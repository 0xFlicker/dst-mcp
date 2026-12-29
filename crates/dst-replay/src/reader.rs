//! Random-access `DSTRPL01` replay reader with O(1) footer seek index, bounded streaming
//! zstd decompression, O(1)-chunk fog & terrain reconstruction, and a 64-chunk LRU cache.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Cursor, Read, Seek, SeekFrom, Write};
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::Arc;

use byteorder::{LittleEndian, ReadBytesExt};
use lru::LruCache;

use crate::codec::{
    decode_chunk, decode_header, decode_index_entries, decode_static_world, DecodedChunk,
};
use crate::legacy::load_legacy_file;
use crate::types::{
    fog_set_tile, FooterSeekEntry, MapOverlaySnap, ReplayError, ReplayEvent, ReplayFrame,
    ReplayMetadata, ReplayStaticWorld, TileDelta, DEFAULT_LRU_CHUNKS, FLAG_HAS_TILE_DELTAS,
    HEADER_SIZE, INDEX_ENTRY_SIZE, KEYFRAME_INTERVAL, MAX_CHUNK_COMPRESSED_BYTES,
    MAX_CHUNK_DECOMPRESSED_BYTES, MAX_INDEX_CHUNKS, MAX_META_JSON_BYTES,
    MAX_STATIC_COMPRESSED_BYTES, MAX_STATIC_DECOMPRESSED_BYTES, MAX_TOTAL_FRAMES, REPLAY_MAGIC,
};

/// Decompresses a zstd payload using a reusable [`zstd::bulk::Decompressor`] when the frame
/// declares a safe bounded content size, falling back to streaming `Read::take` otherwise.
fn decode_zstd_bounded_with(
    decompressor: &mut zstd::bulk::Decompressor<'static>,
    compressed: &[u8],
    max_bytes: usize,
) -> Result<Vec<u8>, ReplayError> {
    if let Ok(Some(exact)) = zstd::zstd_safe::get_frame_content_size(compressed) {
        let exact_usize = usize::try_from(exact).unwrap_or(usize::MAX);
        if exact_usize > max_bytes {
            return Err(ReplayError::Malformed(format!(
                "decompressed zstd payload ({exact} B) exceeds safety budget of {max_bytes} bytes"
            )));
        }
        // Only trust the frame header size for single-shot allocation when it is plausibly
        // bounded relative to the compressed payload length (prevents OOM from forged headers).
        let safe_fast_cap = compressed
            .len()
            .saturating_mul(64)
            .saturating_add(65_536)
            .min(max_bytes);
        if exact_usize <= safe_fast_cap {
            let mut out = Vec::new();
            out.try_reserve_exact(exact_usize).map_err(|_| {
                ReplayError::Malformed(format!(
                    "zstd buffer reservation failed for {exact_usize} bytes"
                ))
            })?;
            out.resize(exact_usize, 0);
            let n = decompressor.decompress_to_buffer(compressed, &mut out)?;
            out.truncate(n);
            return Ok(out);
        }
    }
    decode_zstd_bounded(compressed, max_bytes)
}

/// Decompresses a zstd payload using a bounded streaming `Read::take` limit so zip-bombs
/// fail fast without ever allocating beyond `max_bytes`.
pub(crate) fn decode_zstd_bounded(
    compressed: &[u8],
    max_bytes: usize,
) -> Result<Vec<u8>, ReplayError> {
    let dec = zstd::stream::read::Decoder::with_buffer(compressed)?;
    let mut out = Vec::new();
    let hint = compressed.len().saturating_mul(8).min(max_bytes).min(512 * 1024);
    let _ = out.try_reserve(hint);
    let mut limited = dec.take((max_bytes as u64).saturating_add(1));
    limited.read_to_end(&mut out)?;
    if out.len() > max_bytes {
        return Err(ReplayError::Malformed(format!(
            "decompressed zstd payload exceeds safety budget of {max_bytes} bytes"
        )));
    }
    Ok(out)
}

fn read_exact_bounded(
    file: &mut File,
    offset: u64,
    len: usize,
    max_len: usize,
    file_len: u64,
    label: &'static str,
) -> Result<Vec<u8>, ReplayError> {
    if len > max_len {
        return Err(ReplayError::Malformed(format!(
            "{label} length {len} exceeds max budget {max_len}"
        )));
    }
    let end = offset
        .checked_add(len as u64)
        .ok_or_else(|| ReplayError::Malformed(format!("{label} offset overflow")))?;
    if end > file_len {
        return Err(ReplayError::Malformed(format!(
            "{label} span [{offset}..{end}] exceeds file length {file_len}"
        )));
    }
    let mut buf = Vec::new();
    buf.try_reserve_exact(len)
        .map_err(|_| ReplayError::Malformed(format!("{label} allocation failed for {len} bytes")))?;
    buf.resize(len, 0);
    file.seek(SeekFrom::Start(offset))?;
    file.read_exact(&mut buf)?;
    Ok(buf)
}

enum ReplayBacking {
    Binary {
        file: File,
        index: Vec<FooterSeekEntry>,
        chunk_frame_counts: Vec<u16>,
        /// Prefix sums of `chunk_frame_counts` (`len == index.len() + 1`, last == `total_ticks`).
        chunk_frame_offsets: Vec<u32>,
        decompressor: zstd::bulk::Decompressor<'static>,
        cache: LruCache<usize, Arc<DecodedChunk>>,
    },
    InMemory {
        index: Vec<FooterSeekEntry>,
        chunk_frame_offsets: Vec<u32>,
        chunks: Vec<Arc<DecodedChunk>>,
    },
}

/// Random-access reader for `.dstreplay` (`DSTRPL01`) and imported legacy JSON/JSONL replays.
pub struct ReplayReader {
    meta: ReplayMetadata,
    static_world: ReplayStaticWorld,
    total_ticks: u32,
    flags: u16,
    backing: ReplayBacking,
}

impl ReplayReader {
    /// Opens a canonical `DSTRPL01` `.dstreplay` binary file with a 64-chunk LRU cache.
    pub fn open(path: &Path) -> Result<Self, ReplayError> {
        Self::open_with_cache_capacity(path, DEFAULT_LRU_CHUNKS)
    }

    /// Opens a canonical `DSTRPL01` `.dstreplay` file with a custom chunk LRU capacity.
    pub fn open_with_cache_capacity(path: &Path, lru_chunks: usize) -> Result<Self, ReplayError> {
        let mut file = File::open(path)?;
        let file_len = file.metadata()?.len();
        if file_len < HEADER_SIZE as u64 {
            return Err(ReplayError::Malformed(format!(
                "file length {file_len} shorter than {HEADER_SIZE}-byte header"
            )));
        }

        let mut hdr_buf = [0u8; HEADER_SIZE];
        file.read_exact(&mut hdr_buf)?;
        let header = decode_header(&hdr_buf)?;

        if header.total_ticks > MAX_TOTAL_FRAMES {
            return Err(ReplayError::Malformed(format!(
                "header total_ticks {} exceeds MAX_TOTAL_FRAMES {MAX_TOTAL_FRAMES}",
                header.total_ticks
            )));
        }

        // Validate top-level header offsets against file_len before seeking/allocating.
        if header.static_offset < HEADER_SIZE as u64 || header.static_offset > file_len {
            return Err(ReplayError::Malformed(
                "static_offset outside file bounds".to_string(),
            ));
        }
        if header.chunks_offset < header.static_offset || header.chunks_offset > file_len {
            return Err(ReplayError::Malformed(
                "chunks_offset outside file bounds".to_string(),
            ));
        }
        if header.meta_json_offset < HEADER_SIZE as u64
            || header
                .meta_json_offset
                .checked_add(8)
                .is_none_or(|e| e > file_len)
        {
            return Err(ReplayError::Malformed(
                "meta_json_offset outside file bounds".to_string(),
            ));
        }
        if header.index_offset < HEADER_SIZE as u64
            || header
                .index_offset
                .checked_add(8)
                .is_none_or(|e| e > file_len)
        {
            return Err(ReplayError::Malformed(
                "index_offset outside file bounds".to_string(),
            ));
        }

        // Read metadata JSON block (bounded length + CRC32).
        file.seek(SeekFrom::Start(header.meta_json_offset))?;
        let meta_len = file.read_u32::<LittleEndian>()? as usize;
        let meta_crc_expected = file.read_u32::<LittleEndian>()?;
        let meta_bytes = read_exact_bounded(
            &mut file,
            header.meta_json_offset + 8,
            meta_len,
            MAX_META_JSON_BYTES,
            file_len,
            "metadata",
        )?;
        let meta_crc_actual = crc32fast::hash(&meta_bytes);
        if meta_crc_actual != meta_crc_expected {
            return Err(ReplayError::ChecksumMismatch {
                section: "metadata",
                expected: meta_crc_expected,
                actual: meta_crc_actual,
            });
        }
        let meta: ReplayMetadata = serde_json::from_slice(&meta_bytes)?;

        // Read static world block (bounded compressed & decompressed budgets + CRC32).
        if header
            .static_offset
            .checked_add(12)
            .is_none_or(|e| e > file_len)
        {
            return Err(ReplayError::Malformed(
                "truncated static world block header".to_string(),
            ));
        }
        file.seek(SeekFrom::Start(header.static_offset))?;
        let static_comp_len = file.read_u32::<LittleEndian>()? as usize;
        let static_raw_len = file.read_u32::<LittleEndian>()? as usize;
        let static_crc_expected = file.read_u32::<LittleEndian>()?;
        if static_raw_len > MAX_STATIC_DECOMPRESSED_BYTES {
            return Err(ReplayError::Malformed(format!(
                "static_raw_len {static_raw_len} exceeds max budget {MAX_STATIC_DECOMPRESSED_BYTES}"
            )));
        }
        let static_comp = read_exact_bounded(
            &mut file,
            header.static_offset + 12,
            static_comp_len,
            MAX_STATIC_COMPRESSED_BYTES,
            file_len,
            "static_world",
        )?;
        let static_raw = decode_zstd_bounded(&static_comp, static_raw_len)?;
        if static_raw.len() != static_raw_len {
            return Err(ReplayError::Malformed(format!(
                "static world length mismatch: expected {static_raw_len}, got {}",
                static_raw.len()
            )));
        }
        let static_crc_actual = crc32fast::hash(&static_raw);
        if static_crc_actual != static_crc_expected {
            return Err(ReplayError::ChecksumMismatch {
                section: "static_world",
                expected: static_crc_expected,
                actual: static_crc_actual,
            });
        }
        let static_world = decode_static_world(&static_raw)?;

        // Read footer seek index (`[chunk_count * 24B entries][chunk_count * 2B frame_counts]`).
        file.seek(SeekFrom::Start(header.index_offset))?;
        let chunk_count = file.read_u32::<LittleEndian>()? as usize;
        let idx_crc_expected = file.read_u32::<LittleEndian>()?;
        if chunk_count > MAX_INDEX_CHUNKS {
            return Err(ReplayError::Malformed(format!(
                "footer chunk_count {chunk_count} exceeds max {MAX_INDEX_CHUNKS}"
            )));
        }
        let entries_byte_len = chunk_count
            .checked_mul(INDEX_ENTRY_SIZE)
            .ok_or_else(|| ReplayError::Malformed("footer index byte length overflow".to_string()))?;
        let counts_byte_len = chunk_count
            .checked_mul(2)
            .ok_or_else(|| ReplayError::Malformed("footer frame counts overflow".to_string()))?;
        let total_idx_bytes = entries_byte_len
            .checked_add(counts_byte_len)
            .ok_or_else(|| ReplayError::Malformed("footer total length overflow".to_string()))?;
        let idx_bytes = read_exact_bounded(
            &mut file,
            header.index_offset + 8,
            total_idx_bytes,
            MAX_INDEX_CHUNKS * (INDEX_ENTRY_SIZE + 2),
            file_len,
            "footer_index",
        )?;
        let idx_crc_actual = crc32fast::hash(&idx_bytes);
        if idx_crc_actual != idx_crc_expected {
            return Err(ReplayError::ChecksumMismatch {
                section: "footer_index",
                expected: idx_crc_expected,
                actual: idx_crc_actual,
            });
        }
        let index = decode_index_entries(&idx_bytes[..entries_byte_len], chunk_count)?;
        let mut fc_cursor = Cursor::new(&idx_bytes[entries_byte_len..]);
        let mut chunk_frame_counts = Vec::new();
        chunk_frame_counts
            .try_reserve_exact(chunk_count)
            .map_err(|_| ReplayError::Malformed("frame counts allocation failed".to_string()))?;
        let mut chunk_frame_offsets = Vec::new();
        chunk_frame_offsets
            .try_reserve_exact(chunk_count + 1)
            .map_err(|_| ReplayError::Malformed("frame offsets allocation failed".to_string()))?;
        chunk_frame_offsets.push(0u32);

        let mut frame_sum: u32 = 0;
        for ci in 0..chunk_count {
            let fc = fc_cursor.read_u16::<LittleEndian>()?;
            if fc == 0 {
                return Err(ReplayError::Malformed(format!(
                    "chunk {ci} has frame_count == 0"
                )));
            }
            if header.keyframe_interval > 0 && fc > header.keyframe_interval {
                return Err(ReplayError::Malformed(format!(
                    "chunk {ci} frame_count {fc} exceeds keyframe_interval {}",
                    header.keyframe_interval
                )));
            }
            frame_sum = frame_sum
                .checked_add(fc as u32)
                .ok_or_else(|| ReplayError::Malformed("footer frame sum overflow".to_string()))?;
            chunk_frame_counts.push(fc);
            chunk_frame_offsets.push(frame_sum);
        }

        // Validate footer consistency against header `total_ticks` and strict non-overlapping ranges.
        if frame_sum != header.total_ticks {
            return Err(ReplayError::Malformed(format!(
                "footer frame sum ({frame_sum}) != header total_ticks ({})",
                header.total_ticks
            )));
        }
        let mut prev_end_tick: Option<u32> = None;
        for (ci, entry) in index.iter().enumerate() {
            if entry.start_tick > entry.end_tick {
                return Err(ReplayError::Malformed(format!(
                    "chunk {ci} has start_tick {} > end_tick {}",
                    entry.start_tick, entry.end_tick
                )));
            }
            if let Some(pe) = prev_end_tick {
                if entry.start_tick <= pe {
                    return Err(ReplayError::Malformed(format!(
                        "chunk {ci} start_tick {} overlaps or precedes previous end_tick {pe}",
                        entry.start_tick
                    )));
                }
            }
            prev_end_tick = Some(entry.end_tick);
            if entry.byte_len as usize > MAX_CHUNK_COMPRESSED_BYTES {
                return Err(ReplayError::Malformed(format!(
                    "chunk {ci} byte_len {} exceeds max {MAX_CHUNK_COMPRESSED_BYTES}",
                    entry.byte_len
                )));
            }
            if entry.file_offset < header.chunks_offset {
                return Err(ReplayError::Malformed(format!(
                    "chunk {ci} file_offset {} precedes chunks_offset {}",
                    entry.file_offset, header.chunks_offset
                )));
            }
            let chunk_end = entry
                .file_offset
                .checked_add(entry.byte_len as u64)
                .ok_or_else(|| ReplayError::Malformed("chunk file span overflow".to_string()))?;
            if chunk_end > file_len {
                return Err(ReplayError::Malformed(format!(
                    "chunk {ci} span [{}..{chunk_end}] exceeds file length {file_len}",
                    entry.file_offset
                )));
            }
        }

        let cap = NonZeroUsize::new(lru_chunks.max(1)).expect("nonzero");
        let decompressor = zstd::bulk::Decompressor::new()?;
        Ok(Self {
            meta,
            static_world,
            total_ticks: header.total_ticks,
            flags: header.flags,
            backing: ReplayBacking::Binary {
                file,
                index,
                chunk_frame_counts,
                chunk_frame_offsets,
                decompressor,
                cache: LruCache::new(cap),
            },
        })
    }

    /// Imports a legacy sibling `dst-mcp` JSON or JSONL trace (`dst_combat_sim_replay`,
    /// `dst_ag_sim_replay`, live `.jsonl` demo, `*-trace.json` telemetry, or build-768999
    /// live-harness reference `.jsonl`).
    pub fn open_legacy_jsonl_or_json(path: &Path) -> Result<Self, ReplayError> {
        load_legacy_file(path)
    }

    /// Auto-detects `DSTRPL01` binary vs legacy JSON/JSONL and opens either transparently.
    pub fn open_any(path: &Path) -> Result<Self, ReplayError> {
        let mut f = File::open(path)?;
        let mut magic = [0u8; 8];
        let n = f.read(&mut magic)?;
        drop(f);
        if n == 8 && magic == REPLAY_MAGIC {
            Self::open(path)
        } else {
            Self::open_legacy_jsonl_or_json(path)
        }
    }

    /// Constructs an in-memory [`ReplayReader`] from pre-built metadata, static world, and frames.
    pub fn from_frames(
        mut meta: ReplayMetadata,
        static_world: ReplayStaticWorld,
        frames: Vec<ReplayFrame>,
    ) -> Self {
        let k = if meta.keyframe_interval == 0 {
            meta.keyframe_interval = KEYFRAME_INTERVAL;
            KEYFRAME_INTERVAL as usize
        } else {
            meta.keyframe_interval as usize
        };

        let word_cnt = static_world.fog_word_count();
        let mut running_fog = vec![0u64; word_cnt];
        for (dst, &src) in running_fog
            .iter_mut()
            .zip(static_world.initial_fog_bitset.iter())
        {
            *dst = src;
        }
        let mut running_tiles: BTreeMap<(u16, u16), u16> = BTreeMap::new();

        let mut flags = 0u16;
        let total_ticks = frames.len() as u32;
        let mut index = Vec::new();
        let mut chunk_frame_offsets = vec![0u32];
        let mut chunks = Vec::new();
        let mut offset_acc = 0u32;

        for slice in frames.chunks(k.max(1)) {
            let base_fog = running_fog.clone();
            let base_tile_overrides: Vec<TileDelta> = running_tiles
                .iter()
                .map(|(&(tx, ty), &new_tile)| TileDelta { tx, ty, new_tile })
                .collect();
            let start_tick = slice[0].tick;
            let end_tick = slice[slice.len() - 1].tick;
            let mut arc_frames = Vec::with_capacity(slice.len());
            for f in slice {
                if !f.tile_deltas.is_empty() {
                    flags |= FLAG_HAS_TILE_DELTAS;
                    for td in &f.tile_deltas {
                        running_tiles.insert((td.tx, td.ty), td.new_tile);
                    }
                }
                for &(tx, ty) in &f.fog_deltas {
                    fog_set_tile(
                        &mut running_fog,
                        static_world.width,
                        static_world.height,
                        tx,
                        ty,
                    );
                }
                arc_frames.push(Arc::new(f.clone()));
            }
            offset_acc = offset_acc.saturating_add(slice.len() as u32);
            chunk_frame_offsets.push(offset_acc);
            index.push(FooterSeekEntry {
                start_tick,
                end_tick,
                file_offset: 0,
                byte_len: 0,
                state_hash_lo: 0,
            });
            chunks.push(Arc::new(DecodedChunk {
                frames: arc_frames,
                base_fog,
                base_tile_overrides,
            }));
        }

        Self {
            meta,
            static_world,
            total_ticks,
            flags,
            backing: ReplayBacking::InMemory {
                index,
                chunk_frame_offsets,
                chunks,
            },
        }
    }

    #[inline]
    pub fn meta(&self) -> &ReplayMetadata {
        &self.meta
    }

    #[inline]
    pub fn static_world(&self) -> &ReplayStaticWorld {
        &self.static_world
    }

    /// Total number of recorded frames in this replay (verified against footer frame sum).
    #[inline]
    pub fn total_ticks(&self) -> u32 {
        self.total_ticks
    }

    /// Number of keyframe chunks indexed in the footer.
    #[inline]
    pub fn chunk_count(&self) -> usize {
        self.index_slice().len()
    }

    /// Current number of decoded chunks resident in the LRU cache (0 for in-memory readers).
    #[inline]
    pub fn lru_len(&self) -> usize {
        match &self.backing {
            ReplayBacking::Binary { cache, .. } => cache.len(),
            ReplayBacking::InMemory { .. } => 0,
        }
    }

    /// Returns `(first_tick, last_tick)` recorded in the replay, or `None` if empty.
    pub fn tick_range(&self) -> Option<(u32, u32)> {
        let idx = self.index_slice();
        if idx.is_empty() {
            None
        } else {
            Some((idx[0].start_tick, idx[idx.len() - 1].end_tick))
        }
    }

    #[inline]
    fn index_slice(&self) -> &[FooterSeekEntry] {
        match &self.backing {
            ReplayBacking::Binary { index, .. } => index,
            ReplayBacking::InMemory { index, .. } => index,
        }
    }

    #[inline]
    fn frame_offsets(&self) -> &[u32] {
        match &self.backing {
            ReplayBacking::Binary {
                chunk_frame_offsets,
                ..
            } => chunk_frame_offsets,
            ReplayBacking::InMemory {
                chunk_frame_offsets,
                ..
            } => chunk_frame_offsets,
        }
    }

    fn load_chunk(&mut self, chunk_idx: usize) -> Result<Arc<DecodedChunk>, ReplayError> {
        match &mut self.backing {
            ReplayBacking::InMemory { chunks, .. } => chunks
                .get(chunk_idx)
                .cloned()
                .ok_or(ReplayError::TickOutOfRange {
                    tick: chunk_idx as u32,
                    total_ticks: self.total_ticks,
                }),
            ReplayBacking::Binary {
                file,
                index,
                chunk_frame_counts,
                decompressor,
                cache,
                ..
            } => {
                if let Some(hit) = cache.get(&chunk_idx) {
                    return Ok(Arc::clone(hit));
                }
                let entry = *index.get(chunk_idx).ok_or(ReplayError::TickOutOfRange {
                    tick: chunk_idx as u32,
                    total_ticks: self.total_ticks,
                })?;
                let expected_count = chunk_frame_counts[chunk_idx] as usize;
                let comp_len = entry.byte_len as usize;
                if comp_len > MAX_CHUNK_COMPRESSED_BYTES {
                    return Err(ReplayError::Malformed(format!(
                        "chunk {chunk_idx} compressed size {comp_len} exceeds budget {MAX_CHUNK_COMPRESSED_BYTES}"
                    )));
                }
                file.seek(SeekFrom::Start(entry.file_offset))?;
                let mut comp = Vec::new();
                comp.try_reserve_exact(comp_len).map_err(|_| {
                    ReplayError::Malformed(format!("chunk {chunk_idx} allocation failed"))
                })?;
                comp.resize(comp_len, 0);
                file.read_exact(&mut comp)?;
                let raw =
                    decode_zstd_bounded_with(decompressor, &comp, MAX_CHUNK_DECOMPRESSED_BYTES)?;
                let decoded = decode_chunk(
                    &raw,
                    &self.meta.string_tables,
                    Some(entry.state_hash_lo),
                )?;
                // Verify decoded chunk matches footer index metadata.
                if decoded.frames.len() != expected_count {
                    return Err(ReplayError::Malformed(format!(
                        "chunk {chunk_idx} decoded {} frames, footer declared {expected_count}",
                        decoded.frames.len()
                    )));
                }
                let first_t = decoded.frames[0].tick;
                let last_t = decoded.frames[decoded.frames.len() - 1].tick;
                if first_t != entry.start_tick || last_t != entry.end_tick {
                    return Err(ReplayError::Malformed(format!(
                        "chunk {chunk_idx} tick range [{first_t}..{last_t}] mismatches footer [{}..{}]",
                        entry.start_tick, entry.end_tick
                    )));
                }
                let arc = Arc::new(decoded);
                cache.put(chunk_idx, Arc::clone(&arc));
                Ok(arc)
            }
        }
    }

    /// Locates the chunk containing `tick` (or, for sparse tick timelines where `tick` falls
    /// in a gap between two chunks, the preceding chunk whose last frame is `<= tick`).
    fn find_chunk_for_tick(&self, tick: u32) -> Result<usize, ReplayError> {
        let idx = self.index_slice();
        if idx.is_empty() {
            return Err(ReplayError::TickOutOfRange {
                tick,
                total_ticks: self.total_ticks,
            });
        }
        let first = idx[0].start_tick;
        let last = idx[idx.len() - 1].end_tick;
        if tick < first || tick > last {
            return Err(ReplayError::TickOutOfRange {
                tick,
                total_ticks: self.total_ticks,
            });
        }
        let pos = idx.partition_point(|e| e.end_tick < tick);
        if pos >= idx.len() {
            return Err(ReplayError::TickOutOfRange {
                tick,
                total_ticks: self.total_ticks,
            });
        }
        if idx[pos].start_tick > tick && pos > 0 {
            return Ok(pos - 1);
        }
        Ok(pos)
    }

    /// Reconstructs and returns the frame at simulation tick `tick` in `< 1 ms` via the
    /// footer seek index + 64-chunk LRU cache. On sparse timelines (e.g. 15 Hz recordings),
    /// returns the latest eligible frame with `frame.tick <= tick` (never a future frame).
    pub fn frame_at(&mut self, tick: u32) -> Result<Arc<ReplayFrame>, ReplayError> {
        let ci = self.find_chunk_for_tick(tick)?;
        let chunk = self.load_chunk(ci)?;
        let start_tick = chunk.frames[0].tick;
        if tick >= start_tick {
            let off = (tick - start_tick) as usize;
            if let Some(f) = chunk.frames.get(off) {
                if f.tick == tick {
                    return Ok(Arc::clone(f));
                }
            }
        }
        match chunk.frames.binary_search_by_key(&tick, |f| f.tick) {
            Ok(i) => Ok(Arc::clone(&chunk.frames[i])),
            Err(ins) => {
                let idx = ins.saturating_sub(1);
                Ok(Arc::clone(&chunk.frames[idx]))
            }
        }
    }

    /// Fetches the `idx`-th recorded frame (`0 <= idx < total_ticks()`) in O(log C) via
    /// verified footer chunk frame offsets.
    pub fn frame_by_index(&mut self, idx: u32) -> Result<Arc<ReplayFrame>, ReplayError> {
        if idx >= self.total_ticks {
            return Err(ReplayError::TickOutOfRange {
                tick: idx,
                total_ticks: self.total_ticks,
            });
        }
        let offsets = self.frame_offsets();
        // `offsets` is `[0, c0, c0+c1, ..., total_ticks]`; find chunk where `offsets[ci] <= idx < offsets[ci+1]`.
        let next_pos = offsets.partition_point(|&o| o <= idx);
        let ci = next_pos.saturating_sub(1);
        let local_off = (idx - offsets[ci]) as usize;
        let chunk = self.load_chunk(ci)?;
        chunk
            .frames
            .get(local_off)
            .cloned()
            .ok_or(ReplayError::TickOutOfRange {
                tick: idx,
                total_ticks: self.total_ticks,
            })
    }

    /// Reconstructs the exact cumulative fog-of-war revealed tile bitset at `tick` in O(1) chunks.
    pub fn fog_at(&mut self, tick: u32) -> Result<Vec<u64>, ReplayError> {
        let ci = self.find_chunk_for_tick(tick)?;
        let chunk = self.load_chunk(ci)?;
        let word_cnt = self.static_world.fog_word_count();
        let mut fog = chunk.base_fog.clone();
        if fog.len() < word_cnt {
            fog.resize(word_cnt, 0);
        }
        let w = self.static_world.width;
        let h = self.static_world.height;
        for f in &chunk.frames {
            if f.tick > tick {
                break;
            }
            for &(tx, ty) in &f.fog_deltas {
                fog_set_tile(&mut fog, w, h, tx, ty);
            }
        }
        Ok(fog)
    }

    /// Reconstructs the cumulative terraformed tile overrides `(tx, ty) -> new_tile` applied
    /// from tick 0 up to and including `tick` in **O(1) chunk** using the per-chunk terrain
    /// checkpoint (`base_tile_overrides`) — never rescans chunks `0..ci`!
    pub fn tile_overrides_at(&mut self, tick: u32) -> Result<Vec<TileDelta>, ReplayError> {
        if self.chunk_count() == 0 || (self.flags & FLAG_HAS_TILE_DELTAS) == 0 {
            return Ok(Vec::new());
        }
        let ci = self.find_chunk_for_tick(tick)?;
        let chunk = self.load_chunk(ci)?;
        let mut merged: BTreeMap<(u16, u16), u16> = chunk
            .base_tile_overrides
            .iter()
            .map(|td| ((td.tx, td.ty), td.new_tile))
            .collect();
        for f in &chunk.frames {
            if f.tick > tick {
                break;
            }
            for td in &f.tile_deltas {
                merged.insert((td.tx, td.ty), td.new_tile);
            }
        }
        Ok(merged
            .into_iter()
            .map(|((tx, ty), new_tile)| TileDelta { tx, ty, new_tile })
            .collect())
    }

    /// Collects all [`ReplayEvent`]s occurring in `[from_tick, to_tick]` inclusive.
    pub fn events_in_range(
        &mut self,
        from_tick: u32,
        to_tick: u32,
    ) -> Result<Vec<ReplayEvent>, ReplayError> {
        if from_tick > to_tick || self.chunk_count() == 0 {
            return Ok(Vec::new());
        }
        let idx = self.index_slice();
        let start_c = idx.partition_point(|e| e.end_tick < from_tick);
        let end_c = idx.partition_point(|e| e.start_tick <= to_tick);
        let mut out = Vec::new();
        for ci in start_c..end_c {
            let chunk = self.load_chunk(ci)?;
            for f in &chunk.frames {
                if f.tick < from_tick {
                    continue;
                }
                if f.tick > to_tick {
                    break;
                }
                out.extend(f.events.iter().cloned());
            }
        }
        Ok(out)
    }

    /// Returns `(source_tick, overlay)` for the active MapUNet overlay at or most recently
    /// before `tick` (optionally filtered by `target`).
    pub fn map_overlay_with_tick_at(
        &mut self,
        tick: u32,
        target: Option<&str>,
    ) -> Result<Option<(u32, MapOverlaySnap)>, ReplayError> {
        if self.chunk_count() == 0 {
            return Ok(None);
        }
        let ci = match self.find_chunk_for_tick(tick) {
            Ok(c) => c,
            Err(_) => {
                let idx = self.index_slice();
                if tick > idx[idx.len() - 1].end_tick {
                    idx.len() - 1
                } else {
                    return Ok(None);
                }
            }
        };
        for c_idx in (0..=ci).rev() {
            let chunk = self.load_chunk(c_idx)?;
            for f in chunk.frames.iter().rev() {
                if f.tick > tick {
                    continue;
                }
                if let Some(ov) = &f.map_overlay {
                    if target.is_none_or(|t| t.is_empty() || ov.target == t) {
                        return Ok(Some((f.tick, ov.clone())));
                    }
                }
            }
        }
        Ok(None)
    }

    /// Returns the active MapUNet overlay at or most recently before `tick` (optionally filtered by `target`).
    pub fn map_overlay_at(
        &mut self,
        tick: u32,
        target: Option<&str>,
    ) -> Result<Option<MapOverlaySnap>, ReplayError> {
        Ok(self
            .map_overlay_with_tick_at(tick, target)?
            .map(|(_, ov)| ov))
    }

    /// Exports all frames to a streaming `.jsonl` mirror (1 metadata line + 1 JSON line per frame).
    pub fn export_jsonl(&mut self, path: &Path) -> Result<(), ReplayError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let mut w = BufWriter::new(File::create(path)?);
        let header_line = serde_json::json!({
            "type": "meta",
            "meta": self.meta,
            "total_ticks": self.total_ticks,
            "width": self.static_world.width,
            "height": self.static_world.height,
        });
        serde_json::to_writer(&mut w, &header_line)?;
        w.write_all(b"\n")?;
        for ci in 0..self.chunk_count() {
            let chunk = self.load_chunk(ci)?;
            for f in &chunk.frames {
                serde_json::to_writer(&mut w, f.as_ref())?;
                w.write_all(b"\n")?;
            }
        }
        w.flush()?;
        Ok(())
    }
}
