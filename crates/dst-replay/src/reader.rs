//! Random-access `DSTRPL01` replay reader with O(1) footer seek index and 64-chunk LRU cache.

use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::Arc;

use byteorder::{LittleEndian, ReadBytesExt};
use lru::LruCache;

use crate::codec::{decode_chunk, decode_header, decode_index_entries, decode_static_world, DecodedChunk};
use crate::legacy::load_legacy_file;
use crate::types::{
    fog_set_tile, FooterSeekEntry, MapOverlaySnap, ReplayError, ReplayEvent, ReplayFrame,
    ReplayMetadata, ReplayStaticWorld, DEFAULT_LRU_CHUNKS, HEADER_SIZE, INDEX_ENTRY_SIZE,
    KEYFRAME_INTERVAL, REPLAY_MAGIC,
};

enum ReplayBacking {
    Binary {
        file: File,
        index: Vec<FooterSeekEntry>,
        cache: LruCache<usize, Arc<DecodedChunk>>,
    },
    InMemory {
        index: Vec<FooterSeekEntry>,
        chunks: Vec<Arc<DecodedChunk>>,
    },
}

/// Random-access reader for `.dstreplay` (`DSTRPL01`) and imported legacy JSON/JSONL replays.
pub struct ReplayReader {
    meta: ReplayMetadata,
    static_world: ReplayStaticWorld,
    total_ticks: u32,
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
        let mut hdr_buf = [0u8; HEADER_SIZE];
        file.read_exact(&mut hdr_buf)?;
        let header = decode_header(&hdr_buf)?;

        // Read metadata JSON block.
        file.seek(SeekFrom::Start(header.meta_json_offset))?;
        let meta_len = file.read_u32::<LittleEndian>()? as usize;
        let meta_crc_expected = file.read_u32::<LittleEndian>()?;
        let mut meta_bytes = vec![0u8; meta_len];
        file.read_exact(&mut meta_bytes)?;
        let meta_crc_actual = crc32fast::hash(&meta_bytes);
        if meta_crc_actual != meta_crc_expected {
            return Err(ReplayError::ChecksumMismatch {
                section: "metadata",
                expected: meta_crc_expected,
                actual: meta_crc_actual,
            });
        }
        let meta: ReplayMetadata = serde_json::from_slice(&meta_bytes)?;

        // Read static world block.
        file.seek(SeekFrom::Start(header.static_offset))?;
        let static_comp_len = file.read_u32::<LittleEndian>()? as usize;
        let static_raw_len = file.read_u32::<LittleEndian>()? as usize;
        let static_crc_expected = file.read_u32::<LittleEndian>()?;
        let mut static_comp = vec![0u8; static_comp_len];
        file.read_exact(&mut static_comp)?;
        let static_raw = zstd::decode_all(static_comp.as_slice())?;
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

        // Read footer seek index.
        file.seek(SeekFrom::Start(header.index_offset))?;
        let chunk_count = file.read_u32::<LittleEndian>()? as usize;
        let idx_crc_expected = file.read_u32::<LittleEndian>()?;
        let mut idx_bytes = vec![0u8; chunk_count * INDEX_ENTRY_SIZE];
        file.read_exact(&mut idx_bytes)?;
        let idx_crc_actual = crc32fast::hash(&idx_bytes);
        if idx_crc_actual != idx_crc_expected {
            return Err(ReplayError::ChecksumMismatch {
                section: "footer_index",
                expected: idx_crc_expected,
                actual: idx_crc_actual,
            });
        }
        let index = decode_index_entries(&idx_bytes, chunk_count)?;

        let cap = NonZeroUsize::new(lru_chunks.max(1)).expect("nonzero");
        Ok(Self {
            meta,
            static_world,
            total_ticks: header.total_ticks,
            backing: ReplayBacking::Binary {
                file,
                index,
                cache: LruCache::new(cap),
            },
        })
    }

    /// Imports a legacy sibling `dst-mcp` JSON or JSONL trace (`dst_combat_sim_replay`,
    /// `dst_ag_sim_replay`, live `.jsonl` demo, or `*-trace.json` heuristic telemetry).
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

        let total_ticks = frames.len() as u32;
        let mut index = Vec::new();
        let mut chunks = Vec::new();

        for slice in frames.chunks(k.max(1)) {
            let base_fog = running_fog.clone();
            let start_tick = slice[0].tick;
            let end_tick = slice[slice.len() - 1].tick;
            let mut arc_frames = Vec::with_capacity(slice.len());
            for f in slice {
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
            }));
        }

        Self {
            meta,
            static_world,
            total_ticks,
            backing: ReplayBacking::InMemory { index, chunks },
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

    /// Total number of recorded frames in this replay.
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

    fn load_chunk(&mut self, chunk_idx: usize) -> Result<Arc<DecodedChunk>, ReplayError> {
        match &mut self.backing {
            ReplayBacking::InMemory { chunks, .. } => chunks
                .get(chunk_idx)
                .cloned()
                .ok_or(ReplayError::TickOutOfRange {
                    tick: chunk_idx as u32,
                    total_ticks: self.total_ticks,
                }),
            ReplayBacking::Binary { file, index, cache } => {
                if let Some(hit) = cache.get(&chunk_idx) {
                    return Ok(Arc::clone(hit));
                }
                let entry = *index.get(chunk_idx).ok_or(ReplayError::TickOutOfRange {
                    tick: chunk_idx as u32,
                    total_ticks: self.total_ticks,
                })?;
                file.seek(SeekFrom::Start(entry.file_offset))?;
                let mut comp = vec![0u8; entry.byte_len as usize];
                file.read_exact(&mut comp)?;
                let raw = zstd::decode_all(comp.as_slice())?;
                let decoded = Arc::new(decode_chunk(
                    &raw,
                    &self.meta.string_tables,
                    Some(entry.state_hash_lo),
                )?);
                cache.put(chunk_idx, Arc::clone(&decoded));
                Ok(decoded)
            }
        }
    }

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
        Ok(pos)
    }

    /// Reconstructs and returns the frame at simulation tick `tick` in `< 1 ms` via the
    /// footer seek index + 64-chunk LRU cache.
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
                // Sparse tick timelines (e.g. 15 Hz live traces with even ticks): return nearest <= tick.
                let idx = ins.saturating_sub(1);
                Ok(Arc::clone(&chunk.frames[idx]))
            }
        }
    }

    /// Fetches the `idx`-th recorded frame (`0 <= idx < total_ticks()`), regardless of tick spacing.
    pub fn frame_by_index(&mut self, idx: u32) -> Result<Arc<ReplayFrame>, ReplayError> {
        if idx >= self.total_ticks {
            return Err(ReplayError::TickOutOfRange {
                tick: idx,
                total_ticks: self.total_ticks,
            });
        }
        let k = self.meta.keyframe_interval.max(1) as u32;
        let ci = (idx / k) as usize;
        let off = (idx % k) as usize;
        if ci < self.chunk_count() {
            let chunk = self.load_chunk(ci)?;
            if let Some(f) = chunk.frames.get(off) {
                return Ok(Arc::clone(f));
            }
        }
        // Fallback linear chunk scan if chunks had uneven sizes.
        let mut rem = idx as usize;
        for c_idx in 0..self.chunk_count() {
            let chunk = self.load_chunk(c_idx)?;
            if rem < chunk.frames.len() {
                return Ok(Arc::clone(&chunk.frames[rem]));
            }
            rem -= chunk.frames.len();
        }
        Err(ReplayError::TickOutOfRange {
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

    /// Returns the active MapUNet overlay at or most recently before `tick` (optionally filtered by `target`).
    pub fn map_overlay_at(
        &mut self,
        tick: u32,
        target: Option<&str>,
    ) -> Result<Option<MapOverlaySnap>, ReplayError> {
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
                        return Ok(Some(ov.clone()));
                    }
                }
            }
        }
        Ok(None)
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
