//! Streaming zstd-compressed `DSTRPL01` replay writer with O(1) footer seek index,
//! per-chunk cumulative fog + terrain checkpoints, and checked wire limits.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

use byteorder::{LittleEndian, WriteBytesExt};

use crate::codec::{
    chunk_base_heap_bytes, encode_chunk, encode_header, encode_index_entry, encode_static_world,
    estimate_frame_heap_bytes,
};
use crate::types::{
    fog_set_tile, FileHeader, FooterSeekEntry, ReplayError, ReplayFrame, ReplayMetadata,
    ReplayStaticWorld, StringTableBuilder, TileDelta, FLAG_HAS_ARENA_GRIDS, FLAG_HAS_FOG,
    FLAG_HAS_MAP_OVERLAY, FLAG_HAS_RL_STEPS, FLAG_HAS_TILE_DELTAS, HEADER_SIZE, INDEX_ENTRY_SIZE,
    KEYFRAME_INTERVAL, MAX_ACTION_PROBS_TOP4, MAX_CHUNK_COMPRESSED_BYTES,
    MAX_CHUNK_DECODED_BYTES, MAX_CHUNK_DECOMPRESSED_BYTES, MAX_ENTITIES_PER_FRAME,
    MAX_EVENTS_PER_FRAME, MAX_FOG_DELTAS_PER_FRAME, MAX_INDEX_CHUNKS, MAX_LIGHTS_PER_FRAME,
    MAX_META_JSON_BYTES, MAX_STATIC_COMPRESSED_BYTES, MAX_STATIC_DECOMPRESSED_BYTES,
    MAX_TILE_DELTAS_PER_FRAME, MAX_TOTAL_FRAMES, REPLAY_MAGIC, REPLAY_VERSION,
};

/// Default zstd compression level (level 3 = fast streaming + ~10x compression).
const ZSTD_LEVEL: i32 = 3;

#[inline]
fn checked_section_u32(len: usize, max: usize, label: &str) -> Result<u32, ReplayError> {
    if len > max {
        return Err(ReplayError::Malformed(format!(
            "{label} size {len} exceeds format limit {max}"
        )));
    }
    u32::try_from(len)
        .map_err(|_| ReplayError::Malformed(format!("{label} size {len} exceeds u32::MAX")))
}

/// Streaming writer producing canonical `.dstreplay` (`DSTRPL01`) containers.
pub struct ReplayWriter {
    file: BufWriter<File>,
    meta: ReplayMetadata,
    interner: StringTableBuilder,
    width: u16,
    height: u16,
    keyframe_interval: u16,
    flags: u16,
    static_offset: u64,
    chunks_offset: u64,
    total_ticks: u32,
    last_tick: Option<u32>,
    chunk_buf: Vec<ReplayFrame>,
    /// Fog bitset right before `chunk_buf[0].fog_deltas` were applied.
    chunk_start_fog: Vec<u64>,
    /// Current cumulative fog bitset including all frames pushed so far.
    running_fog: Vec<u64>,
    /// Cumulative terraformed tiles right before `chunk_buf[0].tile_deltas` were applied.
    chunk_start_tile_overrides: Vec<TileDelta>,
    /// Current cumulative terraformed tiles including all frames pushed so far.
    running_tile_overrides: BTreeMap<(u16, u16), u16>,
    /// Decoded heap budget already committed to `chunk_buf` (matches `decode_chunk` exactly).
    chunk_decoded_heap_bytes: usize,
    /// Per-chunk decoded heap cap (defaults to `MAX_CHUNK_DECODED_BYTES`).
    max_chunk_decoded_bytes: usize,
    index: Vec<FooterSeekEntry>,
    chunk_frame_counts: Vec<u16>,
}

impl ReplayWriter {
    /// Creates a new `.dstreplay` file at `path`, writing the static world block immediately
    /// and preparing to stream zstd-compressed chunks of `keyframe_interval` ticks.
    pub fn create(
        path: &Path,
        mut meta: ReplayMetadata,
        static_world: ReplayStaticWorld,
    ) -> Result<Self, ReplayError> {
        let static_raw = encode_static_world(&static_world)?;
        let static_raw_u32 = checked_section_u32(
            static_raw.len(),
            MAX_STATIC_DECOMPRESSED_BYTES,
            "static_world_raw",
        )?;
        let static_crc = crc32fast::hash(&static_raw);
        let static_comp = zstd::encode_all(static_raw.as_slice(), ZSTD_LEVEL)?;
        let static_comp_u32 = checked_section_u32(
            static_comp.len(),
            MAX_STATIC_COMPRESSED_BYTES,
            "static_world_compressed",
        )?;

        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);

        // Reserve 64-byte header (backfilled cleanly in `finish()`).
        writer.write_all(&[0u8; HEADER_SIZE])?;

        let static_offset = HEADER_SIZE as u64;
        writer.write_u32::<LittleEndian>(static_comp_u32)?;
        writer.write_u32::<LittleEndian>(static_raw_u32)?;
        writer.write_u32::<LittleEndian>(static_crc)?;
        writer.write_all(&static_comp)?;
        writer.flush()?;

        let chunks_offset = writer.stream_position()?;

        if meta.keyframe_interval == 0 {
            meta.keyframe_interval = KEYFRAME_INTERVAL;
        }
        let keyframe_interval = meta.keyframe_interval;
        let interner = StringTableBuilder::from_tables(&meta.string_tables);

        let word_cnt = static_world.fog_word_count();
        let mut running_fog = vec![0u64; word_cnt];
        for (dst, &src) in running_fog
            .iter_mut()
            .zip(static_world.initial_fog_bitset.iter())
        {
            *dst = src;
        }

        let mut flags = 0u16;
        if static_world.arena_grid.is_some() {
            flags |= FLAG_HAS_ARENA_GRIDS;
        }
        if running_fog.iter().any(|&w| w != 0) {
            flags |= FLAG_HAS_FOG;
        }

        Ok(Self {
            file: writer,
            meta,
            interner,
            width: static_world.width,
            height: static_world.height,
            keyframe_interval,
            flags,
            static_offset,
            chunks_offset,
            total_ticks: 0,
            last_tick: None,
            chunk_buf: Vec::with_capacity(keyframe_interval as usize),
            chunk_start_fog: running_fog.clone(),
            running_fog,
            chunk_start_tile_overrides: Vec::new(),
            running_tile_overrides: BTreeMap::new(),
            chunk_decoded_heap_bytes: 0,
            max_chunk_decoded_bytes: MAX_CHUNK_DECODED_BYTES,
            index: Vec::new(),
            chunk_frame_counts: Vec::new(),
        })
    }

    #[cfg(test)]
    pub(crate) fn set_max_chunk_decoded_bytes_for_test(&mut self, max_bytes: usize) {
        self.max_chunk_decoded_bytes = max_bytes;
    }

    /// Updates the replay outcome string before `finish()`.
    pub fn set_outcome(&mut self, outcome: impl Into<String>) {
        self.meta.outcome = outcome.into();
    }

    /// Mutable access to metadata before `finish()`.
    pub fn meta_mut(&mut self) -> &mut ReplayMetadata {
        &mut self.meta
    }

    /// Appends a single simulation frame, validating format ceilings before committing
    /// and flushing a zstd-compressed chunk every `keyframe_interval` ticks.
    pub fn push_frame(&mut self, frame: &ReplayFrame) -> Result<(), ReplayError> {
        if let Some(prev) = self.last_tick {
            if frame.tick <= prev {
                return Err(ReplayError::NonMonotonicTick {
                    prev_tick: prev,
                    tick: frame.tick,
                });
            }
        }
        let next_total = self
            .total_ticks
            .checked_add(1)
            .ok_or_else(|| ReplayError::Malformed("total_ticks u32 overflow".to_string()))?;
        if next_total > MAX_TOTAL_FRAMES {
            return Err(ReplayError::Malformed(format!(
                "total_ticks {next_total} exceeds MAX_TOTAL_FRAMES {MAX_TOTAL_FRAMES}"
            )));
        }

        // Validate shared per-frame cardinality ceilings BEFORE mutating writer state.
        if frame.entities.len() > MAX_ENTITIES_PER_FRAME {
            return Err(ReplayError::Malformed(format!(
                "entities length {} exceeds max {MAX_ENTITIES_PER_FRAME}",
                frame.entities.len()
            )));
        }
        if frame.lights.len() > MAX_LIGHTS_PER_FRAME {
            return Err(ReplayError::Malformed(format!(
                "lights length {} exceeds max {MAX_LIGHTS_PER_FRAME}",
                frame.lights.len()
            )));
        }
        if frame.tile_deltas.len() > MAX_TILE_DELTAS_PER_FRAME {
            return Err(ReplayError::Malformed(format!(
                "tile_deltas length {} exceeds max {MAX_TILE_DELTAS_PER_FRAME}",
                frame.tile_deltas.len()
            )));
        }
        if frame.fog_deltas.len() > MAX_FOG_DELTAS_PER_FRAME {
            return Err(ReplayError::Malformed(format!(
                "fog_deltas length {} exceeds max {MAX_FOG_DELTAS_PER_FRAME}",
                frame.fog_deltas.len()
            )));
        }
        if frame.events.len() > MAX_EVENTS_PER_FRAME {
            return Err(ReplayError::Malformed(format!(
                "events length {} exceeds max {MAX_EVENTS_PER_FRAME}",
                frame.events.len()
            )));
        }
        if let Some(rl) = &frame.rl_step {
            if rl.action_probs_top4.len() > MAX_ACTION_PROBS_TOP4 {
                return Err(ReplayError::Malformed(format!(
                    "rl_step.action_probs_top4 length {} exceeds max {MAX_ACTION_PROBS_TOP4}",
                    rl.action_probs_top4.len()
                )));
            }
        }
        if let Some(p) = &frame.player {
            if p.tags.len() > u16::MAX as usize {
                return Err(ReplayError::Malformed(format!(
                    "player.tags length {} exceeds u16::MAX",
                    p.tags.len()
                )));
            }
        }
        for e in &frame.entities {
            if e.tags.len() > u16::MAX as usize {
                return Err(ReplayError::Malformed(format!(
                    "entity.tags length {} exceeds u16::MAX",
                    e.tags.len()
                )));
            }
        }

        let frame_heap = estimate_frame_heap_bytes(frame);
        let fresh_base_heap =
            chunk_base_heap_bytes(self.running_fog.len(), self.running_tile_overrides.len());
        if fresh_base_heap.saturating_add(frame_heap) > self.max_chunk_decoded_bytes {
            return Err(ReplayError::Malformed(format!(
                "single frame decoded heap ({fresh_base_heap} + {frame_heap} bytes) exceeds chunk budget {}",
                self.max_chunk_decoded_bytes
            )));
        }

        // Auto-flush the current chunk BEFORE appending `frame` so every chunk written to disk
        // strictly fits within the reader's `MAX_CHUNK_DECODED_BYTES` budget (even on huge
        // 425x425 FullShard worlds with thousands of entities per tick).
        if !self.chunk_buf.is_empty()
            && self.chunk_decoded_heap_bytes.saturating_add(frame_heap)
                > self.max_chunk_decoded_bytes
        {
            self.flush_chunk()?;
        }

        if self.chunk_buf.is_empty() {
            self.chunk_start_fog.clone_from(&self.running_fog);
            self.chunk_start_tile_overrides.clear();
            self.chunk_start_tile_overrides.extend(
                self.running_tile_overrides
                    .iter()
                    .map(|(&(tx, ty), &new_tile)| TileDelta { tx, ty, new_tile }),
            );
            self.chunk_decoded_heap_bytes = fresh_base_heap;
        }

        if !frame.tile_deltas.is_empty() {
            self.flags |= FLAG_HAS_TILE_DELTAS;
            for td in &frame.tile_deltas {
                self.running_tile_overrides
                    .insert((td.tx, td.ty), td.new_tile);
            }
        }
        if !frame.fog_deltas.is_empty() {
            self.flags |= FLAG_HAS_FOG;
            for &(tx, ty) in &frame.fog_deltas {
                fog_set_tile(&mut self.running_fog, self.width, self.height, tx, ty);
            }
        }
        if frame.rl_step.is_some() {
            self.flags |= FLAG_HAS_RL_STEPS;
        }
        if frame.map_overlay.is_some() {
            self.flags |= FLAG_HAS_MAP_OVERLAY;
        }

        self.chunk_buf.push(frame.clone());
        self.chunk_decoded_heap_bytes = self.chunk_decoded_heap_bytes.saturating_add(frame_heap);
        self.last_tick = Some(frame.tick);
        self.total_ticks = next_total;

        if self.chunk_buf.len() >= self.keyframe_interval as usize {
            self.flush_chunk()?;
        }
        Ok(())
    }

    fn flush_chunk(&mut self) -> Result<(), ReplayError> {
        if self.chunk_buf.is_empty() {
            return Ok(());
        }
        let frames = std::mem::take(&mut self.chunk_buf);
        let base_fog = std::mem::take(&mut self.chunk_start_fog);
        let base_tiles = std::mem::take(&mut self.chunk_start_tile_overrides);
        self.chunk_decoded_heap_bytes = 0;
        self.write_chunk_slice(&frames, base_fog, base_tiles)
    }

    fn write_chunk_slice(
        &mut self,
        frames: &[ReplayFrame],
        base_fog: Vec<u64>,
        base_tiles: Vec<TileDelta>,
    ) -> Result<(), ReplayError> {
        if frames.is_empty() {
            return Ok(());
        }
        if self.index.len() >= MAX_INDEX_CHUNKS {
            return Err(ReplayError::Malformed(format!(
                "chunk count exceeds MAX_INDEX_CHUNKS {MAX_INDEX_CHUNKS}"
            )));
        }

        let (raw, state_hash) = encode_chunk(
            frames,
            &base_fog,
            &base_tiles,
            &mut self.meta.string_tables,
            &mut self.interner,
        )?;
        if raw.len() > MAX_CHUNK_DECOMPRESSED_BYTES {
            if frames.len() > 1 {
                return self.bisect_and_write_chunk(frames, base_fog, base_tiles);
            }
            let _ = checked_section_u32(raw.len(), MAX_CHUNK_DECOMPRESSED_BYTES, "chunk_raw")?;
        }

        let compressed = zstd::encode_all(raw.as_slice(), ZSTD_LEVEL)?;
        if compressed.len() > MAX_CHUNK_COMPRESSED_BYTES {
            if frames.len() > 1 {
                return self.bisect_and_write_chunk(frames, base_fog, base_tiles);
            }
            let _ = checked_section_u32(
                compressed.len(),
                MAX_CHUNK_COMPRESSED_BYTES,
                "chunk_compressed",
            )?;
        }

        let start_tick = frames[0].tick;
        let end_tick = frames[frames.len() - 1].tick;
        let frame_count_u16 = u16::try_from(frames.len()).map_err(|_| {
            ReplayError::Malformed("chunk frame count exceeds u16::MAX".to_string())
        })?;
        let byte_len =
            checked_section_u32(compressed.len(), MAX_CHUNK_COMPRESSED_BYTES, "chunk_compressed")?;
        let file_offset = self.file.stream_position()?;
        self.file.write_all(&compressed)?;

        self.index.push(FooterSeekEntry {
            start_tick,
            end_tick,
            file_offset,
            byte_len,
            state_hash_lo: (state_hash & 0xFFFF_FFFF) as u32,
        });
        self.chunk_frame_counts.push(frame_count_u16);
        Ok(())
    }

    fn bisect_and_write_chunk(
        &mut self,
        frames: &[ReplayFrame],
        base_fog: Vec<u64>,
        base_tiles: Vec<TileDelta>,
    ) -> Result<(), ReplayError> {
        let mid = frames.len() / 2;
        let (left, right) = frames.split_at(mid);
        let mut next_fog = base_fog.clone();
        let mut next_tile_map: BTreeMap<(u16, u16), u16> = base_tiles
            .iter()
            .map(|td| ((td.tx, td.ty), td.new_tile))
            .collect();
        for f in left {
            for &(tx, ty) in &f.fog_deltas {
                fog_set_tile(&mut next_fog, self.width, self.height, tx, ty);
            }
            for td in &f.tile_deltas {
                next_tile_map.insert((td.tx, td.ty), td.new_tile);
            }
        }
        let next_tiles: Vec<TileDelta> = next_tile_map
            .into_iter()
            .map(|((tx, ty), new_tile)| TileDelta { tx, ty, new_tile })
            .collect();
        self.write_chunk_slice(left, base_fog, base_tiles)?;
        self.write_chunk_slice(right, next_fog, next_tiles)
    }

    /// Flushes any trailing partial chunk, writes the metadata JSON block, writes the
    /// fixed-stride footer seek index + per-chunk frame counts, and backfills the 64-byte header.
    pub fn finish(mut self) -> Result<(), ReplayError> {
        self.flush_chunk()?;
        self.file.flush()?;

        // Metadata JSON block (with finalized string_tables).
        let meta_json_offset = self.file.stream_position()?;
        let meta_bytes = serde_json::to_vec(&self.meta)?;
        let meta_len_u32 = checked_section_u32(meta_bytes.len(), MAX_META_JSON_BYTES, "metadata")?;
        let meta_crc = crc32fast::hash(&meta_bytes);
        self.file.write_u32::<LittleEndian>(meta_len_u32)?;
        self.file.write_u32::<LittleEndian>(meta_crc)?;
        self.file.write_all(&meta_bytes)?;

        // Footer seek index: `[chunk_count * 24B FooterSeekEntry][chunk_count * 2B frame_count]`.
        let index_offset = self.file.stream_position()?;
        let chunk_count_u32 =
            checked_section_u32(self.index.len(), MAX_INDEX_CHUNKS, "footer_chunks")?;
        let entry_bytes = self
            .index
            .len()
            .checked_mul(INDEX_ENTRY_SIZE + 2)
            .ok_or_else(|| ReplayError::Malformed("footer byte length overflow".to_string()))?;
        let mut idx_raw = Vec::with_capacity(entry_bytes);
        for entry in &self.index {
            encode_index_entry(entry, &mut idx_raw);
        }
        for &fc in &self.chunk_frame_counts {
            idx_raw.write_u16::<LittleEndian>(fc)?;
        }
        let idx_crc = crc32fast::hash(&idx_raw);
        self.file.write_u32::<LittleEndian>(chunk_count_u32)?;
        self.file.write_u32::<LittleEndian>(idx_crc)?;
        self.file.write_all(&idx_raw)?;

        // Backfill 64-byte header at offset 0.
        let header = FileHeader {
            magic: REPLAY_MAGIC,
            version: REPLAY_VERSION,
            flags: self.flags,
            tick_rate_hz: self.meta.tick_rate_hz,
            keyframe_interval: self.keyframe_interval,
            seed: self.meta.seed,
            total_ticks: self.total_ticks,
            shard: self.meta.shard,
            static_offset: self.static_offset,
            chunks_offset: self.chunks_offset,
            index_offset,
            meta_json_offset,
        };
        self.file.flush()?;
        self.file.seek(SeekFrom::Start(0))?;
        self.file.write_all(&encode_header(&header))?;
        self.file.flush()?;
        Ok(())
    }
}
