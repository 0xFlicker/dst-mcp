//! Streaming zstd-compressed `DSTRPL01` replay writer with O(1) footer seek index.

use std::fs::{self, File};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

use byteorder::{LittleEndian, WriteBytesExt};

use crate::codec::{encode_chunk, encode_header, encode_index_entry, encode_static_world};
use crate::types::{
    fog_set_tile, FileHeader, FooterSeekEntry, ReplayError, ReplayFrame, ReplayMetadata,
    ReplayStaticWorld, StringTableBuilder, FLAG_HAS_ARENA_GRIDS, FLAG_HAS_FOG,
    FLAG_HAS_MAP_OVERLAY, FLAG_HAS_RL_STEPS, FLAG_HAS_TILE_DELTAS, HEADER_SIZE, KEYFRAME_INTERVAL,
    REPLAY_MAGIC, REPLAY_VERSION,
};

/// Default zstd compression level (level 3 = fast streaming + ~10x compression).
const ZSTD_LEVEL: i32 = 3;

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
    index: Vec<FooterSeekEntry>,
}

impl ReplayWriter {
    /// Creates a new `.dstreplay` file at `path`, writing the static world block immediately
    /// and preparing to stream zstd-compressed chunks of `keyframe_interval` ticks.
    pub fn create(
        path: &Path,
        mut meta: ReplayMetadata,
        static_world: ReplayStaticWorld,
    ) -> Result<Self, ReplayError> {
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
        let static_raw = encode_static_world(&static_world)?;
        let static_crc = crc32fast::hash(&static_raw);
        let static_comp = zstd::encode_all(static_raw.as_slice(), ZSTD_LEVEL)?;
        writer.write_u32::<LittleEndian>(static_comp.len() as u32)?;
        writer.write_u32::<LittleEndian>(static_raw.len() as u32)?;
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
            index: Vec::new(),
        })
    }

    /// Updates the replay outcome string before `finish()`.
    pub fn set_outcome(&mut self, outcome: impl Into<String>) {
        self.meta.outcome = outcome.into();
    }

    /// Mutable access to metadata before `finish()`.
    pub fn meta_mut(&mut self) -> &mut ReplayMetadata {
        &mut self.meta
    }

    /// Appends a single simulation frame, flushing a zstd-compressed chunk every
    /// `keyframe_interval` ticks.
    pub fn push_frame(&mut self, frame: &ReplayFrame) -> Result<(), ReplayError> {
        if let Some(prev) = self.last_tick {
            if frame.tick < prev {
                return Err(ReplayError::NonMonotonicTick {
                    prev_tick: prev,
                    tick: frame.tick,
                });
            }
        }
        if self.chunk_buf.is_empty() {
            self.chunk_start_fog.clone_from(&self.running_fog);
        }

        if !frame.tile_deltas.is_empty() {
            self.flags |= FLAG_HAS_TILE_DELTAS;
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
        self.last_tick = Some(frame.tick);
        self.total_ticks += 1;

        if self.chunk_buf.len() >= self.keyframe_interval as usize {
            self.flush_chunk()?;
        }
        Ok(())
    }

    fn flush_chunk(&mut self) -> Result<(), ReplayError> {
        if self.chunk_buf.is_empty() {
            return Ok(());
        }
        let start_tick = self.chunk_buf[0].tick;
        let end_tick = self.chunk_buf[self.chunk_buf.len() - 1].tick;

        let (raw, state_hash) = encode_chunk(
            &self.chunk_buf,
            &self.chunk_start_fog,
            &mut self.meta.string_tables,
            &mut self.interner,
        )?;
        let compressed = zstd::encode_all(raw.as_slice(), ZSTD_LEVEL)?;
        let file_offset = self.file.stream_position()?;
        self.file.write_all(&compressed)?;

        self.index.push(FooterSeekEntry {
            start_tick,
            end_tick,
            file_offset,
            byte_len: compressed.len() as u32,
            state_hash_lo: (state_hash & 0xFFFF_FFFF) as u32,
        });

        self.chunk_buf.clear();
        Ok(())
    }

    /// Flushes any trailing partial chunk, writes the metadata JSON block, writes the
    /// fixed-stride footer seek index, and backfills the 64-byte file header.
    pub fn finish(mut self) -> Result<(), ReplayError> {
        self.flush_chunk()?;
        self.file.flush()?;

        // Metadata JSON block (with finalized string_tables).
        let meta_json_offset = self.file.stream_position()?;
        let meta_bytes = serde_json::to_vec(&self.meta)?;
        let meta_crc = crc32fast::hash(&meta_bytes);
        self.file
            .write_u32::<LittleEndian>(meta_bytes.len() as u32)?;
        self.file.write_u32::<LittleEndian>(meta_crc)?;
        self.file.write_all(&meta_bytes)?;

        // Footer seek index.
        let index_offset = self.file.stream_position()?;
        let mut idx_raw = Vec::with_capacity(self.index.len() * crate::types::INDEX_ENTRY_SIZE);
        for entry in &self.index {
            encode_index_entry(entry, &mut idx_raw);
        }
        let idx_crc = crc32fast::hash(&idx_raw);
        self.file
            .write_u32::<LittleEndian>(self.index.len() as u32)?;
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
