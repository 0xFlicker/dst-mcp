//! Binary encoding and decoding for `DSTRPL01` headers, static world, delta-compressed
//! chunks, and footer seek index.
//!
//! All wire length fields use checked conversions (no wrapping narrow casts), and all
//! decoded collections validate counts against remaining payload bytes and use fallible
//! reservations (`try_reserve_exact`) so corrupt inputs never trigger OOM aborts.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::io::{Cursor, Read, Write};

/// Fast non-cryptographic hasher for dense `Guid(u32)` keys inside chunk encode/decode maps.
#[derive(Default)]
struct GuidHasher(u64);

impl Hasher for GuidHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self.0.wrapping_mul(0x517c_c1b7_2722_0a95) ^ (b as u64);
        }
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

type GuidMap<V> = HashMap<Guid, V, BuildHasherDefault<GuidHasher>>;
type GuidSet = HashSet<Guid, BuildHasherDefault<GuidHasher>>;

use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use dst_core::{Guid, Vec3};

use crate::types::{
    ArenaSubtileGrid, EntitySnap, EquipSlotSnap, EventKind, FileHeader, FooterSeekEntry, HeatCell,
    InventoryItemSnap, LightSnap, MapOverlaySnap, MapPeak, PlayerSnap, RankedFrontier, ReplayError,
    ReplayEvent, ReplayFrame, ReplayShard, ReplayStaticWorld, RlStepSnap, RoadPolyline,
    StaticLight, StaticObstacle, StaticWeb, StringTableBuilder, StringTables, TileDelta,
    TopologyNodeSummary, WorldEnv, HEADER_SIZE, INDEX_ENTRY_SIZE, MAX_ACTION_PROBS_TOP4,
    MAX_CHUNK_DECODED_BYTES, MAX_ENTITIES_PER_FRAME, MAX_EVENTS_PER_FRAME,
    MAX_FOG_DELTAS_PER_FRAME, MAX_LIGHTS_PER_FRAME, MAX_NESTED_COUNT, MAX_TILE_CELLS,
    MAX_TILE_DELTAS_PER_FRAME, MAX_WORLD_DIM, REPLAY_MAGIC, REPLAY_VERSION,
};

// Player delta field bitmask.
const PD_POS: u16 = 1 << 0;
const PD_VEL: u16 = 1 << 1;
const PD_ROT: u16 = 1 << 2;
const PD_VITALS: u16 = 1 << 3;
const PD_ENV_LIGHT: u16 = 1 << 4;
const PD_SG_ANIM: u16 = 1 << 5;
const PD_FLAGS: u16 = 1 << 6;
const PD_EQUIP: u16 = 1 << 7;
const PD_INV: u16 = 1 << 8;
const PD_RAYS: u16 = 1 << 9;
const PD_TAGS: u16 = 1 << 10;
const PD_META: u16 = 1 << 11; // guid, prefab, phys_radius

// Entity delta field bitmask.
const ED_POS: u16 = 1 << 0;
const ED_VEL: u16 = 1 << 1;
const ED_ROT: u16 = 1 << 2;
const ED_RADIUS: u16 = 1 << 3;
const ED_SG: u16 = 1 << 4;
const ED_ANIM: u16 = 1 << 5;
const ED_TAGS: u16 = 1 << 6;
const ED_LIGHT: u16 = 1 << 7;
const ED_HP: u16 = 1 << 8;
const ED_FLAGS: u16 = 1 << 9;
const ED_SLOT: u16 = 1 << 10;
const ED_PREFAB: u16 = 1 << 11;

#[inline]
fn checked_u8(len: usize, field: &str) -> Result<u8, ReplayError> {
    u8::try_from(len)
        .map_err(|_| ReplayError::Malformed(format!("{field} length {len} exceeds u8::MAX")))
}

#[inline]
fn checked_u16(len: usize, field: &str) -> Result<u16, ReplayError> {
    u16::try_from(len)
        .map_err(|_| ReplayError::Malformed(format!("{field} length {len} exceeds u16::MAX")))
}

#[inline]
fn checked_u32(len: usize, field: &str) -> Result<u32, ReplayError> {
    u32::try_from(len)
        .map_err(|_| ReplayError::Malformed(format!("{field} length {len} exceeds u32::MAX")))
}

#[inline]
fn checked_max_u32(len: usize, max: usize, field: &str) -> Result<u32, ReplayError> {
    if len > max {
        return Err(ReplayError::Malformed(format!(
            "{field} length {len} exceeds format limit {max}"
        )));
    }
    checked_u32(len, field)
}

#[inline]
pub(crate) fn validate_world_dims(width: u16, height: u16) -> Result<usize, ReplayError> {
    if width > MAX_WORLD_DIM || height > MAX_WORLD_DIM {
        return Err(ReplayError::Malformed(format!(
            "world dimensions {width}x{height} exceed max {MAX_WORLD_DIM}x{MAX_WORLD_DIM}"
        )));
    }
    let cells = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| ReplayError::Malformed("world dimension product overflow".to_string()))?;
    if cells > MAX_TILE_CELLS {
        return Err(ReplayError::Malformed(format!(
            "world cell count {cells} exceeds max {MAX_TILE_CELLS}"
        )));
    }
    Ok(cells)
}

/// Validates ALL per-frame and nested wire collection cardinality & tile-coordinate limits
/// BEFORE any writer or in-memory reader commits state (`F-048`, `F-066`).
pub(crate) fn validate_frame_wire_limits(
    frame: &ReplayFrame,
    world_w: u16,
    world_h: u16,
) -> Result<(), ReplayError> {
    let _ = checked_u32(frame.world_env.phase.len(), "world_env.phase")?;
    let _ = checked_u32(
        frame.world_env.nightmare_phase.len(),
        "world_env.nightmare_phase",
    )?;
    if frame.entities.len() > MAX_ENTITIES_PER_FRAME {
        return Err(ReplayError::Malformed(format!(
            "entities length {} exceeds max {MAX_ENTITIES_PER_FRAME}",
            frame.entities.len()
        )));
    }
    if frame.entities.len() > 1 {
        let mut seen = GuidSet::with_capacity_and_hasher(
            frame.entities.len(),
            BuildHasherDefault::<GuidHasher>::default(),
        );
        for e in &frame.entities {
            if !seen.insert(e.guid) {
                return Err(ReplayError::Malformed(format!(
                    "duplicate entity {} in frame tick {}",
                    e.guid, frame.tick
                )));
            }
        }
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
    for td in &frame.tile_deltas {
        if td.tx >= world_w || td.ty >= world_h {
            return Err(ReplayError::Malformed(format!(
                "tile_delta ({}, {}) out of bounds for {}x{} world",
                td.tx, td.ty, world_w, world_h
            )));
        }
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
    for ev in &frame.events {
        let _ = checked_u32(ev.detail.len(), "event.detail")?;
    }
    if let Some(p) = &frame.player {
        let _ = checked_u16(p.inventory.len(), "player.inventory")?;
        let _ = checked_u16(p.clr_rays.len(), "player.clr_rays")?;
        let _ = checked_u16(p.tags.len(), "player.tags")?;
    }
    for e in &frame.entities {
        let _ = checked_u16(e.tags.len(), "entity.tags")?;
    }
    if let Some(rl) = &frame.rl_step {
        if rl.action_probs_top4.len() > MAX_ACTION_PROBS_TOP4 {
            return Err(ReplayError::Malformed(format!(
                "rl_step.action_probs_top4 length {} exceeds max {MAX_ACTION_PROBS_TOP4}",
                rl.action_probs_top4.len()
            )));
        }
    }
    if let Some(ov) = &frame.map_overlay {
        let _ = checked_u32(ov.target.len(), "map_overlay.target")?;
        let _ = checked_u16(ov.peaks.len(), "map_overlay.peaks")?;
        let _ = checked_u16(ov.ranked_frontiers.len(), "map_overlay.ranked_frontiers")?;
        if ov.heat_cells.len() > MAX_NESTED_COUNT {
            return Err(ReplayError::Malformed(format!(
                "map_overlay.heat_cells length {} exceeds max {MAX_NESTED_COUNT}",
                ov.heat_cells.len()
            )));
        }
    }
    Ok(())
}

/// Pre-allocation byte budget enforced during chunk decoding so repeated large interned
/// strings or expanded collections fail BEFORE allocating beyond `MAX_CHUNK_DECODED_BYTES`.
struct ChunkHeapBudget {
    used: usize,
    limit: usize,
}

impl ChunkHeapBudget {
    #[inline]
    fn with_used(used: usize, limit: usize) -> Result<Self, ReplayError> {
        if used > limit {
            return Err(ReplayError::Malformed(format!(
                "decoded chunk heap {used} exceeds budget {limit}"
            )));
        }
        Ok(Self { used, limit })
    }

    #[inline]
    fn charge(&mut self, bytes: usize) -> Result<(), ReplayError> {
        let next = self.used.saturating_add(bytes);
        if next > self.limit {
            return Err(ReplayError::Malformed(format!(
                "decoded chunk heap {next} exceeds budget {}",
                self.limit
            )));
        }
        self.used = next;
        Ok(())
    }

    #[inline]
    fn release(&mut self, bytes: usize) {
        self.used = self.used.saturating_sub(bytes);
    }

    #[inline]
    fn charge_slice<T>(&mut self, count: usize) -> Result<(), ReplayError> {
        let bytes = count.saturating_mul(std::mem::size_of::<T>());
        self.charge(bytes)
    }

    #[inline]
    fn resolve_str(&mut self, table: &[String], id: u32) -> Result<String, ReplayError> {
        let s = StringTables::resolve(table, id);
        self.charge(s.len())?;
        Ok(s.to_owned())
    }

    /// Drops `s`'s owned heap buffer completely (replacing with empty `String::new()`)
    /// BEFORE crediting its byte length back to the budget (`F-046`).
    #[inline]
    fn drop_string(&mut self, s: &mut String) {
        let old = std::mem::take(s);
        let len = old.len();
        drop(old);
        self.release(len);
    }
}

#[inline]
pub(crate) fn chunk_base_heap_bytes(
    base_fog_words: usize,
    base_tile_overrides_len: usize,
) -> usize {
    base_fog_words
        .saturating_mul(8)
        .saturating_add(base_tile_overrides_len.saturating_mul(6))
}

fn estimate_tags_heap_bytes(tags: &[String]) -> usize {
    let mut bytes = 0usize;
    for tag in tags {
        bytes = bytes
            .saturating_add(std::mem::size_of::<String>())
            .saturating_add(tag.len());
    }
    bytes
}

fn estimate_player_heap_bytes(p: &PlayerSnap) -> usize {
    let mut bytes = std::mem::size_of::<PlayerSnap>()
        .saturating_add(p.prefab.len() + p.sg_state.len() + p.anim.len())
        .saturating_add(p.clr_rays.len().saturating_mul(4))
        .saturating_add(estimate_tags_heap_bytes(&p.tags));
    for eq in p.equip.iter().flatten() {
        bytes = bytes.saturating_add(eq.prefab.len());
    }
    for item in &p.inventory {
        bytes = bytes
            .saturating_add(std::mem::size_of::<InventoryItemSnap>())
            .saturating_add(item.prefab.len());
    }
    bytes
}

fn estimate_entity_heap_bytes(e: &EntitySnap) -> usize {
    std::mem::size_of::<EntitySnap>()
        .saturating_add(e.prefab.len() + e.sg_state.len() + e.anim.len())
        .saturating_add(estimate_tags_heap_bytes(&e.tags))
}

fn estimate_lights_heap_bytes(lights: &[LightSnap]) -> usize {
    let mut bytes = 0usize;
    for l in lights {
        bytes = bytes
            .saturating_add(std::mem::size_of::<LightSnap>())
            .saturating_add(l.prefab.len());
    }
    bytes
}

pub(crate) fn estimate_frame_heap_bytes(f: &ReplayFrame) -> usize {
    let mut bytes = std::mem::size_of::<ReplayFrame>()
        + f.world_env.phase.len()
        + f.world_env.nightmare_phase.len();
    if let Some(p) = &f.player {
        bytes = bytes.saturating_add(estimate_player_heap_bytes(p));
    }
    for e in &f.entities {
        bytes = bytes.saturating_add(estimate_entity_heap_bytes(e));
    }
    bytes = bytes
        .saturating_add(estimate_lights_heap_bytes(&f.lights))
        .saturating_add(f.tile_deltas.len().saturating_mul(std::mem::size_of::<TileDelta>()))
        .saturating_add(f.fog_deltas.len().saturating_mul(4));
    for ev in &f.events {
        bytes = bytes
            .saturating_add(std::mem::size_of::<ReplayEvent>())
            .saturating_add(ev.detail.len());
    }
    if let Some(rl) = &f.rl_step {
        bytes = bytes
            .saturating_add(std::mem::size_of::<RlStepSnap>())
            .saturating_add(rl.verb_name.len())
            .saturating_add(rl.action_probs_top4.len().saturating_mul(8));
    }
    if let Some(ov) = &f.map_overlay {
        bytes = bytes
            .saturating_add(std::mem::size_of::<MapOverlaySnap>() + ov.target.len())
            .saturating_add(ov.peaks.len().saturating_mul(std::mem::size_of::<MapPeak>()))
            .saturating_add(ov.ranked_frontiers.len().saturating_mul(std::mem::size_of::<RankedFrontier>()))
            .saturating_add(ov.heat_cells.len().saturating_mul(std::mem::size_of::<HeatCell>()));
    }
    bytes
}

#[inline]
fn cursor_remaining(c: &Cursor<&[u8]>) -> usize {
    let pos = c.position() as usize;
    c.get_ref().len().saturating_sub(pos)
}

/// Fallible bounded vector allocation checked against remaining buffer bytes and hard cap.
fn alloc_checked_vec<T>(
    c: &Cursor<&[u8]>,
    count: usize,
    min_bytes_per_elem: usize,
    max_elems: usize,
    label: &str,
) -> Result<Vec<T>, ReplayError> {
    if count > max_elems {
        return Err(ReplayError::Malformed(format!(
            "{label} count {count} exceeds limit {max_elems}"
        )));
    }
    let rem = cursor_remaining(c);
    let min_bytes = count
        .checked_mul(min_bytes_per_elem)
        .ok_or_else(|| ReplayError::Malformed(format!("{label} byte count overflow")))?;
    if min_bytes > rem {
        return Err(ReplayError::Malformed(format!(
            "{label} count {count} requires at least {min_bytes} bytes, only {rem} remaining"
        )));
    }
    let mut v = Vec::new();
    v.try_reserve_exact(count)
        .map_err(|_| ReplayError::Malformed(format!("{label} reservation failed for {count}")))?;
    Ok(v)
}

/// Fallible bounded reservation for an existing Vec (used in delta mutation paths).
fn reserve_checked_vec<T>(
    v: &mut Vec<T>,
    c: &Cursor<&[u8]>,
    count: usize,
    min_bytes_per_elem: usize,
    max_elems: usize,
    label: &str,
) -> Result<(), ReplayError> {
    if count > max_elems {
        return Err(ReplayError::Malformed(format!(
            "{label} count {count} exceeds limit {max_elems}"
        )));
    }
    let rem = cursor_remaining(c);
    let min_bytes = count
        .checked_mul(min_bytes_per_elem)
        .ok_or_else(|| ReplayError::Malformed(format!("{label} byte count overflow")))?;
    if min_bytes > rem {
        return Err(ReplayError::Malformed(format!(
            "{label} count {count} requires at least {min_bytes} bytes, only {rem} remaining"
        )));
    }
    v.try_reserve_exact(count)
        .map_err(|_| ReplayError::Malformed(format!("{label} reservation failed for {count}")))?;
    Ok(())
}

pub(crate) fn encode_header(h: &FileHeader) -> [u8; HEADER_SIZE] {
    let mut buf = [0u8; HEADER_SIZE];
    {
        let mut w = &mut buf[..];
        w.write_all(&h.magic).unwrap();
        w.write_u16::<LittleEndian>(h.version).unwrap();
        w.write_u16::<LittleEndian>(h.flags).unwrap();
        w.write_u16::<LittleEndian>(h.tick_rate_hz).unwrap();
        w.write_u16::<LittleEndian>(h.keyframe_interval).unwrap();
        w.write_u64::<LittleEndian>(h.seed).unwrap();
        w.write_u32::<LittleEndian>(h.total_ticks).unwrap();
        w.write_u8(h.shard.as_u8()).unwrap();
        w.write_all(&[0u8; 3]).unwrap();
        w.write_u64::<LittleEndian>(h.static_offset).unwrap();
        w.write_u64::<LittleEndian>(h.chunks_offset).unwrap();
        w.write_u64::<LittleEndian>(h.index_offset).unwrap();
        w.write_u64::<LittleEndian>(h.meta_json_offset).unwrap();
    }
    buf
}

pub(crate) fn decode_header(buf: &[u8; HEADER_SIZE]) -> Result<FileHeader, ReplayError> {
    let mut c = Cursor::new(&buf[..]);
    let mut magic = [0u8; 8];
    c.read_exact(&mut magic)?;
    if magic != REPLAY_MAGIC {
        return Err(ReplayError::InvalidMagic);
    }
    let version = c.read_u16::<LittleEndian>()?;
    if version != REPLAY_VERSION {
        return Err(ReplayError::UnsupportedVersion(version));
    }
    let flags = c.read_u16::<LittleEndian>()?;
    let tick_rate_hz = c.read_u16::<LittleEndian>()?;
    let keyframe_interval = c.read_u16::<LittleEndian>()?;
    let seed = c.read_u64::<LittleEndian>()?;
    let total_ticks = c.read_u32::<LittleEndian>()?;
    let shard = ReplayShard::from_u8(c.read_u8()?);
    let mut pad = [0u8; 3];
    c.read_exact(&mut pad)?;
    let static_offset = c.read_u64::<LittleEndian>()?;
    let chunks_offset = c.read_u64::<LittleEndian>()?;
    let index_offset = c.read_u64::<LittleEndian>()?;
    let meta_json_offset = c.read_u64::<LittleEndian>()?;
    Ok(FileHeader {
        magic,
        version,
        flags,
        tick_rate_hz,
        keyframe_interval,
        seed,
        total_ticks,
        shard,
        static_offset,
        chunks_offset,
        index_offset,
        meta_json_offset,
    })
}

pub(crate) fn encode_index_entry(e: &FooterSeekEntry, out: &mut Vec<u8>) {
    out.write_u32::<LittleEndian>(e.start_tick).unwrap();
    out.write_u32::<LittleEndian>(e.end_tick).unwrap();
    out.write_u64::<LittleEndian>(e.file_offset).unwrap();
    out.write_u32::<LittleEndian>(e.byte_len).unwrap();
    out.write_u32::<LittleEndian>(e.state_hash_lo).unwrap();
}

pub(crate) fn decode_index_entries(
    bytes: &[u8],
    count: usize,
) -> Result<Vec<FooterSeekEntry>, ReplayError> {
    let needed = count
        .checked_mul(INDEX_ENTRY_SIZE)
        .ok_or_else(|| ReplayError::Malformed("footer index size overflow".to_string()))?;
    if bytes.len() < needed {
        return Err(ReplayError::Malformed("truncated footer index".to_string()));
    }
    let mut c = Cursor::new(bytes);
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(count)
        .map_err(|_| ReplayError::Malformed("footer index allocation failed".to_string()))?;
    for _ in 0..count {
        entries.push(FooterSeekEntry {
            start_tick: c.read_u32::<LittleEndian>()?,
            end_tick: c.read_u32::<LittleEndian>()?,
            file_offset: c.read_u64::<LittleEndian>()?,
            byte_len: c.read_u32::<LittleEndian>()?,
            state_hash_lo: c.read_u32::<LittleEndian>()?,
        });
    }
    Ok(entries)
}

fn write_str(out: &mut Vec<u8>, s: &str) -> Result<(), ReplayError> {
    let b = s.as_bytes();
    out.write_u32::<LittleEndian>(checked_u32(b.len(), "string")?)?;
    out.extend_from_slice(b);
    Ok(())
}

fn read_str(c: &mut Cursor<&[u8]>) -> Result<String, ReplayError> {
    let len = c.read_u32::<LittleEndian>()? as usize;
    let rem = cursor_remaining(c);
    if len > rem {
        return Err(ReplayError::Malformed(format!(
            "string length {len} exceeds remaining {rem} bytes"
        )));
    }
    let pos = c.position() as usize;
    let slice = c.get_ref();
    let s = std::str::from_utf8(&slice[pos..pos + len])
        .map_err(|e| ReplayError::Malformed(format!("invalid UTF-8: {e}")))?
        .to_owned();
    c.set_position((pos + len) as u64);
    Ok(s)
}

fn read_str_budgeted(
    c: &mut Cursor<&[u8]>,
    budget: &mut ChunkHeapBudget,
) -> Result<String, ReplayError> {
    let len = c.read_u32::<LittleEndian>()? as usize;
    let rem = cursor_remaining(c);
    if len > rem {
        return Err(ReplayError::Malformed(format!(
            "string length {len} exceeds remaining {rem} bytes"
        )));
    }
    budget.charge(len)?;
    let pos = c.position() as usize;
    let slice = c.get_ref();
    let s = std::str::from_utf8(&slice[pos..pos + len])
        .map_err(|e| ReplayError::Malformed(format!("invalid UTF-8: {e}")))?
        .to_owned();
    c.set_position((pos + len) as u64);
    Ok(s)
}

fn write_vec3(out: &mut Vec<u8>, v: Vec3) {
    out.write_f32::<LittleEndian>(v.x).unwrap();
    out.write_f32::<LittleEndian>(v.y).unwrap();
    out.write_f32::<LittleEndian>(v.z).unwrap();
}

fn read_vec3(c: &mut Cursor<&[u8]>) -> Result<Vec3, ReplayError> {
    Ok(Vec3::new(
        c.read_f32::<LittleEndian>()?,
        c.read_f32::<LittleEndian>()?,
        c.read_f32::<LittleEndian>()?,
    ))
}

fn write_opt_guid(out: &mut Vec<u8>, g: Option<Guid>) {
    match g {
        Some(v) => {
            out.push(1);
            out.write_u32::<LittleEndian>(v.0).unwrap();
        }
        None => out.push(0),
    }
}

fn read_opt_guid(c: &mut Cursor<&[u8]>) -> Result<Option<Guid>, ReplayError> {
    match c.read_u8()? {
        0 => Ok(None),
        _ => Ok(Some(Guid(c.read_u32::<LittleEndian>()?))),
    }
}

fn write_opt_f32(out: &mut Vec<u8>, v: Option<f32>) {
    match v {
        Some(f) => {
            out.push(1);
            out.write_f32::<LittleEndian>(f).unwrap();
        }
        None => out.push(0),
    }
}

fn read_opt_f32(c: &mut Cursor<&[u8]>) -> Result<Option<f32>, ReplayError> {
    match c.read_u8()? {
        0 => Ok(None),
        _ => Ok(Some(c.read_f32::<LittleEndian>()?)),
    }
}

fn write_tag_ids(
    out: &mut Vec<u8>,
    tags: &[String],
    tables: &mut StringTables,
    interner: &mut StringTableBuilder,
) -> Result<(), ReplayError> {
    out.write_u16::<LittleEndian>(checked_u16(tags.len(), "tags")?)?;
    for t in tags {
        let id = interner.intern_tag(tables, t);
        out.write_u32::<LittleEndian>(id)?;
    }
    Ok(())
}

fn read_tag_ids(
    c: &mut Cursor<&[u8]>,
    tables: &StringTables,
    budget: &mut ChunkHeapBudget,
) -> Result<Vec<String>, ReplayError> {
    let n = c.read_u16::<LittleEndian>()? as usize;
    budget.charge_slice::<String>(n)?;
    let mut out = alloc_checked_vec(c, n, 4, u16::MAX as usize, "tags")?;
    for _ in 0..n {
        let id = c.read_u32::<LittleEndian>()?;
        out.push(budget.resolve_str(&tables.tags, id)?);
    }
    Ok(out)
}

/// Encodes [`ReplayStaticWorld`] into raw binary bytes (caller zstd-compresses).
pub(crate) fn encode_static_world(world: &ReplayStaticWorld) -> Result<Vec<u8>, ReplayError> {
    let dim_cells = validate_world_dims(world.width, world.height)?;
    if world.tiles.len() > MAX_TILE_CELLS || (!world.tiles.is_empty() && world.tiles.len() > dim_cells) {
        return Err(ReplayError::Malformed(format!(
            "static tiles length {} invalid for {}x{} (max {MAX_TILE_CELLS})",
            world.tiles.len(),
            world.width,
            world.height
        )));
    }
    let max_fog_words = dim_cells.div_ceil(64).max(1);
    if world.initial_fog_bitset.len() > max_fog_words && !world.initial_fog_bitset.is_empty() {
        return Err(ReplayError::Malformed(format!(
            "initial_fog_bitset length {} exceeds world dimension words {}",
            world.initial_fog_bitset.len(),
            dim_cells.div_ceil(64)
        )));
    }
    let mut out = Vec::with_capacity(world.tiles.len().min(65536) * 2 + 1024);
    out.write_u16::<LittleEndian>(world.width)?;
    out.write_u16::<LittleEndian>(world.height)?;
    out.write_f32::<LittleEndian>(world.tile_scale)?;

    // RLE-encode tiles (count: u16, tile: u16) for compact storage even before zstd.
    out.write_u32::<LittleEndian>(checked_max_u32(world.tiles.len(), MAX_TILE_CELLS, "tiles")?)?;
    let mut i = 0;
    while i < world.tiles.len() {
        let val = world.tiles[i];
        let mut run = 1u32;
        while i + (run as usize) < world.tiles.len()
            && world.tiles[i + (run as usize)] == val
            && run < u16::MAX as u32
        {
            run += 1;
        }
        out.write_u16::<LittleEndian>(run as u16)?;
        out.write_u16::<LittleEndian>(val)?;
        i += run as usize;
    }

    // Optional arena sub-tile grid.
    match &world.arena_grid {
        Some(ag) => {
            out.push(1);
            out.write_f32::<LittleEndian>(ag.size_u)?;
            out.write_f32::<LittleEndian>(ag.grid_res)?;
            out.write_f32::<LittleEndian>(ag.origin_x)?;
            out.write_f32::<LittleEndian>(ag.origin_z)?;
            for grid in [&ag.passable_grid, &ag.road_grid, &ag.web_grid] {
                out.write_u32::<LittleEndian>(checked_max_u32(
                    grid.len(),
                    MAX_NESTED_COUNT,
                    "arena_grid",
                )?)?;
                for &w in grid {
                    out.write_u64::<LittleEndian>(w)?;
                }
            }
        }
        None => out.push(0),
    }

    // Roads.
    out.write_u32::<LittleEndian>(checked_max_u32(
        world.roads.len(),
        MAX_NESTED_COUNT,
        "roads",
    )?)?;
    for r in &world.roads {
        out.push(r.weight);
        out.write_u32::<LittleEndian>(checked_max_u32(
            r.points.len(),
            MAX_NESTED_COUNT,
            "road.points",
        )?)?;
        for p in &r.points {
            out.write_f32::<LittleEndian>(p[0])?;
            out.write_f32::<LittleEndian>(p[1])?;
        }
    }

    // Topology summaries.
    out.write_u32::<LittleEndian>(checked_max_u32(
        world.topology.len(),
        MAX_NESTED_COUNT,
        "topology",
    )?)?;
    for node in &world.topology {
        out.write_u16::<LittleEndian>(node.id)?;
        write_str(&mut out, &node.name)?;
        out.write_u16::<LittleEndian>(checked_u16(node.tags.len(), "topology.tags")?)?;
        for t in &node.tags {
            write_str(&mut out, t)?;
        }
        out.write_f32::<LittleEndian>(node.centroid[0])?;
        out.write_f32::<LittleEndian>(node.centroid[1])?;
        out.write_u32::<LittleEndian>(checked_max_u32(
            node.poly.len(),
            MAX_NESTED_COUNT,
            "topology.poly",
        )?)?;
        for pt in &node.poly {
            out.write_f32::<LittleEndian>(pt[0])?;
            out.write_f32::<LittleEndian>(pt[1])?;
        }
    }

    // Initial fog bitset.
    out.write_u32::<LittleEndian>(checked_max_u32(
        world.initial_fog_bitset.len(),
        MAX_TILE_CELLS.div_ceil(64),
        "initial_fog_bitset",
    )?)?;
    for &w in &world.initial_fog_bitset {
        out.write_u64::<LittleEndian>(w)?;
    }

    // Static obstacles.
    out.write_u32::<LittleEndian>(checked_max_u32(
        world.static_obstacles.len(),
        MAX_NESTED_COUNT,
        "static_obstacles",
    )?)?;
    for o in &world.static_obstacles {
        out.write_u32::<LittleEndian>(o.id)?;
        write_str(&mut out, &o.prefab)?;
        out.write_f32::<LittleEndian>(o.x)?;
        out.write_f32::<LittleEndian>(o.z)?;
        out.write_f32::<LittleEndian>(o.radius)?;
        out.push(o.kind);
        out.push(o.flags);
    }

    // Static lights.
    out.write_u32::<LittleEndian>(checked_max_u32(
        world.static_lights.len(),
        MAX_NESTED_COUNT,
        "static_lights",
    )?)?;
    for l in &world.static_lights {
        out.write_f32::<LittleEndian>(l.x)?;
        out.write_f32::<LittleEndian>(l.z)?;
        out.write_f32::<LittleEndian>(l.radius)?;
        out.push(l.kind);
        out.push(l.flags);
    }

    // Static webs.
    out.write_u32::<LittleEndian>(checked_max_u32(
        world.static_webs.len(),
        MAX_NESTED_COUNT,
        "static_webs",
    )?)?;
    for w in &world.static_webs {
        out.write_f32::<LittleEndian>(w.x)?;
        out.write_f32::<LittleEndian>(w.z)?;
        out.write_f32::<LittleEndian>(w.radius)?;
        out.push(w.kind);
        out.push(w.flags);
    }

    Ok(out)
}

pub(crate) fn decode_static_world(bytes: &[u8]) -> Result<ReplayStaticWorld, ReplayError> {
    let mut c = Cursor::new(bytes);
    let width = c.read_u16::<LittleEndian>()?;
    let height = c.read_u16::<LittleEndian>()?;
    let dim_cells = validate_world_dims(width, height)?;
    let tile_scale = c.read_f32::<LittleEndian>()?;

    let tile_count = c.read_u32::<LittleEndian>()? as usize;
    if tile_count > MAX_TILE_CELLS || (tile_count > 0 && tile_count > dim_cells) {
        return Err(ReplayError::Malformed(format!(
            "tile_count {tile_count} invalid for {width}x{height} (max {MAX_TILE_CELLS})"
        )));
    }
    let mut tiles = Vec::new();
    tiles
        .try_reserve_exact(tile_count)
        .map_err(|_| ReplayError::Malformed("tiles reservation failed".to_string()))?;
    while tiles.len() < tile_count {
        let run = c.read_u16::<LittleEndian>()? as usize;
        let val = c.read_u16::<LittleEndian>()?;
        if run == 0 || tiles.len() + run > tile_count {
            return Err(ReplayError::Malformed("corrupt tile RLE run".to_string()));
        }
        tiles.resize(tiles.len() + run, val);
    }

    let arena_grid = if c.read_u8()? != 0 {
        let size_u = c.read_f32::<LittleEndian>()?;
        let grid_res = c.read_f32::<LittleEndian>()?;
        let origin_x = c.read_f32::<LittleEndian>()?;
        let origin_z = c.read_f32::<LittleEndian>()?;
        let mut read_grid = || -> Result<Vec<u64>, ReplayError> {
            let n = c.read_u32::<LittleEndian>()? as usize;
            let mut v = alloc_checked_vec(&c, n, 8, MAX_NESTED_COUNT, "arena_grid")?;
            for _ in 0..n {
                v.push(c.read_u64::<LittleEndian>()?);
            }
            Ok(v)
        };
        Some(ArenaSubtileGrid {
            size_u,
            grid_res,
            origin_x,
            origin_z,
            passable_grid: read_grid()?,
            road_grid: read_grid()?,
            web_grid: read_grid()?,
        })
    } else {
        None
    };

    let road_cnt = c.read_u32::<LittleEndian>()? as usize;
    let mut roads = alloc_checked_vec(&c, road_cnt, 5, MAX_NESTED_COUNT, "roads")?;
    for _ in 0..road_cnt {
        let weight = c.read_u8()?;
        let pt_cnt = c.read_u32::<LittleEndian>()? as usize;
        let mut points = alloc_checked_vec(&c, pt_cnt, 8, MAX_NESTED_COUNT, "road.points")?;
        for _ in 0..pt_cnt {
            points.push([c.read_f32::<LittleEndian>()?, c.read_f32::<LittleEndian>()?]);
        }
        roads.push(RoadPolyline { weight, points });
    }

    let topo_cnt = c.read_u32::<LittleEndian>()? as usize;
    let mut topology = alloc_checked_vec(&c, topo_cnt, 20, MAX_NESTED_COUNT, "topology")?;
    for _ in 0..topo_cnt {
        let id = c.read_u16::<LittleEndian>()?;
        let name = read_str(&mut c)?;
        let tag_cnt = c.read_u16::<LittleEndian>()? as usize;
        let mut tags = alloc_checked_vec(&c, tag_cnt, 4, u16::MAX as usize, "topology.tags")?;
        for _ in 0..tag_cnt {
            tags.push(read_str(&mut c)?);
        }
        let centroid = [c.read_f32::<LittleEndian>()?, c.read_f32::<LittleEndian>()?];
        let poly_cnt = c.read_u32::<LittleEndian>()? as usize;
        let mut poly = alloc_checked_vec(&c, poly_cnt, 8, MAX_NESTED_COUNT, "topology.poly")?;
        for _ in 0..poly_cnt {
            poly.push([c.read_f32::<LittleEndian>()?, c.read_f32::<LittleEndian>()?]);
        }
        topology.push(TopologyNodeSummary {
            id,
            name,
            tags,
            centroid,
            poly,
        });
    }

    let fog_len = c.read_u32::<LittleEndian>()? as usize;
    let mut initial_fog_bitset =
        alloc_checked_vec(&c, fog_len, 8, MAX_TILE_CELLS.div_ceil(64), "initial_fog")?;
    for _ in 0..fog_len {
        initial_fog_bitset.push(c.read_u64::<LittleEndian>()?);
    }

    let obs_cnt = c.read_u32::<LittleEndian>()? as usize;
    let mut static_obstacles =
        alloc_checked_vec(&c, obs_cnt, 22, MAX_NESTED_COUNT, "static_obstacles")?;
    for _ in 0..obs_cnt {
        static_obstacles.push(StaticObstacle {
            id: c.read_u32::<LittleEndian>()?,
            prefab: read_str(&mut c)?,
            x: c.read_f32::<LittleEndian>()?,
            z: c.read_f32::<LittleEndian>()?,
            radius: c.read_f32::<LittleEndian>()?,
            kind: c.read_u8()?,
            flags: c.read_u8()?,
        });
    }

    let light_cnt = c.read_u32::<LittleEndian>()? as usize;
    let mut static_lights =
        alloc_checked_vec(&c, light_cnt, 14, MAX_NESTED_COUNT, "static_lights")?;
    for _ in 0..light_cnt {
        static_lights.push(StaticLight {
            x: c.read_f32::<LittleEndian>()?,
            z: c.read_f32::<LittleEndian>()?,
            radius: c.read_f32::<LittleEndian>()?,
            kind: c.read_u8()?,
            flags: c.read_u8()?,
        });
    }

    let web_cnt = c.read_u32::<LittleEndian>()? as usize;
    let mut static_webs = alloc_checked_vec(&c, web_cnt, 14, MAX_NESTED_COUNT, "static_webs")?;
    for _ in 0..web_cnt {
        static_webs.push(StaticWeb {
            x: c.read_f32::<LittleEndian>()?,
            z: c.read_f32::<LittleEndian>()?,
            radius: c.read_f32::<LittleEndian>()?,
            kind: c.read_u8()?,
            flags: c.read_u8()?,
        });
    }

    Ok(ReplayStaticWorld {
        width,
        height,
        tile_scale,
        tiles,
        arena_grid,
        roads,
        topology,
        initial_fog_bitset,
        static_obstacles,
        static_lights,
        static_webs,
    })
}

fn encode_world_env(out: &mut Vec<u8>, env: &WorldEnv) -> Result<(), ReplayError> {
    out.write_u32::<LittleEndian>(env.cycles)?;
    write_str(out, &env.phase)?;
    out.write_f32::<LittleEndian>(env.seg_frac)?;
    write_str(out, &env.nightmare_phase)?;
    out.push(u8::from(env.is_full_moon));
    for c in env.ambient_rgb {
        out.write_f32::<LittleEndian>(c)?;
    }
    out.write_f32::<LittleEndian>(env.weather_moisture)?;
    Ok(())
}

fn decode_world_env(
    c: &mut Cursor<&[u8]>,
    budget: &mut ChunkHeapBudget,
) -> Result<WorldEnv, ReplayError> {
    let cycles = c.read_u32::<LittleEndian>()?;
    let phase = read_str_budgeted(c, budget)?;
    let seg_frac = c.read_f32::<LittleEndian>()?;
    let nightmare_phase = read_str_budgeted(c, budget)?;
    let is_full_moon = c.read_u8()? != 0;
    let ambient_rgb = [
        c.read_f32::<LittleEndian>()?,
        c.read_f32::<LittleEndian>()?,
        c.read_f32::<LittleEndian>()?,
    ];
    let weather_moisture = c.read_f32::<LittleEndian>()?;
    Ok(WorldEnv {
        cycles,
        phase,
        seg_frac,
        nightmare_phase,
        is_full_moon,
        ambient_rgb,
        weather_moisture,
    })
}

fn encode_player_full(
    out: &mut Vec<u8>,
    p: &PlayerSnap,
    tables: &mut StringTables,
    interner: &mut StringTableBuilder,
) -> Result<(), ReplayError> {
    out.write_u32::<LittleEndian>(p.guid.0)?;
    let pf_id = interner.intern_prefab(tables, &p.prefab);
    out.write_u32::<LittleEndian>(pf_id)?;
    write_vec3(out, p.pos);
    write_vec3(out, p.vel);
    out.write_f32::<LittleEndian>(p.rot_deg)?;
    out.write_f32::<LittleEndian>(p.phys_radius)?;
    out.write_f32::<LittleEndian>(p.hp)?;
    out.write_f32::<LittleEndian>(p.hp_max)?;
    out.write_f32::<LittleEndian>(p.hunger)?;
    out.write_f32::<LittleEndian>(p.hunger_max)?;
    out.write_f32::<LittleEndian>(p.sanity)?;
    out.write_f32::<LittleEndian>(p.sanity_max)?;
    out.write_f32::<LittleEndian>(p.temperature)?;
    out.write_f32::<LittleEndian>(p.moisture)?;
    out.push(u8::from(p.in_light));
    out.write_f32::<LittleEndian>(p.light_val)?;
    out.write_f32::<LittleEndian>(p.vis_radius)?;
    let sg_id = interner.intern_sg(tables, &p.sg_state);
    out.write_u32::<LittleEndian>(sg_id)?;
    out.write_f32::<LittleEndian>(p.sg_elapsed)?;
    let anim_id = interner.intern_anim(tables, &p.anim);
    out.write_u32::<LittleEndian>(anim_id)?;
    out.write_i32::<LittleEndian>(p.anim_frame)?;
    out.write_u32::<LittleEndian>(p.flags)?;
    for slot in &p.equip {
        match slot {
            Some(eq) => {
                out.push(1);
                let id = interner.intern_prefab(tables, &eq.prefab);
                out.write_u32::<LittleEndian>(id)?;
                out.write_f32::<LittleEndian>(eq.pct)?;
            }
            None => out.push(0),
        }
    }
    out.write_u16::<LittleEndian>(checked_u16(p.inventory.len(), "player.inventory")?)?;
    for item in &p.inventory {
        out.push(item.slot);
        let id = interner.intern_prefab(tables, &item.prefab);
        out.write_u32::<LittleEndian>(id)?;
        out.write_u16::<LittleEndian>(item.count)?;
        out.write_f32::<LittleEndian>(item.pct)?;
    }
    out.write_u16::<LittleEndian>(checked_u16(p.clr_rays.len(), "player.clr_rays")?)?;
    for &r in &p.clr_rays {
        out.write_f32::<LittleEndian>(r)?;
    }
    write_tag_ids(out, &p.tags, tables, interner)?;
    Ok(())
}

fn decode_player_full(
    c: &mut Cursor<&[u8]>,
    tables: &StringTables,
    budget: &mut ChunkHeapBudget,
) -> Result<PlayerSnap, ReplayError> {
    budget.charge(std::mem::size_of::<PlayerSnap>())?;
    let guid = Guid(c.read_u32::<LittleEndian>()?);
    let prefab = budget.resolve_str(&tables.prefabs, c.read_u32::<LittleEndian>()?)?;
    let pos = read_vec3(c)?;
    let vel = read_vec3(c)?;
    let rot_deg = c.read_f32::<LittleEndian>()?;
    let phys_radius = c.read_f32::<LittleEndian>()?;
    let hp = c.read_f32::<LittleEndian>()?;
    let hp_max = c.read_f32::<LittleEndian>()?;
    let hunger = c.read_f32::<LittleEndian>()?;
    let hunger_max = c.read_f32::<LittleEndian>()?;
    let sanity = c.read_f32::<LittleEndian>()?;
    let sanity_max = c.read_f32::<LittleEndian>()?;
    let temperature = c.read_f32::<LittleEndian>()?;
    let moisture = c.read_f32::<LittleEndian>()?;
    let in_light = c.read_u8()? != 0;
    let light_val = c.read_f32::<LittleEndian>()?;
    let vis_radius = c.read_f32::<LittleEndian>()?;
    let sg_state = budget.resolve_str(&tables.sg_states, c.read_u32::<LittleEndian>()?)?;
    let sg_elapsed = c.read_f32::<LittleEndian>()?;
    let anim = budget.resolve_str(&tables.anims, c.read_u32::<LittleEndian>()?)?;
    let anim_frame = c.read_i32::<LittleEndian>()?;
    let flags = c.read_u32::<LittleEndian>()?;
    let mut equip: [Option<EquipSlotSnap>; 3] = [None, None, None];
    for slot in &mut equip {
        if c.read_u8()? != 0 {
            let id = c.read_u32::<LittleEndian>()?;
            let pct = c.read_f32::<LittleEndian>()?;
            *slot = Some(EquipSlotSnap {
                prefab: budget.resolve_str(&tables.prefabs, id)?,
                pct,
            });
        }
    }
    let inv_cnt = c.read_u16::<LittleEndian>()? as usize;
    budget.charge_slice::<InventoryItemSnap>(inv_cnt)?;
    let mut inventory =
        alloc_checked_vec(c, inv_cnt, 11, u16::MAX as usize, "player.inventory")?;
    for _ in 0..inv_cnt {
        let slot = c.read_u8()?;
        let id = c.read_u32::<LittleEndian>()?;
        let count = c.read_u16::<LittleEndian>()?;
        let pct = c.read_f32::<LittleEndian>()?;
        inventory.push(InventoryItemSnap {
            slot,
            prefab: budget.resolve_str(&tables.prefabs, id)?,
            count,
            pct,
        });
    }
    let ray_cnt = c.read_u16::<LittleEndian>()? as usize;
    budget.charge_slice::<f32>(ray_cnt)?;
    let mut clr_rays = alloc_checked_vec(c, ray_cnt, 4, u16::MAX as usize, "player.clr_rays")?;
    for _ in 0..ray_cnt {
        clr_rays.push(c.read_f32::<LittleEndian>()?);
    }
    let tags = read_tag_ids(c, tables, budget)?;
    Ok(PlayerSnap {
        guid,
        prefab,
        pos,
        vel,
        rot_deg,
        phys_radius,
        hp,
        hp_max,
        hunger,
        hunger_max,
        sanity,
        sanity_max,
        temperature,
        moisture,
        in_light,
        light_val,
        vis_radius,
        sg_state,
        sg_elapsed,
        anim,
        anim_frame,
        flags,
        equip,
        inventory,
        clr_rays,
        tags,
    })
}

fn encode_player_delta(
    out: &mut Vec<u8>,
    prev: &PlayerSnap,
    cur: &PlayerSnap,
    tables: &mut StringTables,
    interner: &mut StringTableBuilder,
) -> Result<(), ReplayError> {
    let mut mask = 0u16;
    if prev.pos != cur.pos {
        mask |= PD_POS;
    }
    if prev.vel != cur.vel {
        mask |= PD_VEL;
    }
    if prev.rot_deg.to_bits() != cur.rot_deg.to_bits() {
        mask |= PD_ROT;
    }
    if prev.hp.to_bits() != cur.hp.to_bits()
        || prev.hp_max.to_bits() != cur.hp_max.to_bits()
        || prev.hunger.to_bits() != cur.hunger.to_bits()
        || prev.hunger_max.to_bits() != cur.hunger_max.to_bits()
        || prev.sanity.to_bits() != cur.sanity.to_bits()
        || prev.sanity_max.to_bits() != cur.sanity_max.to_bits()
    {
        mask |= PD_VITALS;
    }
    if prev.temperature.to_bits() != cur.temperature.to_bits()
        || prev.moisture.to_bits() != cur.moisture.to_bits()
        || prev.in_light != cur.in_light
        || prev.light_val.to_bits() != cur.light_val.to_bits()
        || prev.vis_radius.to_bits() != cur.vis_radius.to_bits()
    {
        mask |= PD_ENV_LIGHT;
    }
    if prev.sg_state != cur.sg_state
        || prev.sg_elapsed.to_bits() != cur.sg_elapsed.to_bits()
        || prev.anim != cur.anim
        || prev.anim_frame != cur.anim_frame
    {
        mask |= PD_SG_ANIM;
    }
    if prev.flags != cur.flags {
        mask |= PD_FLAGS;
    }
    if prev.equip != cur.equip {
        mask |= PD_EQUIP;
    }
    if prev.inventory != cur.inventory {
        mask |= PD_INV;
    }
    if prev.clr_rays != cur.clr_rays {
        mask |= PD_RAYS;
    }
    if prev.tags != cur.tags {
        mask |= PD_TAGS;
    }
    if prev.guid != cur.guid
        || prev.prefab != cur.prefab
        || prev.phys_radius.to_bits() != cur.phys_radius.to_bits()
    {
        mask |= PD_META;
    }

    out.write_u16::<LittleEndian>(mask)?;
    if mask & PD_POS != 0 {
        write_vec3(out, cur.pos);
    }
    if mask & PD_VEL != 0 {
        write_vec3(out, cur.vel);
    }
    if mask & PD_ROT != 0 {
        out.write_f32::<LittleEndian>(cur.rot_deg)?;
    }
    if mask & PD_VITALS != 0 {
        out.write_f32::<LittleEndian>(cur.hp)?;
        out.write_f32::<LittleEndian>(cur.hp_max)?;
        out.write_f32::<LittleEndian>(cur.hunger)?;
        out.write_f32::<LittleEndian>(cur.hunger_max)?;
        out.write_f32::<LittleEndian>(cur.sanity)?;
        out.write_f32::<LittleEndian>(cur.sanity_max)?;
    }
    if mask & PD_ENV_LIGHT != 0 {
        out.write_f32::<LittleEndian>(cur.temperature)?;
        out.write_f32::<LittleEndian>(cur.moisture)?;
        out.push(u8::from(cur.in_light));
        out.write_f32::<LittleEndian>(cur.light_val)?;
        out.write_f32::<LittleEndian>(cur.vis_radius)?;
    }
    if mask & PD_SG_ANIM != 0 {
        let sg_id = interner.intern_sg(tables, &cur.sg_state);
        out.write_u32::<LittleEndian>(sg_id)?;
        out.write_f32::<LittleEndian>(cur.sg_elapsed)?;
        let anim_id = interner.intern_anim(tables, &cur.anim);
        out.write_u32::<LittleEndian>(anim_id)?;
        out.write_i32::<LittleEndian>(cur.anim_frame)?;
    }
    if mask & PD_FLAGS != 0 {
        out.write_u32::<LittleEndian>(cur.flags)?;
    }
    if mask & PD_EQUIP != 0 {
        for slot in &cur.equip {
            match slot {
                Some(eq) => {
                    out.push(1);
                    let id = interner.intern_prefab(tables, &eq.prefab);
                    out.write_u32::<LittleEndian>(id)?;
                    out.write_f32::<LittleEndian>(eq.pct)?;
                }
                None => out.push(0),
            }
        }
    }
    if mask & PD_INV != 0 {
        out.write_u16::<LittleEndian>(checked_u16(cur.inventory.len(), "player.inventory")?)?;
        for item in &cur.inventory {
            out.push(item.slot);
            let id = interner.intern_prefab(tables, &item.prefab);
            out.write_u32::<LittleEndian>(id)?;
            out.write_u16::<LittleEndian>(item.count)?;
            out.write_f32::<LittleEndian>(item.pct)?;
        }
    }
    if mask & PD_RAYS != 0 {
        out.write_u16::<LittleEndian>(checked_u16(cur.clr_rays.len(), "player.clr_rays")?)?;
        for &r in &cur.clr_rays {
            out.write_f32::<LittleEndian>(r)?;
        }
    }
    if mask & PD_TAGS != 0 {
        write_tag_ids(out, &cur.tags, tables, interner)?;
    }
    if mask & PD_META != 0 {
        out.write_u32::<LittleEndian>(cur.guid.0)?;
        let pf_id = interner.intern_prefab(tables, &cur.prefab);
        out.write_u32::<LittleEndian>(pf_id)?;
        out.write_f32::<LittleEndian>(cur.phys_radius)?;
    }
    Ok(())
}

fn apply_player_delta(
    c: &mut Cursor<&[u8]>,
    p: &mut PlayerSnap,
    tables: &StringTables,
    budget: &mut ChunkHeapBudget,
) -> Result<(), ReplayError> {
    let mask = c.read_u16::<LittleEndian>()?;
    if mask & PD_POS != 0 {
        p.pos = read_vec3(c)?;
    }
    if mask & PD_VEL != 0 {
        p.vel = read_vec3(c)?;
    }
    if mask & PD_ROT != 0 {
        p.rot_deg = c.read_f32::<LittleEndian>()?;
    }
    if mask & PD_VITALS != 0 {
        p.hp = c.read_f32::<LittleEndian>()?;
        p.hp_max = c.read_f32::<LittleEndian>()?;
        p.hunger = c.read_f32::<LittleEndian>()?;
        p.hunger_max = c.read_f32::<LittleEndian>()?;
        p.sanity = c.read_f32::<LittleEndian>()?;
        p.sanity_max = c.read_f32::<LittleEndian>()?;
    }
    if mask & PD_ENV_LIGHT != 0 {
        p.temperature = c.read_f32::<LittleEndian>()?;
        p.moisture = c.read_f32::<LittleEndian>()?;
        p.in_light = c.read_u8()? != 0;
        p.light_val = c.read_f32::<LittleEndian>()?;
        p.vis_radius = c.read_f32::<LittleEndian>()?;
    }
    if mask & PD_SG_ANIM != 0 {
        budget.drop_string(&mut p.sg_state);
        budget.drop_string(&mut p.anim);
        p.sg_state = budget.resolve_str(&tables.sg_states, c.read_u32::<LittleEndian>()?)?;
        p.sg_elapsed = c.read_f32::<LittleEndian>()?;
        p.anim = budget.resolve_str(&tables.anims, c.read_u32::<LittleEndian>()?)?;
        p.anim_frame = c.read_i32::<LittleEndian>()?;
    }
    if mask & PD_FLAGS != 0 {
        p.flags = c.read_u32::<LittleEndian>()?;
    }
    if mask & PD_EQUIP != 0 {
        for slot in &mut p.equip {
            if let Some(old_eq) = slot.take() {
                let len = old_eq.prefab.len();
                drop(old_eq);
                budget.release(len);
            }
            if c.read_u8()? != 0 {
                let id = c.read_u32::<LittleEndian>()?;
                let pct = c.read_f32::<LittleEndian>()?;
                *slot = Some(EquipSlotSnap {
                    prefab: budget.resolve_str(&tables.prefabs, id)?,
                    pct,
                });
            }
        }
    }
    if mask & PD_INV != 0 {
        let inv_cnt = c.read_u16::<LittleEndian>()? as usize;
        let old_inv = std::mem::take(&mut p.inventory);
        let old_inv_bytes: usize = old_inv
            .iter()
            .map(|it| std::mem::size_of::<InventoryItemSnap>().saturating_add(it.prefab.len()))
            .sum();
        drop(old_inv);
        budget.release(old_inv_bytes);
        budget.charge_slice::<InventoryItemSnap>(inv_cnt)?;
        reserve_checked_vec(&mut p.inventory, c, inv_cnt, 11, u16::MAX as usize, "player.inventory")?;
        for _ in 0..inv_cnt {
            let slot = c.read_u8()?;
            let id = c.read_u32::<LittleEndian>()?;
            let count = c.read_u16::<LittleEndian>()?;
            let pct = c.read_f32::<LittleEndian>()?;
            p.inventory.push(InventoryItemSnap {
                slot,
                prefab: budget.resolve_str(&tables.prefabs, id)?,
                count,
                pct,
            });
        }
    }
    if mask & PD_RAYS != 0 {
        let ray_cnt = c.read_u16::<LittleEndian>()? as usize;
        let old_rays_vec = std::mem::take(&mut p.clr_rays);
        let old_rays = old_rays_vec.len().saturating_mul(4);
        drop(old_rays_vec);
        budget.release(old_rays);
        budget.charge_slice::<f32>(ray_cnt)?;
        reserve_checked_vec(&mut p.clr_rays, c, ray_cnt, 4, u16::MAX as usize, "player.clr_rays")?;
        for _ in 0..ray_cnt {
            p.clr_rays.push(c.read_f32::<LittleEndian>()?);
        }
    }
    if mask & PD_TAGS != 0 {
        let old_tags_vec = std::mem::take(&mut p.tags);
        let old_tags = estimate_tags_heap_bytes(&old_tags_vec);
        drop(old_tags_vec);
        budget.release(old_tags);
        p.tags = read_tag_ids(c, tables, budget)?;
    }
    if mask & PD_META != 0 {
        budget.drop_string(&mut p.prefab);
        p.guid = Guid(c.read_u32::<LittleEndian>()?);
        p.prefab = budget.resolve_str(&tables.prefabs, c.read_u32::<LittleEndian>()?)?;
        p.phys_radius = c.read_f32::<LittleEndian>()?;
    }
    Ok(())
}

fn encode_entity_full(
    out: &mut Vec<u8>,
    e: &EntitySnap,
    tables: &mut StringTables,
    interner: &mut StringTableBuilder,
) -> Result<(), ReplayError> {
    out.write_u32::<LittleEndian>(e.guid.0)?;
    let pf_id = interner.intern_prefab(tables, &e.prefab);
    out.write_u32::<LittleEndian>(pf_id)?;
    write_vec3(out, e.pos);
    write_vec3(out, e.vel);
    out.write_f32::<LittleEndian>(e.rot_deg)?;
    out.write_f32::<LittleEndian>(e.phys_radius)?;
    let sg_id = interner.intern_sg(tables, &e.sg_state);
    out.write_u32::<LittleEndian>(sg_id)?;
    out.write_f32::<LittleEndian>(e.sg_elapsed)?;
    let anim_id = interner.intern_anim(tables, &e.anim);
    out.write_u32::<LittleEndian>(anim_id)?;
    out.write_i32::<LittleEndian>(e.anim_frame)?;
    write_tag_ids(out, &e.tags, tables, interner)?;
    out.write_f32::<LittleEndian>(e.light_radius)?;
    write_opt_f32(out, e.hp);
    write_opt_f32(out, e.hp_max);
    out.write_u32::<LittleEndian>(e.flags)?;
    match e.slot {
        Some(s) => {
            out.push(1);
            out.push(s);
        }
        None => out.push(0),
    }
    Ok(())
}

fn decode_entity_full(
    c: &mut Cursor<&[u8]>,
    tables: &StringTables,
    budget: &mut ChunkHeapBudget,
) -> Result<EntitySnap, ReplayError> {
    let guid = Guid(c.read_u32::<LittleEndian>()?);
    let prefab = budget.resolve_str(&tables.prefabs, c.read_u32::<LittleEndian>()?)?;
    let pos = read_vec3(c)?;
    let vel = read_vec3(c)?;
    let rot_deg = c.read_f32::<LittleEndian>()?;
    let phys_radius = c.read_f32::<LittleEndian>()?;
    let sg_state = budget.resolve_str(&tables.sg_states, c.read_u32::<LittleEndian>()?)?;
    let sg_elapsed = c.read_f32::<LittleEndian>()?;
    let anim = budget.resolve_str(&tables.anims, c.read_u32::<LittleEndian>()?)?;
    let anim_frame = c.read_i32::<LittleEndian>()?;
    let tags = read_tag_ids(c, tables, budget)?;
    let light_radius = c.read_f32::<LittleEndian>()?;
    let hp = read_opt_f32(c)?;
    let hp_max = read_opt_f32(c)?;
    let flags = c.read_u32::<LittleEndian>()?;
    let slot = if c.read_u8()? != 0 {
        Some(c.read_u8()?)
    } else {
        None
    };
    Ok(EntitySnap {
        guid,
        prefab,
        pos,
        vel,
        rot_deg,
        phys_radius,
        sg_state,
        sg_elapsed,
        anim,
        anim_frame,
        tags,
        light_radius,
        hp,
        hp_max,
        flags,
        slot,
    })
}

fn entity_diff_mask(prev: &EntitySnap, cur: &EntitySnap) -> u16 {
    let mut m = 0u16;
    if prev.pos != cur.pos {
        m |= ED_POS;
    }
    if prev.vel != cur.vel {
        m |= ED_VEL;
    }
    if prev.rot_deg.to_bits() != cur.rot_deg.to_bits() {
        m |= ED_ROT;
    }
    if prev.phys_radius.to_bits() != cur.phys_radius.to_bits() {
        m |= ED_RADIUS;
    }
    if prev.sg_state != cur.sg_state || prev.sg_elapsed.to_bits() != cur.sg_elapsed.to_bits() {
        m |= ED_SG;
    }
    if prev.anim != cur.anim || prev.anim_frame != cur.anim_frame {
        m |= ED_ANIM;
    }
    if prev.tags != cur.tags {
        m |= ED_TAGS;
    }
    if prev.light_radius.to_bits() != cur.light_radius.to_bits() {
        m |= ED_LIGHT;
    }
    if prev.hp.map(f32::to_bits) != cur.hp.map(f32::to_bits)
        || prev.hp_max.map(f32::to_bits) != cur.hp_max.map(f32::to_bits)
    {
        m |= ED_HP;
    }
    if prev.flags != cur.flags {
        m |= ED_FLAGS;
    }
    if prev.slot != cur.slot {
        m |= ED_SLOT;
    }
    if prev.prefab != cur.prefab {
        m |= ED_PREFAB;
    }
    m
}

fn encode_entity_delta(
    out: &mut Vec<u8>,
    cur: &EntitySnap,
    mask: u16,
    tables: &mut StringTables,
    interner: &mut StringTableBuilder,
) -> Result<(), ReplayError> {
    out.write_u32::<LittleEndian>(cur.guid.0)?;
    out.write_u16::<LittleEndian>(mask)?;
    if mask & ED_POS != 0 {
        write_vec3(out, cur.pos);
    }
    if mask & ED_VEL != 0 {
        write_vec3(out, cur.vel);
    }
    if mask & ED_ROT != 0 {
        out.write_f32::<LittleEndian>(cur.rot_deg)?;
    }
    if mask & ED_RADIUS != 0 {
        out.write_f32::<LittleEndian>(cur.phys_radius)?;
    }
    if mask & ED_SG != 0 {
        let sg_id = interner.intern_sg(tables, &cur.sg_state);
        out.write_u32::<LittleEndian>(sg_id)?;
        out.write_f32::<LittleEndian>(cur.sg_elapsed)?;
    }
    if mask & ED_ANIM != 0 {
        let anim_id = interner.intern_anim(tables, &cur.anim);
        out.write_u32::<LittleEndian>(anim_id)?;
        out.write_i32::<LittleEndian>(cur.anim_frame)?;
    }
    if mask & ED_TAGS != 0 {
        write_tag_ids(out, &cur.tags, tables, interner)?;
    }
    if mask & ED_LIGHT != 0 {
        out.write_f32::<LittleEndian>(cur.light_radius)?;
    }
    if mask & ED_HP != 0 {
        write_opt_f32(out, cur.hp);
        write_opt_f32(out, cur.hp_max);
    }
    if mask & ED_FLAGS != 0 {
        out.write_u32::<LittleEndian>(cur.flags)?;
    }
    if mask & ED_SLOT != 0 {
        match cur.slot {
            Some(s) => {
                out.push(1);
                out.push(s);
            }
            None => out.push(0),
        }
    }
    if mask & ED_PREFAB != 0 {
        let pf_id = interner.intern_prefab(tables, &cur.prefab);
        out.write_u32::<LittleEndian>(pf_id)?;
    }
    Ok(())
}

fn apply_entity_delta(
    c: &mut Cursor<&[u8]>,
    e: &mut EntitySnap,
    mask: u16,
    tables: &StringTables,
    budget: &mut ChunkHeapBudget,
) -> Result<(), ReplayError> {
    if mask & ED_POS != 0 {
        e.pos = read_vec3(c)?;
    }
    if mask & ED_VEL != 0 {
        e.vel = read_vec3(c)?;
    }
    if mask & ED_ROT != 0 {
        e.rot_deg = c.read_f32::<LittleEndian>()?;
    }
    if mask & ED_RADIUS != 0 {
        e.phys_radius = c.read_f32::<LittleEndian>()?;
    }
    if mask & ED_SG != 0 {
        budget.drop_string(&mut e.sg_state);
        e.sg_state = budget.resolve_str(&tables.sg_states, c.read_u32::<LittleEndian>()?)?;
        e.sg_elapsed = c.read_f32::<LittleEndian>()?;
    }
    if mask & ED_ANIM != 0 {
        budget.drop_string(&mut e.anim);
        e.anim = budget.resolve_str(&tables.anims, c.read_u32::<LittleEndian>()?)?;
        e.anim_frame = c.read_i32::<LittleEndian>()?;
    }
    if mask & ED_TAGS != 0 {
        let old_tags_vec = std::mem::take(&mut e.tags);
        let old_tags = estimate_tags_heap_bytes(&old_tags_vec);
        drop(old_tags_vec);
        budget.release(old_tags);
        e.tags = read_tag_ids(c, tables, budget)?;
    }
    if mask & ED_LIGHT != 0 {
        e.light_radius = c.read_f32::<LittleEndian>()?;
    }
    if mask & ED_HP != 0 {
        e.hp = read_opt_f32(c)?;
        e.hp_max = read_opt_f32(c)?;
    }
    if mask & ED_FLAGS != 0 {
        e.flags = c.read_u32::<LittleEndian>()?;
    }
    if mask & ED_SLOT != 0 {
        e.slot = if c.read_u8()? != 0 {
            Some(c.read_u8()?)
        } else {
            None
        };
    }
    if mask & ED_PREFAB != 0 {
        budget.drop_string(&mut e.prefab);
        e.prefab = budget.resolve_str(&tables.prefabs, c.read_u32::<LittleEndian>()?)?;
    }
    Ok(())
}

fn encode_lights(
    out: &mut Vec<u8>,
    lights: &[LightSnap],
    tables: &mut StringTables,
    interner: &mut StringTableBuilder,
) -> Result<(), ReplayError> {
    out.write_u32::<LittleEndian>(checked_max_u32(
        lights.len(),
        MAX_LIGHTS_PER_FRAME,
        "lights",
    )?)?;
    for l in lights {
        out.write_u32::<LittleEndian>(l.guid.0)?;
        let pf_id = interner.intern_prefab(tables, &l.prefab);
        out.write_u32::<LittleEndian>(pf_id)?;
        out.write_f32::<LittleEndian>(l.x)?;
        out.write_f32::<LittleEndian>(l.z)?;
        out.write_f32::<LittleEndian>(l.radius)?;
        out.write_f32::<LittleEndian>(l.intensity)?;
        for ch in l.colour {
            out.write_f32::<LittleEndian>(ch)?;
        }
    }
    Ok(())
}

fn decode_lights(
    c: &mut Cursor<&[u8]>,
    tables: &StringTables,
    budget: &mut ChunkHeapBudget,
) -> Result<Vec<LightSnap>, ReplayError> {
    let n = c.read_u32::<LittleEndian>()? as usize;
    budget.charge_slice::<LightSnap>(n)?;
    let mut out = alloc_checked_vec(c, n, 36, MAX_LIGHTS_PER_FRAME, "lights")?;
    for _ in 0..n {
        let guid = Guid(c.read_u32::<LittleEndian>()?);
        let prefab = budget.resolve_str(&tables.prefabs, c.read_u32::<LittleEndian>()?)?;
        let x = c.read_f32::<LittleEndian>()?;
        let z = c.read_f32::<LittleEndian>()?;
        let radius = c.read_f32::<LittleEndian>()?;
        let intensity = c.read_f32::<LittleEndian>()?;
        let colour = [
            c.read_f32::<LittleEndian>()?,
            c.read_f32::<LittleEndian>()?,
            c.read_f32::<LittleEndian>()?,
        ];
        out.push(LightSnap {
            guid,
            prefab,
            x,
            z,
            radius,
            intensity,
            colour,
        });
    }
    Ok(out)
}

fn encode_frame_extras(
    out: &mut Vec<u8>,
    frame: &ReplayFrame,
    tables: &mut StringTables,
    interner: &mut StringTableBuilder,
) -> Result<(), ReplayError> {
    // Tile deltas (shared ceiling between writer & reader).
    out.write_u32::<LittleEndian>(checked_max_u32(
        frame.tile_deltas.len(),
        MAX_TILE_DELTAS_PER_FRAME,
        "tile_deltas",
    )?)?;
    for td in &frame.tile_deltas {
        out.write_u16::<LittleEndian>(td.tx)?;
        out.write_u16::<LittleEndian>(td.ty)?;
        out.write_u16::<LittleEndian>(td.new_tile)?;
    }

    // Fog deltas.
    out.write_u32::<LittleEndian>(checked_max_u32(
        frame.fog_deltas.len(),
        MAX_FOG_DELTAS_PER_FRAME,
        "fog_deltas",
    )?)?;
    for &(tx, ty) in &frame.fog_deltas {
        out.write_u16::<LittleEndian>(tx)?;
        out.write_u16::<LittleEndian>(ty)?;
    }

    // Events.
    out.write_u32::<LittleEndian>(checked_max_u32(
        frame.events.len(),
        MAX_EVENTS_PER_FRAME,
        "events",
    )?)?;
    for ev in &frame.events {
        out.write_u32::<LittleEndian>(ev.tick)?;
        out.write_f64::<LittleEndian>(ev.sim_t)?;
        out.push(ev.kind.as_u8());
        write_opt_guid(out, ev.actor);
        write_opt_guid(out, ev.target);
        out.write_f32::<LittleEndian>(ev.value)?;
        write_str(out, &ev.detail)?;
    }

    // RL step.
    match &frame.rl_step {
        Some(rl) => {
            if rl.action_probs_top4.len() > MAX_ACTION_PROBS_TOP4 {
                return Err(ReplayError::Malformed(format!(
                    "rl_step.action_probs_top4 length {} exceeds max {MAX_ACTION_PROBS_TOP4}",
                    rl.action_probs_top4.len()
                )));
            }
            out.push(1);
            out.push(rl.move_dir);
            out.write_f32::<LittleEndian>(rl.move_dx)?;
            out.write_f32::<LittleEndian>(rl.move_dz)?;
            out.write_u16::<LittleEndian>(rl.verb_id)?;
            let vid = interner.intern_verb(tables, &rl.verb_name);
            out.write_u32::<LittleEndian>(vid)?;
            write_opt_guid(out, rl.target_guid);
            out.write_u64::<LittleEndian>(rl.obs_hash)?;
            out.write_f32::<LittleEndian>(rl.reward)?;
            out.write_f32::<LittleEndian>(rl.cum_reward)?;
            out.write_u8(checked_u8(
                rl.action_probs_top4.len(),
                "rl_step.action_probs_top4",
            )?)?;
            for &(act, prob) in &rl.action_probs_top4 {
                out.write_u16::<LittleEndian>(act)?;
                out.write_f32::<LittleEndian>(prob)?;
            }
            out.write_u64::<LittleEndian>(rl.verb_mask)?;
        }
        None => out.push(0),
    }

    // MapUNet overlay.
    match &frame.map_overlay {
        Some(ov) => {
            out.push(1);
            write_str(out, &ov.target)?;
            out.write_u16::<LittleEndian>(checked_u16(ov.peaks.len(), "map_overlay.peaks")?)?;
            for pk in &ov.peaks {
                out.write_f32::<LittleEndian>(pk.wx)?;
                out.write_f32::<LittleEndian>(pk.wz)?;
                out.write_f32::<LittleEndian>(pk.prob)?;
            }
            out.write_u16::<LittleEndian>(checked_u16(
                ov.ranked_frontiers.len(),
                "map_overlay.ranked_frontiers",
            )?)?;
            for fr in &ov.ranked_frontiers {
                out.write_f32::<LittleEndian>(fr.wx)?;
                out.write_f32::<LittleEndian>(fr.wz)?;
                out.write_f32::<LittleEndian>(fr.score)?;
                out.write_f32::<LittleEndian>(fr.expected_time)?;
            }
            out.write_u32::<LittleEndian>(checked_max_u32(
                ov.heat_cells.len(),
                MAX_NESTED_COUNT,
                "map_overlay.heat_cells",
            )?)?;
            for hc in &ov.heat_cells {
                out.write_f32::<LittleEndian>(hc.wx)?;
                out.write_f32::<LittleEndian>(hc.wz)?;
                out.push(hc.prob_u8);
            }
        }
        None => out.push(0),
    }
    Ok(())
}

fn decode_frame_extras(
    c: &mut Cursor<&[u8]>,
    frame: &mut ReplayFrame,
    tables: &StringTables,
    world_dims: (u16, u16),
    budget: &mut ChunkHeapBudget,
) -> Result<(), ReplayError> {
    let (world_w, world_h) = world_dims;
    let td_cnt = c.read_u32::<LittleEndian>()? as usize;
    budget.charge_slice::<TileDelta>(td_cnt)?;
    reserve_checked_vec(
        &mut frame.tile_deltas,
        c,
        td_cnt,
        6,
        MAX_TILE_DELTAS_PER_FRAME,
        "tile_deltas",
    )?;
    for _ in 0..td_cnt {
        let tx = c.read_u16::<LittleEndian>()?;
        let ty = c.read_u16::<LittleEndian>()?;
        let new_tile = c.read_u16::<LittleEndian>()?;
        if tx >= world_w || ty >= world_h {
            return Err(ReplayError::Malformed(format!(
                "tile_delta ({tx}, {ty}) out of bounds for {world_w}x{world_h} world"
            )));
        }
        frame.tile_deltas.push(TileDelta { tx, ty, new_tile });
    }

    let fd_cnt = c.read_u32::<LittleEndian>()? as usize;
    budget.charge(fd_cnt.saturating_mul(4))?;
    reserve_checked_vec(
        &mut frame.fog_deltas,
        c,
        fd_cnt,
        4,
        MAX_FOG_DELTAS_PER_FRAME,
        "fog_deltas",
    )?;
    for _ in 0..fd_cnt {
        frame
            .fog_deltas
            .push((c.read_u16::<LittleEndian>()?, c.read_u16::<LittleEndian>()?));
    }

    let ev_cnt = c.read_u32::<LittleEndian>()? as usize;
    budget.charge_slice::<ReplayEvent>(ev_cnt)?;
    reserve_checked_vec(
        &mut frame.events,
        c,
        ev_cnt,
        23,
        MAX_EVENTS_PER_FRAME,
        "events",
    )?;
    for _ in 0..ev_cnt {
        frame.events.push(ReplayEvent {
            tick: c.read_u32::<LittleEndian>()?,
            sim_t: c.read_f64::<LittleEndian>()?,
            kind: EventKind::from_u8(c.read_u8()?),
            actor: read_opt_guid(c)?,
            target: read_opt_guid(c)?,
            value: c.read_f32::<LittleEndian>()?,
            detail: read_str_budgeted(c, budget)?,
        });
    }

    frame.rl_step = if c.read_u8()? != 0 {
        budget.charge(std::mem::size_of::<RlStepSnap>())?;
        let move_dir = c.read_u8()?;
        let move_dx = c.read_f32::<LittleEndian>()?;
        let move_dz = c.read_f32::<LittleEndian>()?;
        let verb_id = c.read_u16::<LittleEndian>()?;
        let verb_name = budget.resolve_str(&tables.verbs, c.read_u32::<LittleEndian>()?)?;
        let target_guid = read_opt_guid(c)?;
        let obs_hash = c.read_u64::<LittleEndian>()?;
        let reward = c.read_f32::<LittleEndian>()?;
        let cum_reward = c.read_f32::<LittleEndian>()?;
        let top_n = c.read_u8()? as usize;
        if top_n > MAX_ACTION_PROBS_TOP4 {
            return Err(ReplayError::Malformed(format!(
                "rl_step.action_probs_top4 length {top_n} exceeds max {MAX_ACTION_PROBS_TOP4}"
            )));
        }
        budget.charge(top_n.saturating_mul(8))?;
        let mut action_probs_top4 =
            alloc_checked_vec(c, top_n, 6, MAX_ACTION_PROBS_TOP4, "action_probs_top4")?;
        for _ in 0..top_n {
            action_probs_top4.push((c.read_u16::<LittleEndian>()?, c.read_f32::<LittleEndian>()?));
        }
        let verb_mask = c.read_u64::<LittleEndian>()?;
        Some(RlStepSnap {
            move_dir,
            move_dx,
            move_dz,
            verb_id,
            verb_name,
            target_guid,
            obs_hash,
            reward,
            cum_reward,
            action_probs_top4,
            verb_mask,
        })
    } else {
        None
    };

    frame.map_overlay = if c.read_u8()? != 0 {
        budget.charge(std::mem::size_of::<MapOverlaySnap>())?;
        let target = read_str_budgeted(c, budget)?;
        let pk_cnt = c.read_u16::<LittleEndian>()? as usize;
        budget.charge_slice::<MapPeak>(pk_cnt)?;
        let mut peaks = alloc_checked_vec(c, pk_cnt, 12, u16::MAX as usize, "map_overlay.peaks")?;
        for _ in 0..pk_cnt {
            peaks.push(MapPeak {
                wx: c.read_f32::<LittleEndian>()?,
                wz: c.read_f32::<LittleEndian>()?,
                prob: c.read_f32::<LittleEndian>()?,
            });
        }
        let fr_cnt = c.read_u16::<LittleEndian>()? as usize;
        budget.charge_slice::<RankedFrontier>(fr_cnt)?;
        let mut ranked_frontiers =
            alloc_checked_vec(c, fr_cnt, 16, u16::MAX as usize, "map_overlay.frontiers")?;
        for _ in 0..fr_cnt {
            ranked_frontiers.push(RankedFrontier {
                wx: c.read_f32::<LittleEndian>()?,
                wz: c.read_f32::<LittleEndian>()?,
                score: c.read_f32::<LittleEndian>()?,
                expected_time: c.read_f32::<LittleEndian>()?,
            });
        }
        let hc_cnt = c.read_u32::<LittleEndian>()? as usize;
        budget.charge_slice::<HeatCell>(hc_cnt)?;
        let mut heat_cells =
            alloc_checked_vec(c, hc_cnt, 9, MAX_NESTED_COUNT, "map_overlay.heat_cells")?;
        for _ in 0..hc_cnt {
            heat_cells.push(HeatCell {
                wx: c.read_f32::<LittleEndian>()?,
                wz: c.read_f32::<LittleEndian>()?,
                prob_u8: c.read_u8()?,
            });
        }
        Some(MapOverlaySnap {
            target,
            peaks,
            ranked_frontiers,
            heat_cells,
        })
    } else {
        None
    };

    Ok(())
}

/// Decoded chunk held in the [`crate::ReplayReader`] LRU cache.
#[derive(Clone, Debug)]
pub(crate) struct DecodedChunk {
    pub frames: Vec<std::sync::Arc<ReplayFrame>>,
    /// Fog bitset immediately BEFORE `frames[0].fog_deltas` are applied.
    pub base_fog: Vec<u64>,
    /// Cumulative terraformed tile overrides immediately BEFORE `frames[0].tile_deltas` are applied.
    pub base_tile_overrides: Vec<TileDelta>,
}

/// Encodes a chunk of `1..=KEYFRAME_INTERVAL` frames (1 keyframe + delta frames)
/// alongside the chunk's starting fog & cumulative tile-override checkpoints.
/// Returns `(raw_bytes, state_hash)`.
pub(crate) fn encode_chunk(
    frames: &[ReplayFrame],
    base_fog: &[u64],
    base_tile_overrides: &[TileDelta],
    tables: &mut StringTables,
    interner: &mut StringTableBuilder,
) -> Result<(Vec<u8>, u64), ReplayError> {
    if frames.is_empty() {
        return Err(ReplayError::Malformed("cannot encode empty chunk".to_string()));
    }
    let tick_count_u16 = checked_u16(frames.len(), "chunk.frames")?;
    let mut body =
        Vec::with_capacity(frames.len() * 256 + base_fog.len() * 8 + base_tile_overrides.len() * 6);

    // Base fog bitset checkpoint (prior to frame 0's fog_deltas).
    body.write_u32::<LittleEndian>(checked_max_u32(
        base_fog.len(),
        MAX_TILE_CELLS.div_ceil(64),
        "chunk.base_fog",
    )?)?;
    for &w in base_fog {
        body.write_u64::<LittleEndian>(w)?;
    }

    // Base cumulative tile overrides checkpoint (prior to frame 0's tile_deltas -> O(1)-chunk terrain seek!).
    body.write_u32::<LittleEndian>(checked_max_u32(
        base_tile_overrides.len(),
        MAX_TILE_CELLS,
        "chunk.base_tile_overrides",
    )?)?;
    for td in base_tile_overrides {
        body.write_u16::<LittleEndian>(td.tx)?;
        body.write_u16::<LittleEndian>(td.ty)?;
        body.write_u16::<LittleEndian>(td.new_tile)?;
    }

    // Keyframe (frames[0]).
    let kf = &frames[0];
    body.write_u32::<LittleEndian>(kf.tick)?;
    body.write_f64::<LittleEndian>(kf.sim_t)?;
    encode_world_env(&mut body, &kf.world_env)?;
    match &kf.player {
        Some(p) => {
            body.push(1);
            encode_player_full(&mut body, p, tables, interner)?;
        }
        None => body.push(0),
    }
    body.write_u32::<LittleEndian>(checked_max_u32(
        kf.entities.len(),
        MAX_ENTITIES_PER_FRAME,
        "entities",
    )?)?;
    for e in &kf.entities {
        encode_entity_full(&mut body, e, tables, interner)?;
    }
    encode_lights(&mut body, &kf.lights, tables, interner)?;
    encode_frame_extras(&mut body, kf, tables, interner)?;

    // Delta frames (frames[1..]).
    for win in frames.windows(2) {
        let prev = &win[0];
        let cur = &win[1];
        if cur.entities.len() > MAX_ENTITIES_PER_FRAME {
            return Err(ReplayError::Malformed(format!(
                "entities length {} exceeds max {MAX_ENTITIES_PER_FRAME}",
                cur.entities.len()
            )));
        }
        body.write_u32::<LittleEndian>(cur.tick)?;
        body.write_f64::<LittleEndian>(cur.sim_t)?;

        if cur.world_env != prev.world_env {
            body.push(1);
            encode_world_env(&mut body, &cur.world_env)?;
        } else {
            body.push(0);
        }

        // Player state transition: 0=None, 1=Full, 2=Delta.
        match (&prev.player, &cur.player) {
            (_, None) => body.push(0),
            (None, Some(cp)) => {
                body.push(1);
                encode_player_full(&mut body, cp, tables, interner)?;
            }
            (Some(pp), Some(cp)) => {
                body.push(2);
                encode_player_delta(&mut body, pp, cp, tables, interner)?;
            }
        }

        // Entities diff by GUID.
        let prev_map: GuidMap<&EntitySnap> = prev.entities.iter().map(|e| (e.guid, e)).collect();
        let cur_map: GuidMap<&EntitySnap> = cur.entities.iter().map(|e| (e.guid, e)).collect();

        let mut removed = Vec::new();
        for pe in &prev.entities {
            if !cur_map.contains_key(&pe.guid) {
                removed.push(pe.guid.0);
            }
        }
        let mut spawned = Vec::new();
        let mut updated = Vec::new();
        for ce in &cur.entities {
            match prev_map.get(&ce.guid) {
                None => spawned.push(ce),
                Some(pe) => {
                    let m = entity_diff_mask(pe, ce);
                    if m != 0 {
                        updated.push((ce, m));
                    }
                }
            }
        }

        body.write_u32::<LittleEndian>(checked_max_u32(
            removed.len(),
            MAX_ENTITIES_PER_FRAME,
            "entities.removed",
        )?)?;
        for g in removed {
            body.write_u32::<LittleEndian>(g)?;
        }
        body.write_u32::<LittleEndian>(checked_max_u32(
            spawned.len(),
            MAX_ENTITIES_PER_FRAME,
            "entities.spawned",
        )?)?;
        for se in spawned {
            encode_entity_full(&mut body, se, tables, interner)?;
        }
        body.write_u32::<LittleEndian>(checked_max_u32(
            updated.len(),
            MAX_ENTITIES_PER_FRAME,
            "entities.updated",
        )?)?;
        for (ue, m) in updated {
            encode_entity_delta(&mut body, ue, m, tables, interner)?;
        }

        if cur.lights != prev.lights {
            body.push(1);
            encode_lights(&mut body, &cur.lights, tables, interner)?;
        } else {
            body.push(0);
        }

        encode_frame_extras(&mut body, cur, tables, interner)?;
    }

    let crc = crc32fast::hash(&body);
    let mut fnv: u64 = 0xcbf29ce484222325;
    for &b in &body {
        fnv ^= b as u64;
        fnv = fnv.wrapping_mul(0x100000001b3);
    }
    let state_hash = (fnv & 0xFFFF_FFFF_0000_0000) | (crc as u64);

    let mut full = Vec::with_capacity(14 + body.len());
    full.write_u32::<LittleEndian>(frames[0].tick)?;
    full.write_u16::<LittleEndian>(tick_count_u16)?;
    full.write_u64::<LittleEndian>(state_hash)?;
    full.extend_from_slice(&body);
    Ok((full, state_hash))
}

pub(crate) fn decode_chunk(
    raw: &[u8],
    tables: &StringTables,
    expected_hash_lo: Option<u32>,
    world_dims: (u16, u16),
) -> Result<DecodedChunk, ReplayError> {
    decode_chunk_with_budget(
        raw,
        tables,
        expected_hash_lo,
        world_dims,
        MAX_CHUNK_DECODED_BYTES,
    )
}

pub(crate) fn decode_chunk_with_budget(
    raw: &[u8],
    tables: &StringTables,
    expected_hash_lo: Option<u32>,
    world_dims: (u16, u16),
    max_decoded_bytes: usize,
) -> Result<DecodedChunk, ReplayError> {
    if raw.len() < 14 {
        return Err(ReplayError::Malformed(
            "chunk shorter than 14-byte header".to_string(),
        ));
    }
    let (world_w, world_h) = world_dims;
    let mut c = Cursor::new(raw);
    let _start_tick = c.read_u32::<LittleEndian>()?;
    let tick_count = c.read_u16::<LittleEndian>()? as usize;
    let state_hash = c.read_u64::<LittleEndian>()?;
    if tick_count == 0 {
        return Err(ReplayError::Malformed("chunk has 0 frames".to_string()));
    }
    let body_crc = crc32fast::hash(&raw[14..]);
    let header_crc = (state_hash & 0xFFFF_FFFF) as u32;
    if body_crc != header_crc {
        return Err(ReplayError::ChecksumMismatch {
            section: "chunk_body",
            expected: header_crc,
            actual: body_crc,
        });
    }
    if let Some(exp) = expected_hash_lo {
        if exp != header_crc {
            return Err(ReplayError::ChecksumMismatch {
                section: "chunk_index",
                expected: exp,
                actual: header_crc,
            });
        }
    }

    let mut base_budget = ChunkHeapBudget::with_used(0, max_decoded_bytes)?;
    let fog_len = c.read_u32::<LittleEndian>()? as usize;
    base_budget.charge(fog_len.saturating_mul(8))?;
    let mut base_fog =
        alloc_checked_vec(&c, fog_len, 8, MAX_TILE_CELLS.div_ceil(64), "chunk.base_fog")?;
    for _ in 0..fog_len {
        base_fog.push(c.read_u64::<LittleEndian>()?);
    }

    let base_tile_cnt = c.read_u32::<LittleEndian>()? as usize;
    base_budget.charge(base_tile_cnt.saturating_mul(6))?;
    let mut base_tile_overrides = alloc_checked_vec(
        &c,
        base_tile_cnt,
        6,
        MAX_TILE_CELLS,
        "chunk.base_tile_overrides",
    )?;
    for _ in 0..base_tile_cnt {
        let tx = c.read_u16::<LittleEndian>()?;
        let ty = c.read_u16::<LittleEndian>()?;
        let new_tile = c.read_u16::<LittleEndian>()?;
        if tx >= world_w || ty >= world_h {
            return Err(ReplayError::Malformed(format!(
                "base_tile_override ({tx}, {ty}) out of bounds for {world_w}x{world_h} world"
            )));
        }
        base_tile_overrides.push(TileDelta { tx, ty, new_tile });
    }

    let mut frames = alloc_checked_vec(&c, tick_count, 12, u16::MAX as usize, "chunk.frames")?;
    let mut decoded_heap_bytes: usize =
        chunk_base_heap_bytes(base_fog.len(), base_tile_overrides.len());

    // Keyframe — pre-charge EVERY interned string and collection against remaining budget
    // BEFORE allocating so repeated large interned strings cannot OOM before rejection!
    let mut kf_budget = ChunkHeapBudget::with_used(decoded_heap_bytes, max_decoded_bytes)?;
    kf_budget.charge(std::mem::size_of::<ReplayFrame>())?;
    let mut cur = ReplayFrame {
        tick: c.read_u32::<LittleEndian>()?,
        sim_t: c.read_f64::<LittleEndian>()?,
        world_env: decode_world_env(&mut c, &mut kf_budget)?,
        player: if c.read_u8()? != 0 {
            Some(decode_player_full(&mut c, tables, &mut kf_budget)?)
        } else {
            None
        },
        entities: {
            let n = c.read_u32::<LittleEndian>()? as usize;
            kf_budget.charge_slice::<EntitySnap>(n)?;
            let mut v = alloc_checked_vec(&c, n, 60, MAX_ENTITIES_PER_FRAME, "entities")?;
            for _ in 0..n {
                v.push(decode_entity_full(&mut c, tables, &mut kf_budget)?);
            }
            v
        },
        lights: decode_lights(&mut c, tables, &mut kf_budget)?,
        tile_deltas: Vec::new(),
        fog_deltas: Vec::new(),
        events: Vec::new(),
        rl_step: None,
        map_overlay: None,
    };
    decode_frame_extras(&mut c, &mut cur, tables, world_dims, &mut kf_budget)?;

    // Reject duplicate entity GUIDs on decode as well (even for 1-frame chunks — `F-077`).
    let mut ent_idx: GuidMap<usize> = GuidMap::with_capacity_and_hasher(
        cur.entities.len(),
        BuildHasherDefault::<GuidHasher>::default(),
    );
    for (i, e) in cur.entities.iter().enumerate() {
        if ent_idx.insert(e.guid, i).is_some() {
            return Err(ReplayError::Malformed(format!(
                "duplicate entity {} in chunk keyframe tick {}",
                e.guid, cur.tick
            )));
        }
    }

    let kf_bytes = estimate_frame_heap_bytes(&cur);
    decoded_heap_bytes = decoded_heap_bytes.saturating_add(kf_bytes);
    if tick_count == 1 {
        // Move the sole frame directly into `frames` (ZERO clone -> peak stays `base + kf_bytes`)!
        if decoded_heap_bytes > max_decoded_bytes {
            return Err(ReplayError::Malformed(format!(
                "decoded chunk heap {decoded_heap_bytes} exceeds budget {max_decoded_bytes}"
            )));
        }
        frames.push(std::sync::Arc::new(cur));
        return Ok(DecodedChunk {
            frames,
            base_fog,
            base_tile_overrides,
        });
    }
    // Non-final frame: cloning retains both `frames[0]` and working `cur` simultaneously!
    let kf_clone_peak = decoded_heap_bytes.saturating_add(kf_bytes);
    if kf_clone_peak > max_decoded_bytes {
        return Err(ReplayError::Malformed(format!(
            "decoded chunk peak heap {kf_clone_peak} (including working copy) exceeds budget {max_decoded_bytes}"
        )));
    }
    frames.push(std::sync::Arc::new(cur.clone()));

    for frame_idx in 1..tick_count {
        // Drop and deallocate previous tick's transient Vecs completely (NEVER `.clear()`,
        // which would retain backing Vec capacity uncharged across the next decode — `F-046`)!
        cur.tile_deltas = Vec::new();
        cur.fog_deltas = Vec::new();
        cur.events = Vec::new();
        cur.rl_step = None;
        cur.map_overlay = None;

        // Account for any retained Vec backing capacity on `cur.entities` alongside `len()`.
        let entities_excess_cap = cur
            .entities
            .capacity()
            .saturating_sub(cur.entities.len())
            .saturating_mul(std::mem::size_of::<EntitySnap>());
        let working_live = estimate_frame_heap_bytes(&cur).saturating_add(entities_excess_cap);
        let mut frame_budget = ChunkHeapBudget::with_used(
            decoded_heap_bytes.saturating_add(working_live),
            max_decoded_bytes,
        )?;
        cur.tick = c.read_u32::<LittleEndian>()?;
        cur.sim_t = c.read_f64::<LittleEndian>()?;

        if c.read_u8()? != 0 {
            let old_env = std::mem::take(&mut cur.world_env);
            let old_env_bytes = old_env.phase.len().saturating_add(old_env.nightmare_phase.len());
            drop(old_env);
            frame_budget.release(old_env_bytes);
            cur.world_env = decode_world_env(&mut c, &mut frame_budget)?;
        }

        match c.read_u8()? {
            0 => {
                if let Some(old_p) = cur.player.take() {
                    let old_bytes = estimate_player_heap_bytes(&old_p);
                    drop(old_p);
                    frame_budget.release(old_bytes);
                }
            }
            1 => {
                if let Some(old_p) = cur.player.take() {
                    let old_bytes = estimate_player_heap_bytes(&old_p);
                    drop(old_p);
                    frame_budget.release(old_bytes);
                }
                cur.player = Some(decode_player_full(&mut c, tables, &mut frame_budget)?);
            }
            2 => {
                let p = cur.player.as_mut().ok_or_else(|| {
                    ReplayError::Malformed("player delta without previous player".to_string())
                })?;
                apply_player_delta(&mut c, p, tables, &mut frame_budget)?;
            }
            other => {
                return Err(ReplayError::Malformed(format!(
                    "unknown player delta tag {other}"
                )))
            }
        }

        let rem_cnt = c.read_u32::<LittleEndian>()? as usize;
        if rem_cnt > 0 {
            let mut removed_set =
                alloc_checked_vec(&c, rem_cnt, 4, MAX_ENTITIES_PER_FRAME, "entities.removed")?;
            for _ in 0..rem_cnt {
                removed_set.push(Guid(c.read_u32::<LittleEndian>()?));
            }
            let old_cap_bytes = cur
                .entities
                .capacity()
                .saturating_mul(std::mem::size_of::<EntitySnap>());
            let mut removed_inner_bytes = 0usize;
            cur.entities.retain(|e| {
                if removed_set.contains(&e.guid) {
                    removed_inner_bytes = removed_inner_bytes
                        .saturating_add(e.prefab.len() + e.sg_state.len() + e.anim.len())
                        .saturating_add(estimate_tags_heap_bytes(&e.tags));
                    false
                } else {
                    true
                }
            });
            if cur.entities.is_empty() {
                // Guaranteed full deallocation of backing buffer when all entities are removed.
                cur.entities = Vec::new();
            } else {
                cur.entities.shrink_to_fit();
            }
            let new_cap_bytes = cur
                .entities
                .capacity()
                .saturating_mul(std::mem::size_of::<EntitySnap>());
            // Only credit actually freed backing capacity alongside dropped inner String/Vec data.
            frame_budget.release(
                removed_inner_bytes.saturating_add(old_cap_bytes.saturating_sub(new_cap_bytes)),
            );
            ent_idx.clear();
            for (i, e) in cur.entities.iter().enumerate() {
                ent_idx.insert(e.guid, i);
            }
        }

        let spawn_cnt = c.read_u32::<LittleEndian>()? as usize;
        if cur.entities.len().saturating_add(spawn_cnt) > MAX_ENTITIES_PER_FRAME {
            return Err(ReplayError::Malformed(format!(
                "entity count {} exceeds max {MAX_ENTITIES_PER_FRAME}",
                cur.entities.len().saturating_add(spawn_cnt)
            )));
        }
        frame_budget.charge_slice::<EntitySnap>(spawn_cnt)?;
        reserve_checked_vec(
            &mut cur.entities,
            &c,
            spawn_cnt,
            60,
            MAX_ENTITIES_PER_FRAME,
            "entities.spawned",
        )?;
        for _ in 0..spawn_cnt {
            let e = decode_entity_full(&mut c, tables, &mut frame_budget)?;
            let idx = cur.entities.len();
            if ent_idx.insert(e.guid, idx).is_some() {
                return Err(ReplayError::Malformed(format!(
                    "duplicate spawned entity {} in chunk tick {}",
                    e.guid, cur.tick
                )));
            }
            cur.entities.push(e);
        }

        let upd_cnt = c.read_u32::<LittleEndian>()? as usize;
        if upd_cnt > MAX_ENTITIES_PER_FRAME || upd_cnt.saturating_mul(6) > cursor_remaining(&c) {
            return Err(ReplayError::Malformed(format!(
                "entities.updated count {upd_cnt} exceeds remaining payload"
            )));
        }
        for _ in 0..upd_cnt {
            let guid = Guid(c.read_u32::<LittleEndian>()?);
            let mask = c.read_u16::<LittleEndian>()?;
            let &idx = ent_idx.get(&guid).ok_or_else(|| {
                ReplayError::Malformed(format!("delta update for missing {guid}"))
            })?;
            apply_entity_delta(&mut c, &mut cur.entities[idx], mask, tables, &mut frame_budget)?;
        }

        if c.read_u8()? != 0 {
            let old_lights_vec = std::mem::take(&mut cur.lights);
            let old_lights = estimate_lights_heap_bytes(&old_lights_vec);
            drop(old_lights_vec);
            frame_budget.release(old_lights);
            cur.lights = decode_lights(&mut c, tables, &mut frame_budget)?;
        }

        decode_frame_extras(&mut c, &mut cur, tables, world_dims, &mut frame_budget)?;

        let cur_bytes = estimate_frame_heap_bytes(&cur);
        decoded_heap_bytes = decoded_heap_bytes.saturating_add(cur_bytes);
        if frame_idx + 1 == tick_count {
            // Final frame: MOVE `cur` directly without cloning!
            if decoded_heap_bytes > max_decoded_bytes {
                return Err(ReplayError::Malformed(format!(
                    "decoded chunk heap {decoded_heap_bytes} exceeds budget {max_decoded_bytes}"
                )));
            }
            frames.push(std::sync::Arc::new(cur));
            break;
        }
        // Non-final frame: account for both committed `frames` AND retained working `cur` BEFORE cloning!
        let clone_peak = decoded_heap_bytes.saturating_add(cur_bytes);
        if clone_peak > max_decoded_bytes {
            return Err(ReplayError::Malformed(format!(
                "decoded chunk peak heap {clone_peak} (including working copy) exceeds budget {max_decoded_bytes}"
            )));
        }
        frames.push(std::sync::Arc::new(cur.clone()));
    }

    Ok(DecodedChunk {
        frames,
        base_fog,
        base_tile_overrides,
    })
}
