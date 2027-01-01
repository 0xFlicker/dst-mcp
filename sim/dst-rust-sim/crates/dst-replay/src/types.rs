//! Core data types, constants, and string interning tables for `dst-replay` (`DSTRPL01`).

use std::collections::HashMap;

use dst_core::{Guid, Vec3, TILE_SCALE};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Exact 8-byte binary container magic (`ARCHITECTURE_SPEC.md` §5.7).
pub const REPLAY_MAGIC: [u8; 8] = *b"DSTRPL01";
/// Binary container format version (v2 adds per-chunk `base_tile_overrides` & footer `chunk_frame_counts`).
pub const REPLAY_VERSION: u16 = 2;
/// Default tick rate (DST authoritative 30 Hz).
pub const DEFAULT_TICK_RATE_HZ: u16 = 30;
/// Keyframe chunk interval in ticks (`5.0 s` @ 30 Hz, `ARCHITECTURE_SPEC.md` §5.7).
pub const KEYFRAME_INTERVAL: u16 = 150;
/// Fixed binary file header size in bytes.
pub const HEADER_SIZE: usize = 64;
/// Fixed stride of each footer seek index entry in bytes.
pub const INDEX_ENTRY_SIZE: usize = 24;
/// Default chunk LRU cache capacity in [`crate::ReplayReader`].
pub const DEFAULT_LRU_CHUNKS: usize = 64;

// File header bitflags.
pub const FLAG_HAS_FOG: u16 = 1 << 0;
pub const FLAG_HAS_RL_STEPS: u16 = 1 << 1;
pub const FLAG_HAS_MAP_OVERLAY: u16 = 1 << 2;
pub const FLAG_HAS_ARENA_GRIDS: u16 = 1 << 3;
pub const FLAG_LEGACY_IMPORTED: u16 = 1 << 4;
pub const FLAG_HAS_TILE_DELTAS: u16 = 1 << 5;

// Strict deserialization & wire safety budgets (shared between writer & reader to prevent
// OOM / zip-bomb DoS and guarantee writer never produces unreadable files).
pub const MAX_WORLD_DIM: u16 = 1024;
pub const MAX_TILE_CELLS: usize = (MAX_WORLD_DIM as usize) * (MAX_WORLD_DIM as usize);
pub const MAX_TOTAL_FRAMES: u32 = 10_000_000;
pub const MAX_META_JSON_BYTES: usize = 32 * 1024 * 1024;
pub const MAX_STATIC_COMPRESSED_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_STATIC_DECOMPRESSED_BYTES: usize = 128 * 1024 * 1024;
pub const MAX_CHUNK_COMPRESSED_BYTES: usize = 32 * 1024 * 1024;
pub const MAX_CHUNK_DECOMPRESSED_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_CHUNK_DECODED_BYTES: usize = 128 * 1024 * 1024;
/// Aggregate checkpoint memory cap across all in-memory chunks (`ReplayReader::from_frames`).
pub const MAX_IN_MEMORY_CHECKPOINT_BYTES: usize = MAX_CHUNK_DECODED_BYTES;
pub const MAX_INDEX_CHUNKS: usize = 2_000_000;
pub const MAX_NESTED_COUNT: usize = 1_000_000;
pub const MAX_ENTITIES_PER_FRAME: usize = 65_536;
pub const MAX_LIGHTS_PER_FRAME: usize = 16_384;
pub const MAX_TILE_DELTAS_PER_FRAME: usize = 65_536;
pub const MAX_FOG_DELTAS_PER_FRAME: usize = 65_536;
pub const MAX_EVENTS_PER_FRAME: usize = 65_536;
pub const MAX_ACTION_PROBS_TOP4: usize = 4;

// Player status bitflags.
pub mod player_flags {
    pub const MOVING: u32 = 1 << 0;
    pub const BUSY: u32 = 1 << 1;
    pub const ATTACKING: u32 = 1 << 2;
    pub const FLINCHING: u32 = 1 << 3;
    pub const CRAFTING: u32 = 1 << 4;
    pub const ON_ROAD: u32 = 1 << 5;
    pub const ON_WEB: u32 = 1 << 6;
    pub const GHOST: u32 = 1 << 7;
    pub const FROZEN: u32 = 1 << 8;
    pub const ELECTROCUTED: u32 = 1 << 9;
    pub const FIRE_DMG: u32 = 1 << 10;
    pub const SLURPER_HEAD: u32 = 1 << 11;
    pub const WEARING_BACKPACK: u32 = 1 << 12;
}

// Entity status bitflags.
pub mod entity_flags {
    pub const HOSTILE: u32 = 1 << 0;
    pub const TARGETING: u32 = 1 << 1;
    pub const ATTACKING: u32 = 1 << 2;
    pub const BURNING: u32 = 1 << 3;
    pub const SLEEPING: u32 = 1 << 4;
    pub const DEAD: u32 = 1 << 5;
    pub const CAN_SEE: u32 = 1 << 6;
    pub const CAN_ATTACK: u32 = 1 << 7;
    pub const IS_GOAL_TARGET: u32 = 1 << 8;
    pub const HAZARD: u32 = 1 << 9;
    pub const LOOT: u32 = 1 << 10;
    pub const DESTROYED: u32 = 1 << 11;
}

#[derive(Debug, Error)]
pub enum ReplayError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid replay magic (expected DSTRPL01)")]
    InvalidMagic,
    #[error("unsupported replay version {0}")]
    UnsupportedVersion(u16),
    #[error("truncated or malformed replay stream: {0}")]
    Malformed(String),
    #[error("checksum mismatch in {section}: expected 0x{expected:08x}, got 0x{actual:08x}")]
    ChecksumMismatch {
        section: &'static str,
        expected: u32,
        actual: u32,
    },
    #[error("tick {tick} out of range (total_ticks={total_ticks})")]
    TickOutOfRange { tick: u32, total_ticks: u32 },
    #[error("non-monotonic tick {tick} after {prev_tick}")]
    NonMonotonicTick { prev_tick: u32, tick: u32 },
    #[error("legacy import error: {0}")]
    LegacyImport(String),
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReplayShard {
    #[default]
    Surface = 0,
    Caves = 1,
    Arena = 2,
}

impl ReplayShard {
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Surface,
            1 => Self::Caves,
            _ => Self::Arena,
        }
    }

    pub fn from_name(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "caves" | "cave" => Self::Caves,
            "arena" | "box" => Self::Arena,
            _ => Self::Surface,
        }
    }
}

/// Compact string-interning dictionaries serialized in the replay metadata block.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StringTables {
    #[serde(default)]
    pub prefabs: Vec<String>,
    #[serde(default)]
    pub anims: Vec<String>,
    #[serde(default)]
    pub sg_states: Vec<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub verbs: Vec<String>,
    #[serde(default)]
    pub rpcs: Vec<String>,
}

/// Fast O(1) interner builder paired with [`StringTables`].
#[derive(Clone, Debug, Default)]
pub(crate) struct StringTableBuilder {
    pub prefabs: HashMap<String, u32>,
    pub anims: HashMap<String, u32>,
    pub sg_states: HashMap<String, u32>,
    pub tags: HashMap<String, u32>,
    pub verbs: HashMap<String, u32>,
    pub rpcs: HashMap<String, u32>,
}

impl StringTableBuilder {
    pub fn from_tables(tables: &StringTables) -> Self {
        let mut b = Self::default();
        for (i, s) in tables.prefabs.iter().enumerate() {
            b.prefabs.insert(s.clone(), i as u32);
        }
        for (i, s) in tables.anims.iter().enumerate() {
            b.anims.insert(s.clone(), i as u32);
        }
        for (i, s) in tables.sg_states.iter().enumerate() {
            b.sg_states.insert(s.clone(), i as u32);
        }
        for (i, s) in tables.tags.iter().enumerate() {
            b.tags.insert(s.clone(), i as u32);
        }
        for (i, s) in tables.verbs.iter().enumerate() {
            b.verbs.insert(s.clone(), i as u32);
        }
        for (i, s) in tables.rpcs.iter().enumerate() {
            b.rpcs.insert(s.clone(), i as u32);
        }
        b
    }

    fn intern_in(map: &mut HashMap<String, u32>, vec: &mut Vec<String>, s: &str) -> u32 {
        if let Some(&id) = map.get(s) {
            return id;
        }
        let id = vec.len() as u32;
        vec.push(s.to_owned());
        map.insert(s.to_owned(), id);
        id
    }

    pub fn intern_prefab(&mut self, tables: &mut StringTables, s: &str) -> u32 {
        Self::intern_in(&mut self.prefabs, &mut tables.prefabs, s)
    }

    pub fn intern_anim(&mut self, tables: &mut StringTables, s: &str) -> u32 {
        Self::intern_in(&mut self.anims, &mut tables.anims, s)
    }

    pub fn intern_sg(&mut self, tables: &mut StringTables, s: &str) -> u32 {
        Self::intern_in(&mut self.sg_states, &mut tables.sg_states, s)
    }

    pub fn intern_tag(&mut self, tables: &mut StringTables, s: &str) -> u32 {
        Self::intern_in(&mut self.tags, &mut tables.tags, s)
    }

    pub fn intern_verb(&mut self, tables: &mut StringTables, s: &str) -> u32 {
        Self::intern_in(&mut self.verbs, &mut tables.verbs, s)
    }
}

impl StringTables {
    #[inline]
    pub fn resolve(table: &[String], id: u32) -> &str {
        table.get(id as usize).map(String::as_str).unwrap_or("")
    }
}

/// Optional camera track keyframe for Cinematic 2.5D replay rendering.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CameraKeyframe {
    pub tick: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub y: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub z: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub yaw_deg: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pitch_deg: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dist: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fov_deg: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ease: Option<String>,
}

/// Observed terrain snapshot segment for multi-shard or moved-origin live traces.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TerrainSegment {
    pub start_tick: u32,
    #[serde(default)]
    pub shard: ReplayShard,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub world_id: Option<String>,
    pub width: u16,
    pub height: u16,
    #[serde(default = "default_tile_scale")]
    pub tile_scale: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin_x: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin_z: Option<f32>,
    #[serde(default)]
    pub tiles: Vec<u16>,
}

/// Top-level replay metadata serialized as UTF-8 JSON.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReplayMetadata {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pass: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_step: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arena_archetype: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_metrics: Option<std::collections::BTreeMap<String, f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recording_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub telemetry_sidecar: Option<String>,
    /// Canonical provenance (`"sim"` or `"live_dst"`). When omitted, inferred from `is_live_trace`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// Optional camera keyframes for Cinematic 2.5D replay playback.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera_track: Option<Vec<CameraKeyframe>>,
    /// Optional world-space `(origin_x, origin_z)` corner for local observed tile patches.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tile_origin: Option<[f32; 2]>,
    /// Optional ordered terrain segments emitted across shard transitions or moved patch origins.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub terrain_segments: Vec<TerrainSegment>,
    pub label: String,
    pub world_source: String,
    #[serde(default)]
    pub shard: ReplayShard,
    #[serde(default)]
    pub git_rev: String,
    #[serde(default = "default_dst_build")]
    pub dst_build: String,
    #[serde(default)]
    pub scenario_id: String,
    #[serde(default)]
    pub seed: u64,
    #[serde(default = "default_tick_rate_hz")]
    pub tick_rate_hz: u16,
    #[serde(default = "default_keyframe_interval")]
    pub keyframe_interval: u16,
    #[serde(default)]
    pub rtt_mean_ms: f32,
    #[serde(default)]
    pub rtt_jitter_ms: f32,
    #[serde(default)]
    pub policy_name: String,
    #[serde(default)]
    pub obs_schema_hash: String,
    #[serde(default)]
    pub engine_fingerprint: String,
    #[serde(default)]
    pub outcome: String,
    #[serde(default)]
    pub is_live_trace: bool,
    #[serde(default)]
    pub string_tables: StringTables,
}

fn default_dst_build() -> String {
    "768999".to_string()
}

const fn default_tick_rate_hz() -> u16 {
    DEFAULT_TICK_RATE_HZ
}

const fn default_keyframe_interval() -> u16 {
    KEYFRAME_INTERVAL
}

impl ReplayMetadata {
    /// Returns canonical provenance (`"live_dst"` or `"sim"`), inferring from `is_live_trace`
    /// when `source` is not explicitly set.
    pub fn effective_source(&self) -> &str {
        if let Some(s) = self.source.as_deref() {
            if !s.is_empty() {
                return s;
            }
        }
        if self.is_live_trace {
            "live_dst"
        } else {
            "sim"
        }
    }

    /// Returns the active [`TerrainSegment`] at or before `tick` when multi-segment terrain
    /// transitions are present.
    pub fn terrain_segment_at(&self, tick: u32) -> Option<&TerrainSegment> {
        self.terrain_segments
            .iter()
            .rev()
            .find(|seg| seg.start_tick <= tick)
            .or_else(|| self.terrain_segments.first())
    }
}

impl Default for ReplayMetadata {
    fn default() -> Self {
        Self {
            pass: None,
            checkpoint_step: None,
            arena_archetype: None,
            eval_metrics: None,
            recording_id: None,
            telemetry_sidecar: None,
            source: None,
            camera_track: None,
            tile_origin: None,
            terrain_segments: Vec::new(),
            label: "untitled".to_string(),
            world_source: "sim".to_string(),
            shard: ReplayShard::Surface,
            git_rev: String::new(),
            dst_build: default_dst_build(),
            scenario_id: String::new(),
            seed: 0,
            tick_rate_hz: DEFAULT_TICK_RATE_HZ,
            keyframe_interval: KEYFRAME_INTERVAL,
            rtt_mean_ms: 0.0,
            rtt_jitter_ms: 0.0,
            policy_name: String::new(),
            obs_schema_hash: String::new(),
            engine_fingerprint: String::new(),
            outcome: String::new(),
            is_live_trace: false,
            string_tables: StringTables::default(),
        }
    }
}

/// Optional 1.0u sub-tile bitgrids for `DSTCA001` / combat arenas (64x64u default).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ArenaSubtileGrid {
    pub size_u: f32,
    pub grid_res: f32,
    pub origin_x: f32,
    pub origin_z: f32,
    pub passable_grid: Vec<u64>,
    pub road_grid: Vec<u64>,
    pub web_grid: Vec<u64>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RoadPolyline {
    pub weight: u8,
    pub points: Vec<[f32; 2]>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TopologyNodeSummary {
    pub id: u16,
    pub name: String,
    #[serde(default)]
    pub tags: Vec<String>,
    pub centroid: [f32; 2],
    #[serde(default)]
    pub poly: Vec<[f32; 2]>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StaticObstacle {
    pub id: u32,
    pub prefab: String,
    pub x: f32,
    pub z: f32,
    pub radius: f32,
    pub kind: u8,
    pub flags: u8,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StaticLight {
    pub x: f32,
    pub z: f32,
    pub radius: f32,
    pub kind: u8,
    pub flags: u8,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StaticWeb {
    pub x: f32,
    pub z: f32,
    pub radius: f32,
    pub kind: u8,
    pub flags: u8,
}

/// Static world geometry and initial terrain/fog snapshot stored once per replay.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReplayStaticWorld {
    pub width: u16,
    pub height: u16,
    #[serde(default = "default_tile_scale")]
    pub tile_scale: f32,
    /// Row-major `height * width` `WORLD_TILES` IDs (may be empty for pure arena-grid replays).
    #[serde(default)]
    pub tiles: Vec<u16>,
    #[serde(default)]
    pub arena_grid: Option<ArenaSubtileGrid>,
    #[serde(default)]
    pub roads: Vec<RoadPolyline>,
    #[serde(default)]
    pub topology: Vec<TopologyNodeSummary>,
    /// Bitset of initially revealed tiles (`ceil(width * height / 64)` u64 words).
    #[serde(default)]
    pub initial_fog_bitset: Vec<u64>,
    #[serde(default)]
    pub static_obstacles: Vec<StaticObstacle>,
    #[serde(default)]
    pub static_lights: Vec<StaticLight>,
    #[serde(default)]
    pub static_webs: Vec<StaticWeb>,
}

const fn default_tile_scale() -> f32 {
    TILE_SCALE
}

impl Default for ReplayStaticWorld {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            tile_scale: TILE_SCALE,
            tiles: Vec::new(),
            arena_grid: None,
            roads: Vec::new(),
            topology: Vec::new(),
            initial_fog_bitset: Vec::new(),
            static_obstacles: Vec::new(),
            static_lights: Vec::new(),
            static_webs: Vec::new(),
        }
    }
}

impl ReplayStaticWorld {
    /// Returns the number of `u64` words needed to cover `width * height` tiles.
    #[inline]
    pub fn fog_word_count(&self) -> usize {
        let cells = (self.width as usize) * (self.height as usize);
        cells.div_ceil(64)
    }
}

/// Sets `(tx, ty)` bit in a row-major fog bitset of dimension `(width, height)`.
#[inline]
pub fn fog_set_tile(bitset: &mut [u64], width: u16, height: u16, tx: u16, ty: u16) {
    if tx >= width || ty >= height {
        return;
    }
    let idx = (ty as usize) * (width as usize) + (tx as usize);
    let word = idx / 64;
    let bit = idx % 64;
    if let Some(slot) = bitset.get_mut(word) {
        *slot |= 1u64 << bit;
    }
}

/// Queries whether `(tx, ty)` is revealed in a row-major fog bitset.
#[inline]
pub fn fog_is_tile_revealed(bitset: &[u64], width: u16, height: u16, tx: u16, ty: u16) -> bool {
    if tx >= width || ty >= height {
        return false;
    }
    let idx = (ty as usize) * (width as usize) + (tx as usize);
    let word = idx / 64;
    let bit = idx % 64;
    bitset.get(word).is_some_and(|w| (w & (1u64 << bit)) != 0)
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorldEnv {
    pub cycles: u32,
    pub phase: String,
    pub seg_frac: f32,
    pub nightmare_phase: String,
    pub is_full_moon: bool,
    pub ambient_rgb: [f32; 3],
    pub weather_moisture: f32,
}

impl Default for WorldEnv {
    fn default() -> Self {
        Self {
            cycles: 0,
            phase: "day".to_string(),
            seg_frac: 0.0,
            nightmare_phase: "calm".to_string(),
            is_full_moon: false,
            ambient_rgb: [1.0, 1.0, 1.0],
            weather_moisture: 0.0,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EquipSlotSnap {
    pub prefab: String,
    pub pct: f32,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct InventoryItemSnap {
    pub slot: u8,
    pub prefab: String,
    pub count: u16,
    pub pct: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlayerSnap {
    pub guid: Guid,
    pub prefab: String,
    pub pos: Vec3,
    pub vel: Vec3,
    pub rot_deg: f32,
    pub phys_radius: f32,
    pub hp: f32,
    pub hp_max: f32,
    pub hunger: f32,
    pub hunger_max: f32,
    pub sanity: f32,
    pub sanity_max: f32,
    pub temperature: f32,
    pub moisture: f32,
    pub in_light: bool,
    pub light_val: f32,
    pub vis_radius: f32,
    pub sg_state: String,
    pub sg_elapsed: f32,
    pub anim: String,
    pub anim_frame: i32,
    pub flags: u32,
    /// `[hands, head, body]`.
    pub equip: [Option<EquipSlotSnap>; 3],
    #[serde(default)]
    pub inventory: Vec<InventoryItemSnap>,
    #[serde(default)]
    pub clr_rays: Vec<f32>,
    #[serde(default)]
    pub tags: Vec<String>,
}

impl Default for PlayerSnap {
    fn default() -> Self {
        Self {
            guid: Guid(1),
            prefab: "wilson".to_string(),
            pos: Vec3::ZERO,
            vel: Vec3::ZERO,
            rot_deg: 0.0,
            phys_radius: 0.5,
            hp: 150.0,
            hp_max: 150.0,
            hunger: 150.0,
            hunger_max: 150.0,
            sanity: 200.0,
            sanity_max: 200.0,
            temperature: 25.0,
            moisture: 0.0,
            in_light: true,
            light_val: 1.0,
            vis_radius: 12.0,
            sg_state: "idle".to_string(),
            sg_elapsed: 0.0,
            anim: "idle_loop".to_string(),
            anim_frame: 0,
            flags: 0,
            equip: [None, None, None],
            inventory: Vec::new(),
            clr_rays: Vec::new(),
            tags: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EntitySnap {
    pub guid: Guid,
    pub prefab: String,
    pub pos: Vec3,
    pub vel: Vec3,
    pub rot_deg: f32,
    pub phys_radius: f32,
    pub sg_state: String,
    pub sg_elapsed: f32,
    pub anim: String,
    pub anim_frame: i32,
    #[serde(default)]
    pub tags: Vec<String>,
    pub light_radius: f32,
    /// Evaluator-only ground-truth HP (`None` on zero-cheat live traces).
    #[serde(default)]
    pub hp: Option<f32>,
    #[serde(default)]
    pub hp_max: Option<f32>,
    pub flags: u32,
    #[serde(default)]
    pub slot: Option<u8>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LightSnap {
    pub guid: Guid,
    pub prefab: String,
    pub x: f32,
    pub z: f32,
    pub radius: f32,
    pub intensity: f32,
    pub colour: [f32; 3],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TileDelta {
    pub tx: u16,
    pub ty: u16,
    pub new_tile: u16,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EventKind {
    Hit = 0,
    Damage = 1,
    Death = 2,
    Kill = 3,
    StateChange = 4,
    ActionExec = 5,
    RpcQueued = 6,
    RpcDelivered = 7,
    Craft = 8,
    Pickup = 9,
    Hazard = 10,
    #[default]
    Note = 11,
}

impl EventKind {
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Hit,
            1 => Self::Damage,
            2 => Self::Death,
            3 => Self::Kill,
            4 => Self::StateChange,
            5 => Self::ActionExec,
            6 => Self::RpcQueued,
            7 => Self::RpcDelivered,
            8 => Self::Craft,
            9 => Self::Pickup,
            10 => Self::Hazard,
            _ => Self::Note,
        }
    }

    pub fn from_legacy_kind(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "mob_hit" | "hit" => Self::Hit,
            "wilson_hit" | "damage" | "dmg" => Self::Damage,
            "death" | "player_death" | "died" => Self::Death,
            "kill" | "mob_kill" | "ag_kill" => Self::Kill,
            "state" | "state_change" | "sg" => Self::StateChange,
            "verb" | "action" | "action_exec" => Self::ActionExec,
            "rpc_queued" => Self::RpcQueued,
            "rpc" | "rpc_delivered" => Self::RpcDelivered,
            "craft" => Self::Craft,
            "pickup" | "loot" => Self::Pickup,
            "hazard" => Self::Hazard,
            _ => Self::Note,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ReplayEvent {
    pub tick: u32,
    pub sim_t: f64,
    pub kind: EventKind,
    #[serde(default)]
    pub actor: Option<Guid>,
    #[serde(default)]
    pub target: Option<Guid>,
    #[serde(default)]
    pub value: f32,
    #[serde(default)]
    pub detail: String,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RlStepSnap {
    pub move_dir: u8,
    pub move_dx: f32,
    pub move_dz: f32,
    pub verb_id: u16,
    pub verb_name: String,
    #[serde(default)]
    pub target_guid: Option<Guid>,
    #[serde(default)]
    pub obs_hash: u64,
    #[serde(default)]
    pub reward: f32,
    #[serde(default)]
    pub cum_reward: f32,
    #[serde(default)]
    pub action_probs_top4: Vec<(u16, f32)>,
    #[serde(default)]
    pub verb_mask: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MapPeak {
    pub wx: f32,
    pub wz: f32,
    pub prob: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RankedFrontier {
    pub wx: f32,
    pub wz: f32,
    pub score: f32,
    pub expected_time: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct HeatCell {
    pub wx: f32,
    pub wz: f32,
    pub prob_u8: u8,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MapOverlaySnap {
    pub target: String,
    #[serde(default)]
    pub peaks: Vec<MapPeak>,
    #[serde(default)]
    pub ranked_frontiers: Vec<RankedFrontier>,
    #[serde(default)]
    pub heat_cells: Vec<HeatCell>,
}

/// Complete reconstructed replay frame for a single simulation tick.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ReplayFrame {
    pub tick: u32,
    pub sim_t: f64,
    #[serde(default)]
    pub world_env: WorldEnv,
    #[serde(default)]
    pub player: Option<PlayerSnap>,
    #[serde(default)]
    pub entities: Vec<EntitySnap>,
    #[serde(default)]
    pub lights: Vec<LightSnap>,
    #[serde(default)]
    pub tile_deltas: Vec<TileDelta>,
    #[serde(default)]
    pub fog_deltas: Vec<(u16, u16)>,
    #[serde(default)]
    pub events: Vec<ReplayEvent>,
    #[serde(default)]
    pub rl_step: Option<RlStepSnap>,
    #[serde(default)]
    pub map_overlay: Option<MapOverlaySnap>,
}

/// 64-byte file header for `DSTRPL01`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FileHeader {
    pub magic: [u8; 8],
    pub version: u16,
    pub flags: u16,
    pub tick_rate_hz: u16,
    pub keyframe_interval: u16,
    pub seed: u64,
    pub total_ticks: u32,
    pub shard: ReplayShard,
    pub static_offset: u64,
    pub chunks_offset: u64,
    pub index_offset: u64,
    pub meta_json_offset: u64,
}

/// 24-byte fixed-stride footer seek index entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FooterSeekEntry {
    pub start_tick: u32,
    pub end_tick: u32,
    pub file_offset: u64,
    pub byte_len: u32,
    pub state_hash_lo: u32,
}
