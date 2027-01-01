//! `dst-world`: DST world saves, `.npz` map hydrator, `DSTCA001` combat arenas, synthetic JSON
//! arenas, `WorldMap` + `TileGroupManager`, `RoadManager`, `TopologyGraph`, `GroundCreep`,
//! 1.0u A* `Pathfinder`, live-calibrated `LightWorld`, and `MapExplorer` fog-of-war.
//!
//! All numeric contracts and binary headers match build `768999` live measurements
//! (`docs/research/LIVE_DST_MEASUREMENTS.md`, `docs/research/ARCHITECTURE_SPEC.md` §5.4).

pub mod arena_bin;
pub mod arena_json;
pub mod dst_save;
pub mod error;
pub mod ground_creep;
pub mod light;
pub mod lua_table;
pub mod map_explorer;
pub mod npz;
pub mod pathfinder;
pub mod roads;
pub mod save_codec;
pub mod tile_groups;
pub mod topology;
pub mod world_map;

use std::path::PathBuf;

use dst_core::Vec3;

pub use arena_bin::{ArenaRecord, CombatArenaBank, LightRec, ObstacleRec, SpawnRec, WebRec};
pub use arena_json::{ArenaJsonSpec, ARENA_JSON_SCHEMA};
pub use dst_save::{
    load_dst_save, parse_dst_save_bytes, DstSaveMetadata, ParsedDstSave, PopulationMode,
    SaveEntityStub, WorldClockSnapshot,
};
pub use error::WorldError;
pub use ground_creep::{CreepCircle, GroundCreep};
pub use light::{LightEmitter, LightWatcher, LightWorld};
pub use map_explorer::MapExplorer;
pub use npz::{
    NpzMapData, CAVES_BIOMES, CAVES_POI_PREFABS, SURFACE_BIOMES, SURFACE_POI_PREFABS,
    TAXONOMY_HASH, TAXONOMY_HASH_V3,
};
pub use pathfinder::{PathCaps, Pathfinder, STATUS_CALCULATING, STATUS_FOUNDPATH, STATUS_NOPATH};
pub use roads::{RoadManager, RoadPolyline, MAX_ROAD_COORD, MAX_ROAD_GRID_INSERTS, MAX_ROAD_SEGMENTS};
pub use save_codec::{
    decode_klei_zlib_bounded, RecordedSessionMap, UserSessionDecoded, MAX_SAVE_DECOMPRESSED_BYTES,
};
pub use tile_groups::{world_tiles, TileGroupManager};
pub use topology::{TopologyEdge, TopologyGraph, TopologyNode};
pub use world_map::{
    validate_map_dimensions, SubtileArenaMask, VirtualRoomSet, WorldMap, MAX_WORLD_MAP_CELLS,
    MAX_WORLD_MAP_DIM,
};

/// Target DST world shard type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ShardKind {
    Surface,
    Caves,
    Arena,
}

/// Unified descriptor for all four world sources supported by `dst-world`.
#[derive(Clone, Debug)]
pub enum WorldSource {
    DstSave {
        snapshot_path: PathBuf,
        user_session_path: Option<PathBuf>,
        shard: ShardKind,
    },
    MapDatasetNpz {
        npz_path: PathBuf,
        seed: u64,
    },
    CombatArenaBin {
        bin_path: PathBuf,
        arena_index: usize,
        scenario_id: String,
        seed: u64,
    },
    ArenaJson {
        json_path: PathBuf,
    },
}

impl WorldSource {
    /// Returns a stable, path-free description safe to embed in `.dstreplay` metadata without
    /// disclosing host filesystem paths, usernames, or `KU_` player filenames (`F-008`).
    pub fn sanitized_desc(&self) -> String {
        match self {
            Self::DstSave {
                user_session_path,
                shard,
                ..
            } => {
                let shard_str = match shard {
                    ShardKind::Surface => "surface",
                    ShardKind::Caves => "caves",
                    ShardKind::Arena => "arena",
                };
                format!(
                    "dst_save(shard={shard_str},has_player_session={})",
                    user_session_path.is_some()
                )
            }
            Self::MapDatasetNpz { seed, .. } => format!("map_dataset_npz(seed={seed})"),
            Self::CombatArenaBin {
                arena_index,
                scenario_id,
                seed,
                ..
            } => format!(
                "combat_arena_bin(arena_index={arena_index},scenario={scenario_id},seed={seed})"
            ),
            Self::ArenaJson { .. } => "arena_json".to_owned(),
        }
    }
}

/// Canonical entity spawn record produced by any [`WorldSource`] loader.
#[derive(Clone, Debug, Default)]
pub struct HydratedEntity {
    pub prefab: String,
    pub pos: Vec3,
    pub save_id: Option<u32>,
    pub radius: Option<f32>,
    pub flags: u8,
    /// Raw saved Lua table literal from `ents.<prefab>[i].data` (`SetPersistData` / `LoadPostPass`).
    pub data_lua: Option<String>,
    /// Optional saved scenario script name (`ents.<prefab>[i].scenario`).
    pub scenario: Option<String>,
}

/// Complete hydrated world subsystems ready to attach into `dst-lua` / `dst-sim`.
#[derive(Clone, Debug)]
pub struct LoadedWorld {
    pub shard: ShardKind,
    pub map: WorldMap,
    pub roads: RoadManager,
    pub topology: TopologyGraph,
    pub creep: GroundCreep,
    pub pathfinder: Pathfinder,
    pub lights: LightWorld,
    pub map_explorer: MapExplorer,
    pub spawn_pos: Vec3,
    /// Original DSTCA001 anchors, including mob and scenario-specific spawn roles.
    pub arena_spawns: Vec<SpawnRec>,
    pub arena_archetype: Option<u16>,
    pub entities: Vec<HydratedEntity>,
    pub save_meta: Option<DstSaveMetadata>,
    pub clock: Option<WorldClockSnapshot>,
    pub player_session: Option<UserSessionDecoded>,
    pub raw_save_lua: Option<Vec<u8>>,
}

impl LoadedWorld {
    pub fn from_parts(
        shard: ShardKind,
        map: WorldMap,
        roads: RoadManager,
        topology: TopologyGraph,
        creep: GroundCreep,
        spawn_pos: Vec3,
        entities: Vec<HydratedEntity>,
    ) -> Self {
        let w = map.width;
        let h = map.height;
        Self {
            shard,
            map,
            roads,
            topology,
            creep,
            pathfinder: Pathfinder::new(w, h),
            lights: LightWorld::new(),
            map_explorer: MapExplorer::new(w, h),
            spawn_pos,
            arena_spawns: Vec::new(),
            arena_archetype: None,
            entities,
            save_meta: None,
            clock: None,
            player_session: None,
            raw_save_lua: None,
        }
    }
}

/// Loads any [`WorldSource`] into a ready-to-simulate [`LoadedWorld`].
pub fn load_world(source: &WorldSource) -> Result<LoadedWorld, WorldError> {
    match source {
        WorldSource::DstSave {
            snapshot_path,
            user_session_path,
            shard,
        } => {
            let parsed = load_dst_save(
                snapshot_path,
                user_session_path.as_deref(),
                Some(*shard),
                PopulationMode::FullWorld,
            )?;
            Ok(parsed.into_loaded_world())
        }
        WorldSource::MapDatasetNpz { npz_path, seed } => {
            let npz = NpzMapData::load(npz_path)?;
            Ok(npz.hydrate(*seed))
        }
        WorldSource::CombatArenaBin {
            bin_path,
            arena_index,
            scenario_id: _,
            seed,
        } => {
            let bank = CombatArenaBank::open(bin_path)?;
            bank.hydrate_arena(*arena_index, *seed)
        }
        WorldSource::ArenaJson { json_path } => {
            let spec = ArenaJsonSpec::load(json_path)?;
            spec.hydrate()
        }
    }
}
