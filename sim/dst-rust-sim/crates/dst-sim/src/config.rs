use dst_core::Vec3;
use dst_world::{ShardKind, WorldSource};
use std::path::PathBuf;

/// Physics engine implementation selected for a [`crate::Simulation`] instance.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PhysicsBackendKind {
    /// Default pure-Rust calibrated DST solver (`<1 us` clone reset, `<= 0.02u` parity with Bullet3).
    #[default]
    FastDst,
    /// Upstream Bullet3 C++ core (`--features bullet3`) for 1:1 differential parity and full 3D meshes.
    Bullet3,
}

/// Entity population strategy when booting from a full DST save or `.npz` world.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum SimPopulationMode {
    /// Hydrate all entities across the entire shard.
    #[default]
    FullShard,
    /// Hydrate only entities within `radius` (2D XZ) of `center` (e.g. `64.0u` active bubble).
    RoiCrop { center: Vec3, radius: f32 },
}

/// Input world specification for [`SimConfig`].
#[derive(Clone, Debug)]
pub enum WorldInput {
    /// Load from a real DST save, `.npz` map, `DSTCA001` arena bank, or `dst_arena_v1` JSON.
    Source(WorldSource),
    /// Minimal synthetic flat passable arena (`width x height` tiles) for focused unit/parity scenarios.
    EmptyFlat {
        shard: ShardKind,
        width: u32,
        height: u32,
        default_tile: u16,
    },
}

impl WorldInput {
    /// Returns a stable, path-free description safe to store in `.dstreplay` metadata without
    /// disclosing host filesystem paths, usernames, or `KU_` player filenames (`F-008`).
    pub fn sanitized_desc(&self) -> String {
        match self {
            Self::Source(src) => src.sanitized_desc(),
            Self::EmptyFlat {
                shard,
                width,
                height,
                default_tile,
            } => {
                let shard_str = match shard {
                    ShardKind::Surface => "surface",
                    ShardKind::Caves => "caves",
                    ShardKind::Arena => "arena",
                };
                format!("empty_flat(shard={shard_str},dims={width}x{height},tile={default_tile})")
            }
        }
    }
}

impl Default for WorldInput {
    fn default() -> Self {
        Self::EmptyFlat {
            shard: ShardKind::Surface,
            width: 64,
            height: 64,
            default_tile: dst_world::world_tiles::GRASS,
        }
    }
}

/// Full configuration for constructing a [`crate::Simulation`].
#[derive(Clone, Debug)]
pub struct SimConfig {
    pub world: WorldInput,
    pub seed: u64,
    pub physics_backend: PhysicsBackendKind,
    pub population_mode: SimPopulationMode,
    /// Optional path to write a streaming `DSTRPL01` `.dstreplay` file during `step_tick`.
    pub record_replay: Option<PathBuf>,
    pub replay_label: String,
    pub scenario_id: String,
    /// Enables native 2D XZ wake (`64.0u`) / sleep (`76.8u`) hysteresis around active player(s).
    pub enable_activation_hysteresis: bool,
    /// Enables automatic `MapExplorer::reveal_area(player_pos, 30.0)` each tick.
    pub auto_reveal_minimap: bool,
    /// Optional override for initial gameplay ambient RGB (`None` uses DST day/cave defaults).
    pub ambient_rgb: Option<[f32; 3]>,
    /// Enables dynamic `TheWorld.net` drivers (`clock`, `seasons`, `nightmareclock`, `weather` /
    /// `caveweather`) advancing multi-day cycles, diurnal ambient lighting, full-moon transitions,
    /// temperature/rain/acid-rain exposure, and Ruins nightmare phases in real time.
    pub enable_dynamic_world: bool,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            world: WorldInput::default(),
            seed: 1,
            physics_backend: PhysicsBackendKind::FastDst,
            population_mode: SimPopulationMode::FullShard,
            record_replay: None,
            replay_label: "dst-sim".to_owned(),
            scenario_id: "default".to_owned(),
            enable_activation_hysteresis: true,
            auto_reveal_minimap: true,
            ambient_rgb: None,
            enable_dynamic_world: false,
        }
    }
}
