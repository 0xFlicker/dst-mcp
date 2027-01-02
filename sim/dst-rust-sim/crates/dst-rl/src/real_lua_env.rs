//! One warm Build 768999 simulation per environment. Only actor observations
//! and typed client RPCs cross the policy boundary. Setup, reward accounting
//! and the optional critic have separate, cached Lua entry points.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use dst_anim::AnimCatalog;
use dst_core::{collision, DeterministicRng, Guid, TileWallSegment, Vec3};
use dst_lua::{HostState, ScriptsArchive};
use dst_sim::{SimConfig, Simulation, WorldInput};
use dst_world::{
    world_tiles, CombatArenaBank, GroundCreep, HydratedEntity, LightWatcher, LoadedWorld,
    RoadManager, ShardKind, SubtileArenaMask, TopologyGraph, WorldMap,
};
use mlua::{Function, Table};
use serde::Deserialize;

use crate::priv_obs::PrivReader;
use crate::sim_bridge::{
    extract_native_actor_view_with_targets, sync_enabled_light_emitters, update_darkness_ticks,
};
use crate::{
    dispatch_client_rpc, load_rl_anim_catalog, translate_native_action, LatencyConfig,
    NativeAction, ObsDelayRing, PoolOptions, QueuedRpc, RlError, RpcDelayQueue, TaskConditioning,
    TaskMode, ZeroCheatView,
};

mod guardian;
mod record;
mod roster;
pub use record::RecordPolicy;
use roster::{CrisisSwitch, EpisodePlan, ItemGrant, MobPlan, Scenario, BASE, CAVES, OVERWORLD};
#[cfg(test)]
use roster::{CAVES_STAGE_A, CAVES_STAGE_B, OVERWORLD_STAGE_A, OVERWORLD_STAGE_B};

const SEED_STRIDE: u64 = 0x9E37_79B9_7F4A_7C15;
const SIDE: u32 = 24;

#[derive(Debug)]
struct ScenarioSelection {
    shard: ShardKind,
    mix: Vec<Scenario>,
    lane_scenarios: Option<Vec<Scenario>>,
}

/// Every VM stays on one shard. A named mix or per-lane list may infer that shard.
/// Repeated entries in `scenario_mix` weight the distribution; `lane_scenarios`
/// binds each lane index `0..num_envs` to a fixed scenario in one parallel pool.
fn scenarios(options: &PoolOptions) -> Result<ScenarioSelection, RlError> {
    let base = options.validate()?;
    let mut shard = match options.shard.as_deref() {
        Some("overworld") => Some(ShardKind::Surface),
        Some("caves") => Some(ShardKind::Caves),
        None => None,
        Some(_) => return Err(RlError::Pool("shard must be overworld or caves".into())),
    };
    if options.lane_scenarios.is_some() && options.scenario_mix.is_some() {
        return Err(RlError::Pool(
            "lane_scenarios and scenario_mix are mutually exclusive".into(),
        ));
    }
    if let Some(names) = &options.lane_scenarios {
        if names.len() != options.num_envs as usize {
            return Err(RlError::Pool(format!(
                "lane_scenarios length ({}) must equal num_envs ({})",
                names.len(),
                options.num_envs
            )));
        }
        let mut lanes = Vec::with_capacity(names.len());
        for name in names {
            let scenario = Scenario::deserialize(serde_json::Value::String(name.clone()))?;
            let expected = scenario.shard();
            if shard.is_some_and(|existing| existing != expected) {
                return Err(RlError::Pool(format!(
                    "scenario {name} conflicts with shard"
                )));
            }
            shard = Some(expected);
            lanes.push(scenario);
        }
        let resolved = shard.unwrap_or_else(|| base.shard());
        return Ok(ScenarioSelection {
            shard: resolved,
            mix: vec![lanes[0]],
            lane_scenarios: Some(lanes),
        });
    }
    let mut mix = Vec::new();
    if let Some(names) = &options.scenario_mix {
        if names.is_empty() || names.len() > 256 {
            return Err(RlError::Pool(
                "scenario_mix must have 1..=256 entries".into(),
            ));
        }
        for name in names {
            let scenario = Scenario::deserialize(serde_json::Value::String(name.clone()))?;
            let expected = scenario.shard();
            if shard.is_some_and(|existing| existing != expected) {
                return Err(RlError::Pool(format!(
                    "scenario {name} conflicts with shard"
                )));
            }
            shard = Some(expected);
            mix.push(scenario);
        }
    } else if let Some(shard) = shard {
        mix.extend_from_slice(if shard == ShardKind::Caves {
            CAVES
        } else {
            OVERWORLD
        });
    } else {
        mix.push(BASE[base as usize]);
    }
    Ok(ScenarioSelection {
        shard: shard.unwrap_or_else(|| base.shard()),
        mix,
        lane_scenarios: None,
    })
}

pub(crate) fn validate_real_options(options: &PoolOptions) -> Result<(), RlError> {
    if !options.real_lua {
        return Err(RlError::Pool("real_lua must be true for MpSimPool".into()));
    }
    scenarios(options).map(|_| ())
}

fn hydrate_bank_arena_from(
    bank: &CombatArenaBank,
    index: usize,
    seed: u64,
) -> Result<LoadedWorld, RlError> {
    let mut world = bank.hydrate_arena(index, seed)?;
    let count = bank.arenas[index].obs_cnt as usize;
    // The bank's light and web records are already in LightWorld and GroundCreep.
    // Only solid geometry needs bodies. Interactive objects are scenario prefabs.
    world.entities.truncate(count);
    Ok(world)
}

fn load_and_validate_arena_banks(
    options: &PoolOptions,
    shard: ShardKind,
    scenarios: &[Scenario],
    locked_test_ok: bool,
) -> Result<
    (
        Option<Arc<CombatArenaBank>>,
        Option<guardian::Bank>,
        HashMap<Scenario, Vec<usize>>,
    ),
    RlError,
> {
    let mut arena_indices: HashMap<Scenario, Vec<usize>> = HashMap::new();
    let is_locked_bank_path = |p: &Path| {
        p.file_stem()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.eq_ignore_ascii_case("test"))
            || p.components().any(|c| {
                c.as_os_str()
                    .to_str()
                    .is_some_and(|s| s.eq_ignore_ascii_case("sealed"))
            })
    };
    let bank_path = if let Some(path) = &options.arena_bank_path {
        let path = Path::new(path);
        if is_locked_bank_path(path) && !locked_test_ok {
            return Err(RlError::Pool(
                "held-out bank cannot be used for training".into(),
            ));
        }
        let path = path
            .canonicalize()
            .map_err(|error| RlError::io(path, error))?;
        if is_locked_bank_path(&path) && !locked_test_ok {
            return Err(RlError::Pool(
                "held-out bank cannot be used for training".into(),
            ));
        }
        Some(path)
    } else {
        None
    };
    let mut guardian = None;
    let bank = if scenarios.contains(&Scenario::AncientGuardian) {
        if scenarios.iter().any(|s| *s != Scenario::AncientGuardian) {
            return Err(RlError::Pool(
                "ancient_guardian needs its own worldgen arena pool".into(),
            ));
        }
        let path = bank_path.as_deref().ok_or_else(|| {
            RlError::Pool(
                "ancient_guardian requires arena_bank_path from map_model.guardian_arenas".into(),
            )
        })?;
        guardian = Some(guardian::Bank::open(path, locked_test_ok)?);
        None
    } else if let Some(path) = bank_path {
        let bank = CombatArenaBank::open(&path)?;
        let max_split: u32 = if locked_test_ok { 2 } else { 1 };
        if bank.split > max_split {
            return Err(RlError::Pool("expected train or validation bank".into()));
        }
        for &scenario in scenarios {
            arena_indices.insert(scenario, Vec::new());
        }
        for (i, rec) in bank.arenas.iter().enumerate() {
            if u32::from(rec.split) > max_split || u32::from(rec.split) != bank.split {
                return Err(RlError::Pool(format!(
                    "invalid training split at index {i}"
                )));
            }
            if rec.shard != u8::from(shard == ShardKind::Caves) {
                continue;
            }
            let good_position = |x: f32, z: f32| x.abs() <= 64.0 && z.abs() <= 64.0;
            let good_circle =
                |x: f32, z: f32, r: f32| good_position(x, z) && (0.0..=64.0).contains(&r);
            if rec.size_u != 64.0
                || rec.grid_res != 1.0
                || !good_position(rec.origin_x, rec.origin_z)
                || rec.spawn_cnt == 0
                || rec.spawn_cnt > 256
                || rec.obs_cnt > 1024
                || rec.light_cnt > 1024
                || rec.web_cnt > 1024
                || bank.spawns_for(rec).len() != rec.spawn_cnt as usize
                || bank.obstacles_for(rec).len() != rec.obs_cnt as usize
                || bank.lights_for(rec).len() != rec.light_cnt as usize
                || bank.webs_for(rec).len() != rec.web_cnt as usize
                || !bank
                    .spawns_for(rec)
                    .iter()
                    .all(|s| s.role <= 3 && good_circle(s.x, s.z, s.clearance))
                || !bank
                    .obstacles_for(rec)
                    .iter()
                    .all(|s| good_circle(s.x, s.z, s.radius))
                || !bank
                    .lights_for(rec)
                    .iter()
                    .all(|s| good_circle(s.x, s.z, s.radius))
                || !bank
                    .webs_for(rec)
                    .iter()
                    .all(|s| good_circle(s.x, s.z, s.radius))
            {
                return Err(RlError::Pool(format!(
                    "invalid arena geometry at index {i}"
                )));
            }
            bank.player_spawn(rec)?;
            for (&scenario, indices) in &mut arena_indices {
                if scenario.accepts_archetype(rec.archetype) {
                    indices.push(i);
                }
            }
        }
        for (&scenario, indices) in &arena_indices {
            if indices.is_empty() {
                return Err(RlError::Pool(format!(
                    "no matching {shard:?} arenas for {scenario:?} in {}",
                    path.display()
                )));
            }
            if scenario == Scenario::CvS2DropperwebAvoid {
                let mut has_evade = false;
                let mut has_forage = false;
                for &idx in indices {
                    if !has_evade {
                        let mut world = hydrate_bank_arena_from(&bank, idx, options.seed)?;
                        if try_dropperweb_avoid_layout(&mut world, TaskMode::EvadeEscape, 0.0)
                            .is_some()
                        {
                            has_evade = true;
                        }
                    }
                    if !has_forage {
                        let mut world = hydrate_bank_arena_from(&bank, idx, options.seed)?;
                        if try_dropperweb_avoid_layout(&mut world, TaskMode::ForageSurvive, 0.0)
                            .is_some()
                        {
                            has_forage = true;
                        }
                    }
                    if has_evade && has_forage {
                        break;
                    }
                }
                if !(has_evade && has_forage) {
                    return Err(RlError::Pool(
                        "no arena in bank satisfies web-free dropperweb avoidance constraints"
                            .into(),
                    ));
                }
            } else if matches!(
                scenario,
                Scenario::CvS2CaveSpiderCorridor | Scenario::CvS2ForageCaves
            ) {
                let mut has_clear = false;
                for &idx in indices {
                    let mut world = hydrate_bank_arena_from(&bank, idx, options.seed)?;
                    if relocate_spawn_off_creep(&mut world) {
                        has_clear = true;
                        break;
                    }
                }
                if !has_clear {
                    return Err(RlError::Pool(
                        "no arena in bank satisfies web-free dropperweb avoidance constraints"
                            .into(),
                    ));
                }
            }
        }
        Some(Arc::new(bank))
    } else {
        None
    };
    Ok((bank, guardian, arena_indices))
}

pub(crate) fn validate_arena_bank_options(options: &PoolOptions) -> Result<(), RlError> {
    let ScenarioSelection {
        shard,
        mix,
        lane_scenarios,
    } = scenarios(options)?;
    let selected = lane_scenarios.as_deref().unwrap_or(&mix);
    let locked_test_ok = if options.allow_locked_test_eval == Some(true) {
        if options.seed < 1_000_000 {
            return Err(RlError::Pool(
                "allow_locked_test_eval requires held-out seeds >= 1_000_000".into(),
            ));
        }
        if options.enable_priv_obs.unwrap_or(false) {
            return Err(RlError::Pool(
                "allow_locked_test_eval forbids enable_priv_obs".into(),
            ));
        }
        true
    } else {
        false
    };
    load_and_validate_arena_banks(options, shard, selected, locked_test_ok).map(|_| ())
}

/// Validated once per worker, shared by all its sequential Lua VMs.
pub struct RealLuaAssets {
    options: PoolOptions,
    scripts: Arc<ScriptsArchive>,
    anims: Arc<AnimCatalog>,
    bank: Option<Arc<CombatArenaBank>>,
    guardian: Option<guardian::Bank>,
    arena_indices: HashMap<Scenario, Vec<usize>>,
    shard: ShardKind,
    mix: Vec<Scenario>,
    lane_scenarios: Option<Vec<Scenario>>,
}

impl RealLuaAssets {
    pub fn new(options: PoolOptions, scripts: Arc<ScriptsArchive>) -> Result<Arc<Self>, RlError> {
        let ScenarioSelection {
            shard,
            mix,
            lane_scenarios,
        } = scenarios(&options)?;
        let strict = std::env::var("DST_REQUIRE_LIVE_TESTS")
            .is_ok_and(|s| s == "1" || s.eq_ignore_ascii_case("true"));
        let anims = load_rl_anim_catalog(
            options.data_dir.as_deref().map(Path::new),
            strict || crate::sim_bridge::steam_anim_dir().is_some(),
            options.seed,
            shard,
        )?;
        let scenarios = lane_scenarios.as_deref().unwrap_or(&mix);
        let locked_test_ok = if options.allow_locked_test_eval == Some(true) {
            if options.seed < 1_000_000 {
                return Err(RlError::Pool(
                    "allow_locked_test_eval requires held-out seeds >= 1_000_000".into(),
                ));
            }
            if options.enable_priv_obs.unwrap_or(false) {
                return Err(RlError::Pool(
                    "allow_locked_test_eval forbids enable_priv_obs".into(),
                ));
            }
            true
        } else {
            false
        };
        let (bank, guardian, arena_indices) =
            load_and_validate_arena_banks(&options, shard, scenarios, locked_test_ok)?;
        Ok(Arc::new(Self {
            options,
            scripts,
            anims,
            bank,
            guardian,
            arena_indices,
            shard,
            mix,
            lane_scenarios,
        }))
    }

    fn hydrate_bank_arena(
        &self,
        bank: &CombatArenaBank,
        index: usize,
        seed: u64,
    ) -> Result<LoadedWorld, RlError> {
        hydrate_bank_arena_from(bank, index, seed)
    }

    fn select_geometry(
        &self,
        seed: u64,
        rng: &mut DeterministicRng,
        scenario: Scenario,
        plan: &EpisodePlan,
        base_angle: f32,
    ) -> Result<(LoadedWorld, Option<AvoidLayout>), RlError> {
        let is_avoid = scenario == Scenario::CvS2DropperwebAvoid;
        let needs_web_free_spawn = is_avoid || plan.ground.contains(&"dropperweb");
        if let Some(bank) = &self.bank {
            let pool = &self.arena_indices[&scenario];
            let start = pick(rng, pool.len());
            if !needs_web_free_spawn {
                return Ok((self.hydrate_bank_arena(bank, pool[start], seed)?, None));
            }
            let candidates = pool[start..].iter().chain(pool[..start].iter()).copied();
            for index in candidates {
                let mut world = self.hydrate_bank_arena(bank, index, seed)?;
                if is_avoid {
                    if let Some(layout) =
                        try_dropperweb_avoid_layout(&mut world, plan.mode, base_angle)
                    {
                        return Ok((world, Some(layout)));
                    }
                } else if relocate_spawn_off_creep(&mut world) {
                    return Ok((world, None));
                }
            }
            return Err(RlError::Pool(
                "no arena in bank satisfies web-free dropperweb avoidance constraints".into(),
            ));
        }
        let tile = if self.shard == ShardKind::Caves {
            world_tiles::BRICK
        } else {
            world_tiles::GRASS
        };
        let mut map = WorldMap::new(SIDE, SIDE, tile);
        let mut grid = [u64::MAX; 64];
        if scenario.uses_synthetic_chasm() {
            for row in &mut grid[17..44] {
                *row &= !(0b111 << 36);
            }
        }
        map.subtile_override = Some(SubtileArenaMask {
            origin_x: -32.0,
            origin_z: -32.0,
            grid_res: 1.0,
            dim: 64,
            passable_grid: grid,
            road_grid: [0; 64],
            web_grid: [0; 64],
        });
        let mut world = LoadedWorld::from_parts(
            self.shard,
            map,
            RoadManager::new(),
            TopologyGraph::new(),
            GroundCreep::new(SIDE, SIDE),
            Vec3::ZERO,
            Vec::new(),
        );
        if is_avoid {
            let layout = try_dropperweb_avoid_layout(&mut world, plan.mode, base_angle)
                .ok_or_else(|| {
                    RlError::Pool("synthetic arena failed dropperweb avoidance layout".into())
                })?;
            return Ok((world, Some(layout)));
        }
        Ok((world, None))
    }
}

#[derive(Clone, Copy, Debug)]
struct AvoidLayout {
    objective: Vec3,
    web: Vec3,
}

#[derive(Clone, Copy)]
struct PlaceExclusion<'a> {
    zones: &'a [(Vec3, f32)],
    avoid_creep: bool,
}

fn point_to_segment_dist_sq(a: Vec3, b: Vec3, p: Vec3) -> f32 {
    let dx = b.x - a.x;
    let dz = b.z - a.z;
    let len_sq = dx * dx + dz * dz;
    let t = if len_sq < 1e-8 {
        0.0
    } else {
        (((p.x - a.x) * dx + (p.z - a.z) * dz) / len_sq).clamp(0.0, 1.0)
    };
    let cx = a.x + t * dx;
    let cz = a.z + t * dz;
    (cx - p.x).powi(2) + (cz - p.z).powi(2)
}

/// Exact intersection of closed segment `a -> b` with open rectangle `(x0, x1) × (z0, z1)`.
fn seg_intersects_open_box(a: Vec3, b: Vec3, x0: f32, z0: f32, x1: f32, z1: f32) -> bool {
    let mut tmin = 0.0f32;
    let mut tmax = 1.0f32;
    let mut tmin_open = false;
    let mut tmax_open = false;
    for (p0, p1, lo, hi) in [(a.x, b.x, x0, x1), (a.z, b.z, z0, z1)] {
        let d = p1 - p0;
        if d.abs() < 1e-8 {
            if !(p0 > lo && p0 < hi) {
                return false;
            }
        } else {
            let (t_lo, t_hi) = if d > 0.0 {
                ((lo - p0) / d, (hi - p0) / d)
            } else {
                ((hi - p0) / d, (lo - p0) / d)
            };
            if t_lo > tmin || (t_lo == tmin && !tmin_open) {
                tmin = t_lo;
                tmin_open = true;
            }
            if t_hi < tmax || (t_hi == tmax && !tmax_open) {
                tmax = t_hi;
                tmax_open = true;
            }
        }
    }
    tmin < tmax || (tmin == tmax && !tmin_open && !tmax_open)
}

/// Exact intersection of closed segment `a -> b` with half-open rectangle `[x0, x1) × [z0, z1)`.
fn seg_intersects_half_open_box(a: Vec3, b: Vec3, x0: f32, z0: f32, x1: f32, z1: f32) -> bool {
    let mut tmin = 0.0f32;
    let mut tmax = 1.0f32;
    let mut tmin_open = false;
    let mut tmax_open = false;
    for (p0, p1, lo, hi) in [(a.x, b.x, x0, x1), (a.z, b.z, z0, z1)] {
        let d = p1 - p0;
        if d.abs() < 1e-8 {
            if !(p0 >= lo && p0 < hi) {
                return false;
            }
        } else {
            let (t_lo, lo_open, t_hi, hi_open) = if d > 0.0 {
                ((lo - p0) / d, false, (hi - p0) / d, true)
            } else {
                ((hi - p0) / d, true, (lo - p0) / d, false)
            };
            if t_lo > tmin || (t_lo == tmin && lo_open) {
                tmin = t_lo;
                tmin_open = lo_open;
            }
            if t_hi < tmax || (t_hi == tmax && hi_open) {
                tmax = t_hi;
                tmax_open = hi_open;
            }
        }
    }
    tmin < tmax || (tmin == tmax && !tmin_open && !tmax_open)
}

/// True iff segment `a -> b` comes strictly closer than `r` to closed rectangle `[x0, x1] × [z0, z1]`.
fn seg_hits_capsule_box(a: Vec3, b: Vec3, x0: f32, z0: f32, x1: f32, z1: f32, r: f32) -> bool {
    if seg_intersects_open_box(a, b, x0 - r, z0, x1 + r, z1)
        || seg_intersects_open_box(a, b, x0, z0 - r, x1, z1 + r)
    {
        return true;
    }
    let r_sq = r * r;
    [(x0, z0), (x1, z0), (x0, z1), (x1, z1)]
        .into_iter()
        .any(|(cx, cz)| point_to_segment_dist_sq(a, b, Vec3::new(cx, 0.0, cz)) < r_sq)
}

fn segment_is_clear(
    map: &WorldMap,
    creep: Option<&GroundCreep>,
    obstacles: &[(Vec3, f32)],
    a: Vec3,
    b: Vec3,
    extra_webs: &[Vec3],
) -> bool {
    const PLAYER_RADIUS: f32 = 0.5;
    // 1. Exact minimum segment distance against all circular creep zones and added webs.
    if let Some(creep) = creep {
        for c in &creep.circles {
            if c.radius > 0.0
                && point_to_segment_dist_sq(a, b, Vec3::new(c.x, 0.0, c.z)) <= c.radius * c.radius
            {
                return false;
            }
        }
    }
    for &w in extra_webs {
        if point_to_segment_dist_sq(a, b, w) <= 5.05 * 5.05 {
            return false;
        }
    }
    // 2. Exact swept-capsule clearance against all static obstacles.
    for &(pos, rad) in obstacles {
        let min_dist = rad + 0.6;
        if point_to_segment_dist_sq(a, b, pos) < min_dist * min_dist {
            return false;
        }
    }
    // 3. Exact subtile terrain capsule clearance & half-open web_grid cell intersection.
    if let Some(mask) = map.subtile_override.as_ref() {
        let cell = mask.grid_res;
        let side = mask.dim as f32 * cell;
        let min_x = a.x.min(b.x);
        let max_x = a.x.max(b.x);
        let min_z = a.z.min(b.z);
        let max_z = a.z.max(b.z);
        if min_x - PLAYER_RADIUS < mask.origin_x
            || min_z - PLAYER_RADIUS < mask.origin_z
            || max_x + PLAYER_RADIUS > mask.origin_x + side
            || max_z + PLAYER_RADIUS > mask.origin_z + side
        {
            return false;
        }
        let ix_lo = (((min_x - PLAYER_RADIUS - mask.origin_x) / cell).floor() as isize)
            .clamp(0, mask.dim as isize - 1) as usize;
        let ix_hi = (((max_x + PLAYER_RADIUS - mask.origin_x) / cell).floor() as isize)
            .clamp(0, mask.dim as isize - 1) as usize;
        let iz_lo = (((min_z - PLAYER_RADIUS - mask.origin_z) / cell).floor() as isize)
            .clamp(0, mask.dim as isize - 1) as usize;
        let iz_hi = (((max_z + PLAYER_RADIUS - mask.origin_z) / cell).floor() as isize)
            .clamp(0, mask.dim as isize - 1) as usize;
        for iz in iz_lo..=iz_hi {
            let z0 = mask.origin_z + iz as f32 * cell;
            let z1 = z0 + cell;
            for ix in ix_lo..=ix_hi {
                let x0 = mask.origin_x + ix as f32 * cell;
                let x1 = x0 + cell;
                if mask.passable_grid[iz] & (1u64 << ix) == 0
                    && seg_hits_capsule_box(a, b, x0, z0, x1, z1, PLAYER_RADIUS)
                {
                    return false;
                }
                if creep.is_some()
                    && mask.web_grid[iz] & (1u64 << ix) != 0
                    && seg_intersects_half_open_box(a, b, x0, z0, x1, z1)
                {
                    return false;
                }
            }
        }
    } else {
        let len = (b.x - a.x).hypot(b.z - a.z);
        let samples = (len / 0.25).ceil().max(1.0) as usize;
        for i in 0..=samples {
            let t = i as f32 / samples as f32;
            let x = a.x + (b.x - a.x) * t;
            let z = a.z + (b.z - a.z) * t;
            if !map.is_passable_at_point(x, 0.0, z, false)
                || creep.is_some_and(|c| c.on_creep(map, x, z))
            {
                return false;
            }
        }
    }
    // 4. Coarse tile_creep grid if populated.
    if let Some(creep) = creep {
        if !creep.tile_creep.is_empty() && creep.width == map.width && creep.height == map.height {
            let len = (b.x - a.x).hypot(b.z - a.z);
            let samples = (len / 0.25).ceil().max(1.0) as usize;
            for i in 0..=samples {
                let t = i as f32 / samples as f32;
                let x = a.x + (b.x - a.x) * t;
                let z = a.z + (b.z - a.z) * t;
                if creep.on_creep(map, x, z) {
                    return false;
                }
            }
        }
    }
    true
}

fn world_obstacles(world: &LoadedWorld) -> Vec<(Vec3, f32)> {
    world
        .entities
        .iter()
        .map(|e| (e.pos, e.radius.unwrap_or(0.0)))
        .collect()
}

fn point_clears_world(world: &LoadedWorld, p: Vec3) -> bool {
    let obs = world_obstacles(world);
    segment_is_clear(&world.map, None, &obs, p, p, &[])
}

fn relocate_spawn_off_creep(world: &mut LoadedWorld) -> bool {
    if !world
        .creep
        .on_creep(&world.map, world.spawn_pos.x, world.spawn_pos.z)
    {
        return true;
    }
    if let Some(p) = world
        .arena_spawns
        .iter()
        .filter(|a| matches!(a.role, 0 | 2))
        .map(|a| Vec3::new(a.x, 0.0, a.z))
        .find(|&p| point_clears_world(world, p) && !world.creep.on_creep(&world.map, p.x, p.z))
    {
        world.spawn_pos = p;
        return true;
    }
    false
}

fn web_intersects_segment(start: Vec3, goal: Vec3, web: Vec3) -> bool {
    let sx = goal.x - start.x;
    let sz = goal.z - start.z;
    let len_sq = sx * sx + sz * sz;
    if len_sq < 1e-4 {
        return false;
    }
    let t = ((web.x - start.x) * sx + (web.z - start.z) * sz) / len_sq;
    if !(0.05..=0.95).contains(&t) {
        return false;
    }
    let cx = start.x + t * sx;
    let cz = start.z + t * sz;
    (cx - web.x).hypot(cz - web.z) < 4.5
}

fn has_web_free_detour_in(
    map: &WorldMap,
    creep: &GroundCreep,
    obstacles: &[(Vec3, f32)],
    start: Vec3,
    goal: Vec3,
    extra_webs: &[Vec3],
    step: f32,
) -> bool {
    if !segment_is_clear(map, Some(creep), obstacles, start, start, extra_webs)
        || !segment_is_clear(map, Some(creep), obstacles, goal, goal, extra_webs)
    {
        return false;
    }
    let max_cells = (28.0 / step).ceil() as i32;
    let mut visited = std::collections::HashSet::new();
    let mut queue = std::collections::VecDeque::new();
    visited.insert((0i32, 0i32));
    queue.push_back((0i32, 0i32));
    while let Some((gx, gz)) = queue.pop_front() {
        let cur = Vec3::new(start.x + gx as f32 * step, 0.0, start.z + gz as f32 * step);
        if (cur.x - goal.x).hypot(cur.z - goal.z) <= step
            && segment_is_clear(map, Some(creep), obstacles, cur, goal, extra_webs)
        {
            return true;
        }
        for (dx, dz) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
            let nx = gx + dx;
            let nz = gz + dz;
            if nx.abs() > max_cells || nz.abs() > max_cells || visited.contains(&(nx, nz)) {
                continue;
            }
            let p = Vec3::new(start.x + nx as f32 * step, 0.0, start.z + nz as f32 * step);
            if segment_is_clear(map, Some(creep), obstacles, cur, p, extra_webs) {
                visited.insert((nx, nz));
                queue.push_back((nx, nz));
            }
        }
    }
    false
}

fn has_web_free_detour(
    world: &LoadedWorld,
    start: Vec3,
    goal: Vec3,
    extra_webs: &[Vec3],
    step: f32,
) -> bool {
    let obs = world_obstacles(world);
    has_web_free_detour_in(&world.map, &world.creep, &obs, start, goal, extra_webs, step)
}

fn find_dropperweb_avoid_layout_for_objectives(
    world: &LoadedWorld,
    spawn: Vec3,
    objectives: &[Vec3],
) -> Option<AvoidLayout> {
    for &obj in objectives {
        let dist = spawn.dist_sq_xz(obj).sqrt();
        if dist < 12.2 {
            continue;
        }
        let dx = (obj.x - spawn.x) / dist;
        let dz = (obj.z - spawn.z) / dist;
        let px = -dz;
        let pz = dx;
        for t in [0.5f32, 0.45, 0.55] {
            for lat in [0.0f32, 1.5, -1.5, 3.0, -3.0] {
                let web = Vec3::new(
                    spawn.x + dx * (dist * t) + px * lat,
                    0.0,
                    spawn.z + dz * (dist * t) + pz * lat,
                );
                if web.dist_sq_xz(spawn) >= 6.0 * 6.0
                    && web.dist_sq_xz(obj) >= 6.0 * 6.0
                    && point_clears_world(world, web)
                    && web_intersects_segment(spawn, obj, web)
                    && has_web_free_detour(world, spawn, obj, &[web], 1.0)
                {
                    return Some(AvoidLayout {
                        objective: obj,
                        web,
                    });
                }
            }
        }
    }
    None
}

fn ring_dropperweb_objectives(world: &LoadedWorld, spawn: Vec3, pref_angle: f32) -> Vec<Vec3> {
    let mut objectives = Vec::new();
    for radius in [15.0f32, 13.5, 16.5, 12.5, 18.0] {
        for i in 0..32 {
            let theta = pref_angle + i as f32 * std::f32::consts::TAU / 32.0;
            let p = Vec3::new(
                spawn.x + radius * theta.cos(),
                0.0,
                spawn.z + radius * theta.sin(),
            );
            if point_clears_world(world, p) && !world.creep.on_creep(&world.map, p.x, p.z) {
                objectives.push(p);
            }
        }
    }
    objectives
}

fn try_dropperweb_avoid_layout(
    world: &mut LoadedWorld,
    mode: TaskMode,
    base_angle: f32,
) -> Option<AvoidLayout> {
    if !relocate_spawn_off_creep(world) {
        return None;
    }
    let spawn = world.spawn_pos;
    let pref_angle = if mode == TaskMode::EvadeEscape {
        2.5
    } else {
        base_angle + 1.2
    };
    let mut objectives: Vec<Vec3> = Vec::new();
    if mode == TaskMode::EvadeEscape {
        let desired = Vec3::new(
            spawn.x + 15.0 * pref_angle.cos(),
            0.0,
            spawn.z + 15.0 * pref_angle.sin(),
        );
        let mut anchors: Vec<Vec3> = world
            .arena_spawns
            .iter()
            .filter(|a| a.role == 3 && a.clearance >= 1.0)
            .map(|a| Vec3::new(a.x, 0.0, a.z))
            .filter(|&p| {
                p.dist_sq_xz(spawn) >= 12.2 * 12.2
                    && point_clears_world(world, p)
                    && !world.creep.on_creep(&world.map, p.x, p.z)
            })
            .collect();
        anchors.sort_by(|a, b| a.dist_sq_xz(desired).total_cmp(&b.dist_sq_xz(desired)));
        objectives.extend(anchors);
    }
    objectives.extend(ring_dropperweb_objectives(world, spawn, pref_angle));
    if let Some(layout) = find_dropperweb_avoid_layout_for_objectives(world, spawn, &objectives) {
        return Some(layout);
    }
    // Canonical bearing fallback matching load_and_validate_arena_banks(..., 0.0): preserves
    // randomized-bearing diversity on open arenas while guaranteeing that any arena passing
    // preflight on a narrow opening remains solvable for every episode bearing.
    if mode != TaskMode::EvadeEscape && base_angle != 0.0 {
        let canonical = ring_dropperweb_objectives(world, spawn, 1.2);
        return find_dropperweb_avoid_layout_for_objectives(world, spawn, &canonical);
    }
    None
}

fn pick(rng: &mut DeterministicRng, len: usize) -> usize {
    rng.range_i64(0, len as i64 - 1) as usize
}

/// Emit the actual one-unit mask boundary, including interior voids. Coarse
/// four-unit map tiles would grant movement over narrow chasms.
fn collision_walls(mask: &SubtileArenaMask) -> Vec<TileWallSegment> {
    let mut walls = Vec::new();
    let mut edge = |x: usize, z: usize, dx: usize, dz: usize| {
        let ax = mask.origin_x + x as f32 * mask.grid_res;
        let az = mask.origin_z + z as f32 * mask.grid_res;
        walls.push(TileWallSegment {
            ax,
            az,
            bx: ax + dx as f32 * mask.grid_res,
            bz: az + dz as f32 * mask.grid_res,
            height: 64.0,
        });
    };
    for z in 0..=64 {
        let row = mask.passable_grid.get(z).copied().unwrap_or_default();
        let previous = if z == 0 { 0 } else { mask.passable_grid[z - 1] };
        let mut horizontal = row ^ previous;
        while horizontal != 0 {
            let x = horizontal.trailing_zeros() as usize;
            edge(x, z, 1, 0);
            horizontal &= horizontal - 1;
        }
        let mut vertical = row ^ (row << 1);
        while vertical != 0 {
            let x = vertical.trailing_zeros() as usize;
            edge(x, z, 0, 1);
            vertical &= vertical - 1;
        }
        if row >> 63 != 0 {
            edge(64, z, 0, 1);
        }
    }
    walls
}

/// DSTCA001 obstacle records are stationary collision capsules with a prefab
/// label. Install them directly in the physics, spatial and visible entity
/// stores. They have no script, brain, drops, RPCs or wake/sleep lifecycle.
/// Interactive resources, loot and boss pillars are spawned separately in Lua.
fn install_obstacle(st: &mut HostState, spec: HydratedEntity) -> Guid {
    let guid = st.entities.create();
    let blocker = st.tags.intern("blocker");
    let body = spec.radius.filter(|&r| r > 0.0).map(|radius| {
        let body = st.physics.create_body(guid);
        st.physics.set_mass(body, 0.0);
        st.physics.set_collision_group(body, collision::OBSTACLES);
        st.physics.set_collision_mask(
            body,
            collision::ITEMS | collision::CHARACTERS | collision::GIANTS,
        );
        st.physics.set_capsule(body, radius, 2.0);
        st.physics.teleport(body, spec.pos);
        body
    });
    let record = st.entities.get_mut(guid).expect("new obstacle");
    record.prefab = spec.prefab;
    record.local_pos = spec.pos;
    record.has_transform = true;
    record.has_network = true;
    record.sleep_state_pending = false;
    record.can_sleep = false;
    record.tags.insert(blocker);
    record.physics_body = body;
    st.register_entity_in_spatial(guid);
    guid
}

fn episode_latency(options: &PoolOptions, rng: &mut DeterministicRng) -> LatencyConfig {
    let mut cfg = options.latency();
    if options.rtt_mean_ms.is_none() {
        let local = rng.gen_bool(0.5);
        cfg.rtt_mean_ms = if local {
            rng.range_i64(25, 85) as f32
        } else {
            rng.range_i64(120, 240) as f32
        };
        cfg.rtt_jitter_ms = options
            .rtt_jitter_ms
            .unwrap_or(if local { 25.0 } else { 40.0 });
    }
    if options.obs_delay_ticks.is_none() && options.rtt_mean_ms.is_none() {
        cfg.obs_delay_ticks = rng.range_i64(0, 2) as u32;
    }
    cfg
}

/// Static placement uses only terrain connected to Wilson. Keep the actual
/// map (including visible islands) intact for physics and observations.
struct Placement<'a> {
    world: &'a LoadedWorld,
    terrain: SubtileArenaMask,
}

impl<'a> Placement<'a> {
    fn new(world: &'a LoadedWorld) -> Result<Self, RlError> {
        let mut terrain = world
            .map
            .subtile_override
            .clone()
            .ok_or_else(|| RlError::Pool("arena lacks subtile passability".into()))?;
        let spawn = world.spawn_pos;
        if !terrain.is_passable(spawn.x, spawn.z) {
            return Err(RlError::Pool(
                "arena spawn is not on passable terrain".into(),
            ));
        }
        // Flood four-neighbor cells once per reset, 64 columns at a time.
        let x = ((spawn.x - terrain.origin_x) / terrain.grid_res) as usize;
        let z = ((spawn.z - terrain.origin_z) / terrain.grid_res) as usize;
        let mut rows = [0u64; 64];
        rows[z] = 1 << x;
        loop {
            let mut changed = false;
            for (i, &land) in terrain.passable_grid.iter().enumerate() {
                let row = rows[i];
                let above = rows[i.saturating_sub(1)];
                let below = rows.get(i + 1).copied().unwrap_or(0);
                let next = (row | (row << 1) | (row >> 1) | above | below) & land;
                changed |= next != row;
                rows[i] = next;
            }
            if !changed {
                break;
            }
        }
        terrain.passable_grid = rows;
        Ok(Self { world, terrain })
    }
}

/// Pick a legal near-spawn location without placing training entities on
/// static obstacles or in the void. Bank-specific role 1 anchors are preferred
/// for mobs, role 3 for objective waypoints, with role 2 as the player origin.
fn place_avoiding(
    placement: &Placement<'_>,
    radius: f32,
    angle: f32,
    separation: f32,
    occupied: &[Vec3],
    excl: PlaceExclusion<'_>,
    role: Option<u8>,
) -> Result<Vec3, RlError> {
    let world = placement.world;
    let valid = |p: Vec3| {
        placement.terrain.is_passable(p.x, p.z)
            && occupied
                .iter()
                .all(|o| o.dist_sq_xz(p) >= separation * separation)
            && excl.zones.iter().all(|(c, r)| c.dist_sq_xz(p) >= r * r)
            && (!excl.avoid_creep || !world.creep.on_creep(&world.map, p.x, p.z))
            && world
                .entities
                .iter()
                .all(|e| e.pos.dist_sq_xz(p) >= (e.radius.unwrap_or(0.0) + 0.6).powi(2))
    };
    let center = world.spawn_pos;
    let desired = Vec3::new(
        center.x + radius * angle.cos(),
        0.0,
        center.z + radius * angle.sin(),
    );
    if let Some(role) = role {
        if let Some(anchor) = world
            .arena_spawns
            .iter()
            .filter(|a| a.role == role && a.clearance >= 1.0)
            .map(|a| Vec3::new(a.x, 0.0, a.z))
            .filter(|p| {
                let distance = p.dist_sq_xz(center).sqrt();
                (radius * 0.6..=radius * 1.65).contains(&distance) && valid(*p)
            })
            .min_by(|a, b| a.dist_sq_xz(desired).total_cmp(&b.dist_sq_xz(desired)))
        {
            return Ok(anchor);
        }
    }
    for scale in [1.0, 0.75, 1.25, 0.5, 1.75, 2.25, 3.0] {
        for i in 0..32 {
            let theta = angle + i as f32 * std::f32::consts::TAU / 32.0;
            let p = Vec3::new(
                center.x + radius * scale * theta.cos(),
                0.0,
                center.z + radius * scale * theta.sin(),
            );
            if valid(p) {
                return Ok(p);
            }
        }
    }
    Err(RlError::Pool("no passable spawn position in arena".into()))
}

/// Place an entity around an explicit world `center` (e.g. a live spiderden) within the
/// provided ring distances while staying passable, clear of obstacles, and outside `avoid`.
fn place_around(
    placement: &Placement<'_>,
    center: Vec3,
    radii: &[f32],
    pref_angle: f32,
    separation: f32,
    occupied: &[Vec3],
    avoid: &[(Vec3, f32)],
) -> Option<Vec3> {
    let world = placement.world;
    let valid = |p: Vec3| {
        placement.terrain.is_passable(p.x, p.z)
            && occupied
                .iter()
                .all(|o| o.dist_sq_xz(p) >= separation * separation)
            && avoid.iter().all(|(c, r)| c.dist_sq_xz(p) >= r * r)
            && world
                .entities
                .iter()
                .all(|e| e.pos.dist_sq_xz(p) >= (e.radius.unwrap_or(0.0) + 0.6).powi(2))
    };
    for &radius in radii {
        for i in 0..32 {
            // Search symmetrically outward from `pref_angle` (0, +1, -1, +2, -2, ...).
            let step = if i % 2 == 0 {
                (i / 2) as f32
            } else {
                -((i / 2 + 1) as f32)
            };
            let theta = pref_angle + step * std::f32::consts::TAU / 32.0;
            let p = Vec3::new(
                center.x + radius * theta.cos(),
                0.0,
                center.z + radius * theta.sin(),
            );
            if valid(p) {
                return Some(p);
            }
        }
    }
    None
}

fn place(
    placement: &Placement<'_>,
    radius: f32,
    angle: f32,
    separation: f32,
    occupied: &[Vec3],
    role: Option<u8>,
) -> Result<Vec3, RlError> {
    place_avoiding(
        placement,
        radius,
        angle,
        separation,
        occupied,
        PlaceExclusion {
            zones: &[],
            avoid_creep: false,
        },
        role,
    )
}

fn object_spec(lua: &mlua::Lua, name: &str, pos: Vec3) -> mlua::Result<Table> {
    let t = lua.create_table_with_capacity(3, 0)?;
    t.raw_set(1, name)?;
    t.raw_set(2, pos.x)?;
    t.raw_set(3, pos.z)?;
    Ok(t)
}

fn grant_spec(lua: &mlua::Lua, item: &ItemGrant) -> mlua::Result<Table> {
    let t = lua.create_table_with_capacity(5, 0)?;
    t.raw_set(1, item.prefab.as_ref())?;
    t.raw_set(2, item.count)?;
    t.raw_set(3, item.pct)?;
    t.raw_set(4, item.container)?;
    t.raw_set(5, item.slot)?;
    Ok(t)
}

fn mob_spec(lua: &mlua::Lua, mob: &MobPlan, pos: Vec3) -> mlua::Result<Table> {
    let t = lua.create_table_with_capacity(8, 0)?;
    t.raw_set(1, mob.prefab)?;
    t.raw_set(2, pos.x)?;
    t.raw_set(3, pos.z)?;
    t.raw_set(4, mob.stance.as_str())?;
    t.raw_set(5, mob.is_goal)?;
    t.raw_set(6, mob.is_bystander)?;
    t.raw_set(7, mob.modifier.as_str())?;
    t.raw_set(8, mob.delay_ticks)?;
    Ok(t)
}

impl EpisodePlan {
    fn setup_table(
        &self,
        lua: &mlua::Lua,
        placement: &Placement<'_>,
        rng: &mut DeterministicRng,
        base_angle: f32,
        escape_goal: Option<Vec3>,
        avoid_layout: Option<AvoidLayout>,
    ) -> Result<Table, RlError> {
        let world = placement.world;
        let t = lua.create_table()?;
        t.set("x", world.spawn_pos.x)?;
        t.set("z", world.spawn_pos.z)?;
        t.set("phase", self.phase)?;
        t.set("season", self.season)?;
        t.set("live_den", self.live_den)?;
        t.set("den_is_goal", self.den_is_goal)?;
        t.set("hp", self.hp)?;
        t.set("sanity", self.sanity)?;
        t.set("wild", self.wild_nightmare)?;
        t.set("ag_shadow_spawns", self.ag_shadow_spawns)?;
        t.set("fissure_pulse", self.fissure_pulse)?;
        t.set("dim_flower_tick", self.dim_flower_tick)?;
        t.set("evade_mode", self.mode == TaskMode::EvadeEscape)?;
        t.set("target_mode", self.mode == TaskMode::TargetMobs)?;
        t.set("torch_toss_skill", self.torch_toss_skill)?;
        t.set(
            "aggressive",
            matches!(
                self.mode,
                TaskMode::FightClear | TaskMode::TargetMobs | TaskMode::DefendOnly
            ),
        )?;
        let equip_tbl = lua.create_table_with_capacity(self.equipment.len(), 0)?;
        for (i, item) in self.equipment.iter().enumerate() {
            equip_tbl.raw_set(i + 1, grant_spec(lua, item)?)?;
        }
        t.set("equipment", equip_tbl)?;
        let item_tbl = lua.create_table_with_capacity(self.items.len(), 0)?;
        for (i, item) in self.items.iter().enumerate() {
            item_tbl.raw_set(i + 1, grant_spec(lua, item)?)?;
        }
        t.set("items", item_tbl)?;

        let mut occupied = vec![world.spawn_pos];
        if let Some(layout) = avoid_layout {
            occupied.push(layout.web);
            occupied.push(layout.objective);
        }

        let props = lua.create_table_with_capacity(self.ground.len(), 0)?;
        let goal_angle =
            escape_goal.map(|g| (g.z - world.spawn_pos.z).atan2(g.x - world.spawn_pos.x));
        let web_bearing = goal_angle.unwrap_or(base_angle + 1.2);
        let mut dropperwebs: Vec<Vec3> = Vec::new();
        let mut used_avoid_objective = false;
        let mut pack_den_pos: Option<Vec3> = None;
        let mut ordered_ground: Vec<&str> = self
            .ground
            .iter()
            .copied()
            .filter(|&n| n == "dropperweb")
            .collect();
        ordered_ground.extend(self.ground.iter().copied().filter(|&n| n != "dropperweb"));

        let place_ground_props = |occupied: &mut Vec<Vec3>,
                                  dropperwebs: &mut Vec<Vec3>,
                                  used_avoid_objective: &mut bool,
                                  pack_den_pos: &mut Option<Vec3>|
         -> Result<(), RlError> {
            for (i, &name) in ordered_ground.iter().enumerate() {
                let pos = if let (true, Some(layout)) = (
                    name == "dropperweb" && dropperwebs.is_empty(),
                    avoid_layout,
                ) {
                    layout.web
                } else if let (true, Some(layout)) = (
                    name == "lightbulb" && self.scavenging && !*used_avoid_objective,
                    avoid_layout,
                ) {
                    *used_avoid_objective = true;
                    layout.objective
                } else {
                    let mut avoid: Vec<(Vec3, f32)> = Vec::new();
                    let prefer_web_free = name != "dropperweb" && !name.starts_with("pillar");
                    let (distance, angle) = if name.starts_with("pillar") {
                        (9.0, base_angle + 0.7 + i as f32 * std::f32::consts::FRAC_PI_2)
                    } else if name == "dropperweb" {
                        // Keep Wilson and any escape objective strictly outside the 5.0u web radius.
                        avoid.push((world.spawn_pos, 6.0));
                        let web_dist = if let Some(g) = escape_goal {
                            avoid.push((g, 6.0));
                            (world.spawn_pos.dist_sq_xz(g).sqrt() * 0.5).clamp(6.0, 8.5)
                        } else {
                            7.0
                        };
                        (web_dist, web_bearing)
                    } else if name == "spiderden" {
                        avoid.push((world.spawn_pos, 6.5));
                        (8.5, base_angle)
                    } else if matches!(name, "spiderden_2" | "spiderden_3") {
                        avoid.push((world.spawn_pos, 10.0));
                        (11.5, base_angle)
                    } else if matches!(name, "fissure" | "fissure_lower" | "nightmarelight") {
                        (4.2, base_angle + 2.1 + i as f32 * 1.2)
                    } else if matches!(
                        name,
                        "flower_cave" | "flower_cave_double" | "flower_cave_triple"
                    ) {
                        for &w in dropperwebs.iter() {
                            avoid.push((w, 6.0));
                        }
                        (3.5, base_angle + 2.4 + i as f32 * 1.1)
                    } else {
                        for &w in dropperwebs.iter() {
                            avoid.push((w, 6.0));
                        }
                        (3.5 + i as f32 * 0.65, base_angle + 0.7 + i as f32 * 0.9)
                    };
                    let strict_excl = PlaceExclusion {
                        zones: &avoid,
                        avoid_creep: prefer_web_free,
                    };
                    let relaxed_excl = PlaceExclusion {
                        zones: &avoid,
                        avoid_creep: false,
                    };
                    let fallback_dist = distance.max(9.0);
                    place_avoiding(placement, distance, angle, 1.4, occupied, strict_excl, None)
                        .or_else(|_| {
                            place_avoiding(
                                placement,
                                fallback_dist,
                                angle + 0.5,
                                1.4,
                                occupied,
                                strict_excl,
                                None,
                            )
                        })
                        .or_else(|_| {
                            place_avoiding(
                                placement,
                                fallback_dist,
                                angle + 0.5,
                                1.4,
                                occupied,
                                relaxed_excl,
                                None,
                            )
                        })?
                };
                if name == "dropperweb" {
                    dropperwebs.push(pos);
                }
                if matches!(name, "spiderden" | "spiderden_2" | "spiderden_3") {
                    *pack_den_pos = Some(pos);
                }
                occupied.push(pos);
                props.raw_set(i + 1, object_spec(lua, name, pos)?)?;
            }
            Ok(())
        };

        let mobs = lua.create_table_with_capacity(self.mobs.len(), 0)?;
        if self.live_den && !self.den_is_goal {
            // Place the live bystander den first so every pack target starts strictly inside
            // warrior-summon range (<12u Autumn / <15.96u Spring) and must genuinely be baited.
            place_ground_props(
                &mut occupied,
                &mut dropperwebs,
                &mut used_avoid_objective,
                &mut pack_den_pos,
            )?;
            let den_pos = pack_den_pos.expect("live pack-den scenario must include a spiderden");
            let to_player =
                (world.spawn_pos.z - den_pos.z).atan2(world.spawn_pos.x - den_pos.x);
            let count = self.mobs.len() as f32;
            for (i, m) in self.mobs.iter().enumerate() {
                let offset = (i as f32 - (count - 1.0) * 0.5) * 0.45;
                let pref = to_player + offset;
                let pos = place_around(
                    placement,
                    den_pos,
                    &[4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 3.5, 10.5],
                    pref,
                    2.2,
                    &occupied,
                    &[(world.spawn_pos, 4.0)],
                )
                .or_else(|| {
                    place_around(
                        placement,
                        den_pos,
                        &[4.5, 6.0, 7.5, 9.0, 10.5, 3.0],
                        pref,
                        1.5,
                        &occupied,
                        &[(world.spawn_pos, 2.5)],
                    )
                })
                .ok_or_else(|| {
                    RlError::Pool("no passable pack-spider spawn inside den summon radius".into())
                })?;
                occupied.push(pos);
                mobs.raw_set(i + 1, mob_spec(lua, m, pos)?)?;
            }
        } else {
            for (i, m) in self.mobs.iter().enumerate() {
                let angle = base_angle + i as f32 * 0.85;
                let pos = place(placement, m.dist, angle, 2.8, &occupied, Some(1))?;
                occupied.push(pos);
                mobs.raw_set(i + 1, mob_spec(lua, m, pos)?)?;
            }
            place_ground_props(
                &mut occupied,
                &mut dropperwebs,
                &mut used_avoid_objective,
                &mut pack_den_pos,
            )?;
        }
        t.set("mobs", mobs)?;
        t.set("props", props)?;
        // Separate world spawn randomness from the one-time Wilson construction.
        t.set("spawn_seed", rng.next_u32())?;
        Ok(t)
    }
}

// A trial sidecar and a training worker observe the same authoritative events.
// Only callbacks installed after the initial grant can award positive credit.
const SCORE_LUA: &str = r#"
local score = {}
local urgent = { twigs=true, cutgrass=true, pigskin=true, meat=true, lightbulb=true }
local valuable = {
    footballhat=true, minerhat=true, molehat=true, ruinshat=true,
    cane=true, yellowamulet=true, panflute=true, hambat=true, ruins_bat=true,
    tentaclespike=true, eyebrellahat=true, yellowstaff=true, opalstaff=true,
    piggyback=true,
}
local portable_light = { lantern=true, torch=true }
local fuel_waste = { lightbulb=true }
function score.begin(w, plan, wild)
    local pending = 0
    for _, spec in ipairs(plan.mobs) do
        if (spec[8] or 0) > 0 then pending = pending + 1 end
    end
    local s = {
        plan=plan, player=w, wild=wild, mobs={}, by_id={}, loot={}, urgent=urgent,
        owned={}, valuable_owned={}, light_owned={}, fuel_owned={}, listeners={}, spawned={}, dim_flowers={}, fissures={},
        damage=0, kills=0, hurt=0, healed=0, hits=0, charlie_hits=0, forage=0, crafts=0, fuels=0,
        bystander_hits=0, pf_immune=0, pf_waste=0, pf_escape=0,
        den_child_dmg=0, den_child_count=0, ag_shadow_dmg=0, ag_shadow_kills=0,
        evade_mode=(plan.evade_mode == true),
        required=0, collected=0,
        pending=pending, charlie_target=0,
    }
    return s
end
function score.mob(state, m, index, is_goal, is_bystander, no_reward, from_den_child, is_ag_shadow)
    local c = m.components
    assert(c.health and c.combat, m.prefab.." has no health or combat component")
    local row = {
        ent=m, hp=c.health.currenthealth, maxhp=c.health.maxhealth,
        goal=(is_goal ~= false), bystander=(is_bystander == true),
        no_reward=(no_reward == true), from_den_child=(from_den_child == true),
        ag_shadow=(is_ag_shadow == true),
        credited_dmg=0,
    }
    state.mobs[#state.mobs + 1] = row
    state.by_id[m.GUID] = row
    local p = state.player
    if state.plan.guardian and m.prefab == "minotaur" then
        -- Use resolved misses, not attack starts (which can be interrupted).
        -- A missed leap and a pillar impact both open a real stun window.
        state.counter_damage = 0
        local function opening()
            state.counter = { start=GetTime(), hits=state.hits, hurt=state.hurt }
        end
        m:ListenForEvent("onmissother", function(_, data)
            if data and data.target == p then opening() end
        end)
        m:ListenForEvent("collision_stun", function(_, data)
            if not (data and data.light_stun) then opening() end
        end)
        m:ListenForEvent("onhitother", function(_, data)
            if data and data.target == p then state.counter = nil end
        end)
    end
    m:ListenForEvent("attacked", function(_, data)
        if data and data.attacker == p then
            if row.bystander then
                state.bystander_hits = state.bystander_hits + 1
            elseif not state.evade_mode and not row.no_reward then
                local dealt = math.min(row.hp, math.max(0, data.damageresolved or 0))
                local frac = dealt / row.maxhp
                local add = frac
                if row.from_den_child then
                    -- The entire initial brood shares one damage budget. A
                    -- partial clear followed by death must not pay per kill.
                    local rem = math.max(0, 1 - state.den_child_dmg)
                    add = state.den_child_count > 0 and math.min(frac / state.den_child_count, rem) or 0
                    state.den_child_dmg = state.den_child_dmg + add
                elseif row.ag_shadow then
                    -- Co-spawned AG shadows grant bounded combat credit (4 * 0.25 = +1.0 per
                    -- full kill, capped at 0.6 raw / +2.4 total across the episode) so Wilson
                    -- defends himself and clears pursuing shadows without farming them.
                    local rem = math.max(0, 0.6 - state.ag_shadow_dmg)
                    add = math.min(frac * 0.25, rem)
                    state.ag_shadow_dmg = state.ag_shadow_dmg + add
                end
                state.damage = state.damage + add
                row.credited_dmg = row.credited_dmg + add
                row.hp = row.hp - dealt
                local counter = state.counter
                if counter and not row.ag_shadow and add > 0 and not counter.strike then
                    local elapsed = GetTime() - counter.start
                    if elapsed > 0 and elapsed <= 3 then
                        counter.strike = math.min(add, 0.006)
                    end
                end
            end
        end
    end)
    m:ListenForEvent("loot_prefab_spawned", function(_, data)
        local item = data and data.loot
        if item and item.components.inventoryitem then score.loot(state, item) end
    end)
    m:ListenForEvent("death", function()
        -- Keep the remaining reward budget until the final attacked event,
        -- which may follow death in the same combat callback.
        row.dead = true
    end)
end
local function owned_by(item, w)
    local inv_item = item and item.components and item.components.inventoryitem
    return inv_item ~= nil and inv_item:GetGrandOwner() == w
end
function score.own(s, item)
    local w = s.player
    if s.owned[item.GUID] then return end
    s.owned[item.GUID] = true
    if valuable[item.prefab] then s.valuable_owned[item.GUID] = item end
    if portable_light[item.prefab] then s.light_owned[item.GUID] = item end
    if fuel_waste[item.prefab] then s.fuel_owned[item.GUID] = item end
    if item.components.fueled and not item._rl_fuel_hooked then
        item._rl_fuel_hooked = true
        local f = item.components.fueled
        local orig_take = f.TakeFuelItem
        function f:TakeFuelItem(fuel_item, doer)
            local before = self.maxfuel > 0 and (self.currentfuel / self.maxfuel) or 1
            local ok = orig_take(self, fuel_item, doer)
            if ok and owned_by(self.inst, w) and before < 0.50 and s.fuels < 3 then
                s.fuels = s.fuels + 1
            end
            return ok
        end
    end
    if item.prefab == "panflute" and item.components.instrument and not item._rl_pf_hooked then
        item._rl_pf_hooked = true
        local orig = item.components.instrument.onplayed
        item.components.instrument:SetOnPlayedFn(function(inst, musician)
            if orig then orig(inst, musician) end
            if musician == w then
                local range = (TUNING and TUNING.PANFLUTE_SLEEPRANGE) or 15
                local range_sq = range * range
                local sleepable = 0
                for _, row in ipairs(s.mobs) do
                    local m = row.ent
                    if not row.dead and m:IsValid() and m:GetDistanceSqToInst(w) <= range_sq then
                        local mc = m.components
                        local immune = m:HasTag("shadowcreature") or m:HasTag("nightmarecreature")
                            or (mc.freezable and mc.freezable:IsFrozen())
                            or (mc.pinnable and mc.pinnable:IsStuck())
                            or (mc.fossilizable and mc.fossilizable:IsFossilized())
                            or (not mc.sleeper and not mc.grogginess)
                        local asleep = mc.sleeper and mc.sleeper:IsAsleep()
                        local threat = (mc.combat and mc.combat.target == w) or not row.bystander
                        if not immune and not asleep and threat then
                            sleepable = sleepable + 1
                        end
                    end
                end
                if sleepable == 0 then
                    s.pf_immune = s.pf_immune + 1
                elseif s.evade_mode then
                    s.pf_escape = s.pf_escape + 1
                else
                    s.pf_waste = s.pf_waste + 1
                end
            end
        end)
    end
end
function score.loot(s, obj)
    if s.owned[obj.GUID] or s.loot[obj.GUID] then return end
    s.loot[obj.GUID] = obj
    if urgent[obj.prefab] then s.required = s.required + 1 end
end
local function acquired(s, item)
    if not s.loot[item.GUID] then return end
    s.loot[item.GUID] = nil
    s.forage = s.forage + 1
    if urgent[item.prefab] then s.collected = s.collected + 1 end
end
function score.listen(s)
    local w, c = s.player, s.player.components
    -- A merged stack emits no itemget, and onpickup precedes capacity checks.
    -- Measure the change inside this specific transfer, including the active slot.
    s.give = c.inventory.GiveItem
    function c.inventory:GiveItem(item, ...)
        if not item then return s.give(self, item, ...) end
        if not s.loot[item.GUID] then
            local result = s.give(self, item, ...)
            if result then score.own(s, item) end
            return result
        end
        local prefab = item.prefab
        local _, before = self:Has(prefab, 1)
        local result = s.give(self, item, ...)
        local _, after = self:Has(prefab, 1)
        if after > before then acquired(s, item) end
        return result
    end
    local function listen(event, fn)
        s.listeners[event] = fn
        w:ListenForEvent(event, fn)
    end
    listen("healthdelta", function(_, data)
        local delta = (data.newpercent - data.oldpercent) * c.health.maxhealth
        if delta < 0 then s.hurt = s.hurt - delta else s.healed = s.healed + delta end
    end)
    listen("attacked", function() s.hits = s.hits + 1 end)
    s.charlie_hits = 0
    listen("attackedbygrue", function() s.charlie_hits = s.charlie_hits + 1 end)
    listen("killed", function(_, data)
        local row = data and data.victim and s.by_id[data.victim.GUID]
        if not s.evade_mode and row and not row.bystander and not row.no_reward and not row.from_den_child then
            if row.goal then
                s.kills = s.kills + 1
            elseif row.ag_shadow and s.ag_shadow_kills < 2 then
                s.ag_shadow_kills = s.ag_shadow_kills + 1
                s.kills = s.kills + 1
            end
        end
    end)
    listen("itemget", function(_, data)
        if data and data.item then
            local item = data.item
            if owned_by(item, w) then acquired(s, item) end
            score.own(s, item)
        end
    end)
    listen("equip", function(_, data)
        -- F-002: Native Builder directly equips crafted items into empty hands without
        -- firing `itemget`, so register ownership & scoring categories on `equip` too.
        if data and data.item then
            local item = data.item
            if owned_by(item, w) then acquired(s, item) end
            score.own(s, item)
        end
    end)
    listen("dropitem", function(_, data)
        -- A full inventory can drop unaccepted loot. It remains collectible.
        -- Stack-split single drops spawn a new entity GUID, so register via `score.own`
        -- so every dropped non-loot item lands in its proper scoring category.
        if data and data.item and not s.loot[data.item.GUID] then
            score.own(s, data.item)
        end
    end)
    listen("picksomething", function() s.forage = s.forage + 1 end)
    listen("builditem", function() s.crafts = s.crafts + 1 end)
end
local function has_room_for(inv, item)
    if not inv then return false end
    if not inv:IsFull() then return true end
    local overflow = inv:GetOverflowContainer()
    if overflow and not overflow:IsFull() then return true end
    local eq = item.components.equippable
    if eq and not inv:GetEquippedItem(eq.equipslot) then return true end
    return false
end
function score.outcome(s)
    local victory = s.pending == 0
    local goal_rem_hp, goal_max_hp = 0, 0
    for _, row in ipairs(s.mobs) do
        if row.goal then
            goal_max_hp = goal_max_hp + (row.maxhp or 0)
            if not row.dead then
                victory = false
                local cur_hp = row.hp or 0
                if row.ent and row.ent:IsValid() and row.ent.components and row.ent.components.health then
                    cur_hp = math.max(0, row.ent.components.health.currenthealth or cur_hp)
                end
                goal_rem_hp = goal_rem_hp + cur_hp
            end
        end
    end
    local remaining_goal_hp_frac = 0
    if victory then
        remaining_goal_hp_frac = 0
    elseif s.pending > 0 and goal_max_hp <= 0 then
        remaining_goal_hp_frac = 1
    elseif goal_max_hp > 0 then
        local pending_frac = s.pending > 0 and 0.25 or 0
        remaining_goal_hp_frac = math.min(1, math.max(0, goal_rem_hp / goal_max_hp + pending_frac))
    end
    local remaining = s.required - s.collected
    local health = s.player.components.health
    local dead = not health or health:IsDead() or s.player:HasTag("playerghost")
    local hp = health and health.currenthealth or 0
    local mid_abandoned_pen, end_abandoned_pen, recoverable = 0, 0, 0
    local inv = s.player.components.inventory
    local px, _, pz = s.player.Transform:GetWorldPosition()
    for guid, item in pairs(s.valuable_owned) do
        if item:IsValid() and item.components.inventoryitem then
            if not owned_by(item, s.player) then
                mid_abandoned_pen = mid_abandoned_pen + 0.25
                end_abandoned_pen = end_abandoned_pen + 1.0
                if has_room_for(inv, item) then recoverable = recoverable + 1 end
            end
        else
            s.valuable_owned[guid] = nil
        end
    end
    -- Portable lights (lantern, torch): zero mid-fight penalty so Wilson can freely set down a
    -- lantern or toss a torch to fight; picking it back up gates Victory, and leaving it far away
    -- (> 4u) at episode end incurs a distance-scaled terminal penalty up to 1.0.
    for guid, item in pairs(s.light_owned) do
        if item:IsValid() and item.components.inventoryitem then
            if not owned_by(item, s.player) then
                if has_room_for(inv, item) then recoverable = recoverable + 1 end
                local ix, _, iz = item.Transform:GetWorldPosition()
                local dist = math.sqrt((ix - px) * (ix - px) + (iz - pz) * (iz - pz))
                if dist > 4.0 then
                    end_abandoned_pen = end_abandoned_pen + math.min(1.0, (dist - 4.0) / 8.0)
                end
            end
        else
            s.light_owned[guid] = nil
        end
    end
    -- Discourage dropping owned fuel lightbulbs on the floor as disposable mini-lights instead of
    -- using a lantern/torch (consuming as fuel invalidates the entity and clears the penalty).
    for guid, item in pairs(s.fuel_owned) do
        if item:IsValid() and item.components.inventoryitem then
            if not owned_by(item, s.player) then
                mid_abandoned_pen = mid_abandoned_pen + 0.25
                end_abandoned_pen = end_abandoned_pen + 0.5
            end
        else
            s.fuel_owned[guid] = nil
        end
    end
    -- A shelled bystander can take hundreds of blocked attacks. Keep the
    -- first hit at 0.5, then taper the cumulative cost toward one death.
    local collateral = 3 * s.bystander_hits / (5 + s.bystander_hits)
    local misc_penalty = collateral + 2.5 * s.pf_immune + 1.5 * s.pf_waste + 0.15 * s.pf_escape
    local damage = s.damage
    if s.plan.guardian then
        -- Settle at the decision boundary so trading on the same step never
        -- earns the bonus. At most one strike per opening, worth at most 0.3.
        local counter = s.counter
        if counter and counter.strike then
            if counter.hits == s.hits and counter.hurt == s.hurt then
                s.counter_damage = s.counter_damage + counter.strike
            end
            s.counter = nil
        end
        damage = 4 * damage + 50 * s.counter_damage
    end
    return dead, victory, damage, s.kills, s.hurt, s.healed, s.hits,
           s.forage, s.crafts, s.fuels, remaining, misc_penalty,
           mid_abandoned_pen, end_abandoned_pen, recoverable, hp,
           s.charlie_hits, remaining_goal_hp_frac
end

-- The four native-trial worlds are already populated when recording starts.
function score.trial(guid)
    local w = Ents[guid]
    local s = score.begin(w, {mobs={}, evade_mode=false}, false)
    for _, e in pairs(Ents) do
        local c = e.components
        if e ~= w and c.health and c.combat and not e:HasTag("player") then
            score.mob(s, e, #s.mobs + 1, true, false)
        elseif c.inventoryitem then
            if owned_by(e, w) then score.own(s, e)
            elseif not c.inventoryitem.owner then score.loot(s, e) end
        end
    end
    score.listen(s)
    return s
end
return score
"#;

fn score_functions(lua: &mlua::Lua) -> mlua::Result<Table> {
    lua.load(SCORE_LUA).set_name("@episode_score").eval()
}

/// A recorded native trial keeps running after a win. Award each terminal
/// bonus once, and honor the trial driver's original stopping rule.
pub(crate) struct TrialScore {
    state: Table,
    sample: Function,
    reward: Reward,
    finished: bool,
}

impl TrialScore {
    pub fn new(sim: &Simulation, player: Guid) -> Result<Self, RlError> {
        let functions = score_functions(sim.host().lua())?;
        Ok(Self {
            state: functions.get::<Function>("trial")?.call(player.0)?,
            sample: functions.get("outcome")?,
            reward: Reward::default(),
            finished: false,
        })
    }

    pub fn dark_tick(&mut self) {
        self.reward.dark_ticks += 1;
    }

    pub fn step(&mut self, mode: TaskMode, timeout: bool) -> Result<f32, RlError> {
        if self.finished {
            return Ok(0.0);
        }
        let outcome: Outcome = self.sample.call(&self.state)?;
        let (reward, done) = self.reward.update(
            outcome,
            mode,
            timeout,
            false,
            true,
            0.0,
            RewardConfig::default(),
        );
        self.finished = done.is_some();
        Ok(reward)
    }
}

// LuaJIT randomizes table hashes in each VM. Limit deterministic traversal
// to simultaneous simulation updates (brains, SGs, timers and components).
// Leave all gameplay methods, entity queries, script bytes and module-global
// pairs untouched. Iterator keys are snapshots, deleted tasks are skipped.
const ORDER_UPDATES: &str = r#"
local order = setmetatable({}, {__mode="k"})
local id_cache = setmetatable({}, {__mode="k"})
local component = setmetatable({}, {__mode="k"})
local serial = 0
local periodic = scheduler.ExecutePeriodic
local function schedule(self, ...)
    local task = periodic(self, ...)
    if task then
        serial = serial + 1
        order[task] = serial
        id_cache[task] = serial
    end
    return task
end
scheduler.ExecutePeriodic = schedule
staticScheduler.ExecutePeriodic = schedule

local function key_id(key)
    if type(key) ~= "table" then return key end
    local id = id_cache[key]
    if id ~= nil then return id end
    id = order[key] or rawget(key,"GUID") or rawget(key,"guid")
    if not id then
        local inst = rawget(key,"inst")
        id = inst and inst.GUID
    end
    if id then id_cache[key] = id end
    return id
end
local function component_name(key)
    local name = component[key]
    if not name and key.inst then
        for field,value in pairs(key.inst.components) do
            if key == value then name = field; break end
        end
        component[key] = name
    end
    return name or ""
end
local function before(a, b)
    if a == b then return false end
    local i, j = id_cache[a], id_cache[b]
    if i ~= j then return i < j end
    return component_name(a) < component_name(b)
end
-- A callback can remove itself and rehash t by scheduling more work.
-- Never resume next with the removed key or visit new work this tick.
local function singleton(t, previous)
    if previous == nil then return next(t) end
end
local function ordered(t)
    local first = next(t)
    if first == nil then return next, t, nil end
    if next(t, first) == nil then return singleton, t, nil end
    local ft = type(first)
    local keys = {}
    local n = 0
    if ft == "table" then
        for k in next, t do
            if type(k) ~= "table" or not key_id(k) then return next, t, nil end
            n = n + 1
            keys[n] = k
        end
        table.sort(keys, before)
    elseif ft == "number" or ft == "string" then
        for k in next, t do
            if type(k) ~= ft then return next, t, nil end
            n = n + 1
            keys[n] = k
        end
        table.sort(keys)
    else
        return next, t, nil
    end
    local pos = 0
    return function()
        while pos < n do
            pos = pos + 1
            local k = keys[pos]
            if t[k] ~= nil then return k, t[k] end
        end
    end
end
local env = setmetatable({pairs=ordered}, {__index=_G, __newindex=_G})
for _,fn in ipairs({OnEntityWake, OnEntitySleep, BrainManager.Update, SGManager.Update, SGManager.UpdateEvents,
                    scheduler.OnTick, scheduler.Run, Update, StaticUpdate, WallUpdate}) do
    setfenv(fn,env)
end
"#;

// Compiled once. All reward listeners are attached after granting equipment.
// Player-owned items can never become natural forage by being dropped.
const EPISODE_LUA: &str = r#"
local score = ...
-- The camera is fixed in a headless world. Reticules still unsubscribe at
-- player teardown even when the dedicated client never rendered a frame.
local camera_listeners = {}
function TheCamera:AddListener(owner, fn) camera_listeners[owner] = fn end
function TheCamera:RemoveListener(owner) camera_listeners[owner] = nil end
-- set_player_guid and retire_entity_all own the sole local registration.
-- The player removal hook reports the same transition to TheNet.
function NetworkProxy:SetIsClientInWorld(userid, present)
    assert(not present and userid == ThePlayer.userid, "unexpected client lifecycle")
end
require("worldsettingsutil")
LoadPrefabFile("electrocute_fx")
local persistent = {}
for guid, ent in pairs(Ents) do persistent[guid] = ent end
local player_entities = {}
-- Simple equipped tools/armor can stay mounted across identical loadouts.
-- Restore their exact sampled condition, and always respawn ground items,
-- backpacks, supplies and anything with autonomous fuel/perish/sleep/burn state.
local retained = {}
local retainable = { axe=true, spear=true, footballhat=true, armorwood=true, cane=true }
local function retain_kit(inv, nextplan)
    if inv:GetActiveItem() or inv:GetOverflowContainer() then return false end
    local equipped = {}
    local n = 0
    for _, item in pairs(inv.equipslots) do
        local c = item.components
        if not retainable[item.prefab]
            or c.inventoryitem:IsWet() or (c.burnable and c.burnable.burning)
            or c.fueled or c.perishable then
            return false
        end
        n = n + 1
        equipped[item.prefab] = item
    end
    if n ~= #nextplan.equipment then return false end
    for _, spec in ipairs(nextplan.equipment) do
        if not equipped[spec[1]] then return false end
    end
    for i = inv:GetNumSlots(), 1, -1 do
        local item = inv:GetItemInSlot(i)
        if item then
            inv:RemoveItem(item, true)
            item:Remove()
        end
    end
    for _, spec in ipairs(nextplan.equipment) do
        local item = equipped[spec[1]]
        local pct = spec[3] or 1
        local c = item.components
        if c.finiteuses then c.finiteuses:SetPercent(pct) end
        if c.armor then c.armor:SetPercent(pct) end
        retained[item.GUID] = item
        retained[item.prefab] = item
    end
    return true
end
local function clear(s, nextplan)
    local p = s.player
    for name, fn in pairs(s.listeners) do p:RemoveEventCallback(name, fn) end
    local c = p.components
    if c.inventory then c.inventory.GiveItem = s.give end
    local keep = p:IsValid() and c.health and not c.health:IsDead()
        and not p:HasTag("playerghost") and not p:HasTag("frozen")
        and not p:HasTag("fire") and not p:HasTag("sleeping")
        and p.wormlight == nil
        and not (c.debuffable and next(c.debuffable.debuffs) ~= nil)
        and not (c.pinnable and c.pinnable:IsStuck())
        and not (c.freezable and ((c.freezable.coldness or 0) > 0 or c.freezable:IsFrozen()))
        and not (c.grogginess and (c.grogginess.grog_amount or 0) > 0)
        and not (p.sg and (p.sg:HasStateTag("drowning") or p.sg:HasStateTag("falling")))
    if p:IsValid() then
        p:ClearBufferedAction()
        if c.inventory and not (keep and retain_kit(c.inventory, nextplan)) then
            c.inventory:DestroyContents()
        end
        if keep then
            c.locomotor:Stop()
            p.Physics:Stop()
            c.combat:DropTarget()
            c.combat.lastattacker = nil
            c.combat.lastwasattackedtime = nil
            if c.grue then c.grue:Stop() end
            c.hunger:Pause()
            c.hunger:Resume()
            p.sg:GoToState("idle")
            p.sg:ClearBufferedEvents()
            p.Transform:SetRotation(0)
        else
            p:Remove()
        end
    end
    if not keep then
        for i = #AllPlayers, 1, -1 do AllPlayers[i] = nil end
        ThePlayer = nil
        player_entities = {}
    end
    -- Removal callbacks can create drops and FX. Walk a sorted stable snapshot
    -- on each pass, never mutate the Ents table during traversal.
    for pass = 1, 8 do
        local ids = {}
        for guid in pairs(Ents) do
            if not persistent[guid] and not player_entities[guid] and not retained[guid] then
                ids[#ids+1] = guid
            end
        end
        if #ids == 0 then return keep == true end
        table.sort(ids)
        for _,guid in ipairs(ids) do
            local ent = Ents[guid]
            if ent and ent:IsValid() then ent:Remove() end
        end
    end
    error("episode entities did not retire")
end

local function setphase(phase, frac, nm_phase, season)
    local ws = TheWorld.state
    season = season or "autumn"
    ws.cycles, ws.phase, ws.cavephase, ws.timeinphase = 0, phase, phase, frac
    ws.isday, ws.isdusk, ws.isnight = phase == "day", phase == "dusk", phase == "night"
    ws.iscaveday, ws.iscavedusk, ws.iscavenight = ws.isday, ws.isdusk, ws.isnight
    ws.time = ws.isday and frac * .625 or (ws.isdusk and .625 + frac * .25 or .875 + frac * .125)
    ws.isnewmoon = ws.isnight
    ws.season = season
    ws.isautumn = (season == "autumn")
    ws.iswinter = (season == "winter")
    ws.isspring = (season == "spring")
    ws.issummer = (season == "summer")
    ws.temperature = 25
    if ws.nightmarephase ~= nm_phase then
        TheWorld:PushEvent("nightmarephasechanged", nm_phase)
    end
    ws.nightmarephase = nm_phase
    ws.isnightmarewild = nm_phase == "wild"
    ws.isnightmarecalm = nm_phase == "calm"
    ws.isnightmarewarn = nm_phase == "warn"
    ws.isnightmaredawn = nm_phase == "dawn"
end

local function require_spawn(name)
    local obj = SpawnPrefab(name)
    assert(obj and obj:IsValid(), "failed to spawn "..name)
    return obj
end
local function put(spec)
    local obj = require_spawn(spec[1])
    obj.Transform:SetPosition(spec[2], 0, spec[3])
    return obj
end

local function apply_condition(item, pct)
    if not pct then return end
    local c = item.components
    if c.finiteuses then c.finiteuses:SetPercent(pct) end
    if c.armor then c.armor:SetPercent(pct) end
    if c.perishable then c.perishable:SetPercent(pct) end
    if c.fueled then c.fueled:SetPercent(pct) end
end

local function make_hot(ent)
    -- Combat._ctor initializes laststartattacktime = 0, which only puts mobs on
    -- cooldown during the first few seconds of a fresh Lua VM (GetTime() < min_attack_period).
    -- ResetCooldown() makes every newly spawned mob hot on both Episode 0 and warm resets,
    -- matching real DST worlds where GetTime() >> min_attack_period.
    local c = ent and ent.components
    if c and c.combat and c.combat.laststartattacktime == 0 then
        c.combat:ResetCooldown()
    end
end

local function mob(state, index)
    local spec = state.plan.mobs[index]
    local prefab = spec[1]
    if prefab == "beefalo" then
        LoadPrefabFile("babybeefalo")
    elseif prefab == "bishop" or prefab == "bishop_nightmare" then
        LoadPrefabFile("bishop_charge")
    elseif prefab == "spider_spitter" then
        LoadPrefabFile("spider_web_spit")
    end
    local m
    if state.plan.guardian and prefab == "minotaur" then
        -- Use the actual worldgen spawner. Its post-load pass gives the boss
        -- the home point needed for native falling obstacles on charge impacts.
        local spawner = put({"minotaur_spawner", spec[2], spec[3]})
        spawner:OnLoadPostPass()
        m = assert(spawner.components.objectspawner.objects[1], "missing Guardian")
        assert(m.spawnlocation, "Guardian spawned without a home point")

        -- Scope the cave network's quaker to the episode so delayed drops and
        -- listeners retire with the room, even on a mid-quake reset.
        local net = CreateEntity("cave_network")
        net.entity:AddNetwork()
        net:AddTag("CLASSIFIED")
        net:AddComponent("quaker")
    else
        m = put(spec)
    end
    local stance, is_goal, is_bystander, modifier = spec[4], spec[5], spec[6], spec[7]
    if modifier == "werepig" and m.components.werebeast then
        m.components.werebeast:SetWere(180)
    elseif modifier == "charged_goat" and m.setcharged then
        m:setcharged(true)
    elseif modifier == "shadow_monkey" then
        m:PushEvent("ms_forcenightmarestate", { duration = 300 })
    elseif modifier == "asleep" then
        assert(stance ~= "hostile", "asleep modifier cannot be combined with hostile stance")
        assert(m.components.sleeper ~= nil, m.prefab .. " lacks sleeper component for asleep modifier")
        assert(m.sg and m.sg:HasState("sleeping"), m.prefab .. " lacks sleeping state for asleep modifier")
        m.components.sleeper:GoToSleep()
        m.sg:GoToState("sleeping")
    end
    local c = m.components
    make_hot(m)
    score.mob(state, m, index, is_goal, is_bystander)
    if stance == "hostile" and c.combat then
        c.combat:SetTarget(state.player)
        if prefab == "tentacle" and m.sg and m.sg:HasState("taunt") then
            m.sg:GoToState("taunt")
        end
    end
    state.spawned[index] = true
    return m.GUID
end

local function setup(plan)
    local nm_phase = plan.wild and "wild" or "calm"
    setphase(plan.phase, 0, nm_phase, plan.season)
    local w = rawget(_G, "ThePlayer")
    if not w then
        w = require_spawn("wilson")
        table.insert(AllPlayers, w)
        ThePlayer = w
        for guid in pairs(Ents) do
            if not persistent[guid] then player_entities[guid] = true end
        end
    end
    w.Physics:Teleport(plan.x, 0, plan.z)
    TheWorld._fallback_spawn_x, TheWorld._fallback_spawn_z = plan.x, plan.z
    w.components.combat:ResetCooldown()
    local c = w.components
    if c.drownable then
        c.drownable:PushTeleportPt("arena_spawn", Vector3(plan.x, 0, plan.z))
    end
    local inv = c.inventory
    if not inv.isopen then inv:Open() end
    c.health:SetCurrentHealth(plan.hp)
    -- Reset sanity through 100% first so warm-reused Wilson clears any prior
    -- insanity hysteresis (`mode`/IsCrazy()) before applying `plan.sanity`.
    c.sanity:SetPercent(1)
    c.sanity:SetCurrent(plan.sanity)
    c.hunger:SetCurrent(150)
    if c.temperature then c.temperature:SetTemperature(35) end
    if c.moisture then c.moisture:SetPercent(0) end
    if c.skilltreeupdater then
        -- F-003: Use a legal 4-point Wilson Torch prerequisite path (3 `torch1` skills +
        -- `wilson_torch_7`) so Torch Toss episodes match authentic DST skill progression,
        -- and explicitly reset all four skills across warm resets.
        c.skilltreeupdater:SetSilent(true)
        c.skilltreeupdater:SetSkipValidation(true)
        local want_toss = (plan.torch_toss_skill == true)
        local torch_skills = { "wilson_torch_1", "wilson_torch_2", "wilson_torch_3", "wilson_torch_7" }
        if want_toss then
            for i = 1, #torch_skills do
                local sk = torch_skills[i]
                if not c.skilltreeupdater:IsActivated(sk) then
                    c.skilltreeupdater:ActivateSkill(sk)
                end
            end
        else
            for i = #torch_skills, 1, -1 do
                local sk = torch_skills[i]
                if c.skilltreeupdater:IsActivated(sk) then
                    c.skilltreeupdater:DeactivateSkill(sk)
                end
            end
        end
    end
    local s = score.begin(w, plan, plan.wild)
    s.last_nm_phase = nm_phase
    local function grant(spec, equip)
        local name, count, pct = spec[1], spec[2] or 1, spec[3] or 1
        local container, target_slot = spec[4] or 0, spec[5] or 0
        local item = require_spawn(name)
        if count > 1 and item.components.stackable then
            item.components.stackable:SetStackSize(count)
        end
        apply_condition(item, pct)
        score.own(s, item)
        if equip then
            assert(inv:GiveItem(item), "cannot give "..name)
            inv:Equip(item)
            assert(inv:GetEquippedItem(item.components.equippable.equipslot) == item, "cannot equip "..name)
            if name == "lantern" and item.components.machine and not item.components.machine:IsOn() then
                item.components.machine:TurnOn()
            end
        else
            local placed = false
            if container == 1 then
                local ov = inv:GetOverflowContainer()
                if ov and target_slot >= 1 and target_slot <= (ov.numslots or 0) then
                    placed = ov:GiveItem(item, target_slot, nil, false) == true
                end
                if not placed and ov then
                    placed = ov:GiveItem(item, nil, nil, false) == true
                end
            end
            if not placed then
                if target_slot >= 1 and target_slot <= inv:GetNumSlots() and inv:GetItemInSlot(target_slot) == nil then
                    placed = inv:GiveItem(item, target_slot) and true or false
                end
                if not placed then
                    placed = inv:GiveItem(item) and true or false
                end
            end
            assert(placed, "cannot give "..name)
        end
        return item
    end
    for _, spec in ipairs(plan.equipment) do
        local name = spec[1]
        if retained[name] then
            score.own(s, retained[name])
        else
            grant(spec, true)
        end
    end
    retained = {}
    for _, spec in ipairs(plan.items) do
        grant(spec, false)
    end

    -- The optional persistent loadout must not change world spawn RNG.
    math.randomseed(plan.spawn_seed)
    if plan.ag_shadow_spawns then
        -- First low-sanity Ruins shadow arrives 8-18s into the boss fight if sanity < 50%.
        s.ag_next_shadow_tick = math.random(240, 540)
        s.ag_active_shadow = nil
    end
    local wake = {}
    for _, spec in ipairs(plan.props) do
        if spec[1] == "spiderden" or spec[1] == "spiderden_2" or spec[1] == "spiderden_3" then
            LoadPrefabFile("spider")
            LoadPrefabFile("spidereggsack")
        end
        local obj = put(spec)
        wake[#wake+1] = obj.GUID
        local pname = obj.prefab
        if pname == "fissure" or pname == "fissure_lower" or pname == "nightmarelight" then
            obj._nofissurechildren = true
            if obj.components.childspawner then obj:RemoveComponent("childspawner") end
            s.fissures[#s.fissures + 1] = obj
            if obj.OnNightmarePhaseChanged then
                obj:OnNightmarePhaseChanged(TheWorld.state.nightmarephase, true)
            end
        elseif pname == "spiderden" or spec[1] == "spiderden_2" or spec[1] == "spiderden_3" then
            if plan.live_den then
                if obj.anims and obj.anims.idle then
                    obj.AnimState:PlayAnimation(obj.anims.idle, true)
                end
                local cs = obj.components.childspawner
                if cs then
                    cs:StopRegen()
                    cs.StartRegen = function() end
                    if plan.den_is_goal then
                        s.den_child_count = s.den_child_count + (cs.childreninside or 0)
                        -- Den keeps its own independent 1.0 damage / 1 kill budget (`from_den_child = false`).
                        score.mob(s, obj, #s.mobs + 1, true, false, false, false)
                    else
                        score.mob(s, obj, #s.mobs + 1, false, true, true, false)
                    end
                    local orig_do_spawn = cs.DoSpawnChild
                    function cs:DoSpawnChild(target, prefab, radius, isemergency)
                        local child = orig_do_spawn(self, target, prefab, radius, isemergency)
                        if child and child:IsValid() and not s.by_id[child.GUID] then
                            make_hot(child)
                            local child_goal = (plan.den_is_goal == true)
                            local no_rew = (isemergency == true) or not child_goal
                            score.mob(s, child, #s.mobs + 1, child_goal, false, no_rew, true)
                            child:ListenForEvent("goinghome", function()
                                local row = s.by_id[child.GUID]
                                if row and not row.dead then
                                    row.dead = true
                                    -- Reverse unconverted partial damage credit so poking and
                                    -- retreating spiders yields exact 0 net shaping reward.
                                    if row.credited_dmg and row.credited_dmg > 0 then
                                        s.damage = s.damage - row.credited_dmg
                                        if row.from_den_child then
                                            s.den_child_dmg = s.den_child_dmg - row.credited_dmg
                                        end
                                        row.credited_dmg = 0
                                    end
                                end
                            end)
                        end
                        return child
                    end
                    if plan.den_is_goal then
                        local inside = cs.childreninside or 0
                        local release = 0
                        if plan.phase == "night" then
                            release = inside
                        elseif plan.phase == "dusk" then
                            release = math.max(1, math.floor(inside / 2))
                        end
                        for _ = 1, release do
                            local child = cs:SpawnChild(nil, "spider", 3.0 + math.random() * 2.5)
                            if not child then break end
                            wake[#wake+1] = child.GUID
                        end
                    end
                end
            else
                if obj.components.childspawner then obj:RemoveComponent("childspawner") end
            end
        elseif pname == "flower_cave" or pname == "flower_cave_double" or pname == "flower_cave_triple" then
            s.dim_flowers[#s.dim_flowers + 1] = obj
        elseif obj.components.inventoryitem then
            score.loot(s, obj)
        end
    end
    local targets = {}
    for i, spec in ipairs(plan.mobs) do
        if (spec[8] or 0) == 0 then
            local guid = mob(s, i)
            wake[#wake+1] = guid
            if plan.target_mode and spec[5] then
                targets[#targets+1] = guid
            end
        end
    end
    score.listen(s)
    return w.GUID, wake, s, targets
end

local pulse_phases = { "wild", "dawn", "calm", "warn" }
local function advance(s, tick, phase, frac, season)
    local nm_phase = s.wild and "wild" or "calm"
    if s.plan.fissure_pulse then
        local idx = (math.floor(tick / 300) % 4) + 1
        nm_phase = pulse_phases[idx]
    end
    setphase(phase, frac, nm_phase, season)
    if nm_phase ~= s.last_nm_phase then
        s.last_nm_phase = nm_phase
    end
    if s.plan.dim_flower_tick > 0 and tick == s.plan.dim_flower_tick then
        for _, fl in ipairs(s.dim_flowers) do
            if fl:IsValid() and fl.components.pickable then
                fl.components.pickable:MakeEmpty()
            end
        end
    end
    local spawned = nil
    if s.pending > 0 then
        for i, spec in ipairs(s.plan.mobs) do
            local delay = spec[8] or 0
            if not s.spawned[i] and delay > 0 and tick >= delay then
                s.pending = s.pending - 1
                local guid = mob(s, i)
                spawned = spawned or {}
                spawned[#spawned + 1] = guid
            end
        end
    end
    if s.plan.ag_shadow_spawns then
        local sh = s.ag_active_shadow
        if sh ~= nil then
            local alive = sh:IsValid() and sh.components and sh.components.health and not sh.components.health:IsDead()
            if not alive then
                s.ag_active_shadow = nil
                s.ag_next_shadow_tick = tick + math.random(750, 1350)
            end
        end
        if s.ag_active_shadow == nil and s.ag_next_shadow_tick and tick >= s.ag_next_shadow_tick then
            local w = s.player
            local sanity = w and w:IsValid() and w.components and w.components.sanity
            local health = w and w:IsValid() and w.components and w.components.health
            -- No nightmare fissures exist in the Ancient Guardian labyrinth room: only standard
            -- insanity shadows (crawlinghorror / terrorbeak) spawn when sanity:IsCrazy() (<= 15%),
            -- and killing them natively restores Wilson's sanity (+15 / +33 via shadowcreature.lua).
            if sanity and health and not health:IsDead() and sanity:IsCrazy() then
                local kind = (sanity:GetPercent() < 0.10 and math.random() < 0.50) and "terrorbeak" or "crawlinghorror"
                local px, _, pz = w.Transform:GetWorldPosition()
                local map = TheWorld and TheWorld.Map
                local sx, sz = nil, nil
                local base_a = math.random() * 6.2831853
                for attempt = 0, 15 do
                    local a = base_a + attempt * 0.3926991
                    local d = 10.0 + (attempt % 3) * 2.0
                    local cx, cz = px + math.cos(a) * d, pz + math.sin(a) * d
                    if map == nil or map:IsPassableAtPoint(cx, 0, cz) then
                        sx, sz = cx, cz
                        break
                    end
                end
                if sx ~= nil then
                    local m = require_spawn(kind)
                    m.Transform:SetPosition(sx, 0, sz)
                    make_hot(m)
                    score.mob(s, m, #s.mobs + 1, false, false, false, false, true)
                    if m.components.combat then
                        m.components.combat:SetTarget(w)
                    end
                    s.ag_active_shadow = m
                    spawned = spawned or {}
                    spawned[#spawned + 1] = m.GUID
                else
                    s.ag_next_shadow_tick = tick + 120
                end
            else
                -- Re-check in 5s once AG's insanity aura pushes Wilson below 15% (or after recovery).
                s.ag_next_shadow_tick = tick + 150
            end
        end
    end
    return spawned
end

local function nightvision(s)
    local p = s.player
    local vision = p.components.playervision
    if vision then return vision:HasNightVision() == true end
    return p:HasTag("nightvision") or p.components.inventory:EquipHasTag("nightvision")
end
local function reset_light(s, lit)
    local p = s.player
    p:PushEvent(lit and "enterlight" or "enterdark")
    local g = p.components.grue
    -- Removing an already absent light immunity does not restart a stopped Grue.
    if g and not lit and next(g.immunity) == nil then
        g:Start()
        -- A newly spawned Wilson joins the component update loop after tick one.
        -- Requeue reused Wilson at that same boundary, including Grue's countdown.
        if UpdatingEnts[p.GUID] then
            UpdatingEnts[p.GUID] = nil
            NewUpdatingEnts[p.GUID] = p
        end
    end
end
return clear, setup, advance, score.outcome, nightvision, reset_light
"#;

#[derive(Debug, Default)]
struct GuardianStall {
    direction: u8,
    origin: Vec3,
    ticks: u32,
    charged_units: u32,
}

impl GuardianStall {
    // One second to start moving or turn. Measure from the start of a
    // stationary run so even slow slides eventually count as displacement.
    fn tick(&mut self, direction: u8, pos: Vec3, free: bool) -> f32 {
        if !free || direction == 0 {
            self.direction = 0;
            self.ticks = 0;
            return 0.0;
        }
        if direction != self.direction || self.origin.dist_sq_xz(pos) > 0.005 * 0.005 {
            self.direction = direction;
            self.origin = pos;
            self.ticks = 0;
        }
        self.ticks += 1;
        if self.ticks <= 30 {
            return 0.0;
        }
        // 0.004 per two ticks. Double after five seconds of pushing into
        // the same wall, capped at 16 points across all stalls this episode.
        let units = if self.ticks > 150 { 2 } else { 1 };
        let charge = units.min(8000 - self.charged_units);
        self.charged_units += charge;
        0.002 * charge as f32
    }
}

#[derive(Debug, Default)]
struct Reward {
    stall: GuardianStall,
    cumulative: f32,
    dark_ticks: u32,
    closest_escape: Option<f32>,
    anchor_deficit: Option<f32>,
    blind_weapon: Option<(Guid, bool)>,
    reversals: u32,
    held_light: Option<bool>,
    head_pair: Option<(Guid, Guid)>,
    hands_pair: Option<(Guid, Guid)>,
    body_pair: Option<(Guid, Guid)>,
    equip_switches: u32,
    equip_gap: u8,
    charged_switches: u32,
    // Bounded active-combat engagement stall tracker (FightClear / TargetMobs).
    prev_damage_total: f32,
    prev_healed_total: f32,
    no_dmg_steps: u32,
    engagement_stall_charged: f32,
    // Bounded anti-corner-pinning tracker (AG / chasm rooms).
    corner_pin_steps: u32,
    corner_pin_charged: f32,
}

#[derive(Debug, Clone, Copy)]
struct RewardConfig {
    hit_penalty_mult: f32,
    guardian: bool,
    scavenging: bool,
    bait_grace: bool,
    chasm_room: bool,
}

impl Default for RewardConfig {
    fn default() -> Self {
        Self {
            hit_penalty_mult: 1.0,
            guardian: false,
            scavenging: false,
            bait_grace: false,
            chasm_room: false,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Outcome(
    bool,  // 0: dead
    bool,  // 1: killed_all
    f32,   // 2: damage
    u32,   // 3: kills
    f32,   // 4: hurt
    f32,   // 5: healed
    u32,   // 6: hits
    u32,   // 7: forage
    u32,   // 8: crafts
    u32,   // 9: fuels
    usize, // 10: remaining_loot
    f32,   // 11: misc_penalty (bystander_hits + panflute penalties)
    f32,   // 12: mid_abandoned_pen (non-light valuables + dropped lightbulbs; 0 for dropped lights)
    f32,   // 13: end_abandoned_pen (terminal penalties incl. far-away dropped lights)
    u32,   // 14: recoverable_abandoned_gear (incl. dropped lantern/torch recovery gate)
    f32,   // 15: current_hp
    u32,   // 16: charlie_hits (authoritative `attackedbygrue` count)
    f32,   // 17: remaining_goal_hp_frac (0.0..=1.0 surviving goal mob HP fraction)
);

impl mlua::FromLuaMulti for Outcome {
    fn from_lua_multi(mut values: mlua::MultiValue, lua: &mlua::Lua) -> mlua::Result<Self> {
        let mut next = || values.pop_front().unwrap_or(mlua::Value::Nil);
        Ok(Self(
            mlua::FromLua::from_lua(next(), lua)?,
            mlua::FromLua::from_lua(next(), lua)?,
            mlua::FromLua::from_lua(next(), lua)?,
            mlua::FromLua::from_lua(next(), lua)?,
            mlua::FromLua::from_lua(next(), lua)?,
            mlua::FromLua::from_lua(next(), lua)?,
            mlua::FromLua::from_lua(next(), lua)?,
            mlua::FromLua::from_lua(next(), lua)?,
            mlua::FromLua::from_lua(next(), lua)?,
            mlua::FromLua::from_lua(next(), lua)?,
            mlua::FromLua::from_lua(next(), lua)?,
            mlua::FromLua::from_lua(next(), lua)?,
            mlua::FromLua::from_lua(next(), lua)?,
            mlua::FromLua::from_lua(next(), lua)?,
            mlua::FromLua::from_lua(next(), lua)?,
            mlua::FromLua::from_lua(next(), lua)?,
            mlua::FromLua::from_lua(next(), lua)?,
            mlua::FromLua::from_lua(next(), lua)?,
        ))
    }
}

impl mlua::IntoLuaMulti for Outcome {
    fn into_lua_multi(self, lua: &mlua::Lua) -> mlua::Result<mlua::MultiValue> {
        use mlua::IntoLua;
        let mut mv = mlua::MultiValue::with_capacity(18);
        mv.push_back(self.0.into_lua(lua)?);
        mv.push_back(self.1.into_lua(lua)?);
        mv.push_back(self.2.into_lua(lua)?);
        mv.push_back(self.3.into_lua(lua)?);
        mv.push_back(self.4.into_lua(lua)?);
        mv.push_back(self.5.into_lua(lua)?);
        mv.push_back(self.6.into_lua(lua)?);
        mv.push_back(self.7.into_lua(lua)?);
        mv.push_back(self.8.into_lua(lua)?);
        mv.push_back(self.9.into_lua(lua)?);
        mv.push_back(self.10.into_lua(lua)?);
        mv.push_back(self.11.into_lua(lua)?);
        mv.push_back(self.12.into_lua(lua)?);
        mv.push_back(self.13.into_lua(lua)?);
        mv.push_back(self.14.into_lua(lua)?);
        mv.push_back(self.15.into_lua(lua)?);
        mv.push_back(self.16.into_lua(lua)?);
        mv.push_back(self.17.into_lua(lua)?);
        Ok(mv)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum TerminalOutcome {
    Death = 2,
    Victory = 1,
    Survived = 3,
    Timeout = 4,
}

impl TerminalOutcome {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Death => "death",
            Self::Victory => "victory",
            Self::Survived => "survived",
            Self::Timeout => "timeout",
        }
    }
}

impl Reward {
    fn defense_anchor(
        &mut self,
        mode: TaskMode,
        outcome: &Outcome,
        anchor_distance: f32,
        lit_or_nv: bool,
    ) -> bool {
        const ANCHOR_RADIUS: f32 = 3.0;
        let Outcome(dead, killed_all, .., recoverable_abandoned, _, _, _) = *outcome;
        // Start only after cleanup: Wilson spawns at the anchor. Charge up
        // to one point for the first eight units outside the victory radius.
        // Only new minima refund it. Losing the gate freezes the balance.
        if mode == TaskMode::DefendOnly && !dead && killed_all && recoverable_abandoned == 0 {
            let deficit = ((anchor_distance - ANCHOR_RADIUS) / 8.0).clamp(0.0, 1.0);
            let best = self.anchor_deficit.get_or_insert(deficit);
            *best = best.min(deficit);
        }
        lit_or_nv && anchor_distance <= ANCHOR_RADIUS
    }

    fn equip_cost(
        &mut self,
        action: NativeAction,
        inv: &[Option<crate::ClientInvSlot>],
        lit_or_nv: bool,
    ) -> f32 {
        let equipped = if action.verb == crate::NativeVerb::InvEquip as u8 {
            inv[usize::from(action.arg1)].as_ref()
        } else {
            None
        };
        let blind_weapon = equipped
            .filter(|item| {
                !lit_or_nv && item.weapon_dmg > 0.0 && !item.light_active && item.light_radius == 0.0
            })
            .map(|item| (item.guid, item.slot_kind == crate::InvSlotKind::Hands));
        let blind_cost = self.blind_reversal_cost(blind_weapon);

        // Allow brief waits for queued RPCs. Any other interaction breaks the run.
        if action.verb == crate::NativeVerb::None as u8 && self.equip_gap < 3 {
            self.equip_gap += 1;
            return blind_cost;
        }
        self.equip_gap = 0;
        // Track the delivered items, not command counts. An unchanged pair
        // is an RPC retry. A replacement or a different gear type starts over.
        let switched = match equipped {
            Some(item) if item.equip_slot == crate::EquipSlotKind::Head => {
                self.held_light = None;
                self.hands_pair = None;
                self.body_pair = None;
                let pair = inv[1].as_ref()
                    .filter(|hat| hat.prefab == item.prefab && hat.guid != item.guid)
                    .map(|hat| (hat.guid, item.guid));
                if pair.is_some() && pair == self.head_pair {
                    return blind_cost;
                }
                let previous = self.head_pair;
                self.head_pair = pair;
                matches!((previous, pair), (Some((a, b)), Some((c, d))) if a == d && b == c)
            }
            Some(item) if item.equip_slot == crate::EquipSlotKind::Hands => {
                self.head_pair = None;
                self.body_pair = None;
                let previous_light = self.held_light;
                self.held_light = match inv[0].as_ref() {
                    Some(held) if matches!(held.prefab.as_str(), "lantern" | "torch") => Some(true),
                    Some(held) if held.weapon_dmg > 0.0 => Some(false),
                    _ => None,
                };
                let pair = inv[0].as_ref()
                    .filter(|held| held.guid != item.guid)
                    .map(|held| (held.guid, item.guid));
                let previous_pair = self.hands_pair;
                let light_toggled = previous_light.is_some()
                    && self.held_light.is_some()
                    && previous_light != self.held_light;
                if light_toggled {
                    self.hands_pair = pair;
                    true
                } else if pair.is_some() && pair == previous_pair {
                    return blind_cost;
                } else {
                    self.hands_pair = pair;
                    let pair_toggled = matches!(
                        (previous_pair, pair),
                        (Some((a, b)), Some((c, d))) if a == d && b == c
                    );
                    if !pair_toggled && previous_light.is_some() && previous_light == self.held_light {
                        return blind_cost;
                    }
                    pair_toggled
                }
            }
            Some(item) if item.equip_slot == crate::EquipSlotKind::Body => {
                self.head_pair = None;
                self.held_light = None;
                self.hands_pair = None;
                let pair = inv[2].as_ref()
                    .filter(|worn| worn.guid != item.guid)
                    .map(|worn| (worn.guid, item.guid));
                if pair.is_some() && pair == self.body_pair {
                    return blind_cost;
                }
                let previous = self.body_pair;
                self.body_pair = pair;
                matches!((previous, pair), (Some((a, b)), Some((c, d))) if a == d && b == c)
            }
            _ => {
                self.head_pair = None;
                self.held_light = None;
                self.hands_pair = None;
                self.body_pair = None;
                false
            }
        };
        if switched {
            self.equip_switches += 1;
            // Two tactical round trips are free. Never bill a blind reversal twice.
            if self.equip_switches > 4 && blind_cost == 0.0 {
                // Difference of n/(40+n), at most one point across all runs.
                let n = self.charged_switches as f32;
                self.charged_switches += 1;
                return 40.0 / ((40.0 + n) * (41.0 + n));
            }
        } else {
            self.equip_switches = 0;
        }
        blind_cost
    }

    // Only consecutive requests that reverse the same weapon's observed
    // hand/bag state in darkness count. Repeated input during RPC lag,
    // changing items and restoring vision break or avoid the charge.
    fn blind_reversal_cost(&mut self, weapon: Option<(Guid, bool)>) -> f32 {
        let previous = self.blind_weapon;
        self.blind_weapon = weapon;
        if let (Some((prev, held)), Some((now, equipped))) = (previous, weapon) {
            if prev == now && held != equipped {
                // Difference of 2*n/(40+n), at most two points per episode.
                let n = self.reversals as f32;
                self.reversals += 1;
                return 80.0 / ((40.0 + n) * (41.0 + n));
            }
        }
        0.0
    }

    // The escape waypoint is visible to the actor. Award at most one point
    // over the final 20 units, with no credit for retracing ground or for
    // the location at which a mid-fight escape directive is first issued.
    fn escape_progress(&mut self, distance: f32) -> f32 {
        let remaining = (distance - 2.5).clamp(0.0, 20.0);
        let closest = self.closest_escape.get_or_insert(remaining);
        let gain = (*closest - remaining).max(0.0);
        *closest = closest.min(remaining);
        gain / 20.0
    }

    /// Bounded active-combat engagement pressure in `FightClear` / `TargetMobs`.
    /// Pauses when dark, healing, dodging an active attack windup, or no live target is visible.
    fn engagement_stall_cost(
        &mut self,
        mode: TaskMode,
        outcome: &Outcome,
        view: &ZeroCheatView,
        lit_or_nv: bool,
        cfg: RewardConfig,
    ) -> f32 {
        if !matches!(mode, TaskMode::FightClear | TaskMode::TargetMobs)
            || outcome.0
            || outcome.1
        {
            self.no_dmg_steps = 0;
            return 0.0;
        }
        let dealt_progress = outcome.2 > self.prev_damage_total + 1e-6;
        let healed_now = outcome.5 > self.prev_healed_total + 1e-6;
        self.prev_damage_total = outcome.2;
        self.prev_healed_total = outcome.5;
        if dealt_progress {
            self.no_dmg_steps = 0;
            return 0.0;
        }
        if !lit_or_nv || healed_now {
            return 0.0;
        }
        let mut target_visible = false;
        let mut in_dodge_window = false;
        for e in &view.entities {
            if e.is_dead_or_corpse {
                continue;
            }
            let dist = (e.x - view.player.x).hypot(e.z - view.player.z);
            let is_live_target = if mode == TaskMode::TargetMobs {
                e.is_designated_target
            } else {
                e.has_combat && (e.is_hostile || e.is_aggroed || e.is_epic || e.is_monster)
            };
            if is_live_target && dist <= 22.0 {
                target_visible = true;
            }
            if (e.is_hostile || e.is_aggroed || e.is_epic) && e.attacking && dist <= 7.0 {
                in_dodge_window = true;
            }
        }
        if !target_visible || in_dodge_window {
            return 0.0;
        }
        self.no_dmg_steps += 1;
        let grace_steps = if cfg.guardian || cfg.bait_grace {
            150
        } else {
            90
        };
        if self.no_dmg_steps <= grace_steps {
            return 0.0;
        }
        let rem = (2.0 - self.engagement_stall_charged).max(0.0);
        let charge = 0.003f32.min(rem);
        self.engagement_stall_charged += charge;
        charge
    }

    /// Bounded anti-corner-pinning pressure for Ancient Guardian & chasm rooms when Wilson
    /// backs into a tight chasm/wall dead-end while a hostile boss/mob is closing in.
    fn corner_pin_cost(
        &mut self,
        outcome: &Outcome,
        view: &ZeroCheatView,
        cfg: RewardConfig,
    ) -> f32 {
        if !(cfg.guardian || cfg.chasm_room) || outcome.0 || outcome.1 {
            self.corner_pin_steps = 0;
            return 0.0;
        }
        // `view.env.clr8` is in world units (`0.0..=NATIVE_V1_RAY_RANGE`, 0.5u steps).
        let tight_rays = view
            .env
            .clr8
            .iter()
            .filter(|&&r| r < 3.5)
            .count();
        let hostile_close = view.entities.iter().any(|e| {
            let dist = (e.x - view.player.x).hypot(e.z - view.player.z);
            !e.is_dead_or_corpse
                && dist <= 9.0
                && (e.is_epic || (e.has_combat && (e.is_hostile || e.is_aggroed)))
        });
        if tight_rays >= 5 && hostile_close {
            self.corner_pin_steps += 1;
            if self.corner_pin_steps > 15 {
                let rem = (1.5 - self.corner_pin_charged).max(0.0);
                let charge = 0.004f32.min(rem);
                self.corner_pin_charged += charge;
                return charge;
            }
        } else {
            self.corner_pin_steps = 0;
        }
        0.0
    }

    fn update(
        &mut self,
        result: Outcome,
        mode: TaskMode,
        timed_out: bool,
        escaped: bool,
        at_anchor: bool,
        elapsed_frac: f32,
        cfg: RewardConfig,
    ) -> (f32, Option<TerminalOutcome>) {
        let Outcome(
            dead,
            killed_all,
            damage,
            kills,
            lost,
            healed,
            hits,
            forage,
            crafts,
            fuels,
            remaining_loot,
            misc_penalty,
            mid_abandoned_pen,
            end_abandoned_pen,
            recoverable_abandoned,
            _hp,
            _charlie_hits,
            remaining_goal_hp_frac,
        ) = result;
        let combat_done = killed_all && recoverable_abandoned == 0;
        let win = !dead
            && match mode {
                TaskMode::FightClear | TaskMode::TargetMobs => combat_done,
                TaskMode::DefendOnly => combat_done && at_anchor,
                TaskMode::EvadeEscape => escaped,
                TaskMode::ForageSurvive => {
                    cfg.scavenging && remaining_loot == 0 && recoverable_abandoned == 0
                }
            };
        let abandoned_potential = if mode == TaskMode::EvadeEscape {
            0.0
        } else {
            mid_abandoned_pen
        };
        // Difference of bounded episode totals: no positive cycle for healing
        // after self-damage, re-killing a healed mob, dropping/picking owned
        // gear, or spamming crafts/refuels/forage.
        // A heal helps Wilson survive, but cannot erase the cost of taking a hit.
        // Charge damage taken and first hits aggressively so clean kiting dominates.
        let score = damage + kills as f32 * 0.5
            - cfg.hit_penalty_mult * (lost - 0.15 * healed.min(lost)) / 50.0
            - 0.12 * hits.min(10) as f32
            + 0.08 * forage.min(10) as f32
            + 0.15 * crafts.min(3) as f32
            + 0.10 * fuels.min(3) as f32
            - misc_penalty
            - abandoned_potential
            - self.anchor_deficit.unwrap_or(0.0)
            - self.dark_ticks as f32 * 0.002;
        // At 15 decisions/s a 900s Guardian fight formerly cost 13.5
        // points in time alone, more than depleting the whole health bar.
        let step_cost = if cfg.guardian { 0.0002 } else { 0.001 };
        let mut reward = score - self.cumulative - step_cost;
        self.cumulative = score;
        let elapsed_frac = elapsed_frac.clamp(0.0, 1.0);
        let rem_hp = remaining_goal_hp_frac.clamp(0.0, 1.0);
        let terminal = if dead {
            reward -= 3.0;
            Some(TerminalOutcome::Death)
        } else if win {
            if cfg.guardian {
                let speed_bonus = 3.0 * (1.0 - elapsed_frac);
                let clean_bonus = 2.0 * (1.0 - hits as f32 / 12.0).clamp(0.0, 1.0);
                reward += 6.0 + speed_bonus + clean_bonus;
            } else if matches!(
                mode,
                TaskMode::FightClear | TaskMode::TargetMobs | TaskMode::DefendOnly
            ) {
                let clean_bonus = 2.0 * (1.0 - hits as f32 / 4.0).clamp(0.0, 1.0);
                let clean_scale = (1.0 - hits as f32 / 6.0).clamp(0.35, 1.0);
                let dps_bonus = 1.5 * (1.0 - elapsed_frac).powf(0.75) * clean_scale;
                reward += 3.0 + clean_bonus + dps_bonus;
            } else {
                reward += 3.0 + (1.0 - hits as f32 / 4.0).max(0.0);
            }
            if mode != TaskMode::EvadeEscape && end_abandoned_pen > 0.0 {
                reward -= end_abandoned_pen;
            }
            Some(TerminalOutcome::Victory)
        } else if timed_out {
            // Close the Timeout fleeing loophole: running out the clock in FightClear/TargetMobs
            // penalizes at least as hard as Death (scaled by remaining goal HP).
            reward -= match mode {
                TaskMode::FightClear | TaskMode::TargetMobs => {
                    if cfg.guardian {
                        3.5 + 3.5 * rem_hp
                    } else {
                        4.0 + 3.0 * rem_hp
                    }
                }
                TaskMode::DefendOnly => {
                    if killed_all {
                        2.0
                    } else {
                        3.0 + 2.0 * rem_hp
                    }
                }
                TaskMode::EvadeEscape => 2.0,
                TaskMode::ForageSurvive => {
                    if cfg.scavenging {
                        1.5
                    } else {
                        0.1
                    }
                }
            };
            if mode != TaskMode::EvadeEscape && end_abandoned_pen > 0.0 {
                reward -= end_abandoned_pen;
            }
            Some(if mode == TaskMode::ForageSurvive && !cfg.scavenging {
                TerminalOutcome::Survived
            } else {
                TerminalOutcome::Timeout
            })
        } else {
            None
        };
        (reward, terminal)
    }
}

pub struct RealLuaEnv {
    assets: Arc<RealLuaAssets>,
    index: usize,
    sequence: u64,
    sim: Simulation,
    obstacles: Vec<Guid>,
    clear: Function,
    setup: Function,
    advance: Function,
    outcome: Function,
    nightvision: Function,
    reset_light: Function,
    state: Table,
    critic: Option<PrivReader>,
    player: Guid,
    scenario: Scenario,
    archetype: u8,
    guardian_room_id: Option<String>,
    task: TaskConditioning,
    target_guids: Vec<Guid>,
    crisis_switch: Option<(CrisisSwitch, [f32; 2])>,
    reward_cfg: RewardConfig,
    phase: &'static str,
    season: &'static str,
    dusk_to_night_tick: u32,
    start_tick: u64,
    steps: u32,
    horizon: u32,
    darkness: u32,
    prev_hurt: f32,
    last_step_damage: f32,
    prev_charlie_hits: u32,
    last_step_charlie_hits: u32,
    last_terminal: Option<TerminalOutcome>,
    reward: Reward,
    rpc: RpcDelayQueue,
    due: Vec<QueuedRpc>,
    ring: ObsDelayRing<ZeroCheatView>,
    delivered: ZeroCheatView,
}

impl RealLuaEnv {
    pub fn new(assets: Arc<RealLuaAssets>, index: usize) -> Result<Self, RlError> {
        if let Some(lanes) = &assets.lane_scenarios {
            if index >= lanes.len() {
                return Err(RlError::Pool(format!(
                    "lane index {index} out of range for lane_scenarios of len {}",
                    lanes.len()
                )));
            }
        }
        let seed = assets.options.seed.wrapping_add(index as u64);
        let cfg = SimConfig {
            world: WorldInput::EmptyFlat {
                shard: assets.shard,
                width: SIDE,
                height: SIDE,
                default_tile: if assets.shard == ShardKind::Caves {
                    world_tiles::BRICK
                } else {
                    world_tiles::GRASS
                },
            },
            seed,
            auto_reveal_minimap: false,
            ..SimConfig::default()
        };
        let sim = Simulation::new(cfg, assets.scripts.clone(), assets.anims.clone())?;
        let lua = sim.host().lua();
        // ARM64 LuaJIT's short branch range can exhaust the executable
        // allocation window in an ASLR-dependent subset of workers. Repeated
        // trace aborts stall the entire batch. Keep the LuaJIT interpreter,
        // cached script functions and native bindings on this platform.
        // On Linux x86_64, default maxtrace=1000 / maxmcode=512 KiB causes
        // full trace-cache flushes; raise limits by default and allow A/B
        // override via `DST_RL_LUAJIT_MODE=tuned|off|default`.
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let jit_script: Option<&str> =
            Some("local vm=rawget(_G,'jit'); if vm then vm.off(); vm.flush() end");
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        let jit_script: Option<&str> = match std::env::var("DST_RL_LUAJIT_MODE")
            .unwrap_or_else(|_| "tuned".to_string())
            .as_str()
        {
            "off" => Some("local vm=rawget(_G,'jit'); if vm then vm.off(); vm.flush() end"),
            "default" => None,
            _ => Some(
                "local vm=rawget(_G,'jit'); if vm and vm.opt and vm.opt.start then \
                 vm.opt.start('maxtrace=16000','maxmcode=32768','hotloop=200') end",
            ),
        };
        if let Some(script) = jit_script {
            lua.load(script).set_name("@training_vm").exec()?;
        }
        lua.load(ORDER_UPDATES).set_name("@stable_updates").exec()?;
        let (clear, setup, advance, outcome, nightvision, reset_light) = lua
            .load(EPISODE_LUA)
            .set_name("@episode")
            .call(score_functions(lua)?)?;
        let critic = assets
            .options
            .enable_priv_obs
            .unwrap_or(false)
            .then(|| PrivReader::new(lua))
            .transpose()?;
        let state = lua.create_table()?;
        let mut env = Self {
            index,
            sequence: 0,
            assets,
            sim,
            obstacles: Vec::new(),
            clear,
            setup,
            advance,
            outcome,
            nightvision,
            reset_light,
            state,
            critic,
            player: Guid(0),
            scenario: Scenario::SpiderCombat,
            archetype: 0,
            guardian_room_id: None,
            task: TaskConditioning::default(),
            target_guids: Vec::new(),
            crisis_switch: None,
            reward_cfg: RewardConfig::default(),
            phase: "day",
            season: "autumn",
            dusk_to_night_tick: 150,
            start_tick: 0,
            steps: 0,
            horizon: 0,
            darkness: 0,
            prev_hurt: 0.0,
            last_step_damage: 0.0,
            prev_charlie_hits: 0,
            last_step_charlie_hits: 0,
            last_terminal: None,
            reward: Reward::default(),
            rpc: RpcDelayQueue::new(LatencyConfig::headless_zero(), seed),
            due: Vec::new(),
            ring: ObsDelayRing::new(0),
            delivered: ZeroCheatView::default(),
        };
        env.start_episode(seed)?;
        Ok(env)
    }

    pub fn reset(&mut self, seed: Option<u64>) -> Result<(), RlError> {
        let seed = seed.unwrap_or_else(|| {
            self.sequence = self.sequence.wrapping_add(1);
            self.assets
                .options
                .seed
                .wrapping_add(self.index as u64)
                .wrapping_add(self.sequence.wrapping_mul(SEED_STRIDE))
        });
        self.start_episode(seed)?;
        self.last_terminal = None;
        self.last_step_damage = 0.0;
        self.last_step_charlie_hits = 0;
        Ok(())
    }

    fn start_episode(&mut self, seed: u64) -> Result<(), RlError> {
        if self.assets.options.allow_locked_test_eval == Some(true) && seed < 1_000_000 {
            return Err(RlError::Pool(
                "locked test evaluation requires held-out seeds >= 1_000_000".into(),
            ));
        }
        let mut rng = DeterministicRng::seed_from_u64(seed);
        self.scenario = if let Some(lanes) = &self.assets.lane_scenarios {
            // Preserve exact RNG stream parity with single-scenario pools (`mix.len() == 1`).
            let _ = pick(&mut rng, 1);
            lanes.get(self.index).copied().ok_or_else(|| {
                RlError::Pool(format!(
                    "lane index {} out of range for lane_scenarios of len {}",
                    self.index,
                    lanes.len()
                ))
            })?
        } else {
            self.assets.mix[pick(&mut rng, self.assets.mix.len())]
        };
        let mut plan = EpisodePlan::sample(self.scenario, self.assets.shard, &mut rng);
        let latency = episode_latency(&self.assets.options, &mut rng);
        let base_angle = rng.next_f32() * std::f32::consts::TAU;
        let room = if self.scenario == Scenario::AncientGuardian {
            let bank = self.assets.guardian.as_ref().ok_or_else(|| {
                RlError::Pool("missing Guardian worldgen rooms".into())
            })?;
            Some(bank.choose(&mut rng))
        } else {
            None
        };
        self.guardian_room_id = room.map(|r| r.id.clone());
        let (mut world, avoid_layout) = if let Some(room) = room {
            (room.world(base_angle)?, None)
        } else {
            self.assets.select_geometry(seed, &mut rng, self.scenario, &plan, base_angle)?
        };
        self.archetype = world.arena_archetype.unwrap_or(0) as u8;
        self.task = TaskConditioning {
            mode: plan.mode,
            waypoint: None,
        };
        let placement = Placement::new(&world)?;
        let escape_goal = if plan.mode == TaskMode::EvadeEscape || plan.crisis_switch.is_some() {
            if let Some(layout) = avoid_layout {
                Some(layout.objective)
            } else {
                let goal = place_avoiding(
                    &placement,
                    15.0,
                    2.5,
                    5.0,
                    &[world.spawn_pos],
                    PlaceExclusion {
                        zones: &[],
                        avoid_creep: true,
                    },
                    Some(3),
                )
                .or_else(|_| place(&placement, 15.0, 2.5, 5.0, &[world.spawn_pos], Some(3)))?;
                Some(goal)
            }
        } else {
            None
        };
        if plan.mode == TaskMode::EvadeEscape {
            let g = escape_goal.expect("escape goal");
            self.task.waypoint = Some([g.x, g.z]);
        } else if plan.mode == TaskMode::DefendOnly {
            self.task.waypoint = Some([world.spawn_pos.x, world.spawn_pos.z]);
        }
        self.crisis_switch = plan
            .crisis_switch
            .zip(escape_goal)
            .map(|(sw, g)| (sw, [g.x, g.z]));
        self.reward_cfg = RewardConfig {
            hit_penalty_mult: plan.hit_penalty_mult,
            guardian: self.scenario == Scenario::AncientGuardian,
            scavenging: plan.scavenging,
            bait_grace: plan.live_den || self.scenario == Scenario::OwS2BeefaloHerdSplit,
            chasm_room: self.scenario == Scenario::AncientGuardian
                || self.scenario.uses_synthetic_chasm(),
        };
        // F-004: Always consume the skill draw so pinning `torch_toss_skill` to the
        // sampled value preserves the exact same `spawn_seed` and initial state.
        let sampled_toss = rng.gen_bool(0.5);
        plan.torch_toss_skill = self.assets.options.torch_toss_skill.unwrap_or(sampled_toss);
        let setup = plan.setup_table(
            self.sim.host().lua(),
            &placement,
            &mut rng,
            base_angle,
            escape_goal,
            avoid_layout,
        )?;
        setup.set("guardian", self.reward_cfg.guardian)?;
        if let Some(room) = room {
            room.populate(self.sim.host().lua(), &setup)?;
        }
        // Lua Update/StaticUpdate and the schedulers own monotonic tick
        // cursors. Reset the world and episode clocks, never rewind those
        // private cursors (which would freeze updates until they caught up).
        self.start_tick = self.sim.tick();
        let reused = self.player.0 != 0 && self.clear.call::<bool>((&self.state, &setup))?;
        if !reused {
            self.sim.set_player_guid(None);
        }
        if reused {
            world.lights.upsert_watcher(LightWatcher::new(self.player));
        }
        self.phase = plan.phase;
        self.season = plan.season;
        self.dusk_to_night_tick = plan.dusk_to_night_tick;
        let ambient = match self.phase {
            "day" => 0.84524,
            "dusk" => 0.32,
            _ => 0.0,
        };
        world.lights.set_ambient_colour(ambient, ambient, ambient);
        let mask = world
            .map
            .subtile_override
            .as_ref()
            .ok_or_else(|| RlError::Pool("arena lacks subtile passability".into()))?;
        let walls = collision_walls(mask);
        {
            let mut st = self.sim.host().state().borrow_mut();
            for guid in self.obstacles.drain(..) {
                st.retire_entity_all(guid);
            }
            st.entities.purge_retired();
            st.pending_events.clear();
            st.log_lines.clear();
            st.rng = DeterministicRng::seed_from_u64(seed);
            st.map = world.map;
            st.roads = world.roads;
            st.creep = world.creep;
            st.lights = world.lights;
            st.pathfinder = world.pathfinder;
            st.topology = world.topology;
            st.map_explorer = world.map_explorer;
            st.physics.set_world_tile_walls(
                self.sim.world_summary().world_guid,
                collision::LAND_OCEAN_LIMITS,
                &walls,
            );
            self.obstacles.extend(
                world
                    .entities
                    .into_iter()
                    .map(|spec| install_obstacle(&mut st, spec)),
            );
        }
        if self.guardian_room_id.is_some() {
            dst_sim::bootstrap::sync_topology_to_lua(self.sim.host())?;
        }
        let (player, wake, state, targets): (u32, Vec<u32>, Table, Vec<u32>) =
            self.setup.call(setup)?;
        self.player = Guid(player);
        self.state = state;
        self.target_guids = targets.into_iter().map(Guid).collect();
        if !reused {
            self.sim.set_player_guid(Some(self.player));
            self.sim.wake_entity(self.player)?;
        }
        for guid in wake {
            self.sim.wake_entity(Guid(guid))?;
        }
        sync_enabled_light_emitters(&self.sim);
        self.sim
            .host()
            .state()
            .borrow_mut()
            .lights
            .initialize_watcher_at(self.player, world.spawn_pos);
        {
            let st = self.sim.host().state().borrow();
            let lit = st.lights.watcher(self.player).is_some_and(|w| w.in_light);
            drop(st);
            self.reset_light.call::<()>((&self.state, lit))?;
        }
        self.steps = 0;
        self.horizon = self
            .assets
            .options
            .max_episode_steps
            .unwrap_or_else(|| (plan.horizon_seconds * 30).div_ceil(self.ticks_per_step()));
        self.darkness = 0;
        self.prev_hurt = 0.0;
        self.last_step_damage = 0.0;
        self.prev_charlie_hits = 0;
        self.last_step_charlie_hits = 0;
        self.reward = Reward::default();
        self.due.clear();
        self.rpc = RpcDelayQueue::new(latency, seed ^ SEED_STRIDE);
        self.ring = ObsDelayRing::new(latency.obs_delay_ticks);
        self.delivered = self.snapshot()?;
        if latency.obs_delay_ticks > 0 {
            self.ring.push(0, self.delivered.clone());
        }
        Ok(())
    }

    fn snapshot(&mut self) -> Result<ZeroCheatView, RlError> {
        let mut view = extract_native_actor_view_with_targets(
            &self.sim,
            self.player,
            self.darkness,
            self.task,
            &self.target_guids,
        )?;
        view.tick -= self.start_tick;
        Ok(view)
    }

    fn ticks_per_step(&self) -> u32 {
        self.assets.options.ticks_per_step.unwrap_or(2)
    }

    fn tick(&mut self) -> Result<(), RlError> {
        let tick = self.sim.tick() - self.start_tick;
        let dusk_limit = u64::from(self.dusk_to_night_tick);
        let (phase, phase_tick, length) = if self.phase == "dusk" && tick >= dusk_limit {
            ("night", tick - dusk_limit, 1800)
        } else if self.phase == "dusk" {
            ("dusk", tick, dusk_limit.max(1))
        } else {
            (
                self.phase,
                tick,
                if self.phase == "day" { 9000 } else { 1800 },
            )
        };
        if self.phase == "dusk" && tick == dusk_limit {
            self.sim
                .host()
                .state()
                .borrow_mut()
                .lights
                .set_ambient_colour(0.0, 0.0, 0.0);
        }
        let wave: Option<Vec<u32>> = self.advance.call((
            &self.state,
            tick,
            phase,
            (phase_tick % length) as f32 / length as f32,
            self.season,
        ))?;
        if let Some(mobs) = wave {
            for guid in mobs {
                self.sim.wake_entity(Guid(guid))?;
            }
        }
        self.rpc.drain_due(tick, &mut self.due);
        for q in self.due.drain(..) {
            dispatch_client_rpc(&mut self.sim, &q.rpc)?;
        }
        self.sim.step_tick()?;
        self.darkness = update_darkness_ticks(&self.sim, self.player, self.darkness);
        if self.darkness > 0 && !self.nightvision.call::<bool>(&self.state)? {
            self.reward.dark_ticks += 1;
        }
        Ok(())
    }

    pub fn step(&mut self, action: NativeAction) -> Result<(f32, bool), RlError> {
        self.step_with_next_seed(action, None)
    }

    pub fn step_with_next_seed(
        &mut self,
        action: NativeAction,
        next_seed: Option<u64>,
    ) -> Result<(f32, bool), RlError> {
        let result = self.step_episode(action, |_| Ok(()))?;
        if result.1 {
            let terminal = self.last_terminal;
            let step_dmg = self.last_step_damage;
            let step_charlie = self.last_step_charlie_hits;
            self.reset(next_seed)?;
            self.last_terminal = terminal;
            self.last_step_damage = step_dmg;
            self.last_step_charlie_hits = step_charlie;
        }
        Ok(result)
    }

    fn step_episode(
        &mut self,
        action: NativeAction,
        mut capture: impl FnMut(&Simulation) -> Result<(), RlError>,
    ) -> Result<(f32, bool), RlError> {
        for rpc in translate_native_action(&action, &self.delivered)? {
            self.rpc.enqueue(self.sim.tick() - self.start_tick, rpc);
        }
        let step_ticks = u64::from(self.ticks_per_step());
        let delay = self.ring.delay_ticks();
        let delayed = delay > 0;
        let mut stall_cost = 0.0;
        let walking = self.reward_cfg.guardian
            && action.move_dir != 0
            && crate::NativeVerb::from_u8(action.verb).is_some_and(crate::NativeVerb::is_move_active);
        if !walking {
            self.reward.stall.direction = 0;
        }
        for step_i in 0..step_ticks {
            self.tick()?;
            if walking {
                // Read actual motion and control locks, never the delayed actor view.
                let st = self.sim.host().state().borrow();
                let free = st.entities.get(self.player).is_some_and(|player| {
                    !["busy", "hit", "attack", "frozen", "electrocuted", "playerghost"]
                        .iter()
                        .any(|tag| st.tags.lookup(tag).is_some_and(|id| player.tags.contains(id)))
                });
                let pos = st.entities.world_position(self.player);
                stall_cost += self.reward.stall.tick(action.move_dir, pos, free);
            }
            capture(&self.sim)?;
            // Only extract delayed snapshots on ticks `(t + delay) % step_ticks == 0`
            // that can actually be delivered at a future decision boundary; defer
            // extraction on the final tick of the step until we know `!done`.
            if delayed && step_i + 1 < step_ticks {
                let t = self.sim.tick() - self.start_tick;
                if (t + delay).is_multiple_of(step_ticks) {
                    let view = self.snapshot()?;
                    self.ring.push(view.tick, view);
                }
            }
        }
        self.steps += 1;
        let outcome: Outcome = self.outcome.call(&self.state)?;
        let dead = outcome.0;
        let hurt_total = outcome.4;
        self.last_step_damage = (hurt_total - self.prev_hurt).max(0.0);
        self.prev_hurt = hurt_total;
        let hp = outcome.15;
        let charlie_total = outcome.16;
        self.last_step_charlie_hits = charlie_total.saturating_sub(self.prev_charlie_hits);
        self.prev_charlie_hits = charlie_total;
        let elapsed = self.sim.tick() - self.start_tick;
        // Mid-episode crisis switch: planner flips directive to EvadeEscape.
        if !dead {
            if let Some((sw, goal)) = self.crisis_switch {
                if elapsed >= u64::from(sw.trigger_tick) || hp <= sw.trigger_hp {
                    self.crisis_switch = None;
                    self.task.mode = TaskMode::EvadeEscape;
                    self.task.waypoint = Some(goal);
                    self.target_guids.clear();
                    self.state.set("evade_mode", true)?;
                }
            }
        }
        let player_pos = self
            .sim
            .host()
            .state()
            .borrow()
            .entities
            .world_position(self.player);
        let waypoint_distance = self.task.waypoint
            .map(|[x, z]| (player_pos.x - x).hypot(player_pos.z - z));
        let escape_distance = waypoint_distance.filter(|_| self.task.mode == TaskMode::EvadeEscape);
        let escaped = escape_distance.is_some_and(|d| d < 2.5);
        let lit_or_nv = self.darkness == 0 || self.nightvision.call::<bool>(&self.state)?;
        let at_anchor = self.reward.defense_anchor(
            self.task.mode,
            &outcome,
            waypoint_distance.unwrap_or(f32::INFINITY),
            lit_or_nv,
        );
        let elapsed_frac = self.steps as f32 / self.horizon.max(1) as f32;
        let (mut reward, done) = self.reward.update(
            outcome,
            self.task.mode,
            self.steps >= self.horizon,
            escaped,
            at_anchor,
            elapsed_frac,
            self.reward_cfg,
        );
        // Opening damage compounds through the rest of the fight. Charge it
        // once on the transition that incurred it, including a terminal hit.
        if elapsed <= 150 {
            reward -= self.last_step_damage / 120.0;
        }
        reward -= stall_cost;
        reward -= self.reward.engagement_stall_cost(
            self.task.mode,
            &outcome,
            &self.delivered,
            lit_or_nv,
            self.reward_cfg,
        );
        reward -= self
            .reward
            .corner_pin_cost(&outcome, &self.delivered, self.reward_cfg);
        reward -= self.reward.equip_cost(action, &self.delivered.inv, lit_or_nv);
        if let Some(distance) = escape_distance {
            reward += self.reward.escape_progress(distance);
        }
        if !reward.is_finite() {
            return Err(RlError::Sim("non-finite reward".into()));
        }
        self.last_terminal = done;
        if done.is_none() {
            self.delivered = if delayed {
                if (elapsed + delay).is_multiple_of(step_ticks) {
                    let view = self.snapshot()?;
                    self.ring.push(view.tick, view);
                }
                let mut view = self
                    .ring
                    .take_at(elapsed, step_ticks)
                    .expect("seeded delay ring");
                // Directive updates arrive immediately from the local client planner.
                view.player.task = self.task;
                let mut masks_dirty = false;
                for (slot, ent) in view.entities.iter_mut().enumerate() {
                    ent.is_designated_target = self.target_guids.contains(&ent.guid);
                    if !ent.is_designated_target && !ent.is_hostile && !ent.is_aggroed {
                        if ent.primary_action.as_deref() == Some("ATTACK") {
                            ent.primary_action = None;
                            ent.primary_kind = crate::PrimaryActionKind::None;
                            if slot < view.masks.world_primary_mask.len() {
                                view.masks.world_primary_mask[slot] = 0;
                                masks_dirty = true;
                            }
                        }
                        if ent.secondary_action.as_deref() == Some("ATTACK") {
                            ent.secondary_action = None;
                            if slot < view.masks.world_secondary_mask.len() {
                                view.masks.world_secondary_mask[slot] = 0;
                                masks_dirty = true;
                            }
                        }
                    }
                }
                if masks_dirty {
                    view.masks.recompute_verb_mask();
                }
                view
            } else {
                self.snapshot()?
            };
            self.delivered
                .apply_client_pending_inventory_gate(self.rpc.has_pending_inventory_rpc());
        }
        Ok((reward, done.is_some()))
    }

    /// Outcome of the last step, retained through automatic episode reset.
    pub fn last_terminal_outcome(&self) -> Option<TerminalOutcome> {
        self.last_terminal
    }

    /// Authoritative HP damage taken during the last step, retained through auto-reset.
    pub fn last_step_damage(&self) -> f32 {
        self.last_step_damage
    }

    /// Authoritative Charlie (`attackedbygrue`) strike count during the last step,
    /// retained through automatic episode reset.
    pub fn last_step_charlie_hits(&self) -> u32 {
        self.last_step_charlie_hits
    }

    pub fn view(&self) -> &ZeroCheatView {
        &self.delivered
    }

    pub fn encode(
        &self,
        obs: &mut [f32],
        ids: &mut [u32],
        masks: &mut [u8],
        priv_obs: Option<&mut [f32]>,
    ) -> Result<(), RlError> {
        self.delivered.encode_native_v1_into(obs, ids, masks)?;
        match (&self.critic, priv_obs) {
            (Some(critic), Some(dst)) => critic.write(
                &self.state,
                &self.delivered,
                &self.rpc,
                self.archetype,
                (self.horizon - self.steps) as f32 / self.horizon as f32,
                dst,
            )?,
            (None, None) => (),
            _ => return Err(RlError::Pool("critic configuration mismatch".into())),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::priv_obs::PRIV_DIM;
    use crate::zero_cheat::{
        NATIVE_V1_FLAT_ID_DIM, NATIVE_V1_FLAT_MASK_DIM, NATIVE_V1_FLAT_OBS_DIM,
    };
    use std::sync::OnceLock;
    use std::time::Instant;

    #[test]
    fn singleton_update_defers_tasks_added_by_its_callback() -> mlua::Result<()> {
        let lua = mlua::Lua::new();
        lua.load(
            r#"
            scheduler, staticScheduler, BrainManager, SGManager = {}, {}, {}, {}
            function OnEntityWake(tasks)
                local count = 0
                for task in pairs(tasks) do
                    count = count + 1
                    if count == 1 then
                        tasks[task] = nil
                        -- Force a rehash that discards the removed key.
                        for i = 2, 20 do tasks[{GUID=i}] = true end
                    end
                end
                return count
            end
            "#,
        )
        .exec()?;
        lua.load(ORDER_UPDATES).exec()?;
        // Exercise the cold loop, then a sorted traversal that makes LuaJIT
        // use its generic iterator at the same loop site.
        lua.load(
            r#"
            assert(OnEntityWake({[{GUID=1}]=true}) == 1)
            assert(OnEntityWake({[{GUID=1}]=true, [{GUID=21}]=true}) == 2)
            assert(OnEntityWake({[{GUID=1}]=true}) == 1)
            assert(OnEntityWake({[1234567]=true}) == 1)
            "#,
        )
        .exec()
    }

    fn assets(shard: ShardKind) -> Option<Arc<RealLuaAssets>> {
        let Some(path) = std::env::var_os("DST_SCRIPTS_ZIP") else {
            assert!(
                !std::env::var("DST_REQUIRE_LIVE_TESTS")
                    .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true")),
                "DST_SCRIPTS_ZIP required"
            );
            eprintln!("skipping local Lua check without DST_SCRIPTS_ZIP");
            return None;
        };
        static SCRIPTS: OnceLock<Arc<ScriptsArchive>> = OnceLock::new();
        let scripts =
            SCRIPTS.get_or_init(|| Arc::new(ScriptsArchive::load_zip(Path::new(&path)).unwrap()));
        let config = PoolOptions {
            real_lua: true,
            scenario: if shard == ShardKind::Caves { 2 } else { 1 },
            seed: 193,
            num_envs: 1,
            enable_priv_obs: Some(true),
            rtt_mean_ms: Some(0.0),
            obs_delay_ticks: Some(0),
            ..Default::default()
        };
        let mut shared = RealLuaAssets::new(config, scripts.clone()).unwrap();
        // Roster tests replace the mix after construction, including the
        // Guardian-only pool. Exercise the same typed room path in those tests.
        if shard == ShardKind::Caves {
            Arc::get_mut(&mut shared).unwrap().guardian = Some(guardian::test_bank());
        }
        Some(shared)
    }

    fn check(env: &RealLuaEnv) {
        let mut obs = [0.0; NATIVE_V1_FLAT_OBS_DIM];
        let mut ids = [0; NATIVE_V1_FLAT_ID_DIM];
        let mut masks = [0; NATIVE_V1_FLAT_MASK_DIM];
        let mut labels = [f32::NAN; PRIV_DIM];
        env.encode(&mut obs, &mut ids, &mut masks, Some(&mut labels))
            .unwrap();
        assert!(obs.iter().chain(&labels).all(|x| x.is_finite()));
        assert_eq!(masks[0], 1);
        assert_eq!(masks[9], 1);
        assert!(labels[16 + env.view().entities.len() * 16..]
            .iter()
            .all(|&x| x == 0.0));
    }

    fn find_dark_ruins_bailout_seed() -> u64 {
        for seed in 1u64..2000 {
            let mut rng = DeterministicRng::seed_from_u64(seed);
            let _ = pick(&mut rng, 1);
            let plan = EpisodePlan::sample(Scenario::CvS2EvadeRuinsDisaster, ShardKind::Caves, &mut rng);
            if plan.start_unlit {
                return seed;
            }
        }
        panic!("expected a dark ruins bailout seed");
    }

    #[test]
    fn starting_stacks_build_a_torch_across_warm_resets() {
        let Some(mut assets) = assets(ShardKind::Surface) else {
            return;
        };
        Arc::get_mut(&mut assets).unwrap().mix = vec![Scenario::OverworldSurvival];
        let mut env = RealLuaEnv::new(assets, 0).unwrap();
        for _ in 0..2 {
            for prefab in ["twigs", "cutgrass"] {
                let supply = env
                    .view()
                    .inv
                    .iter()
                    .flatten()
                    .find(|item| item.prefab == prefab)
                    .unwrap();
                assert_eq!(supply.count, 2);
            }
            let slot = env
                .view()
                .recipes
                .iter()
                .position(|r| r.name == "torch" && r.can_build)
                .unwrap();
            let craft = NativeAction {
                verb: crate::NativeVerb::Craft as u8,
                arg1: slot as u8,
                ..NativeAction::default()
            };
            let mut total = env.step(craft).unwrap().0;
            for _ in 0..30 {
                if env
                    .view()
                    .inv
                    .iter()
                    .flatten()
                    .any(|item| item.prefab == "torch")
                {
                    break;
                }
                total += env.step(NativeAction::default()).unwrap().0;
            }
            assert!(env
                .view()
                .inv
                .iter()
                .flatten()
                .any(|item| item.prefab == "torch"));
            assert!(total > 0.0, "craft reward {total}");
            env.reset(Some(193)).unwrap();
        }
    }

    #[test]
    fn arena_blocker_stops_walking_and_is_removed_on_reset() {
        let Some(mut assets) = assets(ShardKind::Surface) else {
            return;
        };
        Arc::get_mut(&mut assets).unwrap().mix = vec![Scenario::OverworldSurvival];
        let mut env = RealLuaEnv::new(assets, 0).unwrap();
        let blocker = install_obstacle(
            &mut env.sim.host().state().borrow_mut(),
            HydratedEntity {
                prefab: "rock1".into(),
                pos: Vec3::new(3.0, 0.0, 0.0),
                radius: Some(1.0),
                flags: 0,
                save_id: None,
                data_lua: None,
                scenario: None,
            },
        );
        env.obstacles.push(blocker);
        let walk = |env: &mut RealLuaEnv| {
            for _ in 0..15 {
                env.step(NativeAction::move_only(1)).unwrap();
            }
            env.view().player.x
        };
        let stopped = walk(&mut env);
        assert!((0.5..=1.7).contains(&stopped), "walked to {stopped}");
        assert!(env
            .view()
            .entities
            .iter()
            .any(|e| e.guid == blocker && e.is_obstacle));
        env.reset(Some(193)).unwrap();
        assert!(env
            .sim
            .host()
            .state()
            .borrow()
            .entities
            .get(blocker)
            .is_none());
        let moved = walk(&mut env);
        assert!(moved > 3.5, "stale collider at {moved}");
    }

    #[cfg(unix)]
    #[test]
    fn large_damage_terminal_outcomes_reach_abi_after_reset() {
        let Some(assets) = assets(ShardKind::Surface) else {
            return;
        };
        let mut env = RealLuaEnv::new(assets.clone(), 0).unwrap();
        for (won, expected) in [(false, 4), (true, 1)] {
            env.horizon = 1;
            env.task.mode = TaskMode::FightClear;
            env.reward_cfg.hit_penalty_mult = 1.0;
            env.outcome = env
                .sim
                .host()
                .lua()
                .create_function(move |_, _: Table| {
                    Ok(Outcome(
                        false,
                        won,
                        0.0,
                        0,
                        120.0,
                        0.0,
                        4,
                        0,
                        0,
                        0,
                        0,
                        0.0,
                        0.0,
                        0.0,
                        0,
                        30.0,
                        0,
                        if won { 0.0 } else { 1.0 },
                    ))
                })
                .unwrap();
            let (reward, done) = env.step(NativeAction::default()).unwrap();
            assert!(done && env.steps == 0);
            assert!(if won { reward < 2.2 } else { reward <= -6.0 });
            let pool = crate::MpSimPool::encoded_fixture(&assets.options, &env);
            let handle = crate::DstPoolHandle::from_fixture(pool);
            unsafe {
                assert_eq!(*crate::dst_pool_outcomes_ptr(&handle), expected);
            }
        }
    }

    #[test]
    fn auto_reset_preserves_terminal_outcome_until_next_step() {
        let Some(assets) = assets(ShardKind::Surface) else {
            return;
        };
        let mut env = RealLuaEnv::new(assets, 0).unwrap();
        env.horizon = 1;
        assert!(env.step(NativeAction::default()).unwrap().1);
        assert_eq!(env.steps, 0);
        assert_eq!(env.last_terminal_outcome(), Some(TerminalOutcome::Timeout));
        assert!(!env.step(NativeAction::default()).unwrap().1);
        assert_eq!(env.last_terminal_outcome(), None);
    }

    #[test]
    fn warm_resets_and_combat() {
        let Some(assets) = assets(ShardKind::Surface) else {
            return;
        };
        let mut env = RealLuaEnv::new(assets, 0).unwrap();
        // SpiderCombat uses T0Bare (no armor!) + 4x hit penalty.
        assert!(env.view().inv[1].is_none() && env.view().inv[2].is_none());
        let first = env.view().encode_native_v1();
        let address = env.sim.host().lua().globals().to_pointer();
        let start = Instant::now();
        for _ in 0..20 {
            env.reset(Some(193)).unwrap();
            assert_eq!(address, env.sim.host().lua().globals().to_pointer());
            assert_eq!(env.view().tick, 0);
            let now = env.view().encode_native_v1();
            assert_eq!(now.ids, first.ids);
            assert_eq!(now.masks, first.masks);
            assert_eq!(now.obs, first.obs);
        }
        eprintln!(
            "spider reset with encoding check: {:?}/env",
            start.elapsed() / 20
        );
        let mut reward = 0.0;
        for _ in 0..360 {
            check(&env);
            let action = env
                .view()
                .entities
                .iter()
                .enumerate()
                .find(|(i, e)| e.prefab == "spider" && env.view().masks.world_primary_mask[*i] != 0)
                .map_or(NativeAction::default(), |(i, _)| NativeAction {
                    verb: 1,
                    arg1: i as u8,
                    ..NativeAction::default()
                });
            let (r, done) = env.step(action).unwrap();
            reward += r;
            if done {
                assert!(reward > 3.0, "missing combat reward {reward}");
                assert_eq!(env.view().tick, 0);
                check(&env);
                return;
            }
        }
        panic!("spider not defeated in 24s, reward={reward}");
    }

    #[test]
    fn seeded_reset_clears_played_state_and_recovers_a_dead_wilson() {
        let Some(assets) = assets(ShardKind::Surface) else {
            return;
        };
        let mut env = RealLuaEnv::new(assets, 0).unwrap();
        let snapshot = |env: &RealLuaEnv| {
            let mut view = env.view().encode_native_v1();
            let mut labels = vec![0.0; PRIV_DIM];
            env.encode(
                &mut view.obs,
                &mut view.ids,
                &mut view.masks,
                Some(&mut labels),
            )
            .unwrap();
            (view.obs, view.ids, view.masks, labels)
        };
        let initial = snapshot(&env);
        let vm = env.sim.host().lua().globals().to_pointer();
        for _ in 0..90 {
            env.step(NativeAction::default()).unwrap();
        }
        env.reset(Some(193)).unwrap();
        assert!(
            initial == snapshot(&env),
            "timers or vitals leaked through reset"
        );
        let player = env.player;
        env.sim
            .host()
            .lua()
            .load("local p=Ents[...]; p.components.health:Kill()")
            .call::<()>(player.0)
            .unwrap();
        let (reward, done) = env.step(NativeAction::default()).unwrap();
        assert!(done && reward < -2.0 && env.view().player.alive);
        assert_ne!(env.player, player);
        assert_eq!(env.sim.host().lua().globals().to_pointer(), vm);
        env.reset(Some(193)).unwrap();
        assert!(initial == snapshot(&env), "death altered the next episode");
    }

    #[test]
    fn canonical_roster_in_a_warm_vm_per_shard() {
        assert_eq!(OVERWORLD_STAGE_A.len(), 14);
        assert_eq!(OVERWORLD_STAGE_B.len(), 15);
        assert_eq!(OVERWORLD.len(), 29);
        assert_eq!(CAVES_STAGE_A.len(), 11);
        assert_eq!(CAVES_STAGE_B.len(), 11);
        assert_eq!(CAVES.len(), 22);
        for shard in [ShardKind::Surface, ShardKind::Caves] {
            let Some(assets) = assets(shard) else {
                return;
            };
            let mut env = RealLuaEnv::new(assets, 0).unwrap();
            let list: Vec<Scenario> = if shard == ShardKind::Surface {
                std::iter::once(Scenario::OverworldSurvival)
                    .chain(std::iter::once(Scenario::SpiderCombat))
                    .chain(OVERWORLD.iter().copied())
                    .collect()
            } else {
                std::iter::once(Scenario::CavesSurvival)
                    .chain(std::iter::once(Scenario::AncientGuardian))
                    .chain(CAVES.iter().copied())
                    .collect()
            };
            for scenario in list {
                Arc::get_mut(&mut env.assets).unwrap().mix = vec![scenario];
                for seed in [77u64, 193, 404] {
                    env.reset(Some(seed)).unwrap();
                    check(&env);
                    for _ in 0..12 {
                        env.step(NativeAction::default()).unwrap();
                        check(&env);
                    }
                }
            }
        }
    }

    #[test]
    fn target_mobs_marks_designated_targets_and_penalizes_bystander_hits() {
        let Some(mut assets) = assets(ShardKind::Surface) else {
            return;
        };
        Arc::get_mut(&mut assets).unwrap().mix = vec![Scenario::OwS2SwampTentacleHazard];
        let mut env = RealLuaEnv::new(assets, 0).unwrap();
        assert_eq!(env.task.mode, TaskMode::TargetMobs);
        assert_eq!(env.target_guids.len(), 1);
        let designated: Vec<_> = env
            .view()
            .entities
            .iter()
            .filter(|e| e.is_designated_target)
            .collect();
        assert_eq!(designated.len(), 1);
        assert_eq!(designated[0].guid, env.target_guids[0]);
        assert!(matches!(designated[0].prefab.as_str(), "merm" | "spider_warrior"));
        let enc = env.view().encode_native_v1();
        assert_eq!(enc.obs[45], 1.0); // TargetMobs bit
        // Strike a bystander tentacle directly and verify -0.5 penalty + zero damage credit.
        env.sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                for _, row in ipairs(s.mobs) do
                    if row.bystander then
                        row.ent:PushEvent("attacked", { attacker = s.player, damageresolved = 34 })
                        break
                    end
                end
            "#,
            )
            .call::<()>(&env.state)
            .unwrap();
        let (r, done) = env.step(NativeAction::default()).unwrap();
        assert!(!done);
        assert!(r <= -0.45, "expected bystander hit penalty, got {r}");
        // The Caves stand-ground loop produced 247 blocked strikes in one
        // episode. Additional hits still cost something, waiting costs only time.
        env.sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                for _, row in ipairs(s.mobs) do
                    if row.bystander then
                        for _ = 2, 247 do
                            row.ent:PushEvent("attacked", { attacker = s.player, damageresolved = 0 })
                        end
                        break
                    end
                end
                assert(s.bystander_hits == 247 and s.damage == 0)
            "#,
            )
            .call::<()>(&env.state)
            .unwrap();
        let (more, _) = env.step(NativeAction::default()).unwrap();
        let (idle, _) = env.step(NativeAction::default()).unwrap();
        assert!((r + more + 0.002 + 3.0 * 247.0 / 252.0).abs() < 1e-5);
        assert!((idle + 0.001).abs() < 1e-6);
    }

    #[test]
    fn panflute_economy_prices_immune_waste_and_evade_correctly() {
        let Some(mut assets) = assets(ShardKind::Caves) else {
            return;
        };
        Arc::get_mut(&mut assets).unwrap().mix = vec![Scenario::CvS1ShadowNightmare];
        let mut env = RealLuaEnv::new(assets, 0).unwrap();
        // Force a panflute in bag and play it against a shadow creature -> immune (-2.5).
        env.sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                local inv = s.player.components.inventory
                local pf = inv:FindItem(function(i) return i.prefab == "panflute" end)
                if not pf then
                    -- Clear slot 1 if full-inventory stress rolled so GiveItem succeeds.
                    if inv:IsFull() and inv.itemslots[1] then
                        inv:RemoveItemBySlot(1):Remove()
                    end
                    pf = SpawnPrefab("panflute")
                    assert(inv:GiveItem(pf), "give panflute failed")
                end
                pf.components.instrument:Play(s.player)
            "#,
            )
            .call::<()>(&env.state)
            .unwrap();
        let (r_immune, _) = env.step(NativeAction::default()).unwrap();
        assert!(r_immune <= -2.4, "expected -2.5 immune panflute penalty, got {r_immune}");

        // Now test against sleepable shadow monkeys in FightClear (-1.5) vs EvadeEscape (-0.15).
        Arc::get_mut(&mut env.assets).unwrap().mix = vec![Scenario::CvS1ShadowMonkeySingle];
        env.reset(Some(55)).unwrap();
        env.sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                local inv = s.player.components.inventory
                if inv:IsFull() and inv.itemslots[1] then
                    inv:RemoveItemBySlot(1):Remove()
                end
                local pf = SpawnPrefab("panflute")
                assert(inv:GiveItem(pf), "give panflute failed")
                pf.components.instrument:Play(s.player)
            "#,
            )
            .call::<()>(&env.state)
            .unwrap();
        let (r_waste, _) = env.step(NativeAction::default()).unwrap();
        assert!(
            (-1.8..-1.3).contains(&r_waste),
            "expected ~-1.5 fight-mode panflute waste, got {r_waste}"
        );
        // Wake monkeys and switch to evade_mode -> small -0.15 cost.
        env.sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                s.evade_mode = true
                for _, row in ipairs(s.mobs) do
                    if row.ent.components.sleeper then row.ent.components.sleeper:WakeUp() end
                end
                local pf = s.player.components.inventory:FindItem(function(i) return i.prefab == "panflute" end)
                pf.components.instrument:Play(s.player)
            "#,
            )
            .call::<()>(&env.state)
            .unwrap();
        let (r_evade, _) = env.step(NativeAction::default()).unwrap();
        assert!(
            (-0.35..-0.10).contains(&r_evade),
            "expected ~-0.15 evade panflute cost, got {r_evade}"
        );
    }

    #[test]
    fn stand_ground_requires_returning_to_anchor_after_kills() {
        let Some(mut assets) = assets(ShardKind::Surface) else {
            return;
        };
        Arc::get_mut(&mut assets).unwrap().mix = vec![Scenario::OwS2StandGround];
        let mut env = RealLuaEnv::new(assets, 0).unwrap();
        assert_eq!(env.task.mode, TaskMode::DefendOnly);
        let anchor = env.task.waypoint.unwrap();
        // Move Wilson far from anchor and kill all goal attackers: should NOT win yet.
        env.sim
            .host()
            .lua()
            .load(
                r#"
                local s, ax, az = ...
                s.player.Physics:Teleport(ax + 6.0, 0, az)
                for _, row in ipairs(s.mobs) do
                    if row.goal then row.ent.components.health:Kill() end
                end
            "#,
            )
            .call::<()>((&env.state, anchor[0], anchor[1]))
            .unwrap();
        let (_, done_far) = env.step(NativeAction::default()).unwrap();
        assert!(!done_far, "StandGround must not win while away from anchor");
        // Return Wilson within 3u of anchor -> immediate Victory!
        env.sim
            .host()
            .lua()
            .load(
                r#"
                local s, ax, az = ...
                s.player.Physics:Teleport(ax + 1.0, 0, az)
            "#,
            )
            .call::<()>((&env.state, anchor[0], anchor[1]))
            .unwrap();
        let (_, done_home) = env.step(NativeAction::default()).unwrap();
        assert!(done_home);
        assert_eq!(env.last_terminal_outcome(), Some(TerminalOutcome::Victory));
    }

    #[test]
    fn abandoned_lantern_waits_for_recovery_and_zero_farms() {
        let Some(mut assets) = assets(ShardKind::Caves) else {
            return;
        };
        Arc::get_mut(&mut assets).unwrap().mix = vec![Scenario::CvS1CaveSpiders];
        let mut env = RealLuaEnv::new(assets, 0).unwrap();
        // Drop owned lantern and kill the spider -> victory waits until lantern is recovered.
        env.sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                local inv = s.player.components.inventory
                local l = inv:FindItem(function(i) return i.prefab == "lantern" end)
                    or inv:GetEquippedItem(EQUIPSLOTS.HANDS)
                assert(l and l.prefab == "lantern")
                inv:DropItem(l, true, true)
                s._test_lantern = l
                for _, row in ipairs(s.mobs) do
                    if row.goal then row.ent.components.health:Kill() end
                end
            "#,
            )
            .call::<()>(&env.state)
            .unwrap();
        let (_, done_dropped) = env.step(NativeAction::default()).unwrap();
        assert!(
            !done_dropped,
            "victory should wait for recoverable dropped lantern"
        );
        // Recover lantern -> Victory!
        env.sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                assert(s.player.components.inventory:GiveItem(s._test_lantern))
            "#,
            )
            .call::<()>(&env.state)
            .unwrap();
        let (_, done_recovered) = env.step(NativeAction::default()).unwrap();
        assert!(done_recovered);
        assert_eq!(env.last_terminal_outcome(), Some(TerminalOutcome::Victory));
    }

    #[test]
    fn lantern_drop_zero_midfight_penalty_far_end_penalty_and_lightbulb_waste() {
        let Some(mut assets) = assets(ShardKind::Caves) else {
            return;
        };
        Arc::get_mut(&mut assets).unwrap().mix = vec![Scenario::CvS1CaveSpiders];
        let env = RealLuaEnv::new(assets, 0).unwrap();

        // 1. Dropping owned lantern next to Wilson: 0 mid-fight penalty, 0 far-end penalty,
        //    recoverable == 1 (part of victory gate).
        env.sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                local inv = s.player.components.inventory
                local l = inv:FindItem(function(i) return i.prefab == "lantern" end)
                    or inv:GetEquippedItem(EQUIPSLOTS.HANDS)
                assert(l and l.prefab == "lantern")
                inv:DropItem(l, true, true)
                s._test_lantern = l
            "#,
            )
            .call::<()>(&env.state)
            .unwrap();
        let o_near: Outcome = env.outcome.call(&env.state).unwrap();
        assert_eq!(o_near.12, 0.0, "dropping lantern must have 0 mid-fight penalty");
        assert_eq!(o_near.13, 0.0, "lantern within 4u must have 0 end-of-fight distance penalty");
        assert_eq!(o_near.14, 1, "dropped lantern must gate Victory recovery");

        // 2. Moving lantern 12u away: still 0 mid-fight penalty, full 1.0 end-of-fight penalty!
        env.sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                local px, _, pz = s.player.Transform:GetWorldPosition()
                s._test_lantern.Transform:SetPosition(px + 12.0, 0, pz)
            "#,
            )
            .call::<()>(&env.state)
            .unwrap();
        let o_far: Outcome = env.outcome.call(&env.state).unwrap();
        assert_eq!(o_far.12, 0.0, "far lantern still has 0 mid-fight penalty");
        assert!((o_far.13 - 1.0).abs() < 1e-4, "lantern 12u away should incur 1.0 end penalty, got {}", o_far.13);
        assert_eq!(o_far.14, 1);

        // Recover lantern -> clears all light recovery state back to 0!
        env.sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                assert(s.player.components.inventory:GiveItem(s._test_lantern))
            "#,
            )
            .call::<()>(&env.state)
            .unwrap();
        let o_rec: Outcome = env.outcome.call(&env.state).unwrap();
        assert_eq!(o_rec.12, 0.0);
        assert_eq!(o_rec.13, 0.0);
        assert_eq!(o_rec.14, 0);

        // 3. Stack-splitting and dropping an owned lightbulb incurs 0.25 mid + 0.5 end penalty,
        //    and feeding/picking it back up clears the penalty cleanly.
        env.sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                local inv = s.player.components.inventory
                local bulb = inv:FindItem(function(i) return i.prefab == "lightbulb" end)
                if not bulb then
                    bulb = SpawnPrefab("lightbulb")
                    bulb.components.stackable:SetStackSize(2)
                    assert(inv:GiveItem(bulb))
                end
                local dropped = inv:DropItem(bulb, false)
                assert(dropped and dropped.prefab == "lightbulb")
                s._test_bulb = dropped
            "#,
            )
            .call::<()>(&env.state)
            .unwrap();
        let o_bulb: Outcome = env.outcome.call(&env.state).unwrap();
        assert!((o_bulb.12 - 0.25).abs() < 1e-4, "dropped owned lightbulb should incur 0.25 mid penalty, got {}", o_bulb.12);
        assert!((o_bulb.13 - 0.5).abs() < 1e-4, "dropped owned lightbulb should incur 0.5 end penalty, got {}", o_bulb.13);
        env.sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                assert(s.player.components.inventory:GiveItem(s._test_bulb))
            "#,
            )
            .call::<()>(&env.state)
            .unwrap();
        let o_bulb_rec: Outcome = env.outcome.call(&env.state).unwrap();
        assert_eq!(o_bulb_rec.12, 0.0);
        assert_eq!(o_bulb_rec.13, 0.0);
    }

    #[test]
    fn torch_toss_skill_input_mask_toss_and_recovery_gate() {
        let Some(mut assets_off) = assets(ShardKind::Surface) else {
            return;
        };
        {
            let a = Arc::get_mut(&mut assets_off).unwrap();
            a.mix = vec![Scenario::OwS1SpiderZeroHit];
            a.options.torch_toss_skill = Some(false);
        }
        let mut env = RealLuaEnv::new(assets_off, 0).unwrap();

        // Equip a fresh torch with skill OFF -> self_obs[50] == 0.0 and inv_use_mask[0] == 0!
        env.sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                local inv = s.player.components.inventory
                local t = SpawnPrefab("torch")
                assert(inv:GiveItem(t))
                inv:Equip(t)
                assert(inv:GetEquippedItem(EQUIPSLOTS.HANDS) == t)
            "#,
            )
            .call::<()>(&env.state)
            .unwrap();
        env.step(NativeAction::default()).unwrap();
        let mut obs = [0.0f32; NATIVE_V1_FLAT_OBS_DIM];
        let mut ids = [0u32; NATIVE_V1_FLAT_ID_DIM];
        let mut masks = [0u8; NATIVE_V1_FLAT_MASK_DIM];
        let mut priv_obs = [0.0f32; PRIV_DIM];
        env.encode(&mut obs, &mut ids, &mut masks, Some(&mut priv_obs))
            .unwrap();
        assert_eq!(obs[50], 0.0, "torch_toss_skill=false must set self_obs[50] = 0.0");
        assert_eq!(
            masks[crate::NATIVE_V1_MASK_INV_USE_OFFSET], 0,
            "held torch must NOT have INV_USE TOSS when wilson_torch_7 is inactive"
        );

        // Now create env with torch_toss_skill = Some(true) and execute native INV_USE(0) TOSS!
        let Some(mut assets_on) = assets(ShardKind::Surface) else {
            return;
        };
        {
            let a = Arc::get_mut(&mut assets_on).unwrap();
            a.mix = vec![Scenario::OwS1SpiderZeroHit];
            a.options.torch_toss_skill = Some(true);
        }
        let mut env_on = RealLuaEnv::new(assets_on, 0).unwrap();
        env_on
            .sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                local inv = s.player.components.inventory
                local t = SpawnPrefab("torch")
                assert(inv:GiveItem(t))
                inv:Equip(t)
                assert(inv:GetEquippedItem(EQUIPSLOTS.HANDS) == t)
                s._test_torch = t
            "#,
            )
            .call::<()>(&env_on.state)
            .unwrap();
        env_on.step(NativeAction::default()).unwrap();
        env_on
            .encode(&mut obs, &mut ids, &mut masks, Some(&mut priv_obs))
            .unwrap();
        assert_eq!(obs[50], 1.0, "torch_toss_skill=true must set self_obs[50] = 1.0");
        assert_eq!(
            masks[crate::NATIVE_V1_MASK_INV_USE_OFFSET], 1,
            "held torch must expose INV_USE(0) TOSS when wilson_torch_7 is active"
        );
        assert_eq!(
            env_on.view().masks.inv_use_actions[0].as_deref(),
            Some("TOSS")
        );

        // Execute native INV_USE(0) TOSS and step until the tossed torch lands burning on the ground!
        env_on
            .step(NativeAction {
                verb: crate::NativeVerb::InvUse as u8,
                arg1: 0,
                ..NativeAction::default()
            })
            .unwrap();
        let mut landed = false;
        for _ in 0..45 {
            env_on.step(NativeAction::default()).unwrap();
            let (is_ground, is_lit, can_pickup): (bool, bool, bool) = env_on
                .sim
                .host()
                .lua()
                .load(
                    r#"
                    local s = ...
                    local t = s._test_torch
                    local held = t.components.inventoryitem:IsHeld()
                    local lit = t.fires ~= nil and #t.fires > 0
                    local pickup = t.components.inventoryitem.canbepickedup == true
                    return (not held), lit, pickup
                "#,
                )
                .call(&env_on.state)
                .unwrap();
            if is_ground && is_lit && can_pickup {
                landed = true;
                break;
            }
        }
        assert!(landed, "tossed torch must land burning and pickable on the ground");

        // Zero mid-fight penalty while tossed torch is burning on ground; killing mob waits for recovery!
        let o_tossed: Outcome = env_on.outcome.call(&env_on.state).unwrap();
        assert_eq!(o_tossed.12, 0.0, "tossed torch must incur 0 mid-fight penalty");
        assert_eq!(o_tossed.14, 1, "tossed torch must gate Victory until picked up");

        env_on
            .sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                for _, row in ipairs(s.mobs) do
                    if row.goal then row.ent.components.health:Kill() end
                end
            "#,
            )
            .call::<()>(&env_on.state)
            .unwrap();
        let (_, done_before_pickup) = env_on.step(NativeAction::default()).unwrap();
        assert!(!done_before_pickup, "victory must wait until tossed torch is recovered");

        // Recover tossed torch -> Victory!
        env_on
            .sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                assert(s.player.components.inventory:GiveItem(s._test_torch))
            "#,
            )
            .call::<()>(&env_on.state)
            .unwrap();
        let (_, done_after_pickup) = env_on.step(NativeAction::default()).unwrap();
        assert!(done_after_pickup);
        assert_eq!(env_on.last_terminal_outcome(), Some(TerminalOutcome::Victory));

        // Warm-reset toggling with torch_toss_skill=None exercises BOTH on and off cleanly on one VM.
        let Some(mut assets_rand) = assets(ShardKind::Surface) else {
            return;
        };
        {
            let a = Arc::get_mut(&mut assets_rand).unwrap();
            a.mix = vec![Scenario::OwS1SpiderZeroHit];
            a.options.torch_toss_skill = None;
        }
        let mut env_rand = RealLuaEnv::new(assets_rand, 0).unwrap();
        let (mut saw_on, mut saw_off) = (false, false);
        for seed in 1u64..20 {
            env_rand.reset(Some(seed)).unwrap();
            env_rand
                .encode(&mut obs, &mut ids, &mut masks, Some(&mut priv_obs))
                .unwrap();
            if obs[50] == 1.0 {
                saw_on = true;
            } else {
                assert_eq!(obs[50], 0.0);
                saw_off = true;
            }
            if saw_on && saw_off {
                break;
            }
        }
        assert!(
            saw_on && saw_off,
            "torch_toss_skill=None must randomize both ON and OFF across warm resets"
        );
    }

    #[test]
    fn cold_and_warm_dark_starts_match_charlie_timer_and_strike_tick() {
        let Some(mut assets) = assets(ShardKind::Caves) else {
            return;
        };
        let seed = find_dark_ruins_bailout_seed();
        let cfg = Arc::get_mut(&mut assets).unwrap();
        cfg.mix = vec![Scenario::CvS2EvadeRuinsDisaster];
        cfg.options.seed = seed;
        let mut env = RealLuaEnv::new(assets, 0).unwrap();
        let player = env.player;
        let measure = |env: &mut RealLuaEnv| {
            let mut labels = [0.0; PRIV_DIM];
            env.encode(
                &mut [0.0; NATIVE_V1_FLAT_OBS_DIM],
                &mut [0; NATIVE_V1_FLAT_ID_DIM],
                &mut [0; NATIVE_V1_FLAT_MASK_DIM],
                Some(&mut labels),
            )
            .unwrap();
            let timer = [labels[0], labels[1]];
            assert!(timer[1] > 0.0);
            env.sim
                .host()
                .lua()
                .load(
                    r#"
                local s = ...
                for _,m in ipairs(s.mobs) do m.ent:Remove() end
                s.player:ListenForEvent("attackedbygrue", function() s.struck = true end)
            "#,
                )
                .call::<()>(&env.state)
                .unwrap();
            for tick in 1..=310 {
                env.tick().unwrap();
                if env.state.get::<bool>("struck").unwrap() {
                    return (timer, tick);
                }
            }
            panic!("Charlie never struck")
        };
        let cold = measure(&mut env);
        env.reset(Some(seed)).unwrap();
        assert_eq!(player, env.player);
        assert_eq!(cold, measure(&mut env));
    }

    #[test]
    fn darkness_reward_ignores_delayed_vision() {
        let Some(mut assets) = assets(ShardKind::Caves) else {
            return;
        };
        let seed = find_dark_ruins_bailout_seed();
        let cfg = Arc::get_mut(&mut assets).unwrap();
        cfg.mix = vec![Scenario::CvS2EvadeRuinsDisaster];
        cfg.options.seed = seed;
        cfg.options.obs_delay_ticks = Some(8);
        let mut env = RealLuaEnv::new(assets, 0).unwrap();
        env.step(NativeAction::default()).unwrap();
        let before = env.reward.dark_ticks;
        assert!(before > 0);
        env.sim
            .host()
            .lua()
            .load(r#"ThePlayer.components.playervision:PushForcedNightVision("test", 1)"#)
            .exec()
            .unwrap();
        env.step(NativeAction::default()).unwrap();
        assert!(!env.view().player.has_nightvision);
        assert_eq!(env.reward.dark_ticks, before);
    }

    #[test]
    fn failed_and_destroyed_loot_do_not_complete_scavenging() {
        let Some(mut assets) = assets(ShardKind::Surface) else {
            return;
        };
        Arc::get_mut(&mut assets).unwrap().mix = vec![Scenario::OwS2ForageScavenge];
        let mut env = RealLuaEnv::new(assets, 0).unwrap();
        env.sim
            .host()
            .lua()
            .load(
                r#"
            local s = ...
            local inv = s.player.components.inventory
            local items, lost = {}, nil
            for _,item in pairs(s.loot) do
                if item.prefab == "meat" then lost = item else table.insert(items, item) end
            end
            -- Clear non-equipped bag/overflow stacks so pre-existing partial stacks (e.g. twigs/pigskin)
            -- cannot absorb `items[1]` when testing a genuinely full inventory.
            for i=1,inv.maxslots do
                local cur = inv.itemslots[i]
                if cur then inv:RemoveItemBySlot(i):Remove() end
            end
            local ov = inv:GetOverflowContainer()
            if ov then
                for i=1,ov.numslots do
                    local cur = ov.slots[i]
                    if cur then ov:RemoveItemBySlot(i):Remove() end
                end
            end
            for i=1,inv.maxslots do
                if not inv.itemslots[i] then assert(inv:GiveItem(SpawnPrefab("axe"), i)) end
            end
            if ov then
                for i=1,ov.numslots do
                    if not ov.slots[i] then assert(ov:GiveItem(SpawnPrefab("axe"), i)) end
                end
            end
            inv.ignorefull = true
            assert(not inv:GiveItem(items[1]))
            assert(s.forage == 0)
            inv.ignorefull = false
            inv:DestroyContents()
            lost:Remove()
            for _,item in ipairs(items) do assert(inv:GiveItem(item)) end
            assert(inv:Has("pigskin", 2) and s.forage == 4)
        "#,
            )
            .call::<()>(&env.state)
            .unwrap();
        let result: Outcome = env.outcome.call(&env.state).unwrap();
        assert_eq!(result.10, 1);
        assert!(!env.step(NativeAction::default()).unwrap().1);
    }

    #[test]
    fn only_the_first_pickup_of_natural_loot_earns_reward() {
        let Some(mut assets) = assets(ShardKind::Surface) else {
            return;
        };
        Arc::get_mut(&mut assets).unwrap().mix = vec![Scenario::OwS2ForageScavenge];
        let mut env = RealLuaEnv::new(assets, 0).unwrap();
        let loot = env
            .view()
            .entities
            .iter()
            .position(|e| e.prefab == "pigskin")
            .unwrap();
        let mut labels = vec![0.0; PRIV_DIM];
        let mut actor = env.view().encode_native_v1();
        env.encode(
            &mut actor.obs,
            &mut actor.ids,
            &mut actor.masks,
            Some(&mut labels),
        )
        .unwrap();
        assert_eq!(labels[14], 5.0 / 16.0);
        assert_eq!(labels[16 + loot * 16 + 15], 1.0);
        let id = env.view().entities[loot].guid.0;
        // Remove any pre-existing pigskin clutter stack so `Ents[id]` isn't destroyed by
        // stack-merging before we test dropping and re-picking the exact same entity GUID.
        env.sim
            .host()
            .lua()
            .load(
                r#"
            local inv = ThePlayer.components.inventory
            while true do
                local cur = inv:FindItem(function(i) return i.prefab == "pigskin" end)
                if not cur then break end
                inv:RemoveItem(cur, true):Remove()
            end
        "#,
            )
            .exec()
            .unwrap();
        let transfer: Function = env
            .sim
            .host()
            .lua()
            .load(
                r#"
            return function(id, drop)
                local inv, item = ThePlayer.components.inventory, Ents[id]
                if drop then assert(inv:DropItem(item, true, true)) end
                assert(inv:GiveItem(item))
            end
        "#,
            )
            .eval()
            .unwrap();
        transfer.call::<()>((id, false)).unwrap();
        let (first, done) = env.step(NativeAction::default()).unwrap();
        assert!(first > 0.07 && !done);
        transfer.call::<()>((id, true)).unwrap();
        let (repeat, done) = env.step(NativeAction::default()).unwrap();
        assert!(repeat < 0.0 && !done);
        env.encode(
            &mut actor.obs,
            &mut actor.ids,
            &mut actor.masks,
            Some(&mut labels),
        )
        .unwrap();
        assert_eq!(labels[14], 4.0 / 16.0);
    }

    #[test]
    fn defense_deficit_waits_for_clearance_and_refunds_only_new_minima() {
        let clear = Outcome(
            false, true, 0.0, 0, 0.0, 0.0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0, 150.0, 0, 0.0,
        );
        let mut fighting = clear;
        fighting.1 = false;
        let mut dropped = clear;
        dropped.14 = 1;
        let mut reward = Reward::default();
        let mut step = |outcome, distance, lit| {
            let at_anchor = reward.defense_anchor(TaskMode::DefendOnly, &outcome, distance, lit);
            let (r, done) = reward.update(
                outcome,
                TaskMode::DefendOnly,
                false,
                false,
                at_anchor,
                1.0,
                RewardConfig::default(),
            );
            // Remove only the ordinary step cost.
            (r + 0.001, done)
        };
        assert_eq!(step(fighting, 0.0, true), (0.0, None));
        assert_eq!(step(dropped, 20.0, true), (0.0, None));
        assert_eq!(step(clear, 7.0, true), (-0.5, None));
        for distance in [7.0, 30.0, 7.0] {
            assert_eq!(step(clear, distance, true), (0.0, None));
        }
        assert_eq!(step(clear, 5.0, true), (0.25, None));
        assert_eq!(step(dropped, 2.0, true), (0.0, None));
        assert_eq!(step(fighting, 1.0, true), (0.0, None));
        assert_eq!(step(clear, 15.0, true), (0.0, None));
        assert_eq!(step(clear, 5.0, true), (0.0, None));
        assert_eq!(step(clear, 3.0, false), (0.25, None));
        assert_eq!(step(clear, 8.0, true), (0.0, None));
        assert_eq!(step(clear, 3.0, true), (5.0, Some(TerminalOutcome::Victory)));
    }

    #[test]
    fn defense_deficit_is_capped_and_only_applies_to_live_defenders() {
        let clear = Outcome(
            false, true, 0.0, 0, 0.0, 0.0, 0, 0, 0, 0, 1, 0.0, 0.0, 0.0, 0, 150.0, 0, 0.0,
        );
        let score = |mode, distance, outcome| {
            let mut reward = Reward::default();
            let at_anchor = reward.defense_anchor(mode, &outcome, distance, true);
            reward.update(
                outcome,
                mode,
                true,
                false,
                at_anchor,
                1.0,
                RewardConfig::default(),
            )
        };
        let mut dead = clear;
        dead.0 = true;
        assert_eq!(score(TaskMode::DefendOnly, 50.0, dead), (-3.001, Some(TerminalOutcome::Death)));
        for mode in [TaskMode::FightClear, TaskMode::TargetMobs, TaskMode::ForageSurvive, TaskMode::EvadeEscape] {
            assert_eq!(score(mode, 50.0, clear), score(mode, 0.0, clear));
        }
        let (r, done) = score(TaskMode::DefendOnly, 50.0, clear);
        assert_eq!(done, Some(TerminalOutcome::Timeout));
        assert!((r + 3.001).abs() < 1e-6);
    }

    #[test]
    fn escape_progress_cannot_be_farmed_by_oscillating() {
        let mut reward = Reward::default();
        assert_eq!(reward.escape_progress(28.0), 0.0);
        assert_eq!(reward.escape_progress(12.5), 0.5);
        for distance in [17.5, 12.5, 25.0, 12.5] {
            assert_eq!(reward.escape_progress(distance), 0.0);
        }
        assert_eq!(reward.escape_progress(2.0), 0.5);
        assert_eq!(reward.escape_progress(0.0), 0.0);
    }

    #[test]
    fn blind_weapon_reversals_are_bounded_and_require_a_slot_change() {
        let mut reward = Reward::default();
        let held = Some((Guid(41), true));
        let stowed = Some((Guid(41), false));
        for request in [held, held, None, stowed, Some((Guid(42), true)), held] {
            assert_eq!(reward.blind_reversal_cost(request), 0.0);
        }
        let first = reward.blind_reversal_cost(stowed);
        assert!((first - 2.0 / 41.0).abs() < 1e-6);
        let total = first + (1..1000)
            .map(|i| reward.blind_reversal_cost(if i % 2 == 0 { stowed } else { held }))
            .sum::<f32>();
        assert!((total - 2000.0 / 1040.0).abs() < 1e-5);
        assert_eq!(reward.blind_reversal_cost(None), 0.0);
        assert_eq!(reward.blind_reversal_cost(stowed), 0.0);
    }

    #[test]
    fn forage_lantern_and_spear_in_one_bag_slot_trigger_switch_cost() {
        let Some(mut a) = assets(ShardKind::Caves) else {
            return;
        };
        Arc::get_mut(&mut a).unwrap().mix = vec![Scenario::CvS2ForageCaves];
        let mut env = RealLuaEnv::new(a, 0).unwrap();
        let equip = NativeAction {
            verb: crate::NativeVerb::InvEquip as u8,
            arg1: 3,
            ..Default::default()
        };
        let mut changes = 0u32;
        let mut previous = None;
        for _ in 0..20 {
            let held = env.view().inv[0].as_ref().unwrap();
            assert!(matches!(held.prefab.as_str(), "lantern" | "spear"));
            if previous.replace(held.guid).is_some_and(|g| g != held.guid) {
                changes += 1;
            }
            let (_, done) = env.step(equip).unwrap();
            assert!(!done);
            assert_eq!(env.reward.charged_switches, changes.saturating_sub(4));
        }
        assert!(changes > 4);
    }

    #[test]
    fn helmet_swaps_require_the_same_pair_and_ignore_retries_and_replacements() {
        use crate::{ClientInvSlot, EquipSlotKind, NativeVerb};
        let hat = |id, name: &str| ClientInvSlot {
            guid: Guid(id),
            prefab: name.into(),
            equip_slot: EquipSlotKind::Head,
            ..Default::default()
        };
        let pair = |a, b| [None, Some(hat(a, "footballhat")), None, Some(hat(b, "footballhat"))];
        let equip = NativeAction { verb: NativeVerb::InvEquip as u8, arg1: 3, ..Default::default() };
        let wait = NativeAction::default();
        let mut reward = Reward::default();
        let (ab, ba) = (pair(1, 2), pair(2, 1));
        for i in 0..10 {
            let inv = if i % 2 == 0 { &ab } else { &ba };
            assert_eq!(reward.equip_cost(equip, inv, true) > 0.0, i > 4);
            assert_eq!(reward.equip_cost(equip, inv, true), 0.0);
            assert_eq!(reward.equip_cost(wait, inv, true), 0.0);
        }
        assert_eq!(reward.charged_switches, 5);
        for i in 2..12 {
            assert_eq!(reward.equip_cost(equip, &pair(i, i + 1), true), 0.0);
        }
        let mut other = ba.clone();
        other[3] = Some(hat(1, "minerhat"));
        for _ in 0..10 {
            assert_eq!(reward.equip_cost(equip, &ab, true), 0.0);
            assert_eq!(reward.equip_cost(equip, &other, true), 0.0);
        }
        assert_eq!(reward.charged_switches, 5);
    }

    #[test]
    fn hand_light_switches_allow_waits_reset_on_interaction_and_do_not_stack() {
        use crate::{ClientInvSlot, EquipSlotKind, InvSlotKind, NativeVerb};
        let torch = ClientInvSlot {
            prefab: "torch".into(),
            equip_slot: EquipSlotKind::Hands,
            weapon_dmg: 17.0,
            ..Default::default()
        };
        let weapon = ClientInvSlot {
            guid: Guid(42),
            prefab: "spear".into(),
            weapon_dmg: 34.0,
            ..torch.clone()
        };
        let mut held = weapon.clone();
        held.slot_kind = InvSlotKind::Hands;
        let light = [Some(torch.clone()), Some(weapon)];
        let armed = [Some(held), Some(torch)];
        let equip = NativeAction {
            verb: NativeVerb::InvEquip as u8,
            arg1: 1,
            ..Default::default()
        };
        let wait = NativeAction::default();
        let primary = NativeAction { verb: NativeVerb::WorldPrimary as u8, ..wait };
        let mut reward = Reward::default();
        for _ in 0..2 {
            for inv in [&light, &armed, &light, &armed, &light] {
                assert_eq!(reward.equip_cost(equip, inv, true), 0.0);
            }
            assert_eq!(reward.equip_cost(primary, &light, true), 0.0);
        }
        let mut total = 0.0;
        for i in 0..1005 {
            let inv = if i % 2 == 0 { &light } else { &armed };
            let cost = reward.equip_cost(equip, inv, true);
            assert_eq!(cost > 0.0, i > 4);
            total += cost;
            assert_eq!(reward.equip_cost(equip, inv, true), 0.0);
            assert_eq!(reward.equip_cost(wait, inv, true), 0.0);
        }
        assert!((total - 1000.0 / 1040.0).abs() < 1e-5);
        assert_eq!(reward.equip_cost(equip, &light, false), 0.0);
        let unequip = NativeAction { arg1: 0, ..equip };
        assert!((reward.equip_cost(unequip, &armed, false) - 2.0 / 41.0).abs() < 1e-6);
        assert_eq!(reward.charged_switches, 1000);
        for _ in 0..4 {
            assert_eq!(reward.equip_cost(wait, &armed, true), 0.0);
        }
        assert_eq!(reward.equip_cost(equip, &light, true), 0.0);
    }

    #[test]
    fn hands_and_body_clutter_oscillation_triggers_switch_cost() {
        use crate::{ClientInvSlot, EquipSlotKind, NativeVerb};
        let spear = ClientInvSlot {
            guid: Guid(10),
            prefab: "spear".into(),
            equip_slot: EquipSlotKind::Hands,
            weapon_dmg: 34.0,
            ..Default::default()
        };
        let hammer = ClientInvSlot {
            guid: Guid(11),
            prefab: "hammer".into(),
            equip_slot: EquipSlotKind::Hands,
            weapon_dmg: 17.0,
            ..Default::default()
        };
        let sh = [Some(spear.clone()), None, None, Some(hammer.clone())];
        let hs = [Some(hammer), None, None, Some(spear)];
        let equip = NativeAction { verb: NativeVerb::InvEquip as u8, arg1: 3, ..Default::default() };
        let wait = NativeAction::default();
        let primary = NativeAction { verb: NativeVerb::WorldPrimary as u8, ..wait };
        let mut reward = Reward::default();
        // Swapping spear <-> hammer back and forth without attacking pays after 4 free switches.
        for i in 0..10 {
            let inv = if i % 2 == 0 { &sh } else { &hs };
            assert_eq!(reward.equip_cost(equip, inv, true) > 0.0, i > 4);
            assert_eq!(reward.equip_cost(equip, inv, true), 0.0); // RPC retry free
        }
        assert_eq!(reward.charged_switches, 5);
        // Attacking resets the streak (so legitimate cane <-> weapon kiting between hits is free).
        assert_eq!(reward.equip_cost(primary, &sh, true), 0.0);
        assert_eq!(reward.equip_cost(equip, &sh, true), 0.0);
        assert_eq!(reward.equip_cost(equip, &hs, true), 0.0);
        assert_eq!(reward.charged_switches, 5);

        // Body swap oscillation (armorwood <-> backpack) is also penalized after 4 switches.
        let armor = ClientInvSlot {
            guid: Guid(20),
            prefab: "armorwood".into(),
            equip_slot: EquipSlotKind::Body,
            ..Default::default()
        };
        let pack = ClientInvSlot {
            guid: Guid(21),
            prefab: "backpack".into(),
            equip_slot: EquipSlotKind::Body,
            ..Default::default()
        };
        let ab = [None, None, Some(armor.clone()), Some(pack.clone())];
        let ba = [None, None, Some(pack), Some(armor)];
        let mut body_rew = Reward::default();
        for i in 0..10 {
            let inv = if i % 2 == 0 { &ab } else { &ba };
            assert_eq!(body_rew.equip_cost(equip, inv, true) > 0.0, i > 4);
            assert_eq!(body_rew.equip_cost(equip, inv, true), 0.0);
        }
        assert_eq!(body_rew.charged_switches, 5);
    }

    #[test]
    fn guardian_stall_requires_sustained_free_motion_requests() {
        let mut stall = GuardianStall::default();
        let pos = Vec3::ZERO;
        for _ in 0..30 {
            assert_eq!(stall.tick(7, pos, true), 0.0);
        }
        assert_eq!(stall.tick(7, pos, true) + stall.tick(7, pos, true), 0.004);
        for (direction, free) in [(0, true), (7, false), (8, true)] {
            assert_eq!(stall.tick(direction, pos, free), 0.0);
            for _ in 0..30 {
                assert_eq!(stall.tick(7, pos, true), 0.0);
            }
            assert_eq!(stall.tick(7, pos, true), 0.002);
        }
        for i in 0..100 {
            let moving = Vec3::new(1.0 + i as f32 * 0.001, 0.0, 0.0);
            assert_eq!(stall.tick(7, moving, true), 0.0);
        }
        for _ in 0..150 {
            assert!(stall.tick(7, pos, true) <= 0.002);
        }
        assert_eq!(stall.tick(7, pos, true), 0.004);
        assert_eq!(stall.tick(0, pos, true), 0.0);
        for _ in 0..7000 {
            stall.tick(7, pos, true);
        }
        assert_eq!(stall.charged_units, 8000);
        assert_eq!(stall.tick(7, pos, true), 0.0);
    }

    #[test]
    fn guardian_progress_and_first_hits_are_charged_only_once() {
        let mut outcome = Outcome(
            false, false, 0.005, 0, 0.0, 0.0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0, 150.0, 0, 0.995,
        );
        let cfg = RewardConfig {
            guardian: true,
            ..RewardConfig::default()
        };
        let mut reward = Reward::default();
        let mut step = |obs| {
            reward
                .update(obs, TaskMode::FightClear, false, false, true, 0.1, cfg)
                .0
        };
        assert!((step(outcome) - 0.0048).abs() < 1e-6);
        assert_eq!(step(outcome), -0.0002);
        outcome.6 = 1;
        assert!((step(outcome) + 0.1202).abs() < 1e-6);
        assert_eq!(step(outcome), -0.0002);
    }

    #[test]
    fn guardian_cavein_falls_lands_and_clears_on_reset() {
        let Some(mut assets) = assets(ShardKind::Caves) else {
            return;
        };
        Arc::get_mut(&mut assets).unwrap().mix = vec![Scenario::AncientGuardian];
        let mut env = RealLuaEnv::new(assets, 0).unwrap();
        let trigger: Function = env.sim.host().lua().load(r#"
            return function(s)
                local boss = s.mobs[1].ent
                boss:StopBrain()
                boss.components.combat:DropTarget()
                boss:startobstacledrop()
                TheWorld:PushEvent("ms_miniquake", {target=boss, rad=20, num=20, duration=2.5})
            end
        "#).eval().unwrap();
        let counts: Function = env.sim.host().lua().load(r#"
            return function()
                local falling, landed, debris = 0, 0, 0
                for _, obj in pairs(Ents) do
                    if obj.prefab == "ruins_cavein_obstacle" then
                        local _, y = obj.Transform:GetWorldPosition()
                        if y > 0.2 and obj.shadow and obj.shadow:IsValid() then
                            falling = falling + 1
                        elseif y == 0 and obj:HasTag("charge_barrier") and not obj.shadow then
                            landed = landed + 1
                        end
                    elseif obj.shadow and obj.shadow.prefab == "warningshadow" then
                        debris = debris + 1
                    end
                end
                return falling, landed, debris
            end
        "#).eval().unwrap();
        trigger.call::<()>(&env.state).unwrap();
        let mut saw = [false; 3];
        for _ in 0..100 {
            assert!(!env.step(NativeAction::default()).unwrap().1);
            let (air, ground, debris): (i32, i32, i32) = counts.call(()).unwrap();
            saw[0] |= air > 0;
            saw[1] |= ground >= 3;
            saw[2] |= debris > 0;
        }
        assert_eq!(saw, [true; 3]);
        // Saturate Wilson's immediate vicinity with 40 closer landed quake rocks while
        // enabling nightvision (molehat parity) so boss, 4 pillars, and landed cavein
        // obstacles are all client-visible. Overflow selection MUST retain the live
        // boss and up to 8 native `charge_barrier` entities (4 pillars + landed obstacles).
        let (boss_guid, pillar_count, landed_obs_count): (u32, usize, usize) = env
            .sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                local p = s.player
                local boss = s.mobs[1].ent
                p.components.playervision:PushForcedNightVision("quake_overflow_test", 1)
                local px, _, pz = p.Transform:GetWorldPosition()
                for i = 1, 40 do
                    local r = SpawnPrefab("rocks")
                    local ang = (i - 1) * (math.pi * 2 / 40)
                    local dist = 1.2 + (i % 5) * 0.25
                    r.Transform:SetPosition(px + math.cos(ang) * dist, 0, pz + math.sin(ang) * dist)
                    if r.components.inventoryitem then
                        r.components.inventoryitem.canbepickedup = true
                    end
                end
                local pillars, obstacles = 0, 0
                for _, obj in pairs(Ents) do
                    if obj.prefab == "pillar_ruins" then
                        assert(obj:HasTag("charge_barrier"), "pillar_ruins missing charge_barrier tag")
                        pillars = pillars + 1
                    elseif obj.prefab == "ruins_cavein_obstacle" then
                        local _, y = obj.Transform:GetWorldPosition()
                        if y == 0 and not obj.shadow then
                            assert(obj:HasTag("charge_barrier"), "ruins_cavein_obstacle missing charge_barrier tag")
                            obstacles = obstacles + 1
                        end
                    end
                end
                return boss.GUID, pillars, obstacles
                "#,
            )
            .call(&env.state)
            .unwrap();
        assert_eq!(pillar_count, 4);
        assert!(landed_obs_count >= 3);
        assert!(!env.step(NativeAction::default()).unwrap().1);
        let view = env.view();
        assert_eq!(view.entities.len(), crate::NATIVE_V1_MAX_ENT_SLOTS);
        assert!(
            view.entities.iter().any(|e| e.guid == Guid(boss_guid)),
            "boss must survive 40 closer landed quake rocks via overflow selector"
        );
        let vis_pillars = view
            .entities
            .iter()
            .filter(|e| e.prefab == "pillar_ruins")
            .count();
        let vis_obstacles = view
            .entities
            .iter()
            .filter(|e| e.prefab == "ruins_cavein_obstacle")
            .count();
        assert_eq!(
            vis_pillars, 4,
            "all 4 pillar_ruins charge_barriers must survive quake debris saturation"
        );
        assert!(
            vis_obstacles >= landed_obs_count.min(4),
            "expected at least {} ruins_cavein_obstacle barriers, got {vis_obstacles}",
            landed_obs_count.min(4)
        );
        assert!(
            vis_pillars + vis_obstacles <= 8,
            "total charge_barrier budget capped at 8, got {}",
            vis_pillars + vis_obstacles
        );
        assert!(
            view.entities.iter().any(|e| e.prefab == "rocks"),
            "nearest landed rocks representative must still be retained"
        );

        env.sim
            .host()
            .lua()
            .load(r#"ThePlayer.components.playervision:PopForcedNightVision("quake_overflow_test")"#)
            .exec()
            .unwrap();
        trigger.call::<()>(&env.state).unwrap();
        env.reset(Some(193)).unwrap();
        for _ in 0..50 {
            assert!(!env.step(NativeAction::default()).unwrap().1);
            assert_eq!(counts.call::<(i32, i32, i32)>(()).unwrap(), (0, 0, 0));
        }
    }

    #[test]
    fn real_lua_overflow_preserves_trader_aux_alignment() {
        let Some(mut assets) = assets(ShardKind::Surface) else {
            return;
        };
        Arc::get_mut(&mut assets).unwrap().mix = vec![Scenario::OwS1SpiderZeroHit];
        let mut env = RealLuaEnv::new(assets, 0).unwrap();
        let pig_guid: u32 = env
            .sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                local p = s.player
                for _, row in ipairs(s.mobs) do row.ent:Remove() end
                local px, _, pz = p.Transform:GetWorldPosition()
                local meat = SpawnPrefab("meat")
                assert(p.components.inventory:GiveItem(meat))
                for i = 1, 35 do
                    local r = SpawnPrefab("rocks")
                    local ang = (i - 1) * (math.pi * 2 / 35)
                    local dist = 1.2 + (i % 4) * 0.2
                    r.Transform:SetPosition(px + math.cos(ang) * dist, 0, pz + math.sin(ang) * dist)
                end
                local pig = SpawnPrefab("pigman")
                pig.Transform:SetPosition(px + 6.0, 0, pz)
                assert(pig:HasTag("trader"))
                return pig.GUID
                "#,
            )
            .call(&env.state)
            .unwrap();
        env.target_guids.push(Guid(pig_guid));
        let view = env.snapshot().unwrap();
        assert_eq!(view.entities.len(), crate::NATIVE_V1_MAX_ENT_SLOTS);
        let pig_slot = view
            .entities
            .iter()
            .position(|e| e.guid == Guid(pig_guid))
            .expect("designated pigman trader must be rescued from 35 closer rocks");
        let meat_slot = view
            .inv
            .iter()
            .position(|s| s.as_ref().is_some_and(|it| it.prefab == "meat"))
            .expect("Wilson must hold meat");
        let mask_idx = meat_slot * crate::NATIVE_V1_MAX_ENT_SLOTS + pig_slot;
        assert_eq!(
            view.masks.inv_apply_world_mask[mask_idx], 1,
            "EntAuxCaps.is_trader must stay aligned with pigman after overflow selection"
        );
        assert_eq!(
            view.masks
                .inv_apply_world_actions
                .get(&(meat_slot as u8, pig_slot as u8))
                .map(String::as_str),
            Some("GIVE")
        );
    }

    #[test]
    fn real_lua_charlie_hits_exact_count_across_warm_resets_and_auto_reset() {
        let Some(mut assets) = assets(ShardKind::Caves) else {
            return;
        };
        let seed = find_dark_ruins_bailout_seed();
        let cfg = Arc::get_mut(&mut assets).unwrap();
        cfg.mix = vec![Scenario::CvS2EvadeRuinsDisaster];
        cfg.options.seed = seed;
        cfg.options.enable_priv_obs = Some(false);
        let mut env = RealLuaEnv::new(assets.clone(), 0).unwrap();
        let initial_player = env.player;
        assert_eq!(env.last_step_charlie_hits(), 0);

        // 3 consecutive warm-reset episodes reusing the same Wilson entity:
        // each Charlie strike MUST count as exactly 1 (never 2 or 3 from leaked listeners!).
        for episode in 0..3 {
            assert_eq!(env.player, initial_player, "expected reused Wilson on warm reset {episode}");
            env.sim
                .host()
                .lua()
                .load(
                    r#"
                    local s = ...
                    for _, m in ipairs(s.mobs) do m.ent:Remove() end
                    s.player.components.health:SetPercent(1.0)
                    "#,
                )
                .call::<()>(&env.state)
                .unwrap();
            let mut struck_once = false;
            for _ in 0..200 {
                let (_, done) = env.step(NativeAction::default()).unwrap();
                assert!(!done, "nonfatal first Charlie hit should not kill full-HP Wilson");
                let ch = env.last_step_charlie_hits();
                if ch > 0 {
                    assert_eq!(
                        ch, 1,
                        "warm episode {episode}: expected exact 1 Charlie hit per strike, got {ch}"
                    );
                    struck_once = true;
                    break;
                }
            }
            assert!(struck_once, "warm episode {episode}: Charlie never struck");
            // Subsequent quiet step MUST report 0.
            let (_, done_next) = env.step(NativeAction::default()).unwrap();
            assert!(!done_next);
            assert_eq!(env.last_step_charlie_hits(), 0);
            env.reset(Some(seed)).unwrap();
            assert_eq!(env.last_step_charlie_hits(), 0);
        }

        // Lethal Charlie strike triggers automatic reset, yet preserves last_step_charlie_hits == 1
        // and exposes it through dst_pool_step_charlie_hits_ptr with enable_priv_obs=false!
        env.sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                for _, m in ipairs(s.mobs) do m.ent:Remove() end
                s.player.components.inventory:DestroyContents()
                s.player.components.health:SetVal(40)
                "#,
            )
            .call::<()>(&env.state)
            .unwrap();
        let mut died = false;
        for _ in 0..200 {
            let (_, done) = env.step(NativeAction::default()).unwrap();
            if done {
                died = true;
                break;
            }
        }
        assert!(died, "expected lethal Charlie strike");
        assert_eq!(env.last_terminal_outcome(), Some(TerminalOutcome::Death));
        assert_eq!(
            env.last_step_charlie_hits(),
            1,
            "terminal Charlie hit must survive automatic reset"
        );
        #[cfg(unix)]
        {
            let pool = crate::MpSimPool::encoded_fixture(&assets.options, &env);
            let handle = crate::DstPoolHandle::from_fixture(pool);
            unsafe {
                assert!(crate::dst_pool_priv_ptr(&handle).is_null());
                let ptr = crate::dst_pool_step_charlie_hits_ptr(&handle);
                assert!(!ptr.is_null());
                assert_eq!(*ptr, 1);
            }
        }
        // First step of the new auto-reset episode counts only new events (0).
        let (_, done_after) = env.step(NativeAction::default()).unwrap();
        assert!(!done_after);
        assert_eq!(env.last_step_charlie_hits(), 0);
    }

    #[test]
    fn guardian_world_has_live_charge_barriers_and_destructible_walls() {
        let Some(mut assets) = assets(ShardKind::Caves) else {
            return;
        };
        Arc::get_mut(&mut assets).unwrap().mix = vec![Scenario::AncientGuardian];
        let env = RealLuaEnv::new(assets, 0).unwrap();
        assert_eq!(env.guardian_room_id, Some("a".repeat(64)));
        env.sim.host().lua().load(r#"
            local s = ...
            local boss = s.mobs[1].ent
            assert(boss.spawnlocation.x == 2 and boss.spawnlocation.z == 2)
            assert(TheWorld.Map:CanPointHaveQuaker(2, 0, 2))
            local walls, broken, pillars, wall = 0, 0, 0
            local found = false
            for _, obj in pairs(Ents) do
                assert(obj.prefab ~= "rabbithouse")
                if obj.prefab == "pillar_ruins" then
                    local x, _, z = obj.Transform:GetWorldPosition()
                    found = found or (x == -11.25 and z == 11)
                    assert(obj:HasTag("charge_barrier"))
                    pillars = pillars + 1
                elseif obj.prefab == "wall_ruins" then
                    walls, wall = walls + 1, obj
                elseif obj.prefab == "brokenwall_ruins" then
                    broken = broken + 1
                end
            end
            assert(found and pillars == 4 and walls == 7 and broken == 6,
                string.format("found %d pillars, %d intact, %d broken", pillars, walls, broken))
            -- The wall's onfinish loads collapse_small via structure_collapse_fx.
            wall.components.workable:Destroy(boss)
            assert(not wall:IsValid() or not wall.components.workable:CanBeWorked())
        "#).call::<()>(&env.state).unwrap();
    }

    #[test]
    fn guardian_counters_require_a_clean_strike_after_a_resolved_miss() {
        let Some(mut assets) = assets(ShardKind::Caves) else {
            return;
        };
        Arc::get_mut(&mut assets).unwrap().mix = vec![Scenario::AncientGuardian];
        let env = RealLuaEnv::new(assets, 0).unwrap();
        env.sim
            .host()
            .lua()
            .load(
                r#"
                local s, outcome = ...
                local p, boss = s.player, s.mobs[1].ent
                local function miss()
                    boss:PushEvent("onmissother", {target=p})
                    s.counter.start = GetTime() - 2.1
                end
                local function strike(amount)
                    boss:PushEvent("attacked", {attacker=p, damageresolved=amount})
                end
                local function check(expected)
                    local _, _, credit = outcome(s)
                    assert(math.abs(credit - 4*s.damage - expected) < 0.00001, credit)
                end
                boss:PushEvent("onmissother", {})
                strike(50)
                check(0)
                miss()
                check(0)
                strike(0)
                strike(50)
                strike(50)
                check(0.25)
                check(0.25)
                strike(50)
                check(0.25)
                miss()
                strike(70)
                s.hurt = s.hurt + 1
                check(0.25)
                miss()
                boss:PushEvent("onhitother", {target=p})
                strike(50)
                check(0.25)
                miss()
                s.counter.start = GetTime() - 3.1
                strike(50)
                check(0.25)
                boss:PushEvent("collision_stun", {light_stun=true})
                assert(s.counter.start < GetTime() - 3)
                boss:PushEvent("collision_stun", {})
                assert(s.counter.start == GetTime())
                s.counter.start = GetTime() - 2.1
                strike(100)
                check(0.55)
                "#,
            )
            .call::<()>((&env.state, &env.outcome))
            .unwrap();
    }

    #[test]
    fn healing_cannot_refund_more_than_a_fifth_of_damage() {
        let outcome = Outcome(
            false, false, 0.0, 0, 10.0, 100.0, 0, 0, 0, 0, 1, 0.0, 0.0, 0.0, 0, 150.0, 0, 1.0,
        );
        let mut reward = Reward::default();
        let (r, done) = reward.update(
            outcome,
            TaskMode::FightClear,
            false,
            false,
            true,
            0.0,
            RewardConfig::default(),
        );
        assert!(r < 0.0 && done.is_none());
        assert!((r + 8.5 / 50.0 + 0.001).abs() < 1e-6);
        assert_eq!(
            reward.update(
                outcome,
                TaskMode::FightClear,
                false,
                false,
                true,
                0.0,
                RewardConfig::default(),
            ),
            (-0.001, None)
        );
    }

    #[test]
    fn falling_into_cave_void_teleports_without_nil_physics_error() {
        let Some(mut assets) = assets(ShardKind::Caves) else {
            return;
        };
        Arc::get_mut(&mut assets).unwrap().mix = vec![Scenario::CvS2RuinsClockworkPair];
        let mut env = RealLuaEnv::new(assets, 0).unwrap();
        env.reset(Some(11)).unwrap();
        let original = env.sim.player_guid().unwrap();
        // Advance 1 step so Drownable's DoTaskInTime(0) sets `enabled = true`.
        assert!(!env.step(NativeAction::default()).unwrap().1);
        env.sim
            .host()
            .lua()
            .load(
                r#"
                TheWorld.Map:SetTile(0, 0, WORLD_TILES.INVALID)
                local vx, _, vz = TheWorld.Map:GetTileCenterPoint(0, 0)
                ThePlayer.Physics:Teleport(vx, 0, vz)
                assert(ThePlayer.components.drownable:ShouldFallInVoid(), "expected void tile")
                ThePlayer:PushEvent("onfallinvoid")
            "#,
            )
            .exec()
            .unwrap();
        let mut entered_fall = false;
        let mut returned_to_land = false;
        for _ in 0..100 {
            let (_r, done) = env.step(NativeAction::default()).unwrap();
            assert!(!done, "episode ended during void recovery");
            assert_eq!(env.sim.player_guid(), Some(original));
            let (in_fall, px, pz): (bool, f32, f32) = env
                .sim
                .host()
                .lua()
                .load(
                    r#"
                    local x, _, z = ThePlayer.Transform:GetWorldPosition()
                    local st = ThePlayer.sg and ThePlayer.sg.currentstate and ThePlayer.sg.currentstate.name or ""
                    local f = st == "abyss_fall" or st == "abyss_drop" or (ThePlayer.sg ~= nil and ThePlayer.sg:HasStateTag("falling"))
                    assert(not ThePlayer:HasTag("playerghost") and ThePlayer.components.health.currenthealth > 0)
                    return f, x, z
                "#,
                )
                .eval()
                .unwrap();
            entered_fall |= in_fall;
            if entered_fall && px.hypot(pz) < 25.0 {
                let state = env.sim.host().state().borrow();
                assert!(state.map.is_passable_at_point(px, 0.0, pz, false));
                assert!(state.map.is_above_ground_at_point(px, 0.0, pz, false));
                returned_to_land = true;
                break;
            }
        }
        assert!(
            entered_fall,
            "expected Wilson to enter abyss_fall over void"
        );
        assert!(
            returned_to_land,
            "expected Drownable:Teleport() to return Wilson onto arena ground"
        );
        env.reset(Some(12)).unwrap();
        env.step(NativeAction::default()).unwrap();
        check(&env);
    }

    #[test]
    fn crisis_switch_flips_mode_to_evade_escape_mid_episode() {
        let Some(mut assets) = assets(ShardKind::Surface) else {
            return;
        };
        // Find a seed for OwS2EvadeOverwhelmed that starts in FightClear with a crisis switch.
        let mut chosen = None;
        for seed in 1u64..500 {
            let mut rng = DeterministicRng::seed_from_u64(seed);
            let _ = pick(&mut rng, 1);
            let plan = EpisodePlan::sample(Scenario::OwS2EvadeOverwhelmed, ShardKind::Surface, &mut rng);
            if plan.mode == TaskMode::FightClear && plan.crisis_switch.is_some() {
                chosen = Some(seed);
                break;
            }
        }
        let seed = chosen.expect("expected crisis switch seed");
        let cfg = Arc::get_mut(&mut assets).unwrap();
        cfg.mix = vec![Scenario::OwS2EvadeOverwhelmed];
        cfg.options.seed = seed;
        let mut env = RealLuaEnv::new(assets, 0).unwrap();
        assert_eq!(env.task.mode, TaskMode::FightClear);
        assert!(env.crisis_switch.is_some());
        // Drop HP below trigger threshold -> immediately flips to EvadeEscape!
        env.sim
            .host()
            .lua()
            .load("ThePlayer.components.health:SetCurrentHealth(35)")
            .exec()
            .unwrap();
        let (_, done) = env.step(NativeAction::default()).unwrap();
        assert!(!done);
        assert_eq!(env.task.mode, TaskMode::EvadeEscape);
        assert!(env.task.waypoint.is_some());
        assert!(env.state.get::<bool>("evade_mode").unwrap());
        assert_eq!(env.view().player.task.mode, TaskMode::EvadeEscape);
    }

    #[test]
    fn bank_archetypes_cover_both_shards_without_crossing_biomes() {
        use Scenario::*;
        let accepted = |s: Scenario| {
            (0..=u8::MAX)
                .filter(|&id| s.accepts_archetype(id))
                .collect::<Vec<_>>()
        };
        for &s in BASE.iter().chain(OVERWORLD).chain(CAVES) {
            let ids = accepted(s);
            if s == AncientGuardian {
                assert!(ids.is_empty(), "generic habitat accepted for Guardian");
                continue;
            }
            assert!(!ids.is_empty(), "{s:?}");
            for id in ids {
                assert!(id <= 14, "{s:?} accepted unknown archetype {id}");
                assert_eq!(id >= 9, s.shard() == ShardKind::Caves, "{s:?} {id}");
            }
        }
        assert_eq!(accepted(OwS1HoundTypes), (0..=8).collect::<Vec<_>>());
        assert_eq!(accepted(CvS2DarkLightStress), (9..=14).collect::<Vec<_>>());
        assert_eq!(accepted(OwS1Marotter), [1]);
        assert_eq!(accepted(OwS2MarotterCoastPair), [1]);
        assert_eq!(accepted(OwS2BeefaloHerdSplit), [5]);
        assert_eq!(accepted(OwS2SwampTentacleHazard), [6]);
        assert_eq!(accepted(OwS2SpiderDenT3), [8]);
        assert_eq!(accepted(CvS1Mushgnome), [10]);
        assert_eq!(accepted(CvS1CaveSpiders), [11]);
        assert_eq!(accepted(CvS2CaveSpiderCorridor), [11]);
        assert_eq!(accepted(CvS2SlurperShadow), [12]);
        assert_eq!(accepted(CvS2RuinsClockworkPair), [13]);
        assert_eq!(accepted(CvS2BunnymanMeatAvoid), [14]);
    }

    #[test]
    fn local_bank_archetypes_cover_full_rosters_and_packed_lanes() {
        let Some(base) = assets(ShardKind::Surface) else {
            return;
        };
        for split in ["train.bin", "val.bin"] {
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../../../.local/combat_arenas")
                .join(split);
            if !path.exists() {
                eprintln!("skipping local arena check without {split}");
                continue;
            }
            let mut options = PoolOptions {
                real_lua: true,
                num_envs: 3,
                arena_bank_path: Some(path.to_string_lossy().into_owned()),
                ..Default::default()
            };
            for (shard, roster) in [("overworld", OVERWORLD), ("caves", CAVES)] {
                options.shard = Some(shard.into());
                let assets = RealLuaAssets::new(options.clone(), base.scripts.clone()).unwrap();
                assert_eq!(assets.arena_indices.len(), roster.len());
                for s in roster {
                    assert!(!assets.arena_indices[s].is_empty(), "{split} {s:?}");
                }
            }
            options.lane_scenarios = Some(vec![
                "cv_s2_ruins_clockwork_pair".into(),
                "cv_s1_bunnyman_solo".into(),
                "cv_s1_bunnyman_solo".into(),
            ]);
            let assets = RealLuaAssets::new(options, base.scripts.clone()).unwrap();
            let bank = assets.bank.as_ref().unwrap();
            let ids = |s: Scenario| {
                assets.arena_indices[&s]
                    .iter()
                    .map(|&i| bank.arenas[i].archetype)
                    .collect::<std::collections::BTreeSet<_>>()
            };
            assert_eq!(ids(Scenario::CvS2RuinsClockworkPair), [13].into());
            assert_eq!(ids(Scenario::CvS1BunnymanSolo), [14].into());
        }
    }

    #[test]
    fn mob_modifiers_and_archetype_bucketing_work_end_to_end() {
        // Verify werepig, charged_goat, shadow_monkey, and walking cane in T2+ kits.
        let Some(mut ow_assets) = assets(ShardKind::Surface) else {
            return;
        };
        let mut saw_werepig = false;
        let mut saw_charged_goat = false;
        let mut saw_cane = false;
        Arc::get_mut(&mut ow_assets).unwrap().mix = vec![Scenario::OwS1PigWerepig];
        let mut env = RealLuaEnv::new(ow_assets, 0).unwrap();
        for seed in 1u64..40 {
            env.reset(Some(seed)).unwrap();
            let is_were: bool = env
                .sim
                .host()
                .lua()
                .load(
                    r#"
                    local s = ...
                    local m = s.mobs[1].ent
                    return m.components.werebeast ~= nil and m.components.werebeast:IsInWereState()
                "#,
                )
                .call(&env.state)
                .unwrap();
            saw_werepig |= is_were;
            saw_cane |= env
                .view()
                .inv
                .iter()
                .flatten()
                .any(|item| item.prefab == "cane");
            if saw_werepig && saw_cane {
                break;
            }
        }
        assert!(saw_werepig, "expected werepig transform in OwS1PigWerepig");
        assert!(saw_cane, "expected walking cane in T2+ draws");

        Arc::get_mut(&mut env.assets).unwrap().mix = vec![Scenario::OwS1Voltgoat];
        for seed in 1u64..40 {
            env.reset(Some(seed)).unwrap();
            let is_charged: bool = env
                .sim
                .host()
                .lua()
                .load("local s = ...; return s.mobs[1].ent:HasTag('charged')")
                .call(&env.state)
                .unwrap();
            if is_charged {
                saw_charged_goat = true;
                break;
            }
        }
        assert!(
            saw_charged_goat,
            "expected charged volt goat in OwS1Voltgoat"
        );

        let Some(mut cv_assets) = assets(ShardKind::Caves) else {
            return;
        };
        Arc::get_mut(&mut cv_assets).unwrap().mix = vec![Scenario::CvS1ShadowMonkeySingle];
        let cv_env = RealLuaEnv::new(cv_assets, 0).unwrap();
        let is_shadow_monkey: bool = cv_env
            .sim
            .host()
            .lua()
            .load("local s = ...; return s.mobs[1].ent:HasTag('nightmare')")
            .call(&cv_env.state)
            .unwrap();
        assert!(
            is_shadow_monkey,
            "expected nightmare shadow monkey in CvS1ShadowMonkeySingle"
        );

        // If local train.bin is present, confirm archetype-matched hydration works cleanly.
        let bank_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../../.local/combat_arenas/train.bin");
        if bank_path.exists() {
            let scripts = cv_env.assets.scripts.clone();
            let cfg = PoolOptions {
                real_lua: true,
                scenario: 1,
                seed: 7,
                num_envs: 1,
                shard: Some("overworld".into()),
                scenario_mix: Some(vec!["ow_s1_marotter".into()]),
                arena_bank_path: Some(bank_path.to_string_lossy().into_owned()),
                rtt_mean_ms: Some(0.0),
                obs_delay_ticks: Some(0),
                enable_priv_obs: Some(true),
                ..Default::default()
            };
            let bank_assets = RealLuaAssets::new(cfg, scripts).unwrap();
            let mut bank_env = RealLuaEnv::new(bank_assets, 0).unwrap();
            assert_eq!(bank_env.archetype, 1, "marotter must pick a coast arena");
            bank_env.step(NativeAction::default()).unwrap();
            check(&bank_env);
        }
    }

    #[test]
    fn evade_escape_accrues_no_offensive_combat_reward() {
        // F-001: Neither initial EvadeEscape nor post-crisis EvadeEscape rewards damage or kills.
        let Some(mut assets) = assets(ShardKind::Surface) else {
            return;
        };
        let mut seed_evade = None;
        for seed in 1u64..200 {
            let mut rng = DeterministicRng::seed_from_u64(seed);
            let _ = pick(&mut rng, 1);
            let plan =
                EpisodePlan::sample(Scenario::OwS2EvadeOverwhelmed, ShardKind::Surface, &mut rng);
            if plan.mode == TaskMode::EvadeEscape {
                seed_evade = Some(seed);
                break;
            }
        }
        let seed = seed_evade.expect("evade seed");
        let cfg = Arc::get_mut(&mut assets).unwrap();
        cfg.mix = vec![Scenario::OwS2EvadeOverwhelmed];
        cfg.options.seed = seed;
        let mut env = RealLuaEnv::new(assets, 0).unwrap();
        assert_eq!(env.task.mode, TaskMode::EvadeEscape);
        env.sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                local m = s.mobs[1].ent
                m:PushEvent("attacked", { attacker = s.player, damageresolved = 50 })
                s.player:PushEvent("killed", { victim = m })
            "#,
            )
            .call::<()>(&env.state)
            .unwrap();
        let (r, done) = env.step(NativeAction::default()).unwrap();
        assert!(!done);
        assert!(r <= 0.0, "EvadeEscape must not award offensive reward, got {r}");
        let dmg: f32 = env.state.get("damage").unwrap();
        let kills: u32 = env.state.get("kills").unwrap();
        assert_eq!(dmg, 0.0);
        assert_eq!(kills, 0);
    }

    #[test]
    fn stand_ground_caves_requires_light_or_nightvision_for_victory() {
        // F-002: DefendOnly in darkness must not declare victory without light or nightvision.
        let Some(mut assets) = assets(ShardKind::Caves) else {
            return;
        };
        Arc::get_mut(&mut assets).unwrap().mix = vec![Scenario::CvS2StandGroundCaves];
        let mut env = RealLuaEnv::new(assets, 0).unwrap();
        assert_eq!(env.task.mode, TaskMode::DefendOnly);
        // Remove props/lights, unequip Wilson's light, and kill all goal attackers at anchor.
        env.sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                for _, fl in ipairs(s.dim_flowers) do if fl:IsValid() then fl:Remove() end end
                for _, f in ipairs(s.fissures) do if f:IsValid() then f:Remove() end end
                local inv = s.player.components.inventory
                for _, slot in pairs({EQUIPSLOTS.HANDS, EQUIPSLOTS.HEAD}) do
                    local it = inv:GetEquippedItem(slot)
                    if it and (it.prefab == "lantern" or it.prefab == "minerhat" or it.prefab == "molehat" or it.prefab == "torch") then
                        inv:Unequip(slot)
                        inv:GiveItem(it)
                    end
                end
                for _, row in ipairs(s.mobs) do
                    if row.goal then row.ent.components.health:Kill() end
                end
            "#,
            )
            .call::<()>(&env.state)
            .unwrap();
        let (_, done_dark) = env.step(NativeAction::default()).unwrap();
        assert!(!done_dark, "StandGround must not win in darkness");
        assert!(env.darkness > 0);
        // Enable nightvision -> immediate Victory at anchor!
        env.sim
            .host()
            .lua()
            .load(r#"ThePlayer.components.playervision:PushForcedNightVision("test", 1)"#)
            .exec()
            .unwrap();
        let (_, done_nv) = env.step(NativeAction::default()).unwrap();
        assert!(done_nv);
        assert_eq!(env.last_terminal_outcome(), Some(TerminalOutcome::Victory));
    }

    #[test]
    fn simultaneous_victory_and_damage_preserves_step_damage_through_auto_reset() {
        // F-003: Nonfatal terminal-step damage must survive auto-reset via step_damage().
        let Some(assets) = assets(ShardKind::Surface) else {
            return;
        };
        let mut env = RealLuaEnv::new(assets.clone(), 0).unwrap();
        env.sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                s.player.components.health:DoDelta(-27)
                for _, row in ipairs(s.mobs) do
                    if row.goal then row.ent.components.health:Kill() end
                end
            "#,
            )
            .call::<()>(&env.state)
            .unwrap();
        let (_, done) = env.step(NativeAction::default()).unwrap();
        assert!(done);
        assert_eq!(env.last_terminal_outcome(), Some(TerminalOutcome::Victory));
        assert!(
            (env.last_step_damage() - 27.0).abs() < 0.5,
            "expected ~27 terminal damage, got {}",
            env.last_step_damage()
        );
        #[cfg(unix)]
        {
            let pool = crate::MpSimPool::encoded_fixture(&assets.options, &env);
            let handle = crate::DstPoolHandle::from_fixture(pool);
            unsafe {
                let d = *crate::dst_pool_step_damage_ptr(&handle);
                assert!((d - 27.0).abs() < 0.5, "C-ABI step_damage={d}");
            }
        }
        env.reset(Some(193)).unwrap();
        assert_eq!(env.last_step_damage(), 0.0);
    }

    #[test]
    fn crisis_switch_clears_delayed_designated_targets() {
        // F-004: TargetMobs -> EvadeEscape switch under obs_delay must clear stale is_designated_target.
        let Some(mut assets) = assets(ShardKind::Surface) else {
            return;
        };
        let mut chosen = None;
        for seed in 1u64..600 {
            let mut rng = DeterministicRng::seed_from_u64(seed);
            let _ = pick(&mut rng, 1);
            let plan =
                EpisodePlan::sample(Scenario::OwS2HoundsWithPigs, ShardKind::Surface, &mut rng);
            if plan.mode == TaskMode::TargetMobs && plan.crisis_switch.is_some() {
                chosen = Some(seed);
                break;
            }
        }
        let seed = chosen.expect("expected TargetMobs crisis seed");
        let cfg = Arc::get_mut(&mut assets).unwrap();
        cfg.mix = vec![Scenario::OwS2HoundsWithPigs];
        cfg.options.seed = seed;
        cfg.options.obs_delay_ticks = Some(4);
        let mut env = RealLuaEnv::new(assets, 0).unwrap();
        assert_eq!(env.task.mode, TaskMode::TargetMobs);
        assert!(env.view().entities.iter().any(|e| e.is_designated_target));
        env.sim
            .host()
            .lua()
            .load("ThePlayer.components.health:SetCurrentHealth(30)")
            .exec()
            .unwrap();
        let (_, done) = env.step(NativeAction::default()).unwrap();
        assert!(!done);
        assert_eq!(env.task.mode, TaskMode::EvadeEscape);
        assert_eq!(env.view().player.task.mode, TaskMode::EvadeEscape);
        assert!(
            env.view().entities.iter().all(|e| !e.is_designated_target),
            "delayed observation retained stale is_designated_target after EvadeEscape switch"
        );
        // Encoding MUST succeed (validates world_primary_mask/verb_mask parity after clearing ATTACK).
        let mut obs = vec![0.0f32; crate::NATIVE_V1_FLAT_OBS_DIM];
        let mut ids = vec![0u32; crate::NATIVE_V1_FLAT_ID_DIM];
        let mut masks = vec![0u8; crate::NATIVE_V1_FLAT_MASK_DIM];
        crate::encode_native_v1_into(env.view(), &mut obs, &mut ids, &mut masks)
            .expect("delayed view masks must remain valid after clearing designated targets");

        // Also test a passive designated beefalo losing designation under obs_delay: both
        // primary_action and world_primary_mask/verb_mask must clear cleanly without breaking encode.
        let Some(mut beef_assets) = self::assets(ShardKind::Surface) else {
            return;
        };
        let bcfg = Arc::get_mut(&mut beef_assets).unwrap();
        bcfg.mix = vec![Scenario::OwS2BeefaloHerdSplit];
        bcfg.options.seed = 42;
        bcfg.options.obs_delay_ticks = Some(4);
        let mut benv = RealLuaEnv::new(beef_assets, 0).unwrap();
        assert!(
            benv.view().entities.iter().any(|e| e.prefab == "beefalo" && e.is_designated_target && e.primary_action.as_deref() == Some("ATTACK")),
            "expected designated passive beefalo with ATTACK before clearing"
        );
        benv.target_guids.clear();
        let (_, bdone) = benv.step(NativeAction::default()).unwrap();
        assert!(!bdone);
        for (slot, ent) in benv.view().entities.iter().enumerate() {
            if ent.prefab == "beefalo" && !ent.is_hostile && !ent.is_aggroed {
                assert_ne!(ent.primary_action.as_deref(), Some("ATTACK"));
                assert_eq!(
                    benv.view().masks.world_primary_mask[slot], 0,
                    "world_primary_mask must clear when delayed passive ATTACK is removed"
                );
            }
        }
        crate::encode_native_v1_into(benv.view(), &mut obs, &mut ids, &mut masks)
            .expect("delayed passive beefalo view must pass validate_native_masks after clearing ATTACK");
    }

    #[test]
    fn partial_coldness_forces_clean_respawn_matching_cold_start() {
        // F-005: Partial freezable coldness from icehound must not leak across warm reset.
        let Some(assets) = assets(ShardKind::Surface) else {
            return;
        };
        let mut env = RealLuaEnv::new(assets, 0).unwrap();
        let original = env.player;
        env.sim
            .host()
            .lua()
            .load("ThePlayer.components.freezable:AddColdness(1.5)")
            .exec()
            .unwrap();
        let cold_before: f32 = env
            .sim
            .host()
            .lua()
            .load("return ThePlayer.components.freezable.coldness")
            .eval()
            .unwrap();
        assert!(cold_before > 0.0);
        env.reset(Some(193)).unwrap();
        assert_ne!(
            env.player, original,
            "partially chilled player must not be warm-reused"
        );
        let cold_after: f32 = env
            .sim
            .host()
            .lua()
            .load("return ThePlayer.components.freezable.coldness")
            .eval()
            .unwrap();
        assert_eq!(cold_after, 0.0);
    }

    #[test]
    fn wormlight_glow_forces_clean_respawn_and_allows_eating_again_next_episode() {
        // Eating a wormlight attaches `ThePlayer.wormlight` (spell + wormlight_light_fx).
        // Warm-reusing the player while clear() sweeps the spell/fx leaves a dangling
        // `ThePlayer.wormlight` whose retired fx netvars crash `wormlight.lua:346` on
        // the next wormlight eaten.
        let Some(assets) = assets(ShardKind::Caves) else {
            return;
        };
        let mut env = RealLuaEnv::new(assets, 0).unwrap();
        let original = env.player;
        env.sim
            .host()
            .lua()
            .load(
                r#"
                local berry = SpawnPrefab("wormlight")
                assert(ThePlayer.components.eater:Eat(berry), "Wilson must eat wormlight")
                assert(ThePlayer.wormlight ~= nil and ThePlayer.wormlight:IsValid(), "wormlight spell must attach")
                "#,
            )
            .exec()
            .unwrap();
        for _ in 0..5 {
            env.sim.step_tick().unwrap();
        }
        env.reset(Some(197)).unwrap();
        assert_ne!(
            env.player, original,
            "wormlight-glowing player must not be warm-reused across episodes"
        );
        let has_wormlight_after: bool = env
            .sim
            .host()
            .lua()
            .load("return ThePlayer.wormlight ~= nil")
            .eval()
            .unwrap();
        assert!(
            !has_wormlight_after,
            "freshly respawned player must have no lingering wormlight spell"
        );

        // Eating both wormlight and wormlight_lesser in the new episode must succeed cleanly.
        env.sim
            .host()
            .lua()
            .load(
                r#"
                local b1 = SpawnPrefab("wormlight")
                assert(ThePlayer.components.eater:Eat(b1), "Wilson must eat wormlight in next episode")
                local b2 = SpawnPrefab("wormlight_lesser")
                assert(ThePlayer.components.eater:Eat(b2), "Wilson must eat wormlight_lesser in next episode")
                "#,
            )
            .exec()
            .unwrap();
        for _ in 0..10 {
            env.sim.step_tick().unwrap();
        }
    }

    #[test]
    fn active_debuff_and_pin_force_clean_respawn_while_clean_player_reuses() {
        // Independent regression coverage for the debuffable and pinnable warm-reset guards,
        // paired with an unaffected control proving warm player reuse still fires otherwise.
        let Some(assets) = assets(ShardKind::Caves) else {
            return;
        };
        let mut env = RealLuaEnv::new(assets, 0).unwrap();

        // 1. Unaffected control: healthy player with no wormlight/debuff/pin retains its GUID.
        let control_guid = env.player;
        env.reset(Some(193)).unwrap();
        assert_eq!(
            env.player, control_guid,
            "clean player must be warm-reused when no reset guard trips"
        );

        // 2. Active debuff only: must force a clean respawn and leave debuffs empty.
        let before_debuff = env.player;
        let (has_debuff_before, has_wl_before, stuck_before): (bool, bool, bool) = env
            .sim
            .host()
            .lua()
            .load(
                r#"
                local d = ThePlayer.components.debuffable:AddDebuff("healthregenbuff", "healthregenbuff")
                assert(d ~= nil and d:IsValid(), "healthregenbuff must attach")
                return next(ThePlayer.components.debuffable.debuffs) ~= nil,
                       ThePlayer.wormlight ~= nil,
                       ThePlayer.components.pinnable:IsStuck()
                "#,
            )
            .eval()
            .unwrap();
        assert!(has_debuff_before && !has_wl_before && !stuck_before);
        env.reset(Some(193)).unwrap();
        assert_ne!(
            env.player, before_debuff,
            "player with active debuff must not be warm-reused"
        );
        let has_debuff_after: bool = env
            .sim
            .host()
            .lua()
            .load("return next(ThePlayer.components.debuffable.debuffs) ~= nil")
            .eval()
            .unwrap();
        assert!(!has_debuff_after, "respawned player must have empty debuffs");

        // 3. Stuck/pinned only: must force a clean respawn and clear IsStuck().
        let before_pin = env.player;
        let (has_debuff_p, has_wl_p, stuck_p): (bool, bool, bool) = env
            .sim
            .host()
            .lua()
            .load(
                r#"
                ThePlayer.components.pinnable:Stick(nil, nil)
                return next(ThePlayer.components.debuffable.debuffs) ~= nil,
                       ThePlayer.wormlight ~= nil,
                       ThePlayer.components.pinnable:IsStuck()
                "#,
            )
            .eval()
            .unwrap();
        assert!(!has_debuff_p && !has_wl_p && stuck_p);
        env.reset(Some(193)).unwrap();
        assert_ne!(
            env.player, before_pin,
            "pinned player must not be warm-reused"
        );
        let stuck_after: bool = env
            .sim
            .host()
            .lua()
            .load("return ThePlayer.components.pinnable:IsStuck()")
            .eval()
            .unwrap();
        assert!(!stuck_after, "respawned player must not be stuck");
    }

    #[test]
    fn hot_mobs_and_mushgnome_immediate_spore_spray_and_hazard_obs() {
        // Newly spawned mobs must start with combat cooldown cleared (matching real DST worlds
        // where GetTime() >> min_attack_period) on both Episode 0 and warm resets.
        // In particular, a hostile Mushgnome must spray its 12-spore ring immediately instead of
        // waiting out its 8s MUSHGNOME_ATTACK_PERIOD, and every visible spore_moon must expose
        // hazard + 3.0u blast radius + attacking state during rumble/explode.
        let Some(base_assets) = assets(ShardKind::Caves) else {
            return;
        };
        let mut cfg = base_assets.options.clone();
        cfg.shard = Some("caves".into());
        cfg.scenario_mix = Some(vec!["cv_s1_mushgnome".into()]);
        let mush_assets = RealLuaAssets::new(cfg, base_assets.scripts.clone()).unwrap();

        // Find a seed where cv_s1_mushgnome spawns hostile (50% of seeds).
        let mut env = RealLuaEnv::new(mush_assets, 0).unwrap();
        let mut hostile_seed = None;
        for seed in 100..140u64 {
            env.reset(Some(seed)).unwrap();
            let is_hostile: bool = env
                .sim
                .host()
                .lua()
                .load(
                    r#"
                    local s = ...
                    local m = s.mobs[1] and s.mobs[1].ent
                    return m ~= nil and m.components.combat ~= nil and m.components.combat.target == s.player
                    "#,
                )
                .call(&env.state)
                .unwrap();
            if is_hostile {
                hostile_seed = Some(seed);
                break;
            }
        }
        let hostile_seed = hostile_seed.expect("expected a hostile cv_s1_mushgnome seed");

        // Verify hot spawn on BOTH a fresh cold VM (Episode 0, GetTime() == 0) and a genuinely
        // advanced warm VM (GetTime() > 8.0s, past MUSHGNOME_ATTACK_PERIOD), plus a delayed spawn
        // inside the initial cooldown window (delay_ticks = 30 -> GetTime() == 1.0s < 8.0s).
        let mut cold_cfg = env.assets.options.clone();
        cold_cfg.seed = hostile_seed;
        let cold_assets = RealLuaAssets::new(cold_cfg, env.assets.scripts.clone()).unwrap();
        let mut cold_env = RealLuaEnv::new(cold_assets, 0).unwrap();

        // Advance `env` past 8.0s before resetting to `hostile_seed` so the warm-reset check runs
        // at advanced Lua clock time (F-003).
        for _ in 0..130 {
            env.step(NativeAction::default()).unwrap();
        }
        let warm_t_before: f64 = env.sim.host().lua().load("return GetTime()").eval().unwrap();
        assert!(
            warm_t_before > 8.0,
            "warm VM clock must exceed MUSHGNOME_ATTACK_PERIOD (8s), got {warm_t_before}"
        );
        env.reset(Some(hostile_seed)).unwrap();
        let warm_t_after: f64 = env.sim.host().lua().load("return GetTime()").eval().unwrap();
        assert!(
            warm_t_after > 8.0,
            "warm reset must retain advanced Lua clock (> 8s), got {warm_t_after}"
        );

        for (label, cur) in [("cold_ep0", &mut cold_env), ("warm_reset", &mut env)] {
            let (in_cd, has_target): (bool, bool) = cur
                .sim
                .host()
                .lua()
                .load(
                    r#"
                    local s = ...
                    local m = s.mobs[1].ent
                    return m.components.combat:InCooldown(), m.components.combat.target == s.player
                    "#,
                )
                .call(&cur.state)
                .unwrap();
            assert!(has_target, "{label}: mushgnome must target Wilson");
            assert!(
                !in_cd,
                "{label}: newly spawned mushgnome must be hot (InCooldown == false)"
            );
        }

        // Delayed spawn inside the initial 8.0s cooldown window on a fresh cold VM (F-003).
        let mut delayed_cfg = env.assets.options.clone();
        delayed_cfg.seed = hostile_seed;
        let delayed_assets = RealLuaAssets::new(delayed_cfg, env.assets.scripts.clone()).unwrap();
        let mut delayed_env = RealLuaEnv::new(delayed_assets, 0).unwrap();
        delayed_env
            .sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                s.pending = s.pending + 1
                s.plan.mobs[#s.plan.mobs + 1] = { "mushgnome", 10.0, 0.0, "hostile", false, false, "none", 30 }
                "#,
            )
            .call::<()>(&delayed_env.state)
            .unwrap();
        for _ in 0..16 {
            delayed_env.step(NativeAction::default()).unwrap();
        }
        let (delayed_t, delayed_spawned, delayed_in_cd): (f64, bool, bool) = delayed_env
            .sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                local m = s.mobs[2] and s.mobs[2].ent
                return GetTime(), m ~= nil and m:IsValid(), m ~= nil and m.components.combat:InCooldown()
                "#,
            )
            .call(&delayed_env.state)
            .unwrap();
        assert!(
            delayed_t > 0.5 && delayed_t < 8.0,
            "delayed spawn must execute inside the initial 8s cooldown window, got t={delayed_t}"
        );
        assert!(delayed_spawned, "delayed mushgnome must spawn at tick 30");
        assert!(
            !delayed_in_cd,
            "delayed mob spawned while GetTime() < min_attack_period must still start hot"
        );

        // Require the hot spray within 4s. Each launched spore then takes
        // 50 native ticks in cough_out before it can enter idle_flight_loop.
        // Anchor the 50-tick launch window to when the spray ring appears so an
        // early single passive `periodicspawner` spore at t~2s cannot cut off
        // the 12-spore attack spray mid-timeline.
        const SPRAY_DEADLINE: usize = 4 * 15;
        const LAUNCH_STEPS: usize = 50 / 2;
        let mut ring_step = None;
        let mut saw_spore_ring = false;
        let mut tracked_spore_guid = None;
        for step in 1..=SPRAY_DEADLINE + LAUNCH_STEPS {
            cold_env.step(NativeAction::default()).unwrap();
            let spores: Vec<_> = cold_env
                .view()
                .entities
                .iter()
                .filter(|e| e.prefab == "spore_moon")
                .collect();
            for sp in &spores {
                assert!(
                    sp.is_hazard_or_web,
                    "spore_moon must be flagged is_hazard_or_web"
                );
                assert!(
                    (sp.effect_radius - 3.0).abs() < 1e-3,
                    "spore_moon effect_radius must match MOONSPORE_ATTACK_RANGE (3.0), got {}",
                    sp.effect_radius
                );
            }
            if spores.len() >= 10 {
                saw_spore_ring = true;
                ring_step.get_or_insert(step);
            }
            assert!(
                step < SPRAY_DEADLINE || saw_spore_ring,
                "hot hostile mushgnome must spray >= 10 spore_moons within 4s"
            );
            if saw_spore_ring {
                if let Some(idle_sp) = spores.iter().find(|sp| sp.anim == "idle_flight_loop") {
                    assert!(
                        !idle_sp.attacking,
                        "idle spore_moon must not be flagged attacking before proximity arming"
                    );
                    tracked_spore_guid = Some(idle_sp.guid);
                    break;
                }
            }
            if ring_step.is_some_and(|first| step >= first + LAUNCH_STEPS) {
                break;
            }
        }
        let tracked_guid = tracked_spore_guid
            .expect("expected an idle_flight_loop spore_moon within 50 ticks of the first launch");

        // Move Wilson right onto the tracked spore_moon and verify (F-004):
        // 1. Standing inside its 3.0u blast circle zeroes web8 hazard clearance.
        // 2. It transitions through `rumble` (attacking=true) STRICTLY BEFORE damage lands.
        // 3. It transitions through `explode` (attacking=true) and damages Wilson.
        let hp_before = cold_env.view().player.hp;
        cold_env
            .sim
            .host()
            .lua()
            .load(
                r#"
                local sg = ...
                local e = Ents[sg]
                assert(e ~= nil and e:IsValid(), "tracked spore_moon must remain valid")
                local x, y, z = e.Transform:GetWorldPosition()
                ThePlayer.Transform:SetPosition(x + 0.5, y, z)
                "#,
            )
            .call::<()>(tracked_guid.0)
            .unwrap();
        let mut saw_zero_hazard_clearance = false;
        let mut saw_rumble_before_damage = false;
        let mut saw_explode_attacking = false;
        let mut took_spore_damage = false;
        for _ in 0..45 {
            cold_env.step(NativeAction::default()).unwrap();
            if cold_env.view().env.web8.iter().all(|&r| r == 0.0) {
                saw_zero_hazard_clearance = true;
            }
            let damaged_now = cold_env.view().player.hp < hp_before - 0.1;
            if let Some(sp) = cold_env
                .view()
                .entities
                .iter()
                .find(|e| e.guid == tracked_guid)
            {
                if sp.anim == "rumble" && sp.attacking && !damaged_now && !took_spore_damage {
                    saw_rumble_before_damage = true;
                }
                if sp.anim == "explode" && sp.attacking {
                    saw_explode_attacking = true;
                }
            }
            if damaged_now {
                took_spore_damage = true;
            }
            if saw_zero_hazard_clearance
                && saw_rumble_before_damage
                && saw_explode_attacking
                && took_spore_damage
            {
                break;
            }
        }
        assert!(
            saw_zero_hazard_clearance,
            "standing inside a spore_moon's 3.0u blast circle must zero web8 hazard clearance"
        );
        assert!(
            saw_rumble_before_damage,
            "tracked spore_moon must advertise anim=rumble & attacking=true strictly before damage lands"
        );
        assert!(
            saw_explode_attacking,
            "tracked spore_moon must advertise anim=explode & attacking=true during detonation"
        );
        assert!(
            took_spore_damage,
            "proximate spore_moon must detonate and damage Wilson (hp stayed {hp_before})"
        );

        // F-001: Den-spawned spiders on a fresh cold Episode 0 night seed must start hot
        // (matching warm-reset spiders after advancing Lua GetTime() > 3.0s).
        let Some(surf_base) = assets(ShardKind::Surface) else {
            return;
        };
        let mut den_cfg = surf_base.options.clone();
        den_cfg.shard = Some("overworld".into());
        den_cfg.scenario_mix = Some(vec!["ow_s1_spider_den_t1".into()]);
        let surf_assets = RealLuaAssets::new(den_cfg, surf_base.scripts.clone()).unwrap();
        let mut den_env = RealLuaEnv::new(surf_assets, 0).unwrap();
        let mut night_seed = None;
        for seed in 1u64..40 {
            den_env.reset(Some(seed)).unwrap();
            let is_night: bool = den_env
                .sim
                .host()
                .lua()
                .load("return TheWorld.state.phase == 'night'")
                .eval()
                .unwrap();
            if is_night {
                night_seed = Some(seed);
                break;
            }
        }
        let night_seed = night_seed.expect("expected a night OwS1SpiderDenT1 seed");

        let mut cold_den_cfg = den_env.assets.options.clone();
        cold_den_cfg.seed = night_seed;
        let cold_den_assets =
            RealLuaAssets::new(cold_den_cfg, den_env.assets.scripts.clone()).unwrap();
        let mut cold_den_env = RealLuaEnv::new(cold_den_assets, 0).unwrap();

        // Advance warm `den_env` past spider's 3s attack period before resetting to `night_seed`.
        for _ in 0..55 {
            den_env.step(NativeAction::default()).unwrap();
        }
        den_env.reset(Some(night_seed)).unwrap();

        for (label, cur) in [("cold_den_ep0", &mut cold_den_env), ("warm_den_reset", &mut den_env)] {
            let (child_count, any_in_cd): (u32, bool) = cur
                .sim
                .host()
                .lua()
                .load(
                    r#"
                    local s = ...
                    local count, in_cd = 0, false
                    for _, row in ipairs(s.mobs) do
                        if row.from_den_child and row.ent:IsValid() then
                            count = count + 1
                            if row.ent.components.combat and row.ent.components.combat:InCooldown() then
                                in_cd = true
                            end
                        end
                    end
                    return count, in_cd
                    "#,
                )
                .call(&cur.state)
                .unwrap();
            assert!(
                child_count > 0,
                "{label}: night T1 den must release spiders on spawn"
            );
            assert!(
                !any_in_cd,
                "{label}: every den-spawned spider must start hot (InCooldown == false)"
            );
        }
    }

    #[test]
    fn nightmarelight_and_fissure_pulse_across_nightmare_phases() {
        // F-006: Both nightmarelight (WatchWorldState) and fissure must change light across phases.
        let Some(mut assets) = assets(ShardKind::Caves) else {
            return;
        };
        let mut seed_light = None;
        let mut seed_fissure = None;
        for seed in 1u64..200 {
            let mut rng = DeterministicRng::seed_from_u64(seed);
            let _ = pick(&mut rng, 1);
            let plan = EpisodePlan::sample(Scenario::CvS2ShadowPair, ShardKind::Caves, &mut rng);
            if plan.ground.contains(&"nightmarelight") && seed_light.is_none() {
                seed_light = Some(seed);
            }
            if plan.ground.contains(&"fissure") && seed_fissure.is_none() {
                seed_fissure = Some(seed);
            }
            if seed_light.is_some() && seed_fissure.is_some() {
                break;
            }
        }
        Arc::get_mut(&mut assets).unwrap().mix = vec![Scenario::CvS2ShadowPair];
        let mut env = RealLuaEnv::new(assets, 0).unwrap();
        for (name, seed) in [
            ("nightmarelight", seed_light.expect("nightmarelight seed")),
            ("fissure", seed_fissure.expect("fissure seed")),
        ] {
            env.reset(Some(seed)).unwrap();
            let read_radius = |env: &RealLuaEnv| -> f32 {
                env.sim
                    .host()
                    .lua()
                    .load("local s = ...; return s.fissures[1].Light:GetRadius()")
                    .call(&env.state)
                    .unwrap()
            };
            // Wild at tick 0 -> lit (radius > 0).
            let r_wild = read_radius(&env);
            assert!(r_wild > 1.0, "{name} expected wild light radius > 1, got {r_wild}");
            // Step past tick 600 (calm phase) + light fade + random 0..2s phase task delay.
            env.sim
                .host()
                .lua()
                .load("local s = ...; for _, m in ipairs(s.mobs) do m.ent:Remove() end")
                .call::<()>(&env.state)
                .unwrap();
            for _ in 0..760 {
                env.tick().unwrap();
            }
            let r_calm = read_radius(&env);
            assert!(
                r_calm < r_wild,
                "{name} did not dim in calm phase (wild={r_wild}, calm={r_calm})"
            );
        }
    }

    #[test]
    fn privileged_impact_frames_match_native_stategraphs() {
        // F-010: Verify catcoon (16), bee (15), molebat (10) report accurate windup countdown.
        let Some(mut ow_assets) = assets(ShardKind::Surface) else {
            return;
        };
        Arc::get_mut(&mut ow_assets).unwrap().mix = vec![Scenario::OwS1CatcoonFrogBee];
        let mut ow_env = RealLuaEnv::new(ow_assets, 0).unwrap();
        for (prefab, expected_frame) in [("catcoon", 16.0f32), ("bee", 15.0f32)] {
            ow_env.reset(Some(77)).unwrap();
            ow_env
                .sim
                .host()
                .lua()
                .load(
                    r#"
                    local s, name = ...
                    for _, row in ipairs(s.mobs) do row.ent:Remove() end
                    local m = SpawnPrefab(name)
                    local px, _, pz = s.player.Transform:GetWorldPosition()
                    m.Transform:SetPosition(px + 2, 0, pz)
                    m.sg:GoToState("attack", s.player)
                "#,
                )
                .call::<()>((&ow_env.state, prefab))
                .unwrap();
            let view = ow_env.snapshot().unwrap();
            let slot = view
                .entities
                .iter()
                .position(|e| e.prefab == prefab)
                .unwrap();
            let mut priv_buf = [0.0f32; PRIV_DIM];
            ow_env
                .critic
                .as_ref()
                .unwrap()
                .write(&ow_env.state, &view, &ow_env.rpc, 0, 1.0, &mut priv_buf)
                .unwrap();
            let windup_norm = priv_buf[16 + slot * 16 + 3];
            let expected_norm = (expected_frame / 30.0) / 2.0;
            assert!(
                (windup_norm - expected_norm).abs() < 1e-3,
                "{prefab}: got windup_norm={windup_norm}, expected {expected_norm}"
            );
        }
        let Some(mut cv_assets) = assets(ShardKind::Caves) else {
            return;
        };
        Arc::get_mut(&mut cv_assets).unwrap().mix = vec![Scenario::CvS1Molebat];
        let mut cv_env = RealLuaEnv::new(cv_assets, 0).unwrap();
        cv_env
            .sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                local m = s.mobs[1].ent
                local px, _, pz = s.player.Transform:GetWorldPosition()
                m.Transform:SetPosition(px + 2, 0, pz)
                m.sg:GoToState("attack", s.player)
            "#,
            )
            .call::<()>(&cv_env.state)
            .unwrap();
        let view = cv_env.snapshot().unwrap();
        let slot = view
            .entities
            .iter()
            .position(|e| e.prefab == "molebat")
            .unwrap();
        let mut priv_buf = [0.0f32; PRIV_DIM];
        cv_env
            .critic
            .as_ref()
            .unwrap()
            .write(&cv_env.state, &view, &cv_env.rpc, 0, 1.0, &mut priv_buf)
            .unwrap();
        let expected_norm = (10.0 / 30.0) / 2.0;
        assert!((priv_buf[16 + slot * 16 + 3] - expected_norm).abs() < 1e-3);

        // F-010: spider_spitter ranged spitter_attack launches at frame 21.
        Arc::get_mut(&mut cv_env.assets).unwrap().mix = vec![Scenario::CvS1CaveSpiders];
        cv_env.reset(Some(77)).unwrap();
        cv_env
            .sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                for _, row in ipairs(s.mobs) do row.ent:Remove() end
                local sp = SpawnPrefab("spider_spitter")
                local px, _, pz = s.player.Transform:GetWorldPosition()
                sp.Transform:SetPosition(px + 6, 0, pz)
                sp.sg:GoToState("spitter_attack", s.player)
            "#,
            )
            .call::<()>(&cv_env.state)
            .unwrap();
        let sp_view = cv_env.snapshot().unwrap();
        let sp_slot = sp_view
            .entities
            .iter()
            .position(|e| e.prefab == "spider_spitter")
            .unwrap();
        let mut sp_priv = [0.0f32; PRIV_DIM];
        cv_env
            .critic
            .as_ref()
            .unwrap()
            .write(&cv_env.state, &sp_view, &cv_env.rpc, 0, 1.0, &mut sp_priv)
            .unwrap();
        let expected_spit = (21.0 / 30.0) / 2.0;
        assert!(
            (sp_priv[16 + sp_slot * 16 + 3] - expected_spit).abs() < 1e-3,
            "spitter_attack windup_norm={}, expected {expected_spit}",
            sp_priv[16 + sp_slot * 16 + 3]
        );
    }

    #[test]
    fn dropperweb_avoid_keeps_spawn_and_objective_clear_with_detour() {
        // F-018: Both Wilson and required loot / escape waypoint stay outside the 5.0u web radius.
        let Some(mut cv_assets) = assets(ShardKind::Caves) else {
            return;
        };
        Arc::get_mut(&mut cv_assets).unwrap().mix = vec![Scenario::CvS2DropperwebAvoid];
        let mut env = RealLuaEnv::new(cv_assets, 0).unwrap();
        let mut saw_evade = false;
        let mut saw_forage = false;
        for seed in 1u64..40 {
            env.reset(Some(seed)).unwrap();
            assert!(!env.view().player.on_web, "seed {seed} started on web");
            let web = env
                .view()
                .entities
                .iter()
                .find(|e| e.prefab == "dropperweb")
                .expect("expected dropperweb");
            let px = env.view().player.x;
            let pz = env.view().player.z;
            let dist_player = (web.x - px).hypot(web.z - pz);
            assert!(
                dist_player > 5.0,
                "seed {seed}: Wilson within web radius ({dist_player}u)"
            );
            let (gx, gz) = if env.task.mode == TaskMode::EvadeEscape {
                saw_evade = true;
                let [x, z] = env.task.waypoint.unwrap();
                (x, z)
            } else {
                saw_forage = true;
                let bulb = env
                    .view()
                    .entities
                    .iter()
                    .find(|e| e.prefab == "lightbulb")
                    .expect("expected lightbulb");
                (bulb.x, bulb.z)
            };
            let dist_goal = (web.x - gx).hypot(web.z - gz);
            assert!(
                dist_goal > 5.0,
                "seed {seed}: objective within web radius ({dist_goal}u)"
            );
            // Confirm the web sits along the direct line between Wilson and the objective.
            let sx = gx - px;
            let sz = gz - pz;
            let seg_len_sq = sx * sx + sz * sz;
            let t = (((web.x - px) * sx + (web.z - pz) * sz) / seg_len_sq.max(1e-6)).clamp(0.0, 1.0);
            let seg_dist = (px + t * sx - web.x).hypot(pz + t * sz - web.z);
            assert!(
                seg_dist < 5.0,
                "seed {seed}: web is not between spawn and objective (seg_dist={seg_dist}u)"
            );
            // Verify a continuous passable 2D grid route from Wilson to objective staying >5.0u from web.
            let st = env.sim.host().state().borrow();
            let step = 0.5f32;
            let start = ((px / step).round() as i32, (pz / step).round() as i32);
            let goal = ((gx / step).round() as i32, (gz / step).round() as i32);
            let mut visited = std::collections::HashSet::new();
            let mut q = std::collections::VecDeque::new();
            visited.insert(start);
            q.push_back(start);
            let mut reached = false;
            while let Some((cx, cz)) = q.pop_front() {
                if (cx - goal.0).abs() <= 1 && (cz - goal.1).abs() <= 1 {
                    reached = true;
                    break;
                }
                for (dx, dz) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                    let nx = cx + dx;
                    let nz = cz + dz;
                    if (nx - start.0).abs() > 60 || (nz - start.1).abs() > 60 || !visited.insert((nx, nz)) {
                        continue;
                    }
                    let wx = nx as f32 * step;
                    let wz = nz as f32 * step;
                    if (wx - web.x).hypot(wz - web.z) > 5.05
                        && st.map.is_passable_at_point(wx, 0.0, wz, false)
                    {
                        q.push_back((nx, nz));
                    }
                }
            }
            assert!(reached, "seed {seed}: no passable web-free route from spawn to objective");
            if saw_evade && saw_forage {
                break;
            }
        }
        assert!(saw_evade && saw_forage);
    }

    #[test]
    fn refuel_credit_requires_strictly_below_50_percent_pre_transfer() {
        // F-019: Pre-transfer fuel >= 50% (even when capped at 100%) earns 0 credit; < 50% earns 1.
        let Some(mut cv_assets) = assets(ShardKind::Caves) else {
            return;
        };
        Arc::get_mut(&mut cv_assets).unwrap().mix = vec![Scenario::CvS1CaveSpiders];
        let env = RealLuaEnv::new(cv_assets, 0).unwrap();
        let (fuels_at_50, fuels_capped_80, fuels_at_49): (u32, u32, u32) = env
            .sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                local inv = s.player.components.inventory
                local l = inv:FindItem(function(i) return i.prefab == "lantern" end)
                    or inv:GetEquippedItem(EQUIPSLOTS.HANDS)
                assert(l and l.prefab == "lantern")
                -- 50% exact boundary -> 0 credit
                l.components.fueled:SetPercent(0.50)
                assert(l.components.fueled:TakeFuelItem(SpawnPrefab("lightbulb"), s.player))
                local a = s.fuels
                -- 80% capped by huge fuel value (would look < 50% if subtracting offered fuel from clamped total) -> 0 credit
                l.components.fueled:SetPercent(0.80)
                local big = SpawnPrefab("lightbulb")
                big.components.fuel.fuelvalue = l.components.fueled.maxfuel
                assert(l.components.fueled:TakeFuelItem(big, s.player))
                local b = s.fuels
                -- 49% pre-transfer -> +1 credit
                l.components.fueled:SetPercent(0.49)
                assert(l.components.fueled:TakeFuelItem(SpawnPrefab("lightbulb"), s.player))
                local c = s.fuels
                return a, b, c
            "#,
            )
            .call(&env.state)
            .unwrap();
        assert_eq!((fuels_at_50, fuels_capped_80, fuels_at_49), (0, 0, 1));
    }

    #[test]
    fn placement_rejects_island_anchors_and_radial_candidates() {
        let mut map = WorldMap::new(SIDE, SIDE, world_tiles::BRICK);
        map.subtile_override = Some(SubtileArenaMask {
            origin_x: -32.0,
            origin_z: -32.0,
            grid_res: 1.0,
            dim: 64,
            passable_grid: [!(0b1111u64 << 24); 64], // gap from x=-8 to x=-4
            road_grid: [0; 64],
            web_grid: [0; 64],
        });
        let mut world = LoadedWorld::from_parts(
            ShardKind::Caves,
            map,
            RoadManager::new(),
            TopologyGraph::new(),
            GroundCreep::new(SIDE, SIDE),
            Vec3::ZERO,
            Vec::new(),
        );
        for role in [1, 3] {
            world.arena_spawns.push(dst_world::SpawnRec {
                x: -12.0,
                z: 9.0,
                clearance: 4.0,
                role,
                flags: 0,
            });
        }
        let placement = Placement::new(&world).unwrap();
        assert!(world.map.is_passable_at_point(-12.0, 0.0, 9.0, false));
        for role in [None, Some(1), Some(3)] {
            let goal = place(&placement, 15.0, 2.5, 5.0, &[world.spawn_pos], role).unwrap();
            assert!(
                goal.x >= -4.0,
                "disconnected placement {goal:?} for {role:?}"
            );
        }
        let unchanged = place(&placement, 15.0, 0.0, 5.0, &[world.spawn_pos], None).unwrap();
        assert_eq!(unchanged, Vec3::new(15.0, 0.0, 0.0));

        // A corner contact between islands is not a walkable bridge.
        let rows = &mut world.map.subtile_override.as_mut().unwrap().passable_grid;
        rows[32] |= 0b1100 << 24;
        rows[33] |= 0b0011 << 24;
        let connected =
            |w: &LoadedWorld| Placement::new(w).unwrap().terrain.is_passable(-12.0, 9.0);
        assert!(!connected(&world));
        world.map.subtile_override.as_mut().unwrap().passable_grid[32] = u64::MAX;
        assert!(connected(&world));
    }

    #[test]
    fn dropperweb_avoid_respects_existing_creep_narrow_bridges_and_real_banks() {
        // F-018: Synthetic existing creep on default spawn + narrow unsolvable bridge rejection.
        let mut map = WorldMap::new(SIDE, SIDE, world_tiles::BRICK);
        map.subtile_override = Some(SubtileArenaMask {
            origin_x: -32.0,
            origin_z: -32.0,
            grid_res: 1.0,
            dim: 64,
            passable_grid: [u64::MAX; 64],
            road_grid: [0; 64],
            web_grid: [0; 64],
        });
        let mut creep = GroundCreep::new(SIDE, SIDE);
        creep.upsert_circle(dst_world::CreepCircle {
            guid: Guid(900_001),
            x: 0.0,
            z: 0.0,
            radius: 5.0,
            spawner_guid: None,
        });
        creep.upsert_circle(dst_world::CreepCircle {
            guid: Guid(900_002),
            x: -12.0,
            z: 9.0,
            radius: 5.0,
            spawner_guid: None,
        });
        let mut world = LoadedWorld::from_parts(
            ShardKind::Caves,
            map,
            RoadManager::new(),
            TopologyGraph::new(),
            creep,
            Vec3::ZERO,
            Vec::new(),
        );
        world.arena_spawns.push(dst_world::SpawnRec {
            x: 10.0,
            z: 0.0,
            role: 2,
            flags: 0,
            clearance: 4.0,
        });
        let layout = try_dropperweb_avoid_layout(&mut world, TaskMode::EvadeEscape, 0.0)
            .expect("must relocate off existing spawn creep and find web-free route");
        assert!(
            !world
                .creep
                .on_creep(&world.map, world.spawn_pos.x, world.spawn_pos.z)
        );
        assert!(
            !world
                .creep
                .on_creep(&world.map, layout.objective.x, layout.objective.z)
        );
        assert!(web_intersects_segment(
            world.spawn_pos,
            layout.objective,
            layout.web
        ));
        assert!(has_web_free_detour(
            &world,
            world.spawn_pos,
            layout.objective,
            &[layout.web],
            0.5
        ));

        // Narrow 5u corridor: any 5u-radius web placed on the centerline blocks every detour.
        let mut narrow_map = WorldMap::new(SIDE, SIDE, world_tiles::BRICK);
        let mut narrow_grid = [0u64; 64];
        for row in &mut narrow_grid[30..35] {
            *row = u64::MAX;
        }
        narrow_map.subtile_override = Some(SubtileArenaMask {
            origin_x: -32.0,
            origin_z: -32.0,
            grid_res: 1.0,
            dim: 64,
            passable_grid: narrow_grid,
            road_grid: [0; 64],
            web_grid: [0; 64],
        });
        let mut narrow = LoadedWorld::from_parts(
            ShardKind::Caves,
            narrow_map,
            RoadManager::new(),
            TopologyGraph::new(),
            GroundCreep::new(SIDE, SIDE),
            Vec3::ZERO,
            Vec::new(),
        );
        assert!(
            try_dropperweb_avoid_layout(&mut narrow, TaskMode::EvadeEscape, 0.0).is_none(),
            "corridor narrower than web diameter must reject unsolvable avoidance layout"
        );

        // Constrained lollipop arena: passable disk r <= 12.1 (all < 12.2 min objective dist)
        // plus a 2-cell-tall horizontal spoke (z in [-1, 1], x in [11, 16]) aligned with the
        // canonical ring ray i=26 (theta ≈ 0.022 rad). Preflight at base_angle=0.0 succeeds
        // (web at t=0.45 detoured inside the disk), while a half-spoke rotated ring misses the
        // spoke at every radius — proving arbitrary ForageSurvive bearings stay solvable via
        // the canonical bearing fallback.
        let mut pocket_map = WorldMap::new(SIDE, SIDE, world_tiles::BRICK);
        let mut pocket_grid = [0u64; 64];
        for row_idx in 0..64usize {
            let wz = -32.0 + row_idx as f32 + 0.5;
            for col_idx in 0..64usize {
                let wx = -32.0 + col_idx as f32 + 0.5;
                let in_disk = wx.hypot(wz) <= 12.1;
                let in_narrow_spoke = (31..=32).contains(&row_idx) && (11.0..=16.0).contains(&wx);
                if in_disk || in_narrow_spoke {
                    pocket_grid[row_idx] |= 1u64 << col_idx;
                }
            }
        }
        pocket_map.subtile_override = Some(SubtileArenaMask {
            origin_x: -32.0,
            origin_z: -32.0,
            grid_res: 1.0,
            dim: 64,
            passable_grid: pocket_grid,
            road_grid: [0; 64],
            web_grid: [0; 64],
        });
        let pocket_template = LoadedWorld::from_parts(
            ShardKind::Caves,
            pocket_map,
            RoadManager::new(),
            TopologyGraph::new(),
            GroundCreep::new(SIDE, SIDE),
            Vec3::ZERO,
            Vec::new(),
        );
        let mut w0 = pocket_template.clone();
        assert!(
            try_dropperweb_avoid_layout(&mut w0, TaskMode::ForageSurvive, 0.0).is_some(),
            "constrained pocket arena must satisfy preflight at base_angle=0.0"
        );
        // Half-spoke shift misses the narrow pocket on the rotated ring alone, proving the test
        // exercises the canonical bearing fallback.
        let half_spoke = std::f32::consts::TAU / 64.0;
        let rotated_only = ring_dropperweb_objectives(&pocket_template, Vec3::ZERO, half_spoke + 1.2);
        assert!(
            find_dropperweb_avoid_layout_for_objectives(
                &pocket_template,
                Vec3::ZERO,
                &rotated_only
            )
            .is_none(),
            "expected half-spoke rotated ring alone to miss the narrow pocket"
        );
        for &angle in &[half_spoke, 0.17f32, 1.03, 2.71, 4.95] {
            let mut wa = pocket_template.clone();
            let layout = try_dropperweb_avoid_layout(&mut wa, TaskMode::ForageSurvive, angle)
                .unwrap_or_else(|| {
                    panic!(
                        "constrained pocket arena passing preflight at 0.0 must also succeed for ForageSurvive base_angle={angle}"
                    )
                });
            assert!(web_intersects_segment(wa.spawn_pos, layout.objective, layout.web));
            assert!(has_web_free_detour(&wa, wa.spawn_pos, layout.objective, &[layout.web], 1.0));
        }

        // F-018 continuous-edge regression: overlapping radius-5 creep circles at (0.25, ±4.999)
        // completely seal x=0.25 in a -9 <= z < 9 strip even though x=0, 0.5, 1 at z=0 are outside.
        let mut strip_map = WorldMap::new(SIDE, SIDE, world_tiles::BRICK);
        let mut strip_grid = [0u64; 64];
        for row in &mut strip_grid[23..41] {
            *row = u64::MAX;
        }
        strip_map.subtile_override = Some(SubtileArenaMask {
            origin_x: -32.0,
            origin_z: -32.0,
            grid_res: 1.0,
            dim: 64,
            passable_grid: strip_grid,
            road_grid: [0; 64],
            web_grid: [0; 64],
        });
        let mut sealed_creep = GroundCreep::new(SIDE, SIDE);
        sealed_creep.upsert_circle(dst_world::CreepCircle {
            guid: Guid(900_010),
            x: 0.25,
            z: 4.999,
            radius: 5.0,
            spawner_guid: None,
        });
        sealed_creep.upsert_circle(dst_world::CreepCircle {
            guid: Guid(900_011),
            x: 0.25,
            z: -4.999,
            radius: 5.0,
            spawner_guid: None,
        });
        let sealed_world = LoadedWorld::from_parts(
            ShardKind::Caves,
            strip_map,
            RoadManager::new(),
            TopologyGraph::new(),
            sealed_creep,
            Vec3::ZERO,
            Vec::new(),
        );
        for step in [1.0f32, 0.5] {
            assert!(
                !has_web_free_detour(
                    &sealed_world,
                    Vec3::ZERO,
                    Vec3::new(24.0, 0.0, 0.0),
                    &[Vec3::new(12.0, 0.0, 0.0)],
                    step,
                ),
                "overlapping creep circles sealing x=0.25 must reject detour at step={step}"
            );
        }

        // F-020 BFS visited-order regression: radius-0.4 creep circle at (1, 0.5) blocks the first
        // approach (1,0)->(1,1) to the sole opening at 1 <= z < 2 in a web-grid barrier across
        // 2 <= x < 3; the second incoming edge (0,1)->(1,1) must still discover (1,1) and succeed.
        let mut gate_map = WorldMap::new(SIDE, SIDE, world_tiles::BRICK);
        let mut gate_web = [0u64; 64];
        for (iz, row) in gate_web.iter_mut().enumerate() {
            if iz != 33 {
                // iz = 33 is 1 <= z < 2 (origin_z = -32), ix = 34 is 2 <= x < 3.
                *row |= 1u64 << 34;
            }
        }
        gate_map.subtile_override = Some(SubtileArenaMask {
            origin_x: -32.0,
            origin_z: -32.0,
            grid_res: 1.0,
            dim: 64,
            passable_grid: [u64::MAX; 64],
            road_grid: [0; 64],
            web_grid: gate_web,
        });
        let mut gate_creep = GroundCreep::new(SIDE, SIDE);
        gate_creep.upsert_circle(dst_world::CreepCircle {
            guid: Guid(900_012),
            x: 1.0,
            z: 0.5,
            radius: 0.4,
            spawner_guid: None,
        });
        let gate_world = LoadedWorld::from_parts(
            ShardKind::Caves,
            gate_map,
            RoadManager::new(),
            TopologyGraph::new(),
            gate_creep,
            Vec3::ZERO,
            Vec::new(),
        );
        assert!(
            has_web_free_detour(
                &gate_world,
                Vec3::ZERO,
                Vec3::new(24.0, 0.0, 0.0),
                &[Vec3::new(12.0, 0.0, 0.0)],
                1.0,
            ),
            "blocked first edge (1,0)->(1,1) must not poison valid second approach (0,1)->(1,1)"
        );

        // Real DSTCA001 bank-backed check (when local train.bin / val.bin exist):
        // specifically verify reviewer-cited arenas and 40 deterministic episodes across both banks.
        let Some(base_assets) = assets(ShardKind::Caves) else {
            return;
        };
        for bank_name in ["train.bin", "val.bin"] {
            let bank_path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../../../.local/combat_arenas")
                .join(bank_name);
            if !bank_path.exists() {
                continue;
            }
            let bank = CombatArenaBank::open(&bank_path).unwrap();
            for arena_id in [1388u32, 1580, 3376] {
                if let Some(idx) = bank.arenas.iter().position(|r| r.id == arena_id) {
                    let mut w = bank.hydrate_arena(idx, 42).unwrap();
                    w.entities.truncate(bank.arenas[idx].obs_cnt as usize);
                    let layout_opt =
                        try_dropperweb_avoid_layout(&mut w, TaskMode::EvadeEscape, 0.0);
                    if arena_id == 3376 {
                        assert!(
                            layout_opt.is_some(),
                            "val.bin arena 3376 must admit a valid web-free layout"
                        );
                    }
                    if let Some(lay) = layout_opt {
                        assert!(
                            !w.creep.on_creep(&w.map, w.spawn_pos.x, w.spawn_pos.z),
                            "{bank_name} arena {arena_id}: spawn still on creep"
                        );
                        assert!(
                            !w.creep.on_creep(&w.map, lay.objective.x, lay.objective.z),
                            "{bank_name} arena {arena_id}: objective still on creep"
                        );
                        assert!(web_intersects_segment(
                            w.spawn_pos,
                            lay.objective,
                            lay.web
                        ));
                        assert!(has_web_free_detour(
                            &w,
                            w.spawn_pos,
                            lay.objective,
                            &[lay.web],
                            0.5
                        ));
                    }
                }
            }
            let cfg = PoolOptions {
                real_lua: true,
                scenario: 2,
                seed: 1000,
                num_envs: 1,
                shard: Some("caves".into()),
                scenario_mix: Some(vec!["cv_s2_dropperweb_avoid".into()]),
                arena_bank_path: Some(bank_path.to_string_lossy().into_owned()),
                rtt_mean_ms: Some(0.0),
                obs_delay_ticks: Some(0),
                enable_priv_obs: Some(false),
                ..Default::default()
            };
            let bank_assets = RealLuaAssets::new(cfg, base_assets.scripts.clone()).unwrap();
            let mut env = RealLuaEnv::new(bank_assets, 0).unwrap();
            for seed in 1000u64..1040 {
                env.reset(Some(seed)).unwrap();
                assert!(!env.view().player.on_web, "{bank_name} seed {seed} on_web");
                let px = env.view().player.x;
                let pz = env.view().player.z;
                let web = env
                    .view()
                    .entities
                    .iter()
                    .find(|e| e.prefab == "dropperweb")
                    .expect("expected dropperweb");
                let (gx, gz) = if env.task.mode == TaskMode::EvadeEscape {
                    let [x, z] = env.task.waypoint.unwrap();
                    (x, z)
                } else {
                    let bulb = env
                        .view()
                        .entities
                        .iter()
                        .find(|e| e.prefab == "lightbulb")
                        .expect("expected lightbulb");
                    (bulb.x, bulb.z)
                };
                let st = env.sim.host().state().borrow();
                let obs: Vec<(Vec3, f32)> = env
                    .obstacles
                    .iter()
                    .filter_map(|&g| {
                        let rec = st.entities.get(g)?;
                        let rad = rec
                            .physics_body
                            .map(|b| st.physics.get_radius(b))
                            .unwrap_or(0.0);
                        Some((rec.local_pos, rad))
                    })
                    .collect();
                assert!(
                    !st.creep.on_creep(&st.map, px, pz),
                    "{bank_name} seed {seed}: spawn ({px},{pz}) on creep"
                );
                assert!(
                    !st.creep.on_creep(&st.map, gx, gz),
                    "{bank_name} seed {seed}: objective ({gx},{gz}) on creep"
                );
                assert!(
                    web_intersects_segment(
                        Vec3::new(px, 0.0, pz),
                        Vec3::new(gx, 0.0, gz),
                        Vec3::new(web.x, 0.0, web.z)
                    ),
                    "{bank_name} seed {seed}: dropperweb off direct route"
                );
                assert!(
                    has_web_free_detour_in(
                        &st.map,
                        &st.creep,
                        &obs,
                        Vec3::new(px, 0.0, pz),
                        Vec3::new(gx, 0.0, gz),
                        &[],
                        0.5,
                    ),
                    "{bank_name} seed {seed}: no continuous obstacle- and creep-free route in live state"
                );
            }
        }
    }

    #[test]
    fn feeding_beefalo_metrics_and_trader_succeed_without_nil_profile_error() {
        let Some(mut ow_assets) = assets(ShardKind::Surface) else {
            return;
        };
        Arc::get_mut(&mut ow_assets).unwrap().mix = vec![Scenario::OwS1Beefalo];
        let mut env = RealLuaEnv::new(ow_assets, 0).unwrap();
        let (accepted, play_inst, remote_ok, unknown_nil): (bool, i32, bool, bool) = env
            .sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                local beefalo = s.mobs[1].ent
                assert(beefalo.prefab == "beefalo" and beefalo.components.trader ~= nil)
                local food = SpawnPrefab("carrot")
                assert(food ~= nil)
                local accepted = beefalo.components.trader:AcceptGift(s.player, food)
                local m = TheNet:GetClientMetricsForUser(s.player.userid)
                local miss = TheNet:GetClientMetricsForUser("KU_unknown_absent")
                return accepted == true,
                    Profile:GetPlayInstance(),
                    m ~= nil and m.play_instance == 1 and type(m.install_id) == "string",
                    miss == nil
            "#,
            )
            .call(&env.state)
            .unwrap();
        assert!(accepted, "beefalo trader must accept carrot and emit beefalometrics cleanly");
        assert_eq!(play_inst, 1);
        assert!(remote_ok);
        assert!(unknown_nil);
        // Step a few ticks to verify zero deferred stategraph or metrics errors.
        for _ in 0..4 {
            env.step(NativeAction::default()).unwrap();
        }
    }

    #[test]
    fn offline_hound_eat_pre_reaches_frame_16_action_before_animover() {
        // Construct purely offline synthetic AnimCatalog directly, bypassing DST_DATA_DIR.
        let Some(base) = assets(ShardKind::Surface) else {
            return;
        };
        let cfg = PoolOptions {
            real_lua: true,
            scenario: 1,
            seed: 7,
            num_envs: 1,
            shard: Some("overworld".into()),
            scenario_mix: Some(vec!["ow_s1_hound_types".into()]),
            rtt_mean_ms: Some(0.0),
            obs_delay_ticks: Some(0),
            enable_priv_obs: Some(false),
            ..Default::default()
        };
        let mut anim_holder = HostState::new(cfg.seed, ShardKind::Surface);
        crate::sim_bridge::populate_default_gameplay_anims(&mut anim_holder).unwrap();
        let offline_anims = anim_holder.anim_catalog;
        let mut offline_assets = RealLuaAssets::new(cfg, base.scripts.clone()).unwrap();
        Arc::get_mut(&mut offline_assets).unwrap().anims = offline_anims;
        let mut env = RealLuaEnv::new(offline_assets, 0).unwrap();
        env.sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                local h = SpawnPrefab("firehound")
                local px, _, pz = s.player.Transform:GetWorldPosition()
                h.Transform:SetPosition(px + 8, 0, pz)
                local meat = SpawnPrefab("monstermeat")
                meat.Transform:SetPosition(px + 8, 0, pz)
                s._test_hound = h
                s._test_meat = meat
                s._hound_ate_in_state = nil
                s._saw_chewing_in_eat_pre = false
                s._entered_eat_chewing = false
                h:ListenForEvent("oneat", function(inst, data)
                    if data and data.food == meat then
                        s._hound_ate_in_state = inst.sg and inst.sg.currentstate and inst.sg.currentstate.name or ""
                    end
                end)
                local ba = BufferedAction(h, meat, ACTIONS.EAT)
                h:PushBufferedAction(ba)
            "#,
            )
            .call::<()>(&env.state)
            .unwrap();
        for _ in 0..14 {
            env.step(NativeAction::default()).unwrap();
            env.sim
                .host()
                .lua()
                .load(
                    r#"
                    local s = ...
                    local h = s._test_hound
                    local st = h.sg and h.sg.currentstate and h.sg.currentstate.name
                    if st == "eat_timeline_from_frame6" and h.sg:HasStateTag("chewing") then
                        s._saw_chewing_in_eat_pre = true
                    elseif st == "eat_chewing" then
                        s._entered_eat_chewing = true
                    end
                "#,
                )
                .call::<()>(&env.state)
                .unwrap();
        }
        let (eaten, ate_state, chewing_in_pre, entered_chewing): (bool, Option<String>, bool, bool) =
            env.sim
                .host()
                .lua()
                .load(
                    r#"
                    local s = ...
                    return not s._test_meat:IsValid(),
                        s._hound_ate_in_state,
                        s._saw_chewing_in_eat_pre,
                        s._entered_eat_chewing
                "#,
                )
                .call(&env.state)
                .unwrap();
        assert!(
            eaten,
            "offline hound eat_pre (23f) must consume monstermeat before animover"
        );
        assert_eq!(
            ate_state.as_deref(),
            Some("eat_timeline_from_frame6"),
            "spawned firehound must fire oneat inside eat_timeline_from_frame6 before animover"
        );
        assert!(
            chewing_in_pre,
            "spawned firehound must gain the chewing state tag inside eat_timeline_from_frame6"
        );
        assert!(
            entered_chewing,
            "spawned firehound must transition to eat_chewing on eat_pre animover"
        );
    }

    #[test]
    fn burning_mob_death_drops_cooked_loot_across_roster() {
        // Verify PrefabExists + cooked loot aliases + DropDeathLoot while burning across surface & cave mobs
        // using pure offline synthetic animations (including guaranteed cooked drops for tallbird, frog, mushgnome).
        for (shard, prefabs) in [
            (
                ShardKind::Surface,
                &[
                    "tallbird",
                    "beefalo",
                    "spider",
                    "pigman",
                    "frog",
                    "merm",
                    "otter",
                    "catcoon",
                    "lightninggoat",
                ][..],
            ),
            (
                ShardKind::Caves,
                &["mushgnome", "bat", "bunnyman", "worm", "slurper", "monkey"][..],
            ),
        ] {
            let Some(base) = assets(shard) else {
                return;
            };
            let cfg = PoolOptions {
                real_lua: true,
                scenario: if shard == ShardKind::Caves { 2 } else { 1 },
                seed: 7,
                num_envs: 1,
                rtt_mean_ms: Some(0.0),
                obs_delay_ticks: Some(0),
                enable_priv_obs: Some(false),
                ..Default::default()
            };
            let mut anim_holder = HostState::new(cfg.seed, shard);
            crate::sim_bridge::populate_default_gameplay_anims(&mut anim_holder).unwrap();
            let mut offline_assets = RealLuaAssets::new(cfg, base.scripts.clone()).unwrap();
            Arc::get_mut(&mut offline_assets).unwrap().anims = anim_holder.anim_catalog;
            let mut env = RealLuaEnv::new(offline_assets, 0).unwrap();
            let list = env.sim.host().lua().create_table().unwrap();
            for (i, &p) in prefabs.iter().enumerate() {
                list.raw_set(i + 1, p).unwrap();
            }
            let (checked, exists_cooked, missing_fake, in_game, paused): (
                usize,
                bool,
                bool,
                bool,
                bool,
            ) = env
                .sim
                .host()
                .lua()
                .load(
                    r#"
                    local s, prefabs = ...
                    local px, _, pz = s.player.Transform:GetWorldPosition()
                    local n = 0
                    local drops = {}
                    s._burn_drops = drops
                    for i, name in ipairs(prefabs) do
                        local m = SpawnPrefab(name)
                        assert(m ~= nil, "failed to spawn " .. name)
                        m.Transform:SetPosition(px + 6 + i, 0, pz)
                        drops[name] = {}
                        m:ListenForEvent("loot_prefab_spawned", function(_, data)
                            if data and data.loot then
                                local lp = data.loot.prefab
                                drops[name][lp] = (drops[name][lp] or 0) + 1
                            end
                        end)
                        if m.components.burnable ~= nil then
                            m.components.burnable:Ignite(true)
                            assert(m.components.burnable:IsBurning(), name .. " must be burning before Kill")
                        end
                        m.components.health:Kill()
                        n = n + 1
                    end
                    return n,
                        PrefabExists("cookedmeat") and PrefabExists("moon_cap_cooked")
                            and PrefabExists("berries_juicy_cooked") and PrefabExists("tallbirdegg_cooked"),
                        not PrefabExists("nonexistent_prefab_xyz"),
                        InGamePlay(),
                        IsPaused()
                "#,
                )
                .call((&env.state, list))
                .unwrap();
            assert_eq!(checked, prefabs.len());
            assert!(exists_cooked);
            assert!(missing_fake);
            assert!(in_game);
            assert!(!paused);
            for _ in 0..4 {
                env.step(NativeAction::default()).unwrap();
            }
            let (
                tallbird_cooked,
                tallbird_raw,
                beefalo_cooked,
                beefalo_raw,
                frog_raw,
                mush_cooked,
                mush_raw,
            ): (u32, u32, u32, u32, u32, u32, u32) = env
                .sim
                .host()
                .lua()
                .load(
                    r#"
                    local s = ...
                    local drops = s._burn_drops
                    local function cnt(mob, item)
                        return drops[mob] and drops[mob][item] or 0
                    end
                    return cnt("tallbird", "cookedmeat"),
                        cnt("tallbird", "meat"),
                        cnt("beefalo", "cookedmeat"),
                        cnt("beefalo", "meat"),
                        cnt("frog", "froglegs"),
                        cnt("mushgnome", "moon_cap_cooked"),
                        cnt("mushgnome", "moon_cap")
                "#,
                )
                .call(&env.state)
                .unwrap();
            if shard == ShardKind::Surface {
                assert_eq!(tallbird_cooked, 2, "burning tallbird must drop 2 cookedmeat");
                assert_eq!(tallbird_raw, 0, "burning tallbird must not drop raw meat");
                assert_eq!(beefalo_cooked, 4, "burning beefalo must drop 4 cookedmeat");
                assert_eq!(beefalo_raw, 0, "burning beefalo must not drop raw meat");
                assert_eq!(frog_raw, 1, "non-burnable frog must drop 1 froglegs");
            } else {
                assert!(
                    mush_cooked >= 2,
                    "burning mushgnome must drop >=2 moon_cap_cooked, got {mush_cooked}"
                );
                assert_eq!(mush_raw, 0, "burning mushgnome must not drop raw moon_cap");
            }
        }
    }

    #[test]
    fn non_charged_voltgoat_sleeps_at_night_until_attacked() {
        let Some(mut a) = assets(ShardKind::Surface) else {
            return;
        };
        Arc::get_mut(&mut a).unwrap().mix = vec![Scenario::OwS1Voltgoat];
        let mut env = RealLuaEnv::new(a, 1).unwrap();
        let mut saw_sleeping_night = false;
        let mut saw_charged_day = false;
        for seed in 1u64..60 {
            env.reset(Some(seed)).unwrap();
            let (is_charged, is_day, is_night, is_asleep, targets_wilson_init, sg_name, gx0, gz0): (
                bool,
                bool,
                bool,
                bool,
                bool,
                String,
                f32,
                f32,
            ) = env
                .sim
                .host()
                .lua()
                .load(
                    r#"
                    local s = ...
                    local g = s.mobs[1].ent
                    local gx, _, gz = g.Transform:GetWorldPosition()
                    return g:HasTag("charged"),
                        TheWorld.state.isday == true,
                        TheWorld.state.isnight == true,
                        g.components.sleeper ~= nil and g.components.sleeper:IsAsleep() == true,
                        g.components.combat ~= nil and g.components.combat.target == s.player,
                        g.sg and g.sg.currentstate and g.sg.currentstate.name or "",
                        gx, gz
                "#,
                )
                .call(&env.state)
                .unwrap();

            if is_charged {
                assert!(is_day, "charged voltgoat should spawn during daytime");
                assert!(!is_asleep, "charged voltgoat must start awake and hostile");
                assert_eq!(env.view().player.task.mode, TaskMode::FightClear);
                assert!(
                    targets_wilson_init,
                    "charged voltgoat must start aggroed on Wilson"
                );
                assert_eq!(
                    env.view().inv[1].as_ref().map(|it| it.prefab.as_str()),
                    Some("eyebrellahat"),
                    "charged voltgoat must equip insulated headgear in head slot"
                );
                saw_charged_day = true;
            } else {
                assert!(
                    is_night,
                    "non-charged voltgoat must spawn at night for melee initiation"
                );
                assert!(is_asleep, "non-charged voltgoat must spawn asleep");
                assert_eq!(sg_name, "sleeping");
                assert_eq!(env.view().player.task.mode, TaskMode::TargetMobs);
                assert!(
                    env.view()
                        .entities
                        .iter()
                        .any(|e| e.prefab == "lightninggoat" && e.is_designated_target),
                    "Wilson's light must illuminate the sleeping designated-target voltgoat at tick 0"
                );
                if !saw_sleeping_night {
                    // Walk toward the sleeping goat using native movement actions until within
                    // melee approach distance (~2.5u), then wait past sleeper.testperiod (~4.5s)
                    // to verify it stays asleep and does not flee under Wilson's lantern.
                    for _ in 0..45 {
                        let goat = env
                            .view()
                            .entities
                            .iter()
                            .find(|e| e.prefab == "lightninggoat" && e.is_designated_target)
                            .expect("sleeping goat remains visible under lantern");
                        let dx = goat.x - env.view().player.x;
                        let dz = goat.z - env.view().player.z;
                        let dist = dx.hypot(dz);
                        if dist <= 2.6 {
                            break;
                        }
                        let oct = ((dz.atan2(dx).rem_euclid(std::f32::consts::TAU)
                            / std::f32::consts::FRAC_PI_4)
                            .round() as u8)
                            % 8;
                        let act = NativeAction {
                            move_dir: oct + 1,
                            ..NativeAction::default()
                        };
                        env.step(act).unwrap();
                    }
                    for _ in 0..75 {
                        env.step(NativeAction::default()).unwrap();
                    }
                    let (still_asleep, gx1, gz1, max_hp): (bool, f32, f32, f32) = env
                        .sim
                        .host()
                        .lua()
                        .load(
                            r#"
                            local s = ...
                            local g = s.mobs[1].ent
                            local gx, _, gz = g.Transform:GetWorldPosition()
                            return g.components.sleeper:IsAsleep() == true, gx, gz,
                                g.components.health.maxhealth
                        "#,
                        )
                        .call(&env.state)
                        .unwrap();
                    assert!(
                        still_asleep,
                        "sleeping voltgoat must stay asleep at night when Wilson walks up with light"
                    );
                    assert!(
                        (gx1 - gx0).hypot(gz1 - gz0) < 0.1,
                        "sleeping voltgoat must not flee before being struck"
                    );

                    // Drop held lantern on ground, equip weapon from bag, and execute native
                    // WORLD_PRIMARY (ATTACK) against the visible sleeping Volt Goat slot!
                    let hand_lantern = env.view().inv[0]
                        .as_ref()
                        .is_some_and(|it| it.prefab == "lantern");
                    assert!(
                        hand_lantern,
                        "T2 night voltgoat should start holding lit lantern"
                    );
                    env.step(NativeAction {
                        verb: crate::NativeVerb::InvDrop as u8,
                        arg1: 0,
                        ..NativeAction::default()
                    })
                    .unwrap();
                    for _ in 0..6 {
                        if env.view().inv[0].is_none() {
                            break;
                        }
                        env.step(NativeAction::default()).unwrap();
                    }
                    let weapon_slot = env
                        .view()
                        .inv
                        .iter()
                        .enumerate()
                        .skip(3)
                        .find_map(|(i, it)| {
                            it.as_ref()
                                .filter(|x| matches!(x.prefab.as_str(), "spear" | "hambat"))
                                .map(|_| i as u8)
                        })
                        .expect("weapon in bag");
                    env.step(NativeAction {
                        verb: crate::NativeVerb::InvEquip as u8,
                        arg1: weapon_slot,
                        ..NativeAction::default()
                    })
                    .unwrap();

                    let mut landed_hit = false;
                    for _ in 0..60 {
                        let goat_slot = env
                            .view()
                            .entities
                            .iter()
                            .enumerate()
                            .find_map(|(i, e)| {
                                (e.prefab == "lightninggoat"
                                    && e.is_designated_target
                                    && env.view().masks.world_primary_mask[i] != 0)
                                    .then_some(i as u8)
                            })
                            .expect("sleeping voltgoat attackable under ground lantern");
                        env.step(NativeAction {
                            verb: crate::NativeVerb::WorldPrimary as u8,
                            arg1: goat_slot,
                            ..NativeAction::default()
                        })
                        .unwrap();
                        let hp_now: f32 = env
                            .sim
                            .host()
                            .lua()
                            .load("local s=...; return s.mobs[1].ent.components.health.currenthealth")
                            .call(&env.state)
                            .unwrap();
                        if hp_now < max_hp {
                            landed_hit = true;
                            break;
                        }
                    }
                    assert!(
                        landed_hit,
                        "native ATTACK action must land melee damage on sleeping voltgoat"
                    );

                    let (awake_after_hit, targets_wilson): (bool, bool) = env
                        .sim
                        .host()
                        .lua()
                        .load(
                            r#"
                            local s = ...
                            local g = s.mobs[1].ent
                            return g.components.sleeper:IsAsleep() == false,
                                g.components.combat.target == s.player
                        "#,
                        )
                        .call(&env.state)
                        .unwrap();
                    assert!(awake_after_hit, "native melee strike must wake sleeping voltgoat");
                    assert!(
                        targets_wilson,
                        "native melee strike must aggro voltgoat onto Wilson"
                    );

                    // Step past sleep_pst (56f = 28 RL steps) and confirm the goat leaves wake
                    // state and actively engages in combat rather than freezing in wake.
                    let mut left_wake = false;
                    for _ in 0..45 {
                        env.step(NativeAction::default()).unwrap();
                        let (still_targeting, cur_sg): (bool, String) = env
                            .sim
                            .host()
                            .lua()
                            .load(
                                r#"
                                local s = ...
                                local g = s.mobs[1].ent
                                return g:IsValid() and g.components.combat.target == s.player,
                                    g.sg and g.sg.currentstate and g.sg.currentstate.name or ""
                            "#,
                            )
                            .call(&env.state)
                            .unwrap();
                        assert!(
                            still_targeting,
                            "woken voltgoat must remain aggroed on Wilson during combat"
                        );
                        if !matches!(cur_sg.as_str(), "sleeping" | "sleep" | "wake") {
                            left_wake = true;
                            break;
                        }
                    }
                    assert!(
                        left_wake,
                        "woken voltgoat must transition out of wake state into active combat"
                    );
                    saw_sleeping_night = true;
                }
            }
            if saw_sleeping_night && saw_charged_day {
                break;
            }
        }
        assert!(
            saw_sleeping_night,
            "expected non-charged night sleeping voltgoat draw"
        );
        assert!(saw_charged_day, "expected charged daytime voltgoat draw");
    }

    #[test]
    fn season_input_and_spring_bee_spider_mechanics() {
        let Some(mut a) = assets(ShardKind::Surface) else {
            return;
        };
        Arc::get_mut(&mut a).unwrap().mix = vec![Scenario::OwS1CatcoonFrogBee];
        let mut env = RealLuaEnv::new(a, 1).unwrap();
        let mut seen_seasons = [false; 4];
        let mut saw_autumn_bee = false;
        let mut saw_spring_bee = false;
        let mut obs = vec![0.0f32; crate::NATIVE_V1_FLAT_OBS_DIM];
        let mut ids = vec![0u32; crate::NATIVE_V1_FLAT_ID_DIM];
        let mut mask = vec![0u8; crate::NATIVE_V1_FLAT_MASK_DIM];
        let mut priv_obs = vec![0.0f32; crate::priv_obs::PRIV_DIM];

        for seed in 1u64..160 {
            env.reset(Some(seed)).unwrap();
            env.encode(&mut obs, &mut ids, &mut mask, Some(&mut priv_obs))
                .unwrap();
            let s_idx = env.view().env.season_index as usize;
            assert!(s_idx < 4);
            seen_seasons[s_idx] = true;
            for k in 0..4 {
                assert_eq!(
                    obs[36 + k],
                    if k == s_idx { 1.0 } else { 0.0 },
                    "self_obs[36..40] must encode exact season one-hot"
                );
            }
            let (prefab, is_spring, angry_build): (String, bool, bool) = env
                .sim
                .host()
                .lua()
                .load(
                    r#"
                    local s = ...
                    local m = s.mobs[1].ent
                    return m.prefab, TheWorld.state.isspring == true,
                        m.AnimState:GetBuild() == "bee_angry_build"
                "#,
                )
                .call(&env.state)
                .unwrap();
            if prefab == "bee" {
                if is_spring {
                    assert!(angry_build, "Spring worker bee must adopt bee_angry_build");
                    assert_eq!(env.view().player.task.mode, TaskMode::FightClear);
                    saw_spring_bee = true;
                } else {
                    assert!(!angry_build, "non-Spring worker bee must keep neutral build");
                    assert_eq!(env.view().player.task.mode, TaskMode::TargetMobs);
                    saw_autumn_bee = true;
                }
            }
            if seen_seasons.iter().all(|&x| x) && saw_autumn_bee && saw_spring_bee {
                break;
            }
        }
        assert!(
            seen_seasons.iter().all(|&x| x),
            "expected all 4 seasons across draws: {seen_seasons:?}"
        );
        assert!(saw_autumn_bee, "expected non-Spring bee draw");
        assert!(saw_spring_bee, "expected Spring hostile bee draw");

        // Verify exact SpringCombatMod warrior-summon distance on a live Tier 2 spiderden:
        // At 14.0u (> 12.0u Autumn radius, < 15.96u Spring radius), striking a spider summons
        // a spider_warrior in Spring but NOT in Autumn!
        let check_summon = |env: &mut RealLuaEnv, season: &str| -> u32 {
            env.sim
                .host()
                .lua()
                .load(
                    r#"
                    local s, season = ...
                    local ws = TheWorld.state
                    ws.season = season
                    ws.isautumn = (season == "autumn")
                    ws.isspring = (season == "spring")
                    ws.iswinter, ws.issummer = false, false
                    ws.phase, ws.cavephase = "day", "day"
                    ws.isday, ws.iscaveday = true, true
                    ws.isdusk, ws.isnight, ws.iscavedusk, ws.iscavenight = false, false, false, false
                    LoadPrefabFile("spider")
                    local px, _, pz = s.player.Transform:GetWorldPosition()
                    local den = SpawnPrefab("spiderden_2")
                    den.Transform:SetPosition(px + 14.0, 0, pz)
                    local sp = SpawnPrefab("spider")
                    sp.Transform:SetPosition(px, 0, pz)
                    sp.components.combat:GetAttacked(s.player, 10)
                    local warriors = 0
                    for _, e in pairs(Ents) do
                        if e:IsValid() and e.prefab == "spider_warrior" then
                            warriors = warriors + 1
                        end
                    end
                    den:Remove()
                    sp:Remove()
                    for _, e in pairs(Ents) do
                        if e:IsValid() and (e.prefab == "spider_warrior" or e.prefab == "spider") then
                            e:Remove()
                        end
                    end
                    return warriors
                "#,
                )
                .call((&env.state, season))
                .unwrap()
        };
        assert_eq!(
            check_summon(&mut env, "autumn"),
            0,
            "Autumn spider hit at 14.0u (>12u) must not summon warriors from T2 den"
        );
        assert!(
            check_summon(&mut env, "spring") >= 1,
            "Spring spider hit at 14.0u (<15.96u) must summon spider_warrior from T2 den"
        );
    }

    #[test]
    fn spider_den_tiers_baiting_and_day_dusk_night() {
        let Some(mut a) = assets(ShardKind::Surface) else {
            return;
        };
        // 1. Verify T1 (day/dusk/night), T2, T3 live dens and OwS2SpiderPackDen.
        Arc::get_mut(&mut a).unwrap().mix = vec![Scenario::OwS1SpiderDenT1];
        let mut env = RealLuaEnv::new(a, 7).unwrap();
        let mut saw_phases = [false; 3]; // day, dusk, night
        for seed in 1u64..40 {
            env.reset(Some(seed)).unwrap();
            let (phase, stage, inside, outside, emerg, on_creep): (
                String,
                u32,
                u32,
                u32,
                u32,
                bool,
            ) = env
                .sim
                .host()
                .lua()
                .load(
                    r#"
                    local s = ...
                    local den = s.mobs[1].ent
                    local px, _, pz = s.player.Transform:GetWorldPosition()
                    local cs = den.components.childspawner
                    return TheWorld.state.phase,
                        den.data and den.data.stage or 0,
                        cs.childreninside or 0,
                        cs.numchildrenoutside or 0,
                        cs.emergencychildreninside or 0,
                        TheWorld.GroundCreep:OnCreep(px, 0, pz) == true
                "#,
                )
                .call(&env.state)
                .unwrap();
            assert_eq!(stage, 1, "OwS1SpiderDenT1 must spawn stage-1 den");
            assert_eq!(emerg, 0, "Tier 1 den has 0 emergency warriors");
            assert!(!on_creep, "Wilson must spawn outside T1 5u web");
            match phase.as_str() {
                "day" => {
                    assert_eq!(outside, 0, "daytime den starts with all spiders inside");
                    assert_eq!(inside, 3, "T1 den holds 3 spiders");
                    saw_phases[0] = true;
                }
                "dusk" => {
                    assert!(outside >= 1 && inside >= 1, "dusk den starts partially exited");
                    saw_phases[1] = true;
                }
                "night" => {
                    assert_eq!(inside, 0, "night den starts with all normal spiders exited");
                    assert_eq!(outside, 3, "T1 night den has all 3 spiders outside");
                    assert!(
                        !env.view().entities.is_empty(),
                        "Wilson must see den or spiders under own light at night"
                    );
                    saw_phases[2] = true;
                }
                other => panic!("unexpected phase {other}"),
            }
            if saw_phases.iter().all(|&x| x) {
                break;
            }
        }
        assert!(
            saw_phases.iter().all(|&x| x),
            "expected day, dusk, and night T1 den draws: {saw_phases:?}"
        );

        // 2. Verify T3 den: stage 3, 9u web clear of Wilson, dusk stays lit past tick 150,
        // night releases all normal spiders while keeping emergency warriors inside, and
        // destroying T3 drops spidereggsack + silk and releases remaining children.
        Arc::get_mut(&mut env.assets).unwrap().mix = vec![Scenario::OwS2SpiderDenT3];
        let mut saw_t3_night = false;
        let mut saw_t3_dusk = false;
        for seed in 1u64..40 {
            env.reset(Some(seed)).unwrap();
            let (phase, stage, inside, outside, emerg, on_creep): (
                String,
                u32,
                u32,
                u32,
                u32,
                bool,
            ) = env
                .sim
                .host()
                .lua()
                .load(
                    r#"
                    local s = ...
                    local den = s.mobs[1].ent
                    local px, _, pz = s.player.Transform:GetWorldPosition()
                    local cs = den.components.childspawner
                    return TheWorld.state.phase,
                        den.data and den.data.stage or 0,
                        cs.childreninside or 0,
                        cs.numchildrenoutside or 0,
                        cs.emergencychildreninside or 0,
                        TheWorld.GroundCreep:OnCreep(px, 0, pz) == true
                "#,
                )
                .call(&env.state)
                .unwrap();
            assert_eq!(stage, 3, "OwS2SpiderDenT3 must spawn stage-3 den");
            assert!(!on_creep, "Wilson must spawn outside T3 9u web");
            if phase == "night" && !saw_t3_night {
                assert_eq!(inside, 0, "T3 night must release all normal spiders");
                assert!(outside >= 9, "T3 night must have >=9 normal spiders outside");
                assert!(emerg > 0, "T3 night must keep emergency warriors inside den");
                assert!(
                    env.view()
                        .entities
                        .iter()
                        .any(|e| e.prefab == "spiderden" && e.anim == "cocoon_large"),
                    "T3 night lantern must illuminate cocoon_large den at tick 0"
                );
                saw_t3_night = true;
            }
            if phase == "dusk" && !saw_t3_dusk {
                // Keep Wilson invulnerable so we can verify the exact 1800-tick dusk->night
                // boundary and ambient drop without early combat death resetting the episode.
                env.sim
                    .host()
                    .lua()
                    .load("local s=...; s.player.components.health:SetInvincible(true)")
                    .call::<()>(&env.state)
                    .unwrap();
                // Step 899 RL steps (1798 ticks): must remain dusk with dusk ambient illumination.
                for _ in 0..899 {
                    let (_, done) = env.step(NativeAction::default()).unwrap();
                    assert!(!done, "controlled dusk episode must stay active before tick 1800");
                }
                let (dusk_before, amb_before): (bool, f32) = (
                    env.sim
                        .host()
                        .lua()
                        .load("return TheWorld.state.isdusk == true")
                        .eval()
                        .unwrap(),
                    env.sim.host().state().borrow().lights.ambient_luminance(),
                );
                assert!(dusk_before, "evening spider den must remain dusk at tick 1798");
                assert!(
                    amb_before > 0.25,
                    "dusk ambient illumination must remain >0.25 before tick 1800, got {amb_before}"
                );
                // Step 2 more RL steps (4 ticks -> tick 1802): must transition to night with 0 ambient.
                for _ in 0..2 {
                    let (_, done) = env.step(NativeAction::default()).unwrap();
                    assert!(!done, "controlled dusk episode must survive tick 1800 transition");
                }
                let (night_after, amb_after): (bool, f32) = (
                    env.sim
                        .host()
                        .lua()
                        .load("return TheWorld.state.isnight == true")
                        .eval()
                        .unwrap(),
                    env.sim.host().state().borrow().lights.ambient_luminance(),
                );
                assert!(night_after, "evening spider den must transition to night after tick 1800");
                assert_eq!(
                    amb_after, 0.0,
                    "night ambient illumination must drop to 0.0 after tick 1800"
                );
                env.sim
                    .host()
                    .lua()
                    .load("local s=...; s.player.components.health:SetInvincible(false)")
                    .call::<()>(&env.state)
                    .unwrap();
                saw_t3_dusk = true;
            }
            if saw_t3_night && saw_t3_dusk {
                break;
            }
        }
        assert!(saw_t3_night, "expected T3 night draw");
        assert!(saw_t3_dusk, "expected T3 dusk draw");

        // 3. Select a DAYTIME T3 draw so childreninside >= 9, then verify:
        //    (a) single wake event per spawned child (F-004),
        //    (b) repeated damage + GoHome reverses unconverted damage credit to 0 and keeps
        //        the den's own 1.0 damage share intact (F-007),
        //    (c) emergency warrior damage/kills give 0 shaping credit while still gating victory,
        //    (d) den destruction drops spidereggsack + 6 silk, releases remaining children,
        //        and production step() does NOT win until all released children die (F-006).
        let mut day_seed = None;
        for seed in 1u64..60 {
            env.reset(Some(seed)).unwrap();
            let (is_day, inside): (bool, u32) = env
                .sim
                .host()
                .lua()
                .load(
                    "local s=...; local cs=s.mobs[1].ent.components.childspawner; return TheWorld.state.isday==true, cs.childreninside or 0",
                )
                .call(&env.state)
                .unwrap();
            if is_day && inside >= 9 {
                day_seed = Some((seed, inside));
                break;
            }
        }
        let (_day_seed, initial_inside) = day_seed.expect("expected daytime T3 den draw");
        // Verify repeated damage + GoHome yields exact 0 net damage and preserves den share,
        // and verify single entitywake per runtime-spawned child.
        let (wake_count, dmg_after_gohome, inside_after_gohome, emerg_dmg, emerg_kills): (
            u32,
            f32,
            u32,
            f32,
            u32,
        ) = env
            .sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                local den = s.mobs[1].ent
                local cs = den.components.childspawner
                local orig_wake = OnEntityWake
                local wakes = {}
                OnEntityWake = function(guid)
                    wakes[guid] = (wakes[guid] or 0) + 1
                    return orig_wake(guid)
                end
                local dx, _, dz = den.Transform:GetWorldPosition()
                local sp = assert(cs:SpawnChild(nil, "spider", 2.0), "daytime spawn must succeed")
                local sp_guid = sp.GUID
                -- Repeatedly damage spiders outside summon range and return them home:
                -- credit must unwind back to 0 without triggering SpawnDefenders.
                sp.Transform:SetPosition(dx + 22.0, 0, dz)
                sp.components.combat:GetAttacked(s.player, 50)
                assert(math.abs(s.damage * s.den_child_count - 0.5) < 0.001,
                       "half a spider should earn half its share of brood damage")
                cs:GoHome(sp)
                for _ = 1, 3 do
                    local sp2 = assert(cs:SpawnChild(nil, "spider", 2.0))
                    sp2.Transform:SetPosition(dx + 22.0, 0, dz)
                    sp2.components.combat:GetAttacked(s.player, 60)
                    cs:GoHome(sp2)
                end
                local dmg_after = s.damage
                local inside_after = cs.childreninside
                -- Emergency warrior must award 0 damage and 0 kills.
                local ew = assert(cs:TrySpawnEmergencyChild(s.player), "expected emergency warrior")
                ew.components.combat:GetAttacked(s.player, ew.components.health.maxhealth + 10)
                local e_dmg, e_kills = s.damage, s.kills
                OnEntityWake = orig_wake
                return wakes[sp_guid] or 0, dmg_after, inside_after, e_dmg, e_kills
            "#,
            )
            .call(&env.state)
            .unwrap();
        assert_eq!(
            wake_count, 0,
            "DoSpawnChild must not fire direct Lua OnEntityWake before host wake pass (F-004)"
        );
        assert!(
            dmg_after_gohome.abs() < 1e-5,
            "goinghome must reverse unconverted damage credit to 0, got {dmg_after_gohome}"
        );
        assert_eq!(
            inside_after_gohome, initial_inside,
            "GoHome must restore childreninside count"
        );
        assert!(
            emerg_dmg.abs() < 1e-5 && emerg_kills == 0,
            "emergency warrior must earn 0 damage/kill shaping: dmg={emerg_dmg}, kills={emerg_kills}"
        );

        // Verify a runtime-spawned spider receives exactly one host-driven entitywake on step().
        let spawned_guid: u32 = env
            .sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                local cs = s.mobs[1].ent.components.childspawner
                local sp = assert(cs:SpawnChild(nil, "spider", 2.5))
                s._wake_cnt = 0
                sp:ListenForEvent("entitywake", function() s._wake_cnt = s._wake_cnt + 1 end)
                return sp.GUID
            "#,
            )
            .call(&env.state)
            .unwrap();
        assert_ne!(spawned_guid, 0);
        let (_, done_mid) = env.step(NativeAction::default()).unwrap();
        assert!(!done_mid);
        let runtime_wakes: u32 = env
            .sim
            .host()
            .lua()
            .load("local s=...; return s._wake_cnt")
            .call(&env.state)
            .unwrap();
        assert_eq!(
            runtime_wakes, 1,
            "runtime-spawned spider must receive exactly one host entitywake"
        );

        // Destroy the den: must drop spidereggsack + >=6 silk, release all remaining children,
        // award the den's own 1.0 damage credit, and NOT trigger production victory yet.
        let (has_eggsack, silk_count, live_released, den_dmg_credit): (bool, u32, u32, f32) = env
            .sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                local den = s.mobs[1].ent
                -- Hit the T3 den with realistic multi-hit damage so OnHit -> SpawnDefenders
                -- drains childreninside across swings before the killing blow, matching DST.
                den.components.combat:GetAttacked(s.player, 200)
                den.components.combat:GetAttacked(s.player, 200)
                den.components.combat:GetAttacked(s.player, den.components.health.maxhealth)
                local eggsack, silk = false, 0
                for _, e in pairs(Ents) do
                    if e:IsValid() then
                        if e.prefab == "spidereggsack" then eggsack = true end
                        if e.prefab == "silk" then silk = silk + 1 end
                    end
                end
                local live = 0
                for _, row in ipairs(s.mobs) do
                    if row.goal and not row.dead and row.ent:IsValid() then
                        live = live + 1
                    end
                end
                return eggsack, silk, live, s.damage
            "#,
            )
            .call(&env.state)
            .unwrap();
        assert!(has_eggsack, "destroying T3 spiderden must drop spidereggsack");
        assert!(silk_count >= 6, "destroying T3 spiderden must drop 6 silk");
        assert!(
            live_released >= initial_inside,
            "destroying T3 den must release all remaining spiders ({live_released} < {initial_inside})"
        );
        assert!(
            (den_dmg_credit - 1.0).abs() < 1e-4,
            "den must retain its own full 1.0 damage budget independent of child GoHome cycles, got {den_dmg_credit}"
        );
        // Step through production Reward::update: must NOT declare victory while spiders live.
        let (_, done_before_clear) = env.step(NativeAction::default()).unwrap();
        assert!(
            !done_before_clear,
            "production Reward::update must not declare victory while released spiders live"
        );
        // Kill every remaining released goal spider and verify production step() reports Victory!
        env.sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                local before = s.kills
                for _, row in ipairs(s.mobs) do
                    if row.goal and not row.dead and row.ent:IsValid() then
                        row.ent.components.combat:GetAttacked(s.player, row.maxhp + 10)
                    end
                end
                assert(s.kills == before, "den children must not pay individual kill bonuses")
                assert(math.abs(s.den_child_dmg - 1) < 0.001, "full brood damage budget must equal one")
                assert(math.abs(s.damage - 2) < 0.001, "den and brood have independent budgets")
            "#,
            )
            .call::<()>(&env.state)
            .unwrap();
        let (_, done_after_clear) = env.step(NativeAction::default()).unwrap();
        assert!(
            done_after_clear,
            "production step() must finish once den and all released spiders are dead"
        );
        assert_eq!(
            env.last_terminal_outcome(),
            Some(TerminalOutcome::Victory),
            "production outcome must be Victory after clearing den and all children (even after GoHome)"
        );

        // 4. Verify OwS2SpiderPackDen bystander-den penalty/zero-reward AND pack-to-den summon
        //    range invariant (F-005), including across the real local val.bin arena bank!
        Arc::get_mut(&mut env.assets).unwrap().mix = vec![Scenario::OwS2SpiderPackDen];
        env.reset(Some(5)).unwrap();
        let (by_hits, by_dmg, by_kills): (u32, f32, u32) = env
            .sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                local den = nil
                for _, row in ipairs(s.mobs) do
                    if row.bystander and row.ent.prefab == "spiderden" then den = row.ent; break end
                end
                assert(den ~= nil, "OwS2SpiderPackDen must register bystander spiderden")
                den.components.combat:GetAttacked(s.player, 34)
                return s.bystander_hits, s.damage, s.kills
            "#,
            )
            .call(&env.state)
            .unwrap();
        assert_eq!(by_hits, 1, "hitting bystander den must increment bystander_hits");
        assert!(
            by_dmg.abs() < 1e-5 && by_kills == 0,
            "hitting bystander den must earn 0 damage/kills: dmg={by_dmg}, kills={by_kills}"
        );

        let val_bank =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../../.local/combat_arenas/val.bin");
        if val_bank.exists() {
            let cfg = PoolOptions {
                real_lua: true,
                scenario: 1,
                seed: 1,
                num_envs: 1,
                shard: Some("overworld".into()),
                scenario_mix: Some(vec!["ow_s2_spider_pack_den".into()]),
                arena_bank_path: Some(val_bank.to_string_lossy().into_owned()),
                ..PoolOptions::default()
            };
            let bank_assets = RealLuaAssets::new(cfg, env.assets.scripts.clone()).unwrap();
            let mut bank_env = RealLuaEnv::new(bank_assets, 0).unwrap();
            for seed in 1u64..=30 {
                bank_env.reset(Some(seed)).unwrap();
                let (max_dist, summon_r, on_creep): (f32, f32, bool) = bank_env
                    .sim
                    .host()
                    .lua()
                    .load(
                        r#"
                        local s = ...
                        local den = nil
                        for _, row in ipairs(s.mobs) do
                            if row.bystander and row.ent.prefab == "spiderden" then den = row.ent; break end
                        end
                        assert(den ~= nil, "missing pack-den")
                        local dx0, _, dz0 = den.Transform:GetWorldPosition()
                        local px, _, pz = s.player.Transform:GetWorldPosition()
                        local max_d = 0
                        for _, row in ipairs(s.mobs) do
                            if row.goal and not row.bystander then
                                local x, _, z = row.ent.Transform:GetWorldPosition()
                                local d = math.sqrt((x - dx0)^2 + (z - dz0)^2)
                                if d > max_d then max_d = d end
                            end
                        end
                        local r = TheWorld.state.isspring and (12.0 * 1.33) or 12.0
                        return max_d, r, TheWorld.GroundCreep:OnCreep(px, 0, pz) == true
                    "#,
                    )
                    .call(&bank_env.state)
                    .unwrap();
                assert!(
                    !on_creep,
                    "seed {seed}: Wilson must spawn off 9u web in val.bin pack-den"
                );
                assert!(
                    max_dist < summon_r,
                    "seed {seed}: every pack spider must start inside warrior summon radius ({max_dist:.2}u < {summon_r:.2}u)"
                );
            }
        }
    }

    #[test]
    fn merm_daytime_sleeptest_runs_without_nil_mermkingmanager() {
        let Some(mut a) = assets(ShardKind::Surface) else {
            return;
        };
        Arc::get_mut(&mut a).unwrap().mix = vec![Scenario::OwS1MermSwamp];
        let mut env = RealLuaEnv::new(a, 1).unwrap();
        // Drop combat target so NocturnalSleepTest reaches merm.lua:594 (mermkingmanager check).
        env.sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                local m = s.mobs[1].ent
                m.components.combat:DropTarget()
                assert(TheWorld.components.mermkingmanager ~= nil)
                assert(m.components.sleeper.sleeptestfn(m) == false)
            "#,
            )
            .call::<()>(&env.state)
            .unwrap();
        for _ in 0..75 {
            env.step(NativeAction::default()).unwrap();
        }
    }

    #[test]
    fn cached_recipe_scan_bit_exact_across_mutations_and_scenarios() {
        let Some(mut a) = assets(ShardKind::Surface) else {
            return;
        };
        Arc::get_mut(&mut a).unwrap().mix = vec![Scenario::OwS2ForageScavenge];
        let mut env = RealLuaEnv::new(a, 0).unwrap();

        let ref_recipes = |env: &RealLuaEnv| -> Vec<(String, bool, bool)> {
            let lua = env.sim.host().lua();
            let tbl: Table = lua
                .load(
                    r#"
                    local pguid = ...
                    local p = Ents[pguid]
                    local builder = p.components.builder
                    local inv = p.components.inventory
                    local inv_open = true
                    if inv and inv.IsOpenedBy then
                        local ok, io_res = pcall(inv.IsOpenedBy, inv, p)
                        if ok then inv_open = (io_res == true) end
                    end
                    local dead = p.components.health and p.components.health:IsDead()
                    local can_act = (not dead) and inv_open
                        and not p:HasTag("playerghost") and not p:HasTag("busy")
                        and not p:HasTag("frozen") and not p:HasTag("electrocuted")
                    local menu = {}
                    for _, rec in pairs(AllRecipes or {}) do
                        if type(rec) == "table" and rec.name and rec.placer == nil then
                            menu[#menu + 1] = rec
                        end
                    end
                    local function sk(r) return math.modf((tonumber(r.sortkey) or 0) * 1000) end
                    table.sort(menu, function(x, y)
                        local kx, ky = sk(x), sk(y)
                        if kx ~= ky then return kx < ky end
                        return x.name < y.name
                    end)
                    local groups = {{}, {}, {}, {}}
                    local trees = builder.accessible_tech_trees
                    local known_levels, proto_levels = {}, {}
                    for i = 1, #menu do
                        local rec = menu[i]
                        if rec.builder_tag == nil or p:HasTag(rec.builder_tag) then
                            local ok_k, knows = pcall(builder.KnowsRecipe, builder, rec, false, known_levels)
                            local known = ok_k and knows == true
                            local eligible = known
                            if not eligible and trees and CanPrototypeRecipe and rec.level then
                                local proto = proto_levels[rec.level]
                                if proto == nil then
                                    local ok_p, cp = pcall(CanPrototypeRecipe, rec.level, trees)
                                    proto = ok_p and cp == true
                                    proto_levels[rec.level] = proto
                                end
                                if proto then
                                    local ok_cl, cl = pcall(builder.CanLearn, builder, rec.name)
                                    eligible = ok_cl and cl == true
                                end
                            end
                            if eligible then
                                local can_build = false
                                if can_act then
                                    local ok_h, has = pcall(builder.HasIngredients, builder, rec)
                                    can_build = ok_h and has == true
                                end
                                local g = groups[(can_build and 0 or 2) + (known and 1 or 2)]
                                g[#g + 1] = {rec.name, can_build, known}
                            end
                        end
                    end
                    local out = {}
                    for gi = 1, 4 do
                        for _, item in ipairs(groups[gi]) do
                            if #out >= 24 then break end
                            out[#out + 1] = item
                        end
                    end
                    return out
                "#,
                )
                .call(env.player.0)
                .unwrap();
            tbl.sequence_values::<Table>()
                .map(|row| {
                    let r = row.unwrap();
                    (
                        r.raw_get::<String>(1).unwrap(),
                        r.raw_get::<bool>(2).unwrap(),
                        r.raw_get::<bool>(3).unwrap(),
                    )
                })
                .collect()
        };

        let check = |env: &mut RealLuaEnv, label: &str| {
            let snap = env.snapshot().unwrap();
            let got: Vec<(String, bool, bool)> = snap
                .recipes
                .iter()
                .map(|r| (r.name.clone(), r.can_build, r.knows_recipe))
                .collect();
            let expected = ref_recipes(env);
            assert_eq!(got, expected, "recipe parity mismatch at stage: {label}");
        };

        check(&mut env, "initial");
        // 1. Add crafting ingredients to inventory
        env.sim
            .host()
            .lua()
            .load(
                r#"
                local p = ThePlayer
                for _, spec in ipairs({{"twigs", 4}, {"cutgrass", 4}, {"flint", 3}, {"log", 4}, {"goldnugget", 2}}) do
                    local it = SpawnPrefab(spec[1])
                    if it.components.stackable then it.components.stackable:SetStackSize(spec[2]) end
                    p.components.inventory:GiveItem(it)
                end
            "#,
            )
            .exec()
            .unwrap();
        check(&mut env, "after_ingredients");

        // 2. Unlock a recipe + grant science tech tree access
        env.sim
            .host()
            .lua()
            .load(
                r#"
                local b = ThePlayer.components.builder
                b:UnlockRecipe("spear")
                b.accessible_tech_trees.SCIENCE = 2
            "#,
            )
            .exec()
            .unwrap();
        check(&mut env, "after_unlock_and_tech");

        // 3. Toggle freebuildmode ON and back OFF
        env.sim
            .host()
            .lua()
            .load("ThePlayer.components.builder.freebuildmode = true")
            .exec()
            .unwrap();
        check(&mut env, "freebuild_on");
        env.sim
            .host()
            .lua()
            .load("ThePlayer.components.builder.freebuildmode = false")
            .exec()
            .unwrap();
        check(&mut env, "freebuild_off");

        // 4. First ingredient held exclusively inside an open inventory's activeitem or overflow (F-006).
        env.sim
            .host()
            .lua()
            .load(
                r#"
                local p = ThePlayer
                p.components.inventory:DestroyContents()
                -- Give flint directly, and place twigs exclusively in an open secondary inventory's activeitem.
                local flint = SpawnPrefab("flint")
                flint.components.stackable:SetStackSize(2)
                p.components.inventory:GiveItem(flint)
                local holder = SpawnPrefab("pigman")
                holder.components.inventory:Open()
                local twigs = SpawnPrefab("twigs")
                twigs.components.stackable:SetStackSize(2)
                holder.components.inventory:SetActiveItem(twigs)
                p.components.inventory.opencontainers[holder] = true
            "#,
            )
            .exec()
            .unwrap();
        check(&mut env, "open_inventory_activeitem");

        env.sim
            .host()
            .lua()
            .load(
                r#"
                local p = ThePlayer
                for c_inst in pairs(p.components.inventory.opencontainers) do
                    if c_inst ~= p and c_inst.components.inventory then
                        local tw = c_inst.components.inventory:GetActiveItem()
                        c_inst.components.inventory:SetActiveItem(nil)
                        local bp = SpawnPrefab("backpack")
                        c_inst.components.inventory:Equip(bp)
                        bp.components.container:GiveItem(tw)
                    end
                end
            "#,
            )
            .exec()
            .unwrap();
        check(&mut env, "open_inventory_overflow");

        // Clean up extra holder before warm reset check.
        env.sim
            .host()
            .lua()
            .load(
                r#"
                local p = ThePlayer
                for c_inst in pairs(p.components.inventory.opencontainers) do
                    p.components.inventory.opencontainers[c_inst] = nil
                    if c_inst:IsValid() then c_inst:Remove() end
                end
            "#,
            )
            .exec()
            .unwrap();

        // 5. Warm reset into another scenario and check across several steps
        Arc::get_mut(&mut env.assets).unwrap().mix = vec![Scenario::OwS2MidfightGearLight];
        env.reset(Some(99)).unwrap();
        check(&mut env, "after_warm_reset");
        for step in 0..4 {
            env.step(NativeAction::default()).unwrap();
            check(&mut env, &format!("step_{step}"));
        }
    }

    #[test]
    fn delayed_snapshot_cadence_bit_exact_parity() {
        for &(k, d) in &[(1u64, 1u32), (2, 1), (2, 2), (2, 3), (2, 5), (3, 1), (3, 2), (3, 4)] {
            let mut full = ObsDelayRing::<u64>::new(d);
            let mut fast = ObsDelayRing::<u64>::new(d);
            full.push(0, 0);
            fast.push(0, 0);
            for step in 1u64..=20 {
                for sub in 1..=k {
                    let t = (step - 1) * k + sub;
                    full.push(t, t);
                    if (t + u64::from(d)).is_multiple_of(k) {
                        fast.push(t, t);
                    }
                }
                let elapsed = step * k;
                let expected = *full.read_at(elapsed).unwrap();
                let actual = fast.take_at(elapsed, k).unwrap();
                assert_eq!(
                    actual, expected,
                    "take_at mismatch for k={k}, d={d} at step={step} elapsed={elapsed}"
                );
            }
        }

        let Some(base_assets) = assets(ShardKind::Surface) else {
            return;
        };
        for d in [1u32, 2, 3] {
            let cfg = PoolOptions {
                real_lua: true,
                scenario: 1,
                seed: 77,
                num_envs: 1,
                obs_delay_ticks: Some(d),
                rtt_mean_ms: Some(0.0),
                ticks_per_step: Some(2),
                ..PoolOptions::default()
            };
            let a = RealLuaAssets::new(cfg, base_assets.scripts.clone()).unwrap();
            let mut env = RealLuaEnv::new(a, 0).unwrap();
            assert_eq!(env.view().tick, 0);
            for step in 1u64..=8 {
                let (_, done) = env.step(NativeAction::default()).unwrap();
                if done {
                    break;
                }
                let expected_tick = (step * 2).saturating_sub(u64::from(d));
                assert_eq!(
                    env.view().tick,
                    expected_tick,
                    "RealLuaEnv delayed tick mismatch for delay={d} step={step}"
                );
            }
        }
    }

    #[test]
    fn ow_s1_tentacle_solo_starts_emerged_and_attackable() {
        let Some(mut a) = assets(ShardKind::Surface) else {
            return;
        };
        Arc::get_mut(&mut a).unwrap().mix = vec![Scenario::OwS1TentacleSolo];
        let mut env = RealLuaEnv::new(a, 0).unwrap();
        for seed in 1u64..=6 {
            env.reset(Some(seed)).unwrap();
            let view = env.view();
            let tentacle = view
                .entities
                .iter()
                .find(|e| e.prefab == "tentacle")
                .unwrap_or_else(|| panic!("seed {seed}: tentacle must be visible on step 0"));
            assert!(
                tentacle.is_designated_target,
                "seed {seed}: tentacle must be marked as designated target"
            );
            assert_eq!(
                tentacle.primary_action.as_deref(),
                Some("ATTACK"),
                "seed {seed}: emerged tentacle must expose legal WORLD_PRIMARY ATTACK on step 0"
            );
            let dist = (tentacle.x - view.player.x).hypot(tentacle.z - view.player.z);
            assert!(
                (4.0..=6.0).contains(&dist),
                "seed {seed}: tentacle spawn dist {dist:.2}u must be in (4.0, 6.0)u"
            );
            assert_eq!(env.last_step_damage(), 0.0);
            // Step 10 policy steps standing still at 4.8u: tentacle stays emerged & targetable
            // (inside 6u stop-attack dist) without hitting Wilson (outside 4u attack dist).
            for _ in 0..10 {
                let (_, done) = env.step(NativeAction::default()).unwrap();
                assert!(!done, "seed {seed}: must not terminate while standing at 4.8u");
            }
            let view_after = env.view();
            let tentacle_after = view_after
                .entities
                .iter()
                .find(|e| e.prefab == "tentacle")
                .expect("tentacle stays visible");
            assert_eq!(
                tentacle_after.primary_action.as_deref(),
                Some("ATTACK"),
                "seed {seed}: tentacle must remain emerged and attackable at 4.8u"
            );
        }
    }

    #[test]
    fn out_of_range_lane_index_returns_pool_error_without_panic() {
        let Some(mut a) = assets(ShardKind::Surface) else {
            return;
        };
        Arc::get_mut(&mut a).unwrap().lane_scenarios =
            Some(vec![Scenario::SpiderCombat, Scenario::OwS1TentacleSolo]);
        let err = match RealLuaEnv::new(a, 2) {
            Ok(_) => panic!("expected Pool error for out-of-range lane index"),
            Err(e) => e,
        };
        let msg = err.to_string();
        assert!(
            msg.contains("lane index 2") && msg.contains("len 2"),
            "unexpected error: {msg}"
        );
    }

    #[test]
    fn f001_toss_rejects_use_item_rpc_and_delayed_turn_keeps_client_target() {
        let Some(mut a) = assets(ShardKind::Surface) else {
            return;
        };
        {
            let cfg = Arc::get_mut(&mut a).unwrap();
            cfg.mix = vec![Scenario::OwS1SpiderZeroHit];
            cfg.options.torch_toss_skill = Some(true);
            cfg.options.rtt_mean_ms = Some(200.0);
            cfg.options.rtt_jitter_ms = Some(0.0);
            cfg.options.obs_delay_ticks = Some(0);
        }
        let mut env = RealLuaEnv::new(a, 0).unwrap();
        // Equip a fresh torch, park Wilson facing East (rot = 0), and verify UseItemFromInvTile("TOSS")
        // is rejected directly by dst-sim (matching live DST inventory.lua semantics).
        let torch_guid: u32 = env
            .sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                local p = s.player
                local inv = p.components.inventory
                local t = SpawnPrefab("torch")
                assert(inv:GiveItem(t))
                inv:Equip(t)
                p.Transform:SetRotation(0)
                s._test_torch = t
                return t.GUID
            "#,
            )
            .call(&env.state)
            .unwrap();
        dispatch_client_rpc(
            &mut env.sim,
            &crate::ClientRpc::UseItemFromInvTile {
                action: "TOSS".to_owned(),
                item_guid: dst_core::Guid(torch_guid),
            },
        )
        .unwrap();
        for _ in 0..4 {
            env.sim.step_tick().unwrap();
        }
        let still_held: bool = env
            .sim
            .host()
            .lua()
            .load("local s = ...; return s.player.components.inventory:GetEquippedItem(EQUIPSLOTS.HANDS) == s._test_torch")
            .call(&env.state)
            .unwrap();
        assert!(
            still_held,
            "UseItemFromInvTile(TOSS) must be rejected and leave torch equipped"
        );

        // F-010: Raw LeftClick(TOSS) must also be rejected (wilson.lua requires right-click).
        let (px_lc, pz_lc): (f32, f32) = (env.view().player.x, env.view().player.z);
        dispatch_client_rpc(
            &mut env.sim,
            &crate::ClientRpc::LeftClick {
                action: "TOSS".to_owned(),
                x: px_lc + 1.5,
                z: pz_lc,
                target: None,
            },
        )
        .unwrap();
        for _ in 0..4 {
            env.sim.step_tick().unwrap();
        }
        let still_held_lc: bool = env
            .sim
            .host()
            .lua()
            .load("local s = ...; return s.player.components.inventory:GetEquippedItem(EQUIPSLOTS.HANDS) == s._test_torch")
            .call(&env.state)
            .unwrap();
        assert!(
            still_held_lc,
            "LeftClick(TOSS) must be rejected and leave torch equipped"
        );

        // Now refresh obs facing East, capture the client-resolved target `(tx, tz)`,
        // queue native INV_USE(0) TOSS under 200ms RTT, then turn 180 deg West BEFORE arrival!
        env.step(NativeAction::default()).unwrap();
        let (px0, pz0): (f32, f32) = (env.view().player.x, env.view().player.z);
        let [tx, tz] = env.view().inv[0]
            .as_ref()
            .and_then(|s| s.toss_target)
            .expect("equipped torch must advertise client-resolved toss_target");
        assert!(
            tx > px0 + 0.5,
            "facing East (rot=0) must resolve toss_target east of player: px0={px0}, tx={tx}"
        );

        env.step(NativeAction {
            verb: crate::NativeVerb::InvUse as u8,
            arg1: 0,
            ..NativeAction::default()
        })
        .unwrap();
        // Rotate 180 deg West while the RightClick(TOSS, tx, tz) RPC is still in flight!
        env.sim
            .host()
            .lua()
            .load("local s = ...; s.player.Transform:SetRotation(180)")
            .call::<()>(&env.state)
            .unwrap();

        let mut landed = false;
        let mut land_pos = (0.0f32, 0.0f32);
        for _ in 0..30 {
            env.step(NativeAction::default()).unwrap();
            let (is_ground, lx, lz): (bool, f32, f32) = env
                .sim
                .host()
                .lua()
                .load(
                    r#"
                    local s = ...
                    local t = s._test_torch
                    if not (t and t:IsValid()) then return false, 0, 0 end
                    local x, _, z = t.Transform:GetWorldPosition()
                    local held = s.player.components.inventory:GetEquippedItem(EQUIPSLOTS.HANDS) == t
                    local on_ground = (not held) and t.components.inventoryitem ~= nil and t.components.inventoryitem.canbepickedup == true
                    return on_ground, x, z
                "#,
                )
                .call(&env.state)
                .unwrap();
            if is_ground {
                landed = true;
                land_pos = (lx, lz);
                break;
            }
        }
        assert!(landed, "tossed torch must land on the ground");
        let dist_to_client_target = (land_pos.0 - tx).hypot(land_pos.1 - tz);
        assert!(
            land_pos.0 > px0 + 0.25 && dist_to_client_target < 1.25,
            "delayed turn must not redirect landing point: player=({px0:.2},{pz0:.2}) target=({tx:.2},{tz:.2}) landed=({:.2},{:.2})",
            land_pos.0,
            land_pos.1
        );
    }

    #[test]
    fn f002_empty_hands_crafted_torch_auto_equip_toss_gates_victory() {
        let Some(mut a) = assets(ShardKind::Surface) else {
            return;
        };
        {
            let cfg = Arc::get_mut(&mut a).unwrap();
            cfg.mix = vec![Scenario::OwS1SpiderZeroHit];
            cfg.options.torch_toss_skill = Some(true);
        }
        let mut env = RealLuaEnv::new(a, 0).unwrap();
        // Clear hands and give exact ingredients for a torch (2 twigs + 2 cutgrass).
        env.sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                local inv = s.player.components.inventory
                local held = inv:GetEquippedItem(EQUIPSLOTS.HANDS)
                if held then inv:Unequip(EQUIPSLOTS.HANDS); held:Remove() end
                for _, spec in ipairs({{"twigs", 2}, {"cutgrass", 2}}) do
                    local it = SpawnPrefab(spec[1])
                    it.components.stackable:SetStackSize(spec[2])
                    assert(inv:GiveItem(it))
                end
            "#,
            )
            .call::<()>(&env.state)
            .unwrap();
        env.step(NativeAction::default()).unwrap();
        assert!(env.view().inv[0].is_none(), "hands must start empty");
        let torch_rec = env
            .view()
            .recipes
            .iter()
            .position(|r| r.name == "torch" && r.can_build)
            .expect("torch recipe must be buildable");

        // Native CRAFT -> Builder auto-equips the new torch into empty hands without firing itemget!
        env.step(NativeAction {
            verb: crate::NativeVerb::Craft as u8,
            arg1: torch_rec as u8,
            ..NativeAction::default()
        })
        .unwrap();
        let mut crafted_equipped = false;
        for _ in 0..20 {
            env.step(NativeAction::default()).unwrap();
            if env.view().inv[0].as_ref().is_some_and(|s| s.prefab == "torch") {
                crafted_equipped = true;
                break;
            }
        }
        assert!(crafted_equipped, "crafted torch must auto-equip into empty hands");

        // Record torch ref and toss it natively.
        env.sim
            .host()
            .lua()
            .load("local s = ...; s._crafted_torch = s.player.components.inventory:GetEquippedItem(EQUIPSLOTS.HANDS)")
            .call::<()>(&env.state)
            .unwrap();
        assert_eq!(env.view().masks.inv_use_mask[0], 1);
        env.step(NativeAction {
            verb: crate::NativeVerb::InvUse as u8,
            arg1: 0,
            ..NativeAction::default()
        })
        .unwrap();
        let mut landed = false;
        for _ in 0..25 {
            env.step(NativeAction::default()).unwrap();
            let ok: bool = env
                .sim
                .host()
                .lua()
                .load("local s = ...; local t = s._crafted_torch; return t ~= nil and t:IsValid() and t.components.inventoryitem.owner == nil and t.components.inventoryitem.canbepickedup == true")
                .call(&env.state)
                .unwrap();
            if ok {
                landed = true;
                break;
            }
        }
        assert!(landed, "crafted auto-equipped torch must land on ground");

        // Kill all goal mobs -> Victory MUST WAIT because the crafted torch is tracked in light_owned!
        env.sim
            .host()
            .lua()
            .load("local s = ...; for _, row in ipairs(s.mobs) do if row.goal then row.ent.components.health:Kill() end end")
            .call::<()>(&env.state)
            .unwrap();
        let (_, done_while_dropped) = env.step(NativeAction::default()).unwrap();
        assert!(
            !done_while_dropped,
            "Victory must wait for recovery of auto-equipped crafted torch"
        );

        // Pick up the crafted torch -> Victory!
        env.sim
            .host()
            .lua()
            .load("local s = ...; assert(s.player.components.inventory:GiveItem(s._crafted_torch))")
            .call::<()>(&env.state)
            .unwrap();
        let (_, done_recovered) = env.step(NativeAction::default()).unwrap();
        assert!(done_recovered);
        assert_eq!(env.last_terminal_outcome(), Some(TerminalOutcome::Victory));
    }

    #[test]
    fn f003_torch_toss_skill_activates_legal_prerequisites_and_resets_cleanly() {
        let Some(mut a) = assets(ShardKind::Surface) else {
            return;
        };
        {
            let cfg = Arc::get_mut(&mut a).unwrap();
            cfg.mix = vec![Scenario::OwS1SpiderZeroHit];
            cfg.options.torch_toss_skill = Some(true);
        }
        let mut env = RealLuaEnv::new(a, 0).unwrap();

        let check_skills = |env: &RealLuaEnv| -> (bool, bool, bool, bool, f32) {
            env.sim
                .host()
                .lua()
                .load(
                    r#"
                    local s = ...
                    local stu = s.player.components.skilltreeupdater
                    local s1 = stu:IsActivated("wilson_torch_1")
                    local s2 = stu:IsActivated("wilson_torch_2")
                    local s3 = stu:IsActivated("wilson_torch_3")
                    local s7 = stu:IsActivated("wilson_torch_7")
                    local t = SpawnPrefab("torch")
                    s.player.components.inventory:Equip(t)
                    local rate = t.components.fueled.rate * t.components.fueled.rate_modifiers:Get()
                    s.player.components.inventory:Unequip(EQUIPSLOTS.HANDS)
                    t:Remove()
                    return s1, s2, s3, s7, rate
                "#,
                )
                .call(&env.state)
                .unwrap()
        };

        // 1. Enabled: all 3 prerequisite duration skills + wilson_torch_7 active; fuel rate < 1.0!
        let (s1, s2, s3, s7, rate_on) = check_skills(&env);
        assert!(s1 && s2 && s3 && s7, "all 4 legal torch skills must be active");
        assert!(
            rate_on < 0.99,
            "wilson_torch_1..3 prerequisites must reduce torch fuel drain rate (<1.0), got {rate_on}"
        );

        // 2. Warm reset with skill OFF: all 4 skills deactivated; baseline fuel rate == 1.0!
        Arc::get_mut(&mut env.assets).unwrap().options.torch_toss_skill = Some(false);
        env.reset(Some(42)).unwrap();
        let (s1, s2, s3, s7, rate_off) = check_skills(&env);
        assert!(!s1 && !s2 && !s3 && !s7, "all 4 torch skills must deactivate on warm reset");
        assert!(
            (rate_off - 1.0).abs() < 1e-4,
            "baseline torch fuel drain rate must return to 1.0 when skills are off, got {rate_off}"
        );

        // 3. Warm reset back ON: all 4 skills re-activated and rate matches enabled!
        Arc::get_mut(&mut env.assets).unwrap().options.torch_toss_skill = Some(true);
        env.reset(Some(43)).unwrap();
        let (s1, s2, s3, s7, rate_back_on) = check_skills(&env);
        assert!(s1 && s2 && s3 && s7, "all 4 torch skills must re-activate cleanly");
        assert!((rate_back_on - rate_on).abs() < 1e-5);
    }

    #[test]
    fn f004_forced_torch_toss_skill_preserves_spawn_seed_and_initial_obs() {
        let Some(mut a_rand) = assets(ShardKind::Surface) else {
            return;
        };
        {
            let cfg = Arc::get_mut(&mut a_rand).unwrap();
            cfg.mix = vec![Scenario::OwS1SpiderZeroHit];
            cfg.options.seed = 2026;
            cfg.options.torch_toss_skill = None;
        }
        let env_rand = RealLuaEnv::new(a_rand, 0).unwrap();
        let sampled_skill = env_rand.view().player.has_torch_toss;

        let Some(mut a_pin) = assets(ShardKind::Surface) else {
            return;
        };
        {
            let cfg = Arc::get_mut(&mut a_pin).unwrap();
            cfg.mix = vec![Scenario::OwS1SpiderZeroHit];
            cfg.options.seed = 2026;
            cfg.options.torch_toss_skill = Some(sampled_skill);
        }
        let env_pin = RealLuaEnv::new(a_pin, 0).unwrap();

        let mut obs_r = [0.0f32; NATIVE_V1_FLAT_OBS_DIM];
        let mut ids_r = [0u32; NATIVE_V1_FLAT_ID_DIM];
        let mut masks_r = [0u8; NATIVE_V1_FLAT_MASK_DIM];
        let mut priv_r = [0.0f32; PRIV_DIM];
        env_rand
            .encode(&mut obs_r, &mut ids_r, &mut masks_r, Some(&mut priv_r))
            .unwrap();

        let mut obs_p = [0.0f32; NATIVE_V1_FLAT_OBS_DIM];
        let mut ids_p = [0u32; NATIVE_V1_FLAT_ID_DIM];
        let mut masks_p = [0u8; NATIVE_V1_FLAT_MASK_DIM];
        let mut priv_p = [0.0f32; PRIV_DIM];
        env_pin
            .encode(&mut obs_p, &mut ids_p, &mut masks_p, Some(&mut priv_p))
            .unwrap();

        assert_eq!(obs_r, obs_p, "pinning sampled torch_toss_skill must preserve initial obs bit-for-bit");
        assert_eq!(ids_r, ids_p, "pinning sampled torch_toss_skill must preserve initial ids bit-for-bit");
        assert_eq!(masks_r, masks_p, "pinning sampled torch_toss_skill must preserve initial masks bit-for-bit");
        assert_eq!(priv_r, priv_p, "pinning sampled torch_toss_skill must preserve initial priv_obs bit-for-bit");
    }

    #[test]
    fn f005_scavenging_victory_waits_for_dropped_lantern_recovery() {
        let Some(mut a) = assets(ShardKind::Caves) else {
            return;
        };
        Arc::get_mut(&mut a).unwrap().mix = vec![Scenario::CvS2ForageCaves];
        let mut env = RealLuaEnv::new(a, 0).unwrap();
        assert_eq!(env.task.mode, TaskMode::ForageSurvive);

        // Drop Wilson's starting lantern right at his feet (< 4u) and collect ALL required loot.
        env.sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                local inv = s.player.components.inventory
                local l = inv:GetEquippedItem(EQUIPSLOTS.HANDS)
                    or inv:FindItem(function(i) return i.prefab == "lantern" end)
                assert(l and l.prefab == "lantern", "CvS2ForageCaves must start with a lantern")
                inv:DropItem(l, true, true)
                s._test_lantern = l
                for _, item in pairs(s.loot) do
                    if item:IsValid() then
                        assert(inv:GiveItem(item))
                    end
                end
            "#,
            )
            .call::<()>(&env.state)
            .unwrap();
        let o: Outcome = env.outcome.call(&env.state).unwrap();
        assert_eq!(o.10, 0, "all required scavenging loot must be collected");
        assert_eq!(o.14, 1, "dropped lantern must still count as recoverable_abandoned");
        assert_eq!(o.13, 0.0, "lantern at Wilson's feet must have 0 far-end distance penalty");

        let (_, done_while_dropped) = env.step(NativeAction::default()).unwrap();
        assert!(
            !done_while_dropped,
            "CvS2ForageCaves scavenging Victory must wait until dropped lantern is recovered"
        );

        // Recover lantern -> immediate Victory!
        env.sim
            .host()
            .lua()
            .load("local s = ...; assert(s.player.components.inventory:GiveItem(s._test_lantern))")
            .call::<()>(&env.state)
            .unwrap();
        let (_, done_recovered) = env.step(NativeAction::default()).unwrap();
        assert!(done_recovered);
        assert_eq!(env.last_terminal_outcome(), Some(TerminalOutcome::Victory));
    }

    #[test]
    fn f009_active_cursor_item_suppresses_toss_at_obs_and_delivery() {
        let Some(mut a) = assets(ShardKind::Surface) else {
            return;
        };
        {
            let cfg = Arc::get_mut(&mut a).unwrap();
            cfg.mix = vec![Scenario::OwS1SpiderZeroHit];
            cfg.options.torch_toss_skill = Some(true);
            cfg.options.rtt_mean_ms = Some(200.0);
            cfg.options.rtt_jitter_ms = Some(0.0);
            cfg.options.obs_delay_ticks = Some(0);
        }
        let mut env = RealLuaEnv::new(a, 0).unwrap();

        // 1. Equipped torch + active cursor item (twigs) at observation time -> TOSS suppressed!
        env.sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                local inv = s.player.components.inventory
                local t = SpawnPrefab("torch")
                assert(inv:GiveItem(t))
                inv:Equip(t)
                s._test_torch = t
                local tw = SpawnPrefab("twigs")
                inv:SetActiveItem(tw)
                s._test_twigs = tw
            "#,
            )
            .call::<()>(&env.state)
            .unwrap();
        env.step(NativeAction::default()).unwrap();
        assert!(env.view().player.has_active_item);
        assert_eq!(
            env.view().masks.inv_use_mask[0], 0,
            "active cursor item must suppress INV_USE(0) TOSS at observation time"
        );
        assert_eq!(env.view().inv[0].as_ref().unwrap().use_action, None);
        assert_eq!(env.view().inv[0].as_ref().unwrap().toss_target, None);

        // 2. Clear active cursor item -> TOSS is legal; queue INV_USE(0) under 200ms RTT,
        //    then place twigs back onto active cursor BEFORE the RPC arrives -> delivery rejects TOSS!
        env.sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                local inv = s.player.components.inventory
                inv:SetActiveItem(nil)
            "#,
            )
            .call::<()>(&env.state)
            .unwrap();
        env.step(NativeAction::default()).unwrap();
        assert!(!env.view().player.has_active_item);
        assert_eq!(env.view().masks.inv_use_mask[0], 1);
        assert_eq!(env.view().masks.inv_use_actions[0].as_deref(), Some("TOSS"));

        env.step(NativeAction {
            verb: crate::NativeVerb::InvUse as u8,
            arg1: 0,
            ..NativeAction::default()
        })
        .unwrap();
        env.sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                local tw = SpawnPrefab("twigs")
                s.player.components.inventory:SetActiveItem(tw)
            "#,
            )
            .call::<()>(&env.state)
            .unwrap();
        for _ in 0..15 {
            env.step(NativeAction::default()).unwrap();
        }
        let still_held: bool = env
            .sim
            .host()
            .lua()
            .load("local s = ...; return s.player.components.inventory:GetEquippedItem(EQUIPSLOTS.HANDS) == s._test_torch")
            .call(&env.state)
            .unwrap();
        assert!(
            still_held,
            "rpc.click must reject TOSS when cursor becomes occupied during RPC latency"
        );
    }

    #[test]
    fn phase1_fight_timeout_closes_flee_loophole_and_rewards_fast_clean_dps() {
        let untouched = Outcome(
            false, false, 0.0, 0, 0.0, 0.0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0, 150.0, 0, 1.0,
        );
        let dead = Outcome(
            true, false, 0.5, 0, 150.0, 0.0, 5, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0, 0.0, 0, 0.5,
        );
        let (to_r, to_done) = Reward::default().update(
            untouched,
            TaskMode::FightClear,
            true,
            false,
            true,
            1.0,
            RewardConfig::default(),
        );
        let (dead_r, dead_done) = Reward::default().update(
            dead,
            TaskMode::FightClear,
            false,
            false,
            true,
            0.3,
            RewardConfig::default(),
        );
        assert_eq!(to_done, Some(TerminalOutcome::Timeout));
        assert_eq!(dead_done, Some(TerminalOutcome::Death));
        assert!(
            to_r <= dead_r,
            "untouched FightClear timeout ({to_r}) must be at least as costly as fighting & dying ({dead_r})"
        );

        let clean_win = Outcome(
            false, true, 1.0, 1, 0.0, 0.0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0, 150.0, 0, 0.0,
        );
        let fast_clean = Reward::default()
            .update(
                clean_win,
                TaskMode::FightClear,
                false,
                false,
                true,
                0.15,
                RewardConfig::default(),
            )
            .0;
        let slow_clean = Reward::default()
            .update(
                clean_win,
                TaskMode::FightClear,
                false,
                false,
                true,
                0.90,
                RewardConfig::default(),
            )
            .0;
        let sloppy_win = Outcome(
            false, true, 1.0, 1, 60.0, 0.0, 3, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0, 90.0, 0, 0.0,
        );
        let fast_sloppy = Reward::default()
            .update(
                sloppy_win,
                TaskMode::FightClear,
                false,
                false,
                true,
                0.15,
                RewardConfig::default(),
            )
            .0;
        assert!(
            fast_clean > slow_clean + 0.8,
            "fast clean kill ({fast_clean}) must strongly beat slow timid kill ({slow_clean})"
        );
        assert!(
            fast_clean > fast_sloppy + 2.5,
            "zero-hit fast kill ({fast_clean}) must strongly beat face-tank kill ({fast_sloppy})"
        );

        // Engagement stall: charges after 90-step grace when visible hostile is untouched,
        // pauses during active attack windup or darkness, and stays capped at 2.0.
        let mut view = ZeroCheatView::default();
        view.entities.push(crate::ClientEntitySnap {
            guid: Guid(99),
            has_combat: true,
            is_hostile: true,
            x: 8.0,
            z: 0.0,
            ..Default::default()
        });
        let mut rew = Reward::default();
        for _ in 0..90 {
            assert_eq!(
                rew.engagement_stall_cost(
                    TaskMode::FightClear,
                    &untouched,
                    &view,
                    true,
                    RewardConfig::default()
                ),
                0.0
            );
        }
        let charge1 = rew.engagement_stall_cost(
            TaskMode::FightClear,
            &untouched,
            &view,
            true,
            RewardConfig::default(),
        );
        assert!(charge1 > 0.0);
        // Pause during dodge window (enemy attacking within 7u).
        view.entities[0].x = 5.0;
        view.entities[0].attacking = true;
        assert_eq!(
            rew.engagement_stall_cost(
                TaskMode::FightClear,
                &untouched,
                &view,
                true,
                RewardConfig::default()
            ),
            0.0
        );
        // Corner pinning charges when >= 5 clr8 rays < 3.5u and boss within 9u.
        view.env.clr8 = [0.1, 0.1, 0.1, 0.1, 0.1, 0.5, 0.5, 0.5];
        view.entities[0].is_epic = true;
        let ag_cfg = RewardConfig {
            guardian: true,
            chasm_room: true,
            ..Default::default()
        };
        for _ in 0..15 {
            assert_eq!(rew.corner_pin_cost(&untouched, &view, ag_cfg), 0.0);
        }
        assert!(rew.corner_pin_cost(&untouched, &view, ag_cfg) > 0.0);
    }

    #[test]
    fn phase1_shuffled_cluttered_inventories_and_ag_shadow_realism() {
        let Some(mut assets) = assets(ShardKind::Caves) else {
            return;
        };
        Arc::get_mut(&mut assets).unwrap().mix = vec![Scenario::AncientGuardian];
        let mut env = RealLuaEnv::new(assets, 0).unwrap();
        let mut saw_low_sanity = false;
        let mut saw_high_sanity = false;
        let mut saw_overflow_items = false;
        let mut saw_shuffled_gaps = false;
        let mut low_sanity_seed = None;
        let mut high_sanity_seed = None;
        for seed in 1u64..40 {
            env.reset(Some(seed)).unwrap();
            let v = env.view();
            if v.player.sanity < 100.0 {
                saw_low_sanity = true;
                low_sanity_seed.get_or_insert(seed);
            } else {
                saw_high_sanity = true;
                high_sanity_seed.get_or_insert(seed);
            }
            let main_occupied: Vec<usize> = (3..18).filter(|&s| v.inv[s].is_some()).collect();
            let ov_occupied: Vec<usize> = (18..32).filter(|&s| v.inv[s].is_some()).collect();
            if !ov_occupied.is_empty() {
                saw_overflow_items = true;
            }
            if let Some(&max_s) = main_occupied.last() {
                if main_occupied.len() < (max_s - 3 + 1) {
                    saw_shuffled_gaps = true;
                }
            }
            assert!(
                main_occupied.len() + ov_occupied.len() >= 10,
                "T5 AG kit should have cluttered survival inventory, got {}",
                main_occupied.len() + ov_occupied.len()
            );
        }
        assert!(saw_low_sanity && saw_high_sanity, "AG must mix low and high sanity arrivals");
        assert!(saw_overflow_items, "AG T5 backpack episodes must place items in overflow slots");
        assert!(saw_shuffled_gaps, "Fisher-Yates slot shuffling must leave random slot positions");

        // Verify low-sanity (insane <= 15%) AG spawns a standard insanity shadow (crawlinghorror /
        // terrorbeak, NEVER fissure crawlingnightmare/nightmarebeak) and killing it restores sanity.
        env.reset(low_sanity_seed).unwrap();
        env.sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                s.player.components.sanity:SetPercent(0.10)
                for _, row in ipairs(s.mobs) do
                    if row.ent and row.ent:IsValid() then row.ent:StopBrain() end
                end
            "#,
            )
            .call::<()>(&env.state)
            .unwrap();
        let mut spawned_prefab: Option<String> = None;
        for _ in 0..320 {
            if env.step(NativeAction::default()).unwrap().1 {
                break;
            }
            let sh_prefab: Option<String> = env
                .sim
                .host()
                .lua()
                .load("local s = ...; return s.ag_active_shadow and s.ag_active_shadow.prefab or nil")
                .call(&env.state)
                .unwrap();
            if sh_prefab.is_some() {
                spawned_prefab = sh_prefab;
                break;
            }
        }
        assert!(
            matches!(spawned_prefab.as_deref(), Some("crawlinghorror" | "terrorbeak")),
            "insane AG arrival must spawn standard insanity shadow (crawlinghorror/terrorbeak), got {spawned_prefab:?}"
        );
        let (san_before, san_after): (f32, f32) = env
            .sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                local before = s.player.components.sanity.current
                s.ag_active_shadow.components.combat:GetAttacked(s.player, 1000)
                local after = s.player.components.sanity.current
                return before, after
            "#,
            )
            .call(&env.state)
            .unwrap();
        assert!(
            san_after > san_before + 10.0,
            "killing AG insanity shadow must restore sanity natively (before={san_before}, after={san_after})"
        );

        // Verify high-sanity AG arrival (>= 50%) suppresses Ruins shadow spawns.
        env.reset(high_sanity_seed).unwrap();
        env.sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                s.player.components.sanity:SetPercent(0.85)
                for _, row in ipairs(s.mobs) do
                    if row.ent and row.ent:IsValid() then row.ent:StopBrain() end
                end
            "#,
            )
            .call::<()>(&env.state)
            .unwrap();
        for _ in 0..320 {
            if env.step(NativeAction::default()).unwrap().1 {
                break;
            }
            let has_sh: bool = env
                .sim
                .host()
                .lua()
                .load("return ... and (...).ag_active_shadow ~= nil")
                .call(&env.state)
                .unwrap();
            assert!(!has_sh, "high-sanity AG arrival must not spawn a Ruins shadow");
        }
    }

    #[test]
    fn corner_pin_cost_uses_world_units_for_clr8_rays() {
        let mut reward = Reward::default();
        let outcome = Outcome(
            false, false, 0.0, 0, 0.0, 0.0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0, 150.0, 0, 1.0,
        );
        let cfg = RewardConfig {
            guardian: true,
            ..RewardConfig::default()
        };
        let mut view = ZeroCheatView::default();
        view.entities.push(crate::ClientEntitySnap {
            x: 5.0,
            z: 0.0,
            is_epic: true,
            has_combat: true,
            is_hostile: true,
            is_aggroed: true,
            ..crate::ClientEntitySnap::default()
        });

        // Rays at 4.5 world units (>= 3.5u): no corner pin penalty even after 20 steps.
        view.env.clr8 = [4.5; 8];
        for _ in 0..20 {
            assert_eq!(reward.corner_pin_cost(&outcome, &view, cfg), 0.0);
        }

        // Realistic nearby walls at 1.5..2.5 world units (< 3.5u, >= 5 rays): triggers after 15 steps!
        view.env.clr8 = [1.5, 2.0, 2.5, 2.0, 1.5, 3.0, 8.0, 10.0];
        for _ in 0..15 {
            assert_eq!(reward.corner_pin_cost(&outcome, &view, cfg), 0.0);
        }
        let pen = reward.corner_pin_cost(&outcome, &view, cfg);
        assert!(pen > 0.0, "expected corner pin penalty for walls at 1.5-3.0 world units, got {pen}");
    }

    fn write_synthetic_locked_test_dstca001(tag: &str) -> std::path::PathBuf {
        let mut buf = Vec::new();
        // 64B header: version=1, split=2 (Test), 1 arena, 1 obstacle, 1 light, 1 web, 1 spawn.
        buf.extend_from_slice(b"DSTCA001");
        for v in [1u32, 2, 1, 1, 1, 1, 1, 1600, 16, 16, 16, 16] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(&[0u8; 8]);
        assert_eq!(buf.len(), 64);

        // 1600B ArenaRecord: split=2 (Test), shard=0 (Surface), source=2 (proc), archetype=0 (open).
        buf.extend_from_slice(&9001u32.to_le_bytes());
        buf.extend_from_slice(&[2u8, 0, 2, 0]);
        for f in [64.0f32, 1.0, -32.0, -32.0, 1.0] {
            buf.extend_from_slice(&f.to_le_bytes());
        }
        buf.extend_from_slice(&70001u32.to_le_bytes());
        for v in [0u32, 1, 0, 1, 0, 1, 0, 1] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for _ in 0..64 {
            buf.extend_from_slice(&u64::MAX.to_le_bytes()); // passable_grid
        }
        for _ in 0..64 {
            buf.extend_from_slice(&0u64.to_le_bytes()); // road_grid
        }
        for _ in 0..64 {
            buf.extend_from_slice(&0u64.to_le_bytes()); // web_grid
        }
        // 1 Obstacle, 1 Light, 1 Web, 1 Spawn (16B each).
        for &(a, b, c, k, fl) in &[
            (10.0f32, 10.0f32, 1.0f32, 2u8, 2u8),
            (-8.0, 0.0, 4.0, 4, 1),
            (14.0, -14.0, 4.0, 0, 1),
            (0.0, 0.0, 4.0, 0, 1),
        ] {
            buf.extend_from_slice(&a.to_le_bytes());
            buf.extend_from_slice(&b.to_le_bytes());
            buf.extend_from_slice(&c.to_le_bytes());
            buf.push(k);
            buf.push(fl);
            buf.extend_from_slice(&0u16.to_le_bytes());
        }
        let path = std::env::temp_dir().join(format!(
            "dst-rl-synth-split2-{}-{tag}.bin",
            std::process::id()
        ));
        std::fs::write(&path, &buf).expect("write synthetic split-2 DSTCA001 fixture");
        path
    }

    #[test]
    fn locked_test_bank_requires_triple_eval_gate() {
        let Some(base) = assets(ShardKind::Surface) else {
            return;
        };
        let path = write_synthetic_locked_test_dstca001("triple-gate");
        let bank_str = path.to_string_lossy().into_owned();
        let make_opts = |allow: Option<bool>, seed: u64, priv_obs: Option<bool>| PoolOptions {
            real_lua: true,
            num_envs: 1,
            seed,
            shard: Some("overworld".into()),
            scenario_mix: Some(vec!["ow_s1_spider_zero_hit".into()]),
            arena_bank_path: Some(bank_str.clone()),
            enable_priv_obs: priv_obs,
            allow_locked_test_eval: allow,
            ..Default::default()
        };

        // 1. Default (None) and Some(false) must reject split-2 bank even with eval seed.
        assert!(RealLuaAssets::new(make_opts(None, 1_500_000, None), base.scripts.clone()).is_err());
        assert!(
            RealLuaAssets::new(make_opts(Some(false), 1_500_000, None), base.scripts.clone())
                .is_err()
        );
        // 2. Training seed (< 1_000_000) must be rejected even with allow_locked_test_eval=true.
        assert!(
            RealLuaAssets::new(make_opts(Some(true), 42, None), base.scripts.clone()).is_err()
        );
        // 3. Privileged training obs must be rejected even with allow_locked_test_eval=true.
        assert!(
            RealLuaAssets::new(
                make_opts(Some(true), 1_500_000, Some(true)),
                base.scripts.clone()
            )
            .is_err()
        );
        // 4. All three gates satisfied -> accepted, and warm reset still rejects training seeds.
        let ok_assets = RealLuaAssets::new(
            make_opts(Some(true), 1_500_000, Some(false)),
            base.scripts.clone(),
        )
        .expect("triple-gated locked test bank must load");
        let mut env = RealLuaEnv::new(ok_assets, 0).expect("env creation on synthetic locked bank");
        assert!(env.reset(Some(42)).is_err(), "reset must reject seed < 1_000_000");
        assert!(
            env.reset(Some(1_500_001)).is_ok(),
            "reset must accept held-out seed >= 1_000_000"
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn warm_reset_clears_sanity_insanity_hysteresis() {
        let Some(mut base) = assets(ShardKind::Caves) else {
            return;
        };
        Arc::get_mut(&mut base).unwrap().mix = vec![Scenario::AncientGuardian];
        // Find a deterministic seed whose sampled arrival sanity lies inside Wilson's
        // DST sanity hysteresis band (30.0..=39.9: sane if entered from above, crazy if from below).
        let hysteresis_seed = (1_500_000u64..1_505_000)
            .find(|&s| {
                let mut rng = DeterministicRng::seed_from_u64(s);
                let _ = pick(&mut rng, 1);
                let plan = EpisodePlan::sample(Scenario::AncientGuardian, ShardKind::Caves, &mut rng);
                plan.sanity > 30.0 && plan.sanity < 40.0
            })
            .expect("expected a Guardian seed inside Wilson's sanity hysteresis band");

        let mut env_from_insane = RealLuaEnv::new(base.clone(), 0).unwrap();
        let mut env_from_sane = RealLuaEnv::new(base, 0).unwrap();

        // Force lane A deep into insanity (IsCrazy() == true), keep lane B fully sane.
        env_from_insane
            .sim
            .host()
            .lua()
            .load("local s = ...; s.player.components.sanity:SetCurrent(5); assert(s.player.components.sanity:IsCrazy())")
            .call::<()>(&env_from_insane.state)
            .unwrap();
        env_from_sane
            .sim
            .host()
            .lua()
            .load("local s = ...; s.player.components.sanity:SetPercent(1); assert(not s.player.components.sanity:IsCrazy())")
            .call::<()>(&env_from_sane.state)
            .unwrap();

        env_from_insane.reset(Some(hysteresis_seed)).unwrap();
        env_from_sane.reset(Some(hysteresis_seed)).unwrap();

        let crazy_a: bool = env_from_insane
            .sim
            .host()
            .lua()
            .load("local s = ...; return s.player.components.sanity:IsCrazy()")
            .call(&env_from_insane.state)
            .unwrap();
        let crazy_b: bool = env_from_sane
            .sim
            .host()
            .lua()
            .load("local s = ...; return s.player.components.sanity:IsCrazy()")
            .call(&env_from_sane.state)
            .unwrap();
        assert!(!crazy_a, "warm reset from insane state must clear insanity hysteresis");
        assert_eq!(crazy_a, crazy_b, "warm reset insanity state must not depend on previous episode");
    }

    #[test]
    fn passive_bystanders_have_no_attack_mask_matching_live_host() {
        let Some(mut base) = assets(ShardKind::Surface) else {
            return;
        };
        Arc::get_mut(&mut base).unwrap().mix = vec![Scenario::OwS2BeefaloHerdSplit];
        let mut env = RealLuaEnv::new(base, 0).unwrap();
        env.reset(Some(42)).unwrap();
        let view = env.view();
        let mut obs = vec![0.0f32; crate::NATIVE_V1_FLAT_OBS_DIM];
        let mut ids = vec![0u32; crate::NATIVE_V1_FLAT_ID_DIM];
        let mut masks = vec![0u8; crate::NATIVE_V1_FLAT_MASK_DIM];
        crate::encode_native_v1_into(view, &mut obs, &mut ids, &mut masks).unwrap();

        let mut saw_designated = false;
        let mut saw_passive_bystander = false;
        for (slot, ent) in view.entities.iter().enumerate() {
            if ent.prefab != "beefalo" {
                continue;
            }
            let mask_bit = masks[crate::NATIVE_V1_MASK_WORLD_PRIMARY_OFFSET + slot];
            if ent.is_designated_target {
                saw_designated = true;
                assert_eq!(ent.primary_action.as_deref(), Some("ATTACK"));
                assert_eq!(mask_bit, 1, "designated target beefalo must allow WORLD_PRIMARY ATTACK");
            } else if !ent.is_hostile && !ent.is_aggroed {
                saw_passive_bystander = true;
                assert_ne!(
                    ent.primary_action.as_deref(),
                    Some("ATTACK"),
                    "passive undesignated beefalo herdmate must not expose ATTACK"
                );
                assert_eq!(
                    mask_bit, 0,
                    "passive undesignated beefalo herdmate must have WORLD_PRIMARY mask disabled"
                );
            }
        }
        assert!(saw_designated, "expected designated target beefalo in OwS2BeefaloHerdSplit");
        assert!(saw_passive_bystander, "expected passive bystander beefalo in OwS2BeefaloHerdSplit");
    }

    #[test]
    fn sealed_guardian_bank_requires_locked_test_eval() {
        let Some(base) = assets(ShardKind::Caves) else {
            return;
        };
        let room = base
            .guardian
            .as_ref()
            .expect("caves fixture has guardian bank")
            .choose(&mut DeterministicRng::seed_from_u64(1));
        let room_val = serde_json::to_value(room).unwrap();

        let dir = std::env::temp_dir().join(format!("dst-rl-sealed-guard-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let sealed_dir = dir.join("sealed");
        std::fs::create_dir_all(&sealed_dir).unwrap();

        let sealed_val = sealed_dir.join("val.json");
        std::fs::write(
            &sealed_val,
            serde_json::json!({
                "schema": "dst_guardian_rooms_v2",
                "split": "val",
                "rooms": [room_val.clone()]
            })
            .to_string(),
        )
        .unwrap();

        let test_split = dir.join("rooms_split_test.json");
        std::fs::write(
            &test_split,
            serde_json::json!({
                "schema": "dst_guardian_rooms_v2",
                "split": "test",
                "rooms": [room_val.clone()]
            })
            .to_string(),
        )
        .unwrap();

        let sealed_flag = dir.join("rooms_flag.json");
        std::fs::write(
            &sealed_flag,
            serde_json::json!({
                "schema": "dst_guardian_rooms_v2",
                "split": "val",
                "sealed": true,
                "rooms": [room_val]
            })
            .to_string(),
        )
        .unwrap();

        for p in [&sealed_val, &test_split, &sealed_flag] {
            assert!(
                guardian::Bank::open(p, false).is_err(),
                "locked/sealed Guardian bank {} must fail without allow_locked_test_eval",
                p.display()
            );
            assert!(
                guardian::Bank::open(p, true).is_ok(),
                "locked/sealed Guardian bank {} must load when allow_locked_test_eval=true",
                p.display()
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn guardian_priv_obs_excludes_shadow_damage() {
        let Some(mut base) = assets(ShardKind::Caves) else {
            return;
        };
        Arc::get_mut(&mut base).unwrap().mix = vec![Scenario::AncientGuardian];
        let mut opts = base.options.clone();
        opts.enable_priv_obs = Some(true);
        Arc::get_mut(&mut base).unwrap().options = opts;
        let mut env = RealLuaEnv::new(base, 0).unwrap();
        env.reset(Some(1_500_062)).unwrap();

        // Spawn an insanity crawlinghorror (goal = false) and damage ONLY the shadow while
        // keeping the Ancient Guardian untouched at 100% HP.
        env.sim
            .host()
            .lua()
            .load(
                r#"
                local s = ...
                local sh = SpawnPrefab("crawlinghorror")
                local px, _, pz = s.player.Transform:GetWorldPosition()
                sh.Transform:SetPosition(px + 2, 0, pz)
                sh.components.health:DoDelta(-100)
                s.mobs[#s.mobs + 1] = {
                    ent = sh,
                    prefab = "crawlinghorror",
                    maxhp = sh.components.health.maxhealth,
                    goal = false,
                    bystander = false,
                    dead = false,
                    is_ag_shadow = true,
                }
                "#,
            )
            .call::<()>(&env.state)
            .unwrap();

        let mut obs = vec![0.0f32; crate::NATIVE_V1_FLAT_OBS_DIM];
        let mut ids = vec![0u32; crate::NATIVE_V1_FLAT_ID_DIM];
        let mut masks = vec![0u8; crate::NATIVE_V1_FLAT_MASK_DIM];
        let mut priv_buf = vec![0.0f32; crate::priv_obs::PRIV_DIM];
        env.encode(&mut obs, &mut ids, &mut masks, Some(&mut priv_buf))
            .unwrap();
        // Index 11 is PrivGlobal.hostile_hp_frac; must stay 1.0 (0% Guardian depletion).
        assert!(
            (priv_buf[11] - 1.0).abs() < 1e-5,
            "shadow damage must not reduce Guardian goal HP fraction (got {})",
            priv_buf[11]
        );
    }

    #[cfg(unix)]
    #[test]
    fn mp_pool_validates_locked_seeds_before_dispatch_and_recovers() {
        let scripts_zip = match std::env::var("DST_SCRIPTS_ZIP") {
            Ok(p) if Path::new(&p).is_file() => p,
            _ => {
                let fallback = Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../../../../.local/scripts.zip");
                if fallback.is_file() {
                    fallback.to_string_lossy().into_owned()
                } else {
                    eprintln!("skipping mp_pool locked seed test: DST_SCRIPTS_ZIP / .local/scripts.zip absent");
                    return;
                }
            }
        };
        let path = write_synthetic_locked_test_dstca001("mp-pool-seed");
        let opts = PoolOptions {
            real_lua: true,
            num_envs: 1,
            num_workers: Some(1),
            seed: 1_500_000,
            shard: Some("overworld".into()),
            scenario_mix: Some(vec!["ow_s1_spider_zero_hit".into()]),
            scripts_zip: Some(scripts_zip),
            arena_bank_path: Some(path.to_string_lossy().into_owned()),
            enable_priv_obs: Some(false),
            allow_locked_test_eval: Some(true),
            ..Default::default()
        };
        let mut pool = match crate::MpSimPool::new(opts) {
            Ok(p) => p,
            Err(RlError::Pool(msg)) if msg.contains("dst-rl-worker") => {
                let _ = std::fs::remove_file(&path);
                eprintln!("skipping mp_pool locked seed test: dst-rl-worker binary not built");
                return;
            }
            Err(e) => {
                let _ = std::fs::remove_file(&path);
                panic!("unexpected MpSimPool::new error: {e}");
            }
        };
        assert!(
            pool.reset(None, Some(&[42])).is_err(),
            "coordinator must reject training seed 42 on locked test pool"
        );
        assert!(
            pool.reset(None, Some(&[1_500_001])).is_ok(),
            "pool must stay alive and accept subsequent valid held-out seed 1_500_001"
        );
        drop(pool);
        let _ = std::fs::remove_file(&path);
    }
}
