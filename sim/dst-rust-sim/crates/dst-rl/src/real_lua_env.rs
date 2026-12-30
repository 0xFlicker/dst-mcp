//! One warm Build 768999 simulation per environment. Only actor observations
//! and typed client RPCs cross the policy boundary. Setup, reward accounting
//! and the optional critic have separate, cached Lua entry points.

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
    extract_native_actor_view, sync_enabled_light_emitters, update_darkness_ticks,
};
use crate::{
    dispatch_client_rpc, load_rl_anim_catalog, translate_native_action, LatencyConfig,
    NativeAction, ObsDelayRing, PoolOptions, QueuedRpc, RlError, RpcDelayQueue, TaskConditioning,
    TaskMode, ZeroCheatView,
};

mod record;
pub use record::RecordPolicy;

const SEED_STRIDE: u64 = 0x9E37_79B9_7F4A_7C15;
const SIDE: u32 = 24;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Scenario {
    OverworldSurvival,
    SpiderCombat,
    CavesSurvival,
    AncientGuardian,
    OwSpiderSkirmish,
    OwTallbirdNight,
    OwBeefaloPairDayNight,
    OwPigHoundPack,
    OwClockworkRookInterference,
    OwSwampGoatCoastMisc,
    CvShadowNightmareMastery,
    CvRuinsClockworkChasm,
    CvCaveSpidersWebsDark,
    CvDepthwormWave,
    CvMonkeyPanfluteEcon,
    CvSlurperFrogGearRecovery,
    CvBunnymanBatSlurtle,
    CvDarkRuinsEscape,
    LcMidfightEquipRefuel,
    LcMidfightHealCraft,
    LcTentacleHazardKite,
    LcWantedLootScavenge,
    SurvOverworldOpening,
    SurvCavesRuins,
    BossAncientGuardian,
}

use Scenario::*;

const BASE: [Scenario; 4] = [
    OverworldSurvival,
    SpiderCombat,
    CavesSurvival,
    AncientGuardian,
];
const SURFACE: &[Scenario] = &[
    OwSpiderSkirmish,
    OwTallbirdNight,
    OwBeefaloPairDayNight,
    OwPigHoundPack,
    OwClockworkRookInterference,
    OwSwampGoatCoastMisc,
    SurvOverworldOpening,
];
const CAVES: &[Scenario] = &[
    CvShadowNightmareMastery,
    CvRuinsClockworkChasm,
    CvCaveSpidersWebsDark,
    CvDepthwormWave,
    CvMonkeyPanfluteEcon,
    CvSlurperFrogGearRecovery,
    CvBunnymanBatSlurtle,
    CvDarkRuinsEscape,
    SurvCavesRuins,
    BossAncientGuardian,
];
const CROSS: &[Scenario] = &[
    LcMidfightEquipRefuel,
    LcMidfightHealCraft,
    LcTentacleHazardKite,
    LcWantedLootScavenge,
];

/// Every VM stays on one shard. A named mix may infer that shard. Repeated
/// entries intentionally weight the distribution without a separate schema.
fn scenarios(options: &PoolOptions) -> Result<(ShardKind, Vec<Scenario>), RlError> {
    let base = options.validate()?;
    let mut shard = match options.shard.as_deref() {
        Some("overworld") => Some(ShardKind::Surface),
        Some("caves") => Some(ShardKind::Caves),
        None => None,
        Some(_) => return Err(RlError::Pool("shard must be overworld or caves".into())),
    };
    let mut mix = Vec::new();
    if let Some(names) = &options.scenario_mix {
        if names.is_empty() || names.len() > 256 {
            return Err(RlError::Pool(
                "scenario_mix must have 1..=256 entries".into(),
            ));
        }
        for name in names {
            let scenario = Scenario::deserialize(serde_json::Value::String(name.clone()))?;
            if !CROSS.contains(&scenario) {
                let expected = if CAVES.contains(&scenario)
                    || matches!(scenario, CavesSurvival | AncientGuardian)
                {
                    ShardKind::Caves
                } else {
                    ShardKind::Surface
                };
                if shard.is_some_and(|existing| existing != expected) {
                    return Err(RlError::Pool(format!(
                        "scenario {name} conflicts with shard"
                    )));
                }
                shard = Some(expected);
            }
            mix.push(scenario);
        }
    } else if let Some(shard) = shard {
        mix.extend_from_slice(if shard == ShardKind::Caves {
            CAVES
        } else {
            SURFACE
        });
        mix.extend_from_slice(CROSS);
    } else {
        mix.push(BASE[base as usize]);
    }
    Ok((shard.unwrap_or_else(|| base.shard()), mix))
}

pub(crate) fn validate_real_options(options: &PoolOptions) -> Result<(), RlError> {
    if !options.real_lua {
        return Err(RlError::Pool("real_lua must be true for MpSimPool".into()));
    }
    scenarios(options).map(|_| ())
}

/// Validated once per worker, shared by all its sequential Lua VMs.
pub struct RealLuaAssets {
    options: PoolOptions,
    scripts: Arc<ScriptsArchive>,
    anims: Arc<AnimCatalog>,
    bank: Option<Arc<CombatArenaBank>>,
    indices: Vec<usize>,
    shard: ShardKind,
    mix: Vec<Scenario>,
}

impl RealLuaAssets {
    pub fn new(options: PoolOptions, scripts: Arc<ScriptsArchive>) -> Result<Arc<Self>, RlError> {
        let (shard, mix) = scenarios(&options)?;
        let strict = std::env::var("DST_REQUIRE_LIVE_TESTS")
            .is_ok_and(|s| s == "1" || s.eq_ignore_ascii_case("true"));
        let anims = load_rl_anim_catalog(
            options.data_dir.as_deref().map(Path::new),
            strict || crate::sim_bridge::steam_anim_dir().is_some(),
            options.seed,
            shard,
        )?;
        let mut indices = Vec::new();
        let bank = if let Some(path) = &options.arena_bank_path {
            let path = Path::new(path);
            if path.file_name().is_some_and(|name| name == "test.bin") {
                return Err(RlError::Pool(
                    "held-out bank cannot be used for training".into(),
                ));
            }
            let path = path
                .canonicalize()
                .map_err(|error| RlError::io(path, error))?;
            if path.file_name().is_some_and(|name| name == "test.bin") {
                return Err(RlError::Pool(
                    "held-out bank cannot be used for training".into(),
                ));
            }
            let bank = CombatArenaBank::open(&path)?;
            if bank.split > 1 {
                return Err(RlError::Pool("expected train or validation bank".into()));
            }
            for (i, rec) in bank.arenas.iter().enumerate() {
                if rec.split > 1 || u32::from(rec.split) != bank.split {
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
                indices.push(i);
            }
            if indices.is_empty() {
                return Err(RlError::Pool(format!("no arenas for {shard:?}")));
            }
            Some(Arc::new(bank))
        } else {
            None
        };
        Ok(Arc::new(Self {
            options,
            scripts,
            anims,
            bank,
            indices,
            shard,
            mix,
        }))
    }

    fn geometry(
        &self,
        seed: u64,
        rng: &mut DeterministicRng,
        scenario: Scenario,
    ) -> Result<LoadedWorld, RlError> {
        if let Some(bank) = &self.bank {
            let index = self.indices[pick(rng, self.indices.len())];
            let mut world = bank.hydrate_arena(index, seed)?;
            let count = bank.arenas[index].obs_cnt as usize;
            // The bank's light and web records are already in LightWorld and GroundCreep.
            // Only solid geometry needs bodies. Interactive objects are scenario prefabs.
            world.entities.truncate(count);
            return Ok(world);
        }
        let tile = if self.shard == ShardKind::Caves {
            world_tiles::BRICK
        } else {
            world_tiles::GRASS
        };
        let mut map = WorldMap::new(SIDE, SIDE, tile);
        let mut grid = [u64::MAX; 64];
        if matches!(scenario, CvRuinsClockworkChasm | CvDarkRuinsEscape) {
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
        let world = LoadedWorld::from_parts(
            self.shard,
            map,
            RoadManager::new(),
            TopologyGraph::new(),
            GroundCreep::new(SIDE, SIDE),
            Vec3::ZERO,
            Vec::new(),
        );
        Ok(world)
    }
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
            rng.range_i64(120, 260) as f32
        };
        cfg.rtt_jitter_ms = options
            .rtt_jitter_ms
            .unwrap_or(if local { 30.0 } else { 45.0 });
    }
    cfg
}

struct Episode {
    mode: TaskMode,
    phase: &'static str,
    horizon_seconds: u32,
    mobs: &'static [&'static str],
    items: &'static [&'static str],
    equipment: &'static [&'static str],
    ground: &'static [&'static str],
    wave: usize,
    engage_one: bool,
    hp: f32,
    sanity: f32,
    dim_lantern: bool,
}

impl Episode {
    fn sample(scenario: Scenario, shard: ShardKind, rng: &mut DeterministicRng) -> Self {
        let cave = shard == ShardKind::Caves;
        let mut plan = Self {
            mode: TaskMode::FightClear,
            phase: if cave { "night" } else { "day" },
            horizon_seconds: 90,
            mobs: &["spider"],
            items: if cave {
                &["lantern", "lightbulb", "perogies"]
            } else {
                &["carrot"]
            },
            equipment: &["axe", "armorwood", "footballhat"],
            ground: &[],
            wave: 0,
            engage_one: false,
            hp: 150.0,
            sanity: 200.0,
            dim_lantern: false,
        };
        match scenario {
            OverworldSurvival | SurvOverworldOpening => {
                plan.mode = TaskMode::ForageSurvive;
                plan.horizon_seconds = 260;
                plan.equipment = &["axe"];
                plan.items = &["twigs", "cutgrass", "flint", "cutgrass", "twigs"];
                plan.ground = &[
                    "carrot",
                    "twigs",
                    "cutgrass",
                    "flint",
                    "grass",
                    "sapling",
                    "evergreen",
                ];
                if scenario == SurvOverworldOpening && rng.gen_bool(0.5) {
                    plan.phase = "dusk";
                }
            }
            CavesSurvival | SurvCavesRuins => {
                plan.mode = TaskMode::ForageSurvive;
                plan.horizon_seconds = 260;
                plan.equipment = &["lantern"];
                plan.items = &["axe", "lightbulb", "footballhat", "twigs", "cutgrass"];
                plan.ground = &["lightbulb", "rocks", "flower_cave", "pillar_cave"];
                plan.mobs = if scenario == SurvCavesRuins {
                    &["spider_hider", "bat"]
                } else {
                    &["spider"]
                };
                plan.dim_lantern = true;
            }
            SpiderCombat => plan.horizon_seconds = 45,
            AncientGuardian | BossAncientGuardian => {
                plan.horizon_seconds = 900;
                plan.mobs = &["minotaur"];
                plan.equipment = &["hambat", "footballhat", "armorwood"];
                plan.items = &["lantern", "lightbulb", "perogies", "perogies"];
                plan.ground = &[
                    "pillar_ruins",
                    "pillar_ruins",
                    "pillar_ruins",
                    "pillar_ruins",
                ];
            }
            OwSpiderSkirmish => {
                plan.mobs = match pick(rng, 3) {
                    0 => &["spider"],
                    1 => &["spider", "spider_warrior"],
                    _ => &["spider", "spider", "spider_warrior"],
                };
            }
            OwTallbirdNight => {
                plan.phase = if rng.gen_bool(0.5) { "dusk" } else { "night" };
                plan.mobs = &["tallbird"];
                plan.equipment = &["lantern", "armorwood", "footballhat"];
                plan.items = &["axe", "lightbulb", "perogies"];
            }
            OwBeefaloPairDayNight => {
                plan.horizon_seconds = 180;
                plan.phase = if rng.gen_bool(0.5) { "day" } else { "night" };
                plan.mobs = &["beefalo", "beefalo"];
                plan.engage_one = true;
                plan.items = &["lantern", "lightbulb", "perogies"];
            }
            OwPigHoundPack => plan.mobs = &["hound", "pigman", "hound"],
            OwClockworkRookInterference => plan.mobs = &["knight", "bishop", "rook"],
            OwSwampGoatCoastMisc => {
                plan.mobs = if rng.gen_bool(0.5) {
                    &["lightninggoat", "frog"]
                } else {
                    &["tentacle", "killerbee"]
                }
            }
            CvShadowNightmareMastery => {
                plan.sanity = 10.0;
                plan.mobs = match pick(rng, 4) {
                    0 => &["crawlinghorror"],
                    1 => &["terrorbeak"],
                    2 => &["crawlingnightmare"],
                    _ => &["nightmarebeak"],
                };
                plan.items = &["molehat", "lantern", "lightbulb", "panflute"];
            }
            CvRuinsClockworkChasm => {
                plan.mobs = &["knight_nightmare", "bishop_nightmare", "rook_nightmare"];
                plan.items = &["molehat", "minerhat", "lightbulb", "lantern"];
            }
            CvCaveSpidersWebsDark => {
                plan.mobs = &["spider_hider", "spider_dropper"];
                plan.ground = &["dropperweb", "lightbulb"];
                plan.dim_lantern = true;
            }
            CvDepthwormWave => {
                plan.mobs = &["worm"];
                plan.wave = 2;
                plan.horizon_seconds = 180;
            }
            CvMonkeyPanfluteEcon => {
                plan.mobs = &["monkey", "monkey", "monkey"];
                plan.items = &[
                    "panflute",
                    "molehat",
                    "minerhat",
                    "yellowamulet",
                    "lightbulb",
                    "lantern",
                ];
            }
            CvSlurperFrogGearRecovery => {
                plan.mobs = &["slurper", "bunnyman", "frog"];
                plan.items = &["molehat", "minerhat", "lightbulb", "lantern"];
            }
            CvBunnymanBatSlurtle => plan.mobs = &["bunnyman", "bat", "slurtle"],
            CvDarkRuinsEscape => {
                plan.mode = TaskMode::EvadeEscape;
                plan.mobs = &["rook_nightmare", "slurper"];
                plan.items = &["minerhat", "twigs", "cutgrass", "lantern"];
                plan.ground = &["lightbulb", "flower_cave", "pillar_ruins"];
                plan.dim_lantern = true;
            }
            LcMidfightEquipRefuel => {
                plan.items = &[
                    "lantern",
                    "lightbulb",
                    "minerhat",
                    "molehat",
                    "yellowamulet",
                    "armormarble",
                ];
                plan.dim_lantern = true;
                plan.phase = "night";
            }
            LcMidfightHealCraft => {
                plan.items = &[
                    "perogies",
                    "healingsalve",
                    "twigs",
                    "twigs",
                    "cutgrass",
                    "cutgrass",
                ];
                plan.hp = 90.0;
            }
            LcTentacleHazardKite => {
                plan.mobs = &["tentacle", "spider"];
                plan.ground = &["tentacle"];
                plan.engage_one = true;
            }
            LcWantedLootScavenge => {
                plan.mode = TaskMode::ForageSurvive;
                plan.ground = &[
                    "pigskin",
                    "meat",
                    "twigs",
                    "cutgrass",
                    "pigskin",
                    "lightbulb",
                ];
            }
        }
        plan
    }
}

/// Pick a legal near-spawn location without placing training entities on
/// static obstacles or in the void. Bank-specific role 1 anchors are preferred
/// for mobs, role 3 for objective waypoints, with role 2 as the player origin.
fn place(
    world: &LoadedWorld,
    radius: f32,
    angle: f32,
    separation: f32,
    occupied: &[Vec3],
    role: Option<u8>,
) -> Result<Vec3, RlError> {
    let valid = |p: Vec3| {
        world.map.is_passable_at_point(p.x, 0.0, p.z, false)
            && occupied
                .iter()
                .all(|o| o.dist_sq_xz(p) >= separation * separation)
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

fn object_spec(lua: &mlua::Lua, name: &str, pos: Vec3) -> mlua::Result<Table> {
    let t = lua.create_table_with_capacity(3, 0)?;
    t.raw_set(1, name)?;
    t.raw_set(2, pos.x)?;
    t.raw_set(3, pos.z)?;
    Ok(t)
}

impl Episode {
    fn setup_table(
        &self,
        lua: &mlua::Lua,
        world: &LoadedWorld,
        rng: &mut DeterministicRng,
    ) -> Result<Table, RlError> {
        let t = lua.create_table()?;
        t.set("x", world.spawn_pos.x)?;
        t.set("z", world.spawn_pos.z)?;
        t.set("phase", self.phase)?;
        t.set("hp", self.hp)?;
        t.set("sanity", self.sanity)?;
        t.set("dim", self.dim_lantern)?;
        t.set("engage", self.engage_one)?;
        t.set("aggressive", self.mode != TaskMode::ForageSurvive)?;
        t.set(
            "items",
            lua.create_sequence_from(self.items.iter().copied())?,
        )?;
        t.set(
            "equipment",
            lua.create_sequence_from(self.equipment.iter().copied())?,
        )?;
        let mut occupied = vec![world.spawn_pos];
        let base_angle = rng.next_f32() * std::f32::consts::TAU;
        let mobs = lua.create_table()?;
        let distance = match self.mode {
            TaskMode::ForageSurvive => 16.0,
            _ if self.mobs[0] == "minotaur" => 11.0,
            _ => 7.0,
        };
        for (i, name) in self
            .mobs
            .iter()
            .copied()
            .chain(std::iter::repeat_n("worm", self.wave))
            .enumerate()
        {
            let pos = place(
                world,
                distance,
                base_angle + i as f32 * 0.75,
                3.0,
                &occupied,
                Some(1),
            )?;
            occupied.push(pos);
            mobs.raw_set(i + 1, object_spec(lua, name, pos)?)?;
        }
        t.set("mobs", mobs)?;
        t.set("initial_mobs", self.mobs.len())?;
        let props = lua.create_table()?;
        for (i, name) in self.ground.iter().enumerate() {
            let distance = if name.starts_with("pillar") {
                9.0
            } else {
                3.5 + i as f32 * 0.6
            };
            let angle = base_angle + 0.7 + i as f32 * std::f32::consts::FRAC_PI_2;
            let pos = place(world, distance, angle, 1.4, &occupied, None)?;
            occupied.push(pos);
            props.raw_set(i + 1, object_spec(lua, name, pos)?)?;
        }
        let ground_light = self.phase == "night"
            && !self.equipment.contains(&"lantern")
            && self.mode != TaskMode::EvadeEscape;
        if ground_light {
            let pos = place(world, 1.8, base_angle + 2.5, 0.9, &occupied, None)?;
            props.raw_set(self.ground.len() + 1, object_spec(lua, "lantern", pos)?)?;
        }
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
function score.begin(w, plan, wild)
    local s = {
        plan=plan, player=w, wild=wild, mobs={}, by_id={}, loot={}, urgent=urgent, owned={}, listeners={},
        damage=0, kills=0, hurt=0, healed=0, hits=0, forage=0, crafts=0, fuels=0,
        required=0, collected=0,
        pending=#plan.mobs-plan.initial_mobs, charlie_target=0,
    }
    return s
end
function score.mob(state, m, index)
    local c = m.components
    assert(c.health and c.combat, m.prefab.." has no health or combat component")
    local row = { ent=m, hp=c.health.currenthealth, maxhp=c.health.maxhealth, goal=not state.plan.engage or index==1 }
    state.mobs[index] = row
    state.by_id[m.GUID] = row
    local p = state.player
    m:ListenForEvent("attacked", function(_, data)
        if data and data.attacker == p then
            local dealt = math.min(row.hp, math.max(0, data.damageresolved or 0))
            state.damage = state.damage + dealt / row.maxhp
            row.hp = row.hp - dealt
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
function score.own(s, item)
    local w = s.player
    if s.owned[item.GUID] then return end
    s.owned[item.GUID] = true
    if item.components.fueled then
        item:ListenForEvent("takefuel", function(_, data)
            if data and data.fuelvalue > 0 and item.components.inventoryitem.owner == w then
                s.fuels = s.fuels + 1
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
        if not item or not s.loot[item.GUID] then return s.give(self, item, ...) end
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
    listen("killed", function(_, data)
        if data and data.victim and s.by_id[data.victim.GUID] then s.kills = s.kills + 1 end
    end)
    listen("itemget", function(_, data)
        if data and data.item then
            local item = data.item
            if item.components.inventoryitem.owner == w then acquired(s, item) end
            score.own(s, item)
        end
    end)
    listen("dropitem", function(_, data)
        -- A full inventory can drop unaccepted loot. It remains collectible.
        if data and data.item and not s.loot[data.item.GUID] then
            s.owned[data.item.GUID] = true
        end
    end)
    listen("picksomething", function() s.forage = s.forage + 1 end)
    listen("builditem", function() s.crafts = s.crafts + 1 end)
end
function score.outcome(s)
    local victory = s.pending == 0
    for _,row in ipairs(s.mobs) do
        if row.goal and not row.dead then victory = false end
    end
    local remaining = s.required - s.collected
    local health = s.player.components.health
    local dead = not health or health:IsDead() or s.player:HasTag("playerghost")
    return dead, victory, s.damage, s.kills, s.hurt, s.healed, s.hits, s.forage, s.crafts, s.fuels, remaining
end

-- The four native-trial worlds are already populated when recording starts.
function score.trial(guid)
    local w = Ents[guid]
    local s = score.begin(w, {mobs={}, initial_mobs=0}, false)
    for _,e in pairs(Ents) do
        local c = e.components
        if e ~= w and c.health and c.combat and not e:HasTag("player") then
            score.mob(s, e, #s.mobs+1)
        elseif c.inventoryitem then
            if c.inventoryitem.owner == w then score.own(s, e)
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
        let (reward, done) = self.reward.update(outcome, mode, timeout, false, false);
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
local component = setmetatable({}, {__mode="k"})
local serial = 0
local periodic = scheduler.ExecutePeriodic
local function schedule(self, ...)
    local task = periodic(self, ...)
    if task then
        serial = serial + 1
        order[task] = serial
    end
    return task
end
scheduler.ExecutePeriodic = schedule
staticScheduler.ExecutePeriodic = schedule

local function key_id(key)
    if type(key) ~= "table" then return key end
    local id = order[key] or rawget(key,"GUID") or rawget(key,"guid")
    if id then return id end
    local inst = rawget(key,"inst")
    return inst and inst.GUID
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
    local i, j = key_id(a), key_id(b)
    if i ~= j then return i < j end
    return component_name(a) < component_name(b)
end
local function ordered(t)
    local first = next(t)
    if not first or not next(t, first) then return next, t, nil end
    local keys = {}
    for k in next, t do
        if not key_id(k) then return next, t, nil end
        keys[#keys+1] = k
    end
    if type(first) == "table" then table.sort(keys, before) else table.sort(keys) end
    local pos = 0
    return function()
        while pos < #keys do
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
-- Wilson's ordinary equipped tools/armor can stay mounted across identical
-- loadouts. Restore their condition, and always respawn ground items, supplies
-- and anything with autonomous fuel, perish, sleep or burn behaviour.
local retained = {}
local function retain_kit(inv, nextplan)
    if inv:GetActiveItem() or inv:GetOverflowContainer() then return false end
    local equipped = {}
    local n = 0
    for _,item in pairs(inv.equipslots) do
        local c = item.components
        if not (item.prefab == "axe" or item.prefab == "footballhat" or item.prefab == "armorwood")
            or c.inventoryitem:IsWet() or (c.burnable and c.burnable.burning)
            or c.fueled or c.perishable then
            return false
        end
        n = n + 1
        equipped[item.prefab] = item
    end
    if n ~= #nextplan.equipment then return false end
    for _,name in ipairs(nextplan.equipment) do
        if not equipped[name] then return false end
    end
    for i = inv:GetNumSlots(), 1, -1 do
        local item = inv:GetItemInSlot(i)
        if item then
            inv:RemoveItem(item, true)
            item:Remove()
        end
    end
    for _,item in pairs(equipped) do
        local c = item.components
        if c.finiteuses then c.finiteuses:SetPercent(1) end
        if c.armor then c.armor:SetPercent(1) end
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

local function setphase(phase, frac, wild)
    local ws = TheWorld.state
    ws.cycles, ws.phase, ws.cavephase, ws.timeinphase = 0, phase, phase, frac
    ws.isday, ws.isdusk, ws.isnight = phase == "day", phase == "dusk", phase == "night"
    ws.iscaveday, ws.iscavedusk, ws.iscavenight = ws.isday, ws.isdusk, ws.isnight
    ws.time = ws.isday and frac * .625 or (ws.isdusk and .625 + frac * .25 or .875 + frac * .125)
    ws.isnewmoon = ws.isnight
    ws.nightmarephase = wild and "wild" or "calm"
    ws.isnightmarewild, ws.isnightmarecalm = wild, not wild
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

local function mob(state, index)
    if state.plan.mobs[index][1] == "beefalo" then
        -- The herd component validates the offspring factory before it spawns.
        LoadPrefabFile("babybeefalo")
    elseif state.plan.mobs[index][1] == "bishop" or state.plan.mobs[index][1] == "bishop_nightmare" then
        LoadPrefabFile("bishop_charge")
    end
    local m = put(state.plan.mobs[index])
    local c = m.components
    -- The initial cooldown is relative to episode zero. Lua's scheduler
    -- keeps advancing across episodes even though the client clock restarts.
    if c.combat and c.combat.laststartattacktime == 0 and index <= state.plan.initial_mobs then
        c.combat.laststartattacktime = GetTime()
    end
    score.mob(state, m, index)
    if state.plan.aggressive then c.combat:SetTarget(state.player) end
    return m.GUID
end

local function setup(plan)
    local wild = plan.sanity < 30 or plan.mobs[1][1] == "monkey"
    setphase(plan.phase, 0, wild)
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
    c.sanity:SetCurrent(plan.sanity)
    c.hunger:SetCurrent(150)
    if c.temperature then c.temperature:SetTemperature(35) end
    if c.moisture then c.moisture:SetPercent(0) end
    local s = score.begin(w, plan, wild)
    local function grant(name, equip)
        local item = require_spawn(name)
        score.own(s, item)
        if plan.dim and name == "lantern" then item.components.fueled:SetPercent(0.18) end
        assert(inv:GiveItem(item), "cannot give "..name)
        if equip then
            inv:Equip(item)
            assert(inv:GetEquippedItem(item.components.equippable.equipslot) == item, "cannot equip "..name)
            if name == "lantern" and not item.components.machine:IsOn() then item.components.machine:TurnOn() end
        end
        return item
    end
    for _,name in ipairs(plan.equipment) do
        if retained[name] then score.own(s, retained[name]) else grant(name, true) end
    end
    retained = {}
    -- Set up repeated supplies through their native stackable component.
    -- Spawning a second entity for each extra twig or grass would retire it
    -- again in the same GiveItem call.
    local stacks = {}
    for _,name in ipairs(plan.items) do
        local stack = stacks[name]
        if stack and not stack:IsFull() then
            stack:SetStackSize(stack:StackSize() + 1)
        else
            stacks[name] = grant(name, false).components.stackable
        end
    end

    -- The optional persistent loadout must not change world spawn RNG.
    math.randomseed(plan.spawn_seed)
    local wake = {}
    for _,spec in ipairs(plan.props) do
        local obj = put(spec)
        wake[#wake+1] = obj.GUID
        if obj.prefab == "lantern" then
            if not obj.components.machine:IsOn() then obj.components.machine:TurnOn() end
        elseif obj.components.inventoryitem then
            score.loot(s, obj)
        end
    end
    for i = 1, plan.initial_mobs do wake[#wake+1] = mob(s, i) end
    score.listen(s)
    return w.GUID, wake, s, plan.engage and s.mobs[1].ent.GUID or nil
end

local function advance(s, tick, phase, frac)
    setphase(phase, frac, s.wild)
    if s.pending > 0 and tick >= 90 * #s.mobs then
        s.pending = s.pending - 1
        return mob(s, #s.mobs+1)
    end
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
struct Reward {
    cumulative: f32,
    dark_ticks: u32,
}

type Outcome = (bool, bool, f32, u32, f32, f32, u32, u32, u32, u32, usize);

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
    fn update(
        &mut self,
        result: Outcome,
        mode: TaskMode,
        timed_out: bool,
        escaped: bool,
        scavenging: bool,
    ) -> (f32, Option<TerminalOutcome>) {
        let (dead, killed_all, damage, kills, lost, healed, hits, forage, crafts, fuels, loot) =
            result;
        let win = !dead
            && ((mode == TaskMode::FightClear && killed_all)
                || (mode == TaskMode::EvadeEscape && escaped)
                || (scavenging && loot == 0));
        // Difference of bounded episode totals: no positive cycle for healing
        // after self-damage, re-killing a healed mob, or re-picking owned gear.
        let score = damage + kills as f32 * 0.5 - (lost - healed.min(0.9 * lost)) / 75.0
            + 0.08 * forage as f32
            + 0.15 * crafts as f32
            + 0.1 * fuels as f32
            - self.dark_ticks as f32 * 0.002;
        let mut reward = score - self.cumulative - 0.001;
        self.cumulative = score;
        let terminal = if dead {
            reward -= 3.0;
            Some(TerminalOutcome::Death)
        } else if win {
            reward += 3.0 + (1.0 - hits as f32 / 4.0).max(0.0);
            Some(TerminalOutcome::Victory)
        } else if timed_out {
            reward -= if mode == TaskMode::ForageSurvive {
                0.1
            } else {
                1.0
            };
            Some(if mode == TaskMode::ForageSurvive && !scavenging {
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
    task: TaskConditioning,
    target: Option<Guid>,
    phase: &'static str,
    start_tick: u64,
    steps: u32,
    horizon: u32,
    darkness: u32,
    last_terminal: Option<TerminalOutcome>,
    reward: Reward,
    rpc: RpcDelayQueue,
    due: Vec<QueuedRpc>,
    ring: ObsDelayRing<ZeroCheatView>,
    delivered: ZeroCheatView,
}

impl RealLuaEnv {
    pub fn new(assets: Arc<RealLuaAssets>, index: usize) -> Result<Self, RlError> {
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
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        lua.load("local vm=rawget(_G,'jit'); if vm then vm.off(); vm.flush() end")
            .set_name("@training_vm")
            .exec()?;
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
            scenario: SpiderCombat,
            archetype: 0,
            task: TaskConditioning::default(),
            target: None,
            phase: "day",
            start_tick: 0,
            steps: 0,
            horizon: 0,
            darkness: 0,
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
        Ok(())
    }

    fn start_episode(&mut self, seed: u64) -> Result<(), RlError> {
        let mut rng = DeterministicRng::seed_from_u64(seed);
        self.scenario = self.assets.mix[pick(&mut rng, self.assets.mix.len())];
        let plan = Episode::sample(self.scenario, self.assets.shard, &mut rng);
        let latency = episode_latency(&self.assets.options, &mut rng);
        let mut world = self.assets.geometry(seed, &mut rng, self.scenario)?;
        self.archetype = world.arena_archetype.unwrap_or(0) as u8;
        self.task = TaskConditioning {
            mode: plan.mode,
            waypoint: None,
        };
        if plan.mode == TaskMode::EvadeEscape {
            let goal = place(&world, 15.0, 2.5, 5.0, &[world.spawn_pos], Some(3))?;
            self.task.waypoint = Some([goal.x, goal.z]);
        }
        let setup = plan.setup_table(self.sim.host().lua(), &world, &mut rng)?;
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
        let (player, wake, state, target): (u32, Vec<u32>, Table, Option<u32>) =
            self.setup.call(setup)?;
        self.player = Guid(player);
        self.state = state;
        if !reused {
            self.sim.set_player_guid(Some(self.player));
            self.sim.wake_entity(self.player)?;
        }
        self.target = target.map(Guid);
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
        let mut view = extract_native_actor_view(&self.sim, self.player, self.darkness, self.task)?;
        view.tick -= self.start_tick;
        // EngageTarget follows the last visible position, never hidden motion.
        if let Some(id) = self.target {
            if let Some(ent) = view.entities.iter().find(|ent| ent.guid == id) {
                self.task.waypoint = Some([ent.x, ent.z]);
                view.player.task = self.task;
            }
        }
        Ok(view)
    }

    fn ticks_per_step(&self) -> u32 {
        self.assets.options.ticks_per_step.unwrap_or(2)
    }

    fn tick(&mut self) -> Result<(), RlError> {
        let tick = self.sim.tick() - self.start_tick;
        let (phase, phase_tick, length) = if self.phase == "dusk" && tick >= 150 {
            ("night", tick - 150, 1800)
        } else if self.phase == "dusk" {
            ("dusk", tick, 150)
        } else {
            (
                self.phase,
                tick,
                if self.phase == "day" { 9000 } else { 1800 },
            )
        };
        if self.phase == "dusk" && tick == 150 {
            self.sim
                .host()
                .state()
                .borrow_mut()
                .lights
                .set_ambient_colour(0.0, 0.0, 0.0);
        }
        let wave: Option<u32> = self.advance.call((
            &self.state,
            tick,
            phase,
            (phase_tick % length) as f32 / length as f32,
        ))?;
        if let Some(mob) = wave {
            self.sim.wake_entity(Guid(mob))?;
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
        let result = self.step_episode(action, |_| Ok(()))?;
        if result.1 {
            let terminal = self.last_terminal;
            self.reset(None)?;
            self.last_terminal = terminal;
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
        let delayed = self.ring.delay_ticks() > 0;
        for _ in 0..self.ticks_per_step() {
            self.tick()?;
            capture(&self.sim)?;
            if delayed {
                let view = self.snapshot()?;
                self.ring.push(view.tick, view);
            }
        }
        self.steps += 1;
        let outcome: Outcome = self.outcome.call(&self.state)?;
        let escaped = self.task.mode == TaskMode::EvadeEscape
            && self.task.waypoint.is_some_and(|[x, z]| {
                let p = self
                    .sim
                    .host()
                    .state()
                    .borrow()
                    .entities
                    .world_position(self.player);
                (p.x - x).hypot(p.z - z) < 2.0
            });
        let (reward, done) = self.reward.update(
            outcome,
            self.task.mode,
            self.steps >= self.horizon,
            escaped,
            self.scenario == LcWantedLootScavenge,
        );
        if !reward.is_finite() {
            return Err(RlError::Sim("non-finite reward".into()));
        }
        self.last_terminal = done;
        if done.is_none() {
            self.delivered = if delayed {
                self.ring
                    .read_at(self.sim.tick() - self.start_tick)
                    .expect("seeded delay ring")
                    .clone()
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
            ..Default::default()
        };
        Some(RealLuaAssets::new(config, scripts.clone()).unwrap())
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

    #[test]
    fn starting_stacks_build_a_torch_across_warm_resets() {
        let Some(mut assets) = assets(ShardKind::Surface) else {
            return;
        };
        Arc::get_mut(&mut assets).unwrap().mix = vec![OverworldSurvival];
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
        Arc::get_mut(&mut assets).unwrap().mix = vec![OverworldSurvival];
        let mut env = RealLuaEnv::new(assets, 0).unwrap();
        let blocker = install_obstacle(
            &mut env.sim.host().state().borrow_mut(),
            HydratedEntity {
                prefab: "rock1".into(),
                pos: Vec3::new(3.0, 0.0, 0.0),
                radius: Some(1.0),
                flags: 0,
                save_id: None,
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
            env.outcome = env
                .sim
                .host()
                .lua()
                .create_function(move |_, _: Table| {
                    Ok((false, won, 0., 0, 120., 0., 4, 0, 0, 0, 0))
                })
                .unwrap();
            let (reward, done) = env.step(NativeAction::default()).unwrap();
            assert!(done && env.steps == 0);
            assert!(if won { reward < 2.2 } else { reward <= -2.2 });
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
        for shard in [ShardKind::Surface, ShardKind::Caves] {
            let Some(assets) = assets(shard) else {
                return;
            };
            let mut env = RealLuaEnv::new(assets, 0).unwrap();
            let mix = if shard == ShardKind::Surface {
                SURFACE
            } else {
                CAVES
            };
            for &scenario in mix.iter().chain(CROSS) {
                eprintln!("scenario {scenario:?} {shard:?}");
                Arc::get_mut(&mut env.assets).unwrap().mix = vec![scenario];
                env.reset(Some(77)).unwrap();
                check(&env);
                for _ in 0..105 {
                    env.step(NativeAction::default()).unwrap();
                    check(&env);
                }
            }
        }
    }

    #[test]
    fn cold_and_warm_dark_starts_match_charlie_timer_and_strike_tick() {
        let Some(mut assets) = assets(ShardKind::Caves) else {
            return;
        };
        Arc::get_mut(&mut assets).unwrap().mix = vec![CvDarkRuinsEscape];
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
                -- Keep rook knockback from moving Wilson into a glowing flower.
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
        env.reset(Some(193)).unwrap();
        assert_eq!(player, env.player);
        assert_eq!(cold, measure(&mut env));
    }

    #[test]
    fn darkness_reward_ignores_delayed_vision() {
        let Some(mut assets) = assets(ShardKind::Caves) else {
            return;
        };
        let cfg = Arc::get_mut(&mut assets).unwrap();
        cfg.mix = vec![CvDarkRuinsEscape];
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
        Arc::get_mut(&mut assets).unwrap().mix = vec![LcWantedLootScavenge];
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
            for i=1,inv.maxslots do
                if not inv.itemslots[i] then assert(inv:GiveItem(SpawnPrefab("axe"))) end
            end
            inv.ignorefull = true
            assert(not inv:GiveItem(items[1]))
            assert(s.forage == 0)
            inv.ignorefull = false
            inv:DestroyContents()
            lost:Remove()
            for _,item in ipairs(items) do assert(inv:GiveItem(item)) end
            assert(inv:Has("pigskin", 2) and s.forage == 5)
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
        Arc::get_mut(&mut assets).unwrap().mix = vec![LcWantedLootScavenge];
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
        assert_eq!(labels[14], 6.0 / 16.0);
        assert_eq!(labels[16 + loot * 16 + 15], 1.0);
        let id = env.view().entities[loot].guid.0;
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
        assert_eq!(labels[14], 5.0 / 16.0);
    }

    #[test]
    fn score_never_pays_for_more_healing_than_loss() {
        let outcome = (false, false, 0.0, 0, 10.0, 100.0, 0, 0, 0, 0, 1);
        let mut reward = Reward::default();
        let (r, done) = reward.update(outcome, TaskMode::FightClear, false, false, false);
        assert!(r < 0.0 && done.is_none());
        assert!((r + 1.0 / 75.0 + 0.001).abs() < 1e-6);
        assert_eq!(
            reward.update(outcome, TaskMode::FightClear, false, false, false),
            (-0.001, None)
        );
    }

    #[test]
    fn falling_into_cave_void_teleports_without_nil_physics_error() {
        let Some(mut assets) = assets(ShardKind::Caves) else {
            return;
        };
        Arc::get_mut(&mut assets).unwrap().mix = vec![CvRuinsClockworkChasm];
        let mut env = RealLuaEnv::new(assets, 0).unwrap();
        env.reset(Some(11)).unwrap();
        let original = env.sim.player_guid().unwrap();
        // Advance 1 step so Drownable's DoTaskInTime(0) sets `enabled = true`.
        assert!(!env.step(NativeAction::default()).unwrap().1);
        // Move Wilson onto an impassable cave void tile and trigger fall-in-void,
        // verifying Drownable:OnFallInVoid -> Drownable:Teleport() returns him to passable ground.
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
                // Visual ground can overhang the void. Require actual land too.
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
        // Warm reset after fall/drown state must also stay error-free.
        env.reset(Some(12)).unwrap();
        env.step(NativeAction::default()).unwrap();
        check(&env);
    }
}
