//! Core `Simulation` runtime implementing the exact live-verified 11-step 30 Hz DST tick pipeline
//! (`docs/research/LIVE_DST_MEASUREMENTS.md` §3, `docs/research/ARCHITECTURE_SPEC.md` §5.6).

use crate::bootstrap::boot_world_runtime;
use crate::config::{PhysicsBackendKind, SimConfig, SimPopulationMode, WorldInput};
use crate::error::SimError;
use crate::replay_bridge::{build_static_world, capture_frame, classify_event_kind, shard_to_replay};
use crate::rpc::{SimRpc, SimRpcQueue};
use dst_anim::AnimCatalog;
use dst_core::{
    Guid, Vec3, PLAYER_REVEAL_RADIUS, SLEEP_RADIUS_SQ, TICK_DT_F32, WAKE_RADIUS_SQ,
};
use dst_lua::{ClientUserRecord, DstLuaHost, HostState, ScriptsArchive};
use dst_physics::{ContactEvent, FastDstPhysics, PhysicsBackend};
use dst_replay::{ReplayEvent, ReplayFrame, ReplayMetadata, ReplayWriter, TileDelta};
use dst_world::{
    load_dst_save, load_world, GroundCreep, HydratedEntity, LoadedWorld, PopulationMode,
    RoadManager, ShardKind, TopologyGraph, WorldMap, WorldSource,
};
use mlua::{Function, Table};
use std::cell::RefCell;
use std::sync::Arc;

/// Shared Lua arrival-time eligibility guards matching DST Build `768999` `inventory.lua`,
/// `simutil.lua` (`CanEntitySeeTarget`), and `actions.lua` (`F-006`).
const INVENTORY_RPC_ELIGIBILITY_LUA: &str = r#"
local function is_player_alive_and_acting(player)
    if not (player and player:IsValid()) then
        return false
    end
    if player:HasTag("playerghost") then
        return false
    end
    if player.components == nil or player.components.inventory == nil then
        return false
    end
    if player.components.health and player.components.health:IsDead() then
        return false
    end
    if player.components.freezable and player.components.freezable:IsFrozen() then
        return false
    end
    if player.sg and (player.sg:HasStateTag("dead") or player.sg:HasStateTag("sleeping") or player.sg:HasStateTag("frozen")) then
        return false
    end
    return true
end

local function is_player_busy(player)
    return player:HasTag("busy") or (player.sg ~= nil and player.sg:HasStateTag("busy"))
end

local function is_player_riding(player)
    if player == nil then
        return false
    end
    if player.replica and player.replica.rider and player.replica.rider.IsRiding
        and player.replica.rider:IsRiding() == true
    then
        return true
    end
    if player.components and player.components.rider and player.components.rider.IsRiding
        and player.components.rider:IsRiding() == true
    then
        return true
    end
    return false
end

local function is_player_heavy_lifting(player)
    if player == nil then
        return false
    end
    if player.replica and player.replica.inventory and player.replica.inventory.IsHeavyLifting
        and player.replica.inventory:IsHeavyLifting() == true
    then
        return true
    end
    if player.components and player.components.inventory and player.components.inventory.IsHeavyLifting
        and player.components.inventory:IsHeavyLifting() == true
    then
        return true
    end
    return false
end

local function is_accessible_item(player, obj, require_grand_owner)
    if not (obj and obj:IsValid() and obj.components and obj.components.inventoryitem) then
        return false
    end
    local inv = player.components.inventory
    if inv == nil or not inv:CanAccessItem(obj) then
        return false
    end
    if require_grand_owner then
        local ii = obj.components.inventoryitem
        if not ii:IsHeldBy(player) and ii:GetGrandOwner() ~= player then
            return false
        end
    end
    return true
end

local function can_add_fuel_authoritative(player, target_ent, fuel_item, expect_wet)
    local fueled = target_ent and target_ent.components and target_ent.components.fueled
    if not (fueled and fueled.accepting) then
        return false
    end
    if not (fuel_item and fuel_item.components and (fuel_item.components.fuel or fuel_item.components.fueler)) then
        return false
    end
    if not fueled:CanAcceptFuelItem(fuel_item) then
        return false
    end
    if fueled.cantakefuelitemfn and not fueled.cantakefuelitemfn(target_ent, fuel_item, player) then
        return false
    end
    local is_wet = fuel_item.GetIsWet ~= nil and fuel_item:GetIsWet() == true
    if is_wet ~= expect_wet then
        return false
    end
    return true
end

local function can_repair_authoritative(target_ent, mat_item)
    local rep = target_ent and target_ent.components and target_ent.components.repairable
    local mat = mat_item and mat_item.components and mat_item.components.repairer
    if not (rep and mat and rep.repairmaterial ~= nil and rep.repairmaterial == mat.repairmaterial) then
        return false
    end
    local v = rep.repairmaterial
    local mode_ok = (mat_item:HasTag("work_"..v) and target_ent:HasTag("workrepairable"))
        or (mat_item:HasTag("health_"..v) and target_ent:HasTag("healthrepairable"))
        or (mat_item:HasTag("freshen_"..v) and target_ent:HasAnyTag("fresh", "stale", "spoiled"))
        or (mat_item:HasTag("finiteuses_"..v) and target_ent:HasTag("finiteusesrepairable"))
    if not mode_ok then
        return false
    end
    if rep.testvalidrepairfn and not rep.testvalidrepairfn(target_ent, mat_item) then
        return false
    end
    return true
end

local function can_player_see_target(player, tgt)
    if not (tgt and tgt:IsValid() and not tgt:IsInLimbo()) then
        return false
    end
    if CanEntitySeeTarget ~= nil then
        return CanEntitySeeTarget(player, tgt)
    end
    return true
end
"#;

/// Curated set of headless-verified DST gameplay prefabs hydrated via full `SpawnPrefab`
/// when inside the active radius of a loaded save/map/arena.
fn is_full_hydration_prefab(prefab: &str) -> bool {
    matches!(
        prefab,
        "evergreen"
            | "evergreen_short"
            | "evergreen_normal"
            | "evergreen_tall"
            | "evergreen_sparse"
            | "pillar_ruins"
            | "pillar_cave"
            | "pillar_cave_rock"
            | "pillar_algae"
            | "pillar_stalactite"
            | "minotaur"
            | "log"
            | "axe"
            | "armorwood"
            | "lantern"
            | "twigs"
            | "cutgrass"
            | "flint"
            | "rocks"
            | "goldnugget"
            | "silk"
            | "spidergland"
            | "pinecone"
            | "beefalo"
            | "tallbird"
            | "hound"
            | "firehound"
            | "icehound"
            | "pigman"
            | "killerbee"
            | "lightninggoat"
            | "frog"
            | "bee"
            | "butterfly"
            | "crawlinghorror"
            | "terrorbeak"
            | "crawlingnightmare"
            | "nightmarebeak"
            | "ruinsnightmare"
            | "rook"
            | "bishop"
            | "knight"
            | "rook_nightmare"
            | "bishop_nightmare"
            | "knight_nightmare"
            | "slurper"
            | "worm"
            | "monkey"
            | "bunnyman"
            | "tentacle"
            | "bigshadowtentacle"
            | "bat"
            | "slurtle"
            | "snurtle"
            | "spider"
            | "spider_warrior"
            | "spider_hider"
            | "spider_spitter"
            | "spider_dropper"
            | "dropperweb"
            | "spiderhole"
            | "spiderden"
            | "molehat"
            | "minerhat"
            | "yellowamulet"
            | "hambat"
            | "footballhat"
            | "panflute"
            | "torch"
            | "armormarble"
            | "backpack"
            | "cane"
            | "spear"
            | "tentaclespike"
            | "slurtlehat"
            | "ruinshat"
            | "eyebrellahat"
            | "pickaxe"
            | "perogies"
            | "blue_cap"
            | "green_cap"
            | "red_cap"
            | "trailmix"
            | "butterflymuffin"
            | "healingsalve"
            | "berries"
            | "butterflywings"
            | "meat"
            | "smallmeat"
            | "lightbulb"
            | "carrot"
            | "monstermeat"
            | "pigskin"
            | "berrybush"
            | "berrybush2"
            | "berrybush_juicy"
            | "rock1"
            | "rock2"
            | "rock_flintless"
            | "campfire"
            | "firepit"
            | "pighouse"
            | "grass"
            | "sapling"
            | "rabbithouse"
            | "minotaurchest"
            | "flower_cave"
            | "flower_cave_double"
            | "flower_cave_triple"
            | "flower_cave_withered"
            | "flower_cave_double_withered"
            | "flower_cave_triple_withered"
            | "cave_fern"
    )
}

/// Synthetic (clip, facing mask, frame rate, frame count) for offline simulation tests.
pub type FixtureClip = (&'static str, u8, f32, u32);

/// Shared archive-only fixtures for the active roster. Real animation catalogs never
/// load these banks, so missing clips in a supplied Steam data directory still fail.
pub const ROSTER_ANIM_BANKS: &[(&str, &[FixtureClip])] = &[
    ("spear", &[("idle", 0xff, 30.0, 2)]),
    ("ham_bat", &[("idle", 0xff, 30.0, 2)]),
    ("armor_wood", &[("anim", 0xff, 30.0, 2), ("idle", 0xff, 30.0, 2)]),
    ("footballhat", &[("anim", 0xff, 30.0, 2), ("idle", 0xff, 30.0, 2)]),
    ("molehat", &[("anim", 0xff, 30.0, 2), ("idle", 0xff, 30.0, 2)]),
    (
        "spider_cocoon",
        &[
            ("grow_sac_to_small", 0xff, 30.0, 12),
            ("grow_small_to_medium", 0xff, 30.0, 12),
            ("grow_medium_to_large", 0xff, 30.0, 12),
            ("grow_small_to_med", 0xff, 30.0, 12),
            ("grow_med_to_large", 0xff, 30.0, 12),
            ("cocoon_small", 0xff, 30.0, 4),
            ("cocoon_medium", 0xff, 30.0, 4),
            ("cocoon_large", 0xff, 30.0, 4),
            ("cocoon_small_hit", 0xff, 30.0, 8),
            ("cocoon_medium_hit", 0xff, 30.0, 8),
            ("cocoon_large_hit", 0xff, 30.0, 8),
            ("cocoon_small_hit_combat", 0xff, 30.0, 8),
            ("cocoon_medium_hit_combat", 0xff, 30.0, 8),
            ("cocoon_large_hit_combat", 0xff, 30.0, 8),
            ("cocoon_enter", 0xff, 30.0, 8),
            ("cocoon_sleep_loop", 0xff, 30.0, 12),
            ("cocoon_dead", 0xff, 30.0, 4),
        ],
    ),
    (
        "campfire_fire",
        &[
            ("level1", 0xff, 30.0, 12),
            ("level2", 0xff, 30.0, 12),
            ("level3", 0xff, 30.0, 12),
            ("level4", 0xff, 30.0, 12),
        ],
    ),
    (
        "ferns",
        &[
            ("f1", 0xff, 30.0, 4),
            ("f2", 0xff, 30.0, 4),
            ("f3", 0xff, 30.0, 4),
            ("f4", 0xff, 30.0, 4),
            ("f5", 0xff, 30.0, 4),
            ("f6", 0xff, 30.0, 4),
            ("f7", 0xff, 30.0, 4),
            ("f8", 0xff, 30.0, 4),
            ("f9", 0xff, 30.0, 4),
            ("f10", 0xff, 30.0, 4),
        ],
    ),
    ("torch", &[("idle", 0xff, 30.0, 2)]),
    ("bulb", &[("idle", 0xff, 30.0, 4)]),
    ("pickaxe", &[("idle", 0xff, 30.0, 2)]),
    ("campfire", &[("idle", 0xff, 30.0, 4), ("dead", 0xff, 30.0, 2)]),
    ("grass", &[("idle", 0xff, 30.0, 30), ("picked", 0xff, 30.0, 4)]),
    ("sapling", &[("sway", 0xff, 30.0, 30), ("empty", 0xff, 30.0, 4)]),
    ("rock", &[("full", 0xff, 30.0, 4), ("med", 0xff, 30.0, 4), ("low", 0xff, 30.0, 4), ("f1", 0xff, 30.0, 4), ("f2", 0xff, 30.0, 4), ("f3", 0xff, 30.0, 4), ("idle", 0xff, 30.0, 4)]),
    ("pig_house", &[("idle", 0xff, 30.0, 4), ("lit", 0xff, 30.0, 4)]),
    ("pig_king", &[("idle", 0xff, 30.0, 40), ("sleep_loop", 0xff, 30.0, 40)]),
    ("shadowcreature1", &[("appear", 0xff, 30.0, 12), ("idle_loop", 0xff, 30.0, 47)]),
    ("shadowcreature2", &[("appear", 0xff, 30.0, 15), ("idle_loop", 0xff, 30.0, 42)]),
    ("shadowcreature3", &[("appear", 0xff, 30.0, 15), ("idle_loop", 0xff, 30.0, 43), ("taunt", 0xff, 30.0, 46)]),
    ("beefalo", &[("idle_loop", 0xff, 30.0, 72)]),
    ("tallbird", &[("sleep_pst", 0xff, 30.0, 46)]),
    ("bishop", &[("idle_loop", 0xff, 30.0, 34)]),
    ("knight", &[("idle_loop", 0xff, 30.0, 34)]),
    ("slurper", &[("idle_loop", 0xff, 30.0, 20)]),
    ("slurtle", &[("idle", 0xff, 30.0, 59)]),
    ("worm", &[("mound_idle", 0xff, 30.0, 3)]),
    ("kiki", &[("idle_loop", 0xff, 30.0, 18)]),
    ("manrabbit", &[("idle_loop", 0xff, 30.0, 16), ("idle_creepy", 0xff, 30.0, 54)]),
    ("tentacle", &[("idle", 0xff, 30.0, 1)]),
    ("tentacle_arm", &[("idle", 0xff, 30.0, 1), ("breach_pre", 0xff, 30.0, 18), ("breach_loop", 0xff, 30.0, 21)]),
    ("spider_mound", &[("full", 0xff, 30.0, 5)]),
    ("spider_hider", &[("cower", 0xff, 30.0, 3), ("cower_loop", 0xff, 30.0, 30)]),
    ("spider_spitter", &[("cower", 0xff, 30.0, 3), ("cower_loop", 0xff, 30.0, 30)]),
    ("hound", &[("taunt", 0xff, 30.0, 39)]),
    ("pigman", &[("idle_loop", 0xff, 30.0, 16)]),
    ("bat", &[("fly_loop", 0xff, 30.0, 20)]),
    ("bee", &[("idle", 0xff, 30.0, 3), ("idle_angry", 0xff, 30.0, 4)]),
    ("lightning_goat", &[("idle_loop", 0xff, 30.0, 44)]),
    ("frog", &[("idle", 0xff, 30.0, 89)]),
    ("butterfly", &[("take_off", 0xff, 30.0, 16), ("idle_flight_loop", 0xff, 30.0, 44)]),
    ("minerhat", &[("anim", 0xff, 30.0, 1)]),
    ("eyebrellahat", &[("anim", 0xff, 30.0, 1)]),
    ("slurtlehat", &[("anim", 0xff, 30.0, 1)]),
    ("ruinshat", &[("anim", 0xff, 30.0, 1)]),
    ("amulets", &[("yellowamulet", 0xff, 30.0, 2)]),
    ("armor_marble", &[("anim", 0xff, 30.0, 1)]),
    ("backpack1", &[("anim", 0xff, 30.0, 1), ("swap14", 0xff, 30.0, 1)]),
    ("statue_ruins_fx", &[("transform_nightmare", 0xff, 30.0, 27)]),
    ("cane", &[("idle", 0xff, 30.0, 1)]),
    ("pan_flute", &[("idle", 0xff, 30.0, 1)]),
    ("spike", &[("idle", 0xff, 30.0, 45)]),
    ("spider_gland_salve", &[("idle", 0xff, 30.0, 4)]),
    ("cook_pot_food", &[("idle", 0xff, 30.0, 1)]),
    ("mushrooms", &[("blue_cap", 0xff, 30.0, 3), ("green_cap", 0xff, 30.0, 3), ("red_cap", 0xff, 30.0, 3)]),
    ("butterfly_wings", &[("idle", 0xff, 30.0, 1)]),
    ("berries", &[("idle", 0xff, 30.0, 3)]),
    ("meat", &[("raw", 0xff, 30.0, 4)]),
    ("meat_small", &[("raw", 0xff, 30.0, 3)]),
    ("pigskin", &[("idle", 0xff, 30.0, 4)]),
    ("berrybush", &[("idle", 0xff, 30.0, 1)]),
    ("berrybush2", &[("idle", 0xff, 30.0, 69)]),
    ("berrybush_juicy", &[("idle", 0xff, 30.0, 79)]),
    ("firepit", &[("idle", 0xff, 30.0, 1)]),
    ("rock2", &[("full", 0xff, 30.0, 6)]),
    ("rock_flintless", &[("full", 0xff, 30.0, 6)]),
    ("pandoras_chest_large", &[("closed", 0xff, 30.0, 2)]),
    ("rabbithouse", &[("idle", 0xff, 30.0, 2)]),
    ("bulb_plant_single", &[("off", 0xff, 30.0, 1), ("recharge", 0xff, 30.0, 19)]),
    ("bulb_plant_double", &[("off", 0xff, 30.0, 1), ("recharge", 0xff, 30.0, 20)]),
    ("bulb_plant_triple", &[("off", 0xff, 30.0, 1), ("recharge", 0xff, 30.0, 20)]),
    ("bulb_plant_springy", &[("off", 0xff, 30.0, 1), ("recharge", 0xff, 30.0, 20)]),
];

/// Summary metadata about the loaded world snapshot/map/arena.
#[derive(Clone, Debug)]
pub struct WorldSummary {
    pub shard: ShardKind,
    pub width: u32,
    pub height: u32,
    pub spawn_pos: Vec3,
    /// Actual number of loaded entities instantiated into the live runtime (`EntityStore` + `SpatialIndex` + `Ents`).
    pub hydrated_entity_count: usize,
    /// Subset hydrated via full real DST `SpawnPrefab(name)`.
    pub hydrated_prefab_count: usize,
    /// Subset hydrated as lightweight `EntityScript` + `Transform` + optional obstacle physics records.
    pub hydrated_record_count: usize,
    /// Total input entity descriptors returned by the world loader before hydration.
    pub hydrated_source_count: usize,
    pub world_guid: Guid,
    pub tile_checksum: u64,
    pub world_cycles: u32,
    pub world_phase: String,
    pub world_season: String,
}

#[derive(Clone, Debug)]
struct TileDeltaTracker {
    last_checksum: u32,
    last_tiles: Vec<u16>,
}

impl TileDeltaTracker {
    fn from_map(map: &WorldMap) -> Self {
        Self {
            last_checksum: map.tile_checksum(),
            last_tiles: map.tiles.clone(),
        }
    }

    /// Computes tile mutations relative to the last committed baseline without mutating state.
    fn peek_deltas(&self, map: &WorldMap) -> Vec<TileDelta> {
        let cur_checksum = map.tile_checksum();
        if cur_checksum == self.last_checksum && map.tiles == self.last_tiles {
            return Vec::new();
        }
        let w = map.width as usize;
        let mut deltas = Vec::new();
        if self.last_tiles.len() == map.tiles.len() {
            for (idx, (&old_t, &new_t)) in
                self.last_tiles.iter().zip(map.tiles.iter()).enumerate()
            {
                if old_t != new_t {
                    let tx = (idx % w) as u16;
                    let ty = (idx / w) as u16;
                    deltas.push(TileDelta {
                        tx,
                        ty,
                        new_tile: new_t,
                    });
                }
            }
        }
        deltas
    }

    /// Advances the committed baseline to `map` (called ONLY after output succeeds).
    fn commit(&mut self, map: &WorldMap) {
        self.last_tiles.clone_from(&map.tiles);
        self.last_checksum = map.tile_checksum();
    }
}

/// Complete authoritative DST simulation world (isolated per worker thread, zero global locks).
pub struct Simulation {
    config: SimConfig,
    host: DstLuaHost,
    rpc_queue: SimRpcQueue,
    recorder: Option<ReplayWriter>,
    player_guid: Option<Guid>,
    summary: WorldSummary,
    hydrated_entities: Vec<HydratedEntity>,
    hydrated_guids: Vec<Guid>,
    /// Independent committed tile baseline for the active `ReplayWriter` (`F-039`).
    recorder_tile_tracker: TileDeltaTracker,
    /// Separate tile baseline for manual `capture_replay_frame` calls so manual captures never
    /// steal tile deltas from the active recorder (`F-039`).
    manual_tile_tracker: RefCell<TileDeltaTracker>,
}

/// Summary returned by each [`Simulation::step_tick`] call.
#[derive(Clone, Debug, Default)]
pub struct TickSummary {
    pub tick: u64,
    pub sim_time: f64,
    pub rpcs_delivered: usize,
    pub physics_contacts: usize,
    pub woke_count: usize,
    pub slept_count: usize,
}

fn make_physics_backend(kind: PhysicsBackendKind) -> Result<Box<dyn PhysicsBackend>, SimError> {
    match kind {
        PhysicsBackendKind::FastDst => Ok(Box::new(FastDstPhysics::default())),
        PhysicsBackendKind::Bullet3 => {
            #[cfg(feature = "bullet3")]
            {
                Ok(Box::new(dst_physics::Bullet3Backend::default()))
            }
            #[cfg(not(feature = "bullet3"))]
            {
                Err(SimError::Bullet3NotEnabled)
            }
        }
    }
}

fn resolve_loaded_world(cfg: &SimConfig) -> Result<LoadedWorld, SimError> {
    match &cfg.world {
        WorldInput::Source(WorldSource::DstSave {
            snapshot_path,
            user_session_path,
            shard,
        }) => {
            let pop = match cfg.population_mode {
                SimPopulationMode::FullShard => PopulationMode::FullWorld,
                SimPopulationMode::RoiCrop { center, radius } => {
                    PopulationMode::RegionCropped { center, radius }
                }
            };
            let parsed = load_dst_save(
                snapshot_path,
                user_session_path.as_deref(),
                Some(*shard),
                pop,
            )?;
            Ok(parsed.into_loaded_world())
        }
        WorldInput::Source(src) => {
            let mut loaded = load_world(src)?;
            if let SimPopulationMode::RoiCrop { center, radius } = cfg.population_mode {
                let r2 = radius * radius;
                loaded
                    .entities
                    .retain(|e| e.pos.dist_sq_xz(center) <= r2);
            }
            Ok(loaded)
        }
        WorldInput::EmptyFlat {
            shard,
            width,
            height,
            default_tile,
        } => {
            let map = WorldMap::try_new(*width, *height, *default_tile)?;
            Ok(LoadedWorld::from_parts(
                *shard,
                map,
                RoadManager::new(),
                TopologyGraph::default(),
                GroundCreep::new(*width, *height),
                Vec3::ZERO,
                Vec::new(),
            ))
        }
    }
}

impl Simulation {
    /// Creates a new isolated simulation from `SimConfig` plus shared immutable `ScriptsArchive`
    /// and `AnimCatalog` (cheaply shared via `Arc` across parallel worker threads).
    pub fn new(
        cfg: SimConfig,
        shared_scripts: Arc<ScriptsArchive>,
        shared_anims: Arc<AnimCatalog>,
    ) -> Result<Self, SimError> {
        let loaded = resolve_loaded_world(&cfg)?;
        Self::from_loaded_world(cfg, loaded, shared_scripts, shared_anims)
    }

    /// Creates a new simulation directly from a pre-loaded [`LoadedWorld`].
    pub fn from_loaded_world(
        cfg: SimConfig,
        loaded: LoadedWorld,
        shared_scripts: Arc<ScriptsArchive>,
        shared_anims: Arc<AnimCatalog>,
    ) -> Result<Self, SimError> {
        let shard = loaded.shard;
        let width = loaded.map.width;
        let height = loaded.map.height;
        let spawn_pos = loaded.spawn_pos;
        let tile_checksum = loaded.map.tile_checksum();
        let saved_clock = loaded.clock.clone();
        let hydrated_entities = loaded.entities.clone();
        let recorder_tile_tracker = TileDeltaTracker::from_map(&loaded.map);
        let manual_tile_tracker = recorder_tile_tracker.clone();

        let physics = make_physics_backend(cfg.physics_backend)?;
        let state = HostState::from_loaded_world(cfg.seed, loaded, shared_anims, physics);
        let host = DstLuaHost::new(shared_scripts, state)?;

        let (world_guid, validated_env) =
            boot_world_runtime(&host, shard, saved_clock.as_ref(), cfg.ambient_rgb)?;

        // Actually populate `loaded.entities` into the live `HostState` (`EntityStore` +
        // `SpatialIndex` + Lua `Ents`) so loaded worlds are populated rather than empty (`F-015`).
        let (hydrated_guids, hydrated_prefab_count, hydrated_record_count) =
            hydrate_loaded_entities(&host, &hydrated_entities, spawn_pos, cfg.population_mode)?;
        let hydrated_entity_count = hydrated_guids.len();

        let recorder = if let Some(ref path) = cfg.record_replay {
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            let st = host.state().borrow();
            let static_world = build_static_world(&st);
            let meta = ReplayMetadata {
                label: cfg.replay_label.clone(),
                world_source: cfg.world.sanitized_desc(),
                shard: shard_to_replay(shard),
                scenario_id: cfg.scenario_id.clone(),
                seed: cfg.seed,
                ..ReplayMetadata::default()
            };
            Some(ReplayWriter::create(path, meta, static_world)?)
        } else {
            None
        };

        let summary = WorldSummary {
            shard,
            width,
            height,
            spawn_pos,
            hydrated_entity_count,
            hydrated_prefab_count,
            hydrated_record_count,
            hydrated_source_count: hydrated_entities.len(),
            world_guid,
            tile_checksum: u64::from(tile_checksum),
            world_cycles: validated_env.cycles,
            world_phase: validated_env.phase.to_owned(),
            world_season: validated_env.season.to_owned(),
        };

        Ok(Self {
            config: cfg,
            host,
            rpc_queue: SimRpcQueue::new(),
            recorder,
            player_guid: None,
            summary,
            hydrated_entities,
            hydrated_guids,
            recorder_tile_tracker,
            manual_tile_tracker: RefCell::new(manual_tile_tracker),
        })
    }

    /// Executes the exact live-verified 11-step 30 Hz authoritative tick pipeline (`#17` §3):
    ///  1. Drain due client RPCs into Lua -> `WallUpdate(dt32)`
    ///  2. `PhysicsBackend::step(dt32)` (2×1/60s substeps) -> `OnPhysicsCollision` BEFORE `Update`
    ///  3. `PostPhysicsWallUpdate(dt32)`
    ///  4. `clock.advance_tick()` (`tick += 1`); `flush_dirty_netvars()`
    ///  5. `StaticUpdate(dt32)` + `Update(dt32)` (`RunScheduler` -> `StaticCmp` -> `UpdatingEnts` -> `SGManager` -> `BrainManager`)
    ///  6. Native `AnimManager::step(dt32)` AFTER `Update` -> `PushEntityEvent("animover"/"animqueueover")`
    ///  7. Native `LightWorld::step_watchers(dt32)` -> `PushEntityEvent("enterdark"/"enterlight")`
    ///  8. `PostUpdate(dt32)`
    ///  9. Native 2D XZ Activation Hysteresis (`R_wake=64.0u`, `R_sleep=76.8u`) -> `OnEntityWake`/`OnEntitySleep`
    /// 10. `MapExplorer::reveal_area(player_pos, 30.0)`
    /// 11. Emit `ReplayFrame` delta to `ReplayWriter` (`DSTRPL01`) when recording!
    pub fn step_tick(&mut self) -> Result<TickSummary, SimError> {
        // Step 1: Drain due RPCs at current tick -> WallUpdate(dt32)
        let cur_tick = self.host.state().borrow().clock.tick;
        let mut due = Vec::new();
        self.rpc_queue.drain_due(cur_tick, &mut due);
        let rpcs_delivered = due.len();
        for item in due {
            self.dispatch_rpc_now(&item.rpc)?;
        }
        self.host.call_wall_update(TICK_DT_F32)?;

        // Step 2: Bullet physics step (2×1/60s) -> OnPhysicsCollision BEFORE Update()!
        let contacts: Vec<ContactEvent> = self.host.step_physics(TICK_DT_F32)?;

        // Step 3: PostPhysicsWallUpdate(dt32)
        self.host.call_post_physics_wall_update(TICK_DT_F32)?;

        // Step 4: Advance authoritative simulation tick + pathfinder delay counters + flush netvars
        let (new_tick, sim_time) = {
            let mut st = self.host.state().borrow_mut();
            st.clock.advance_tick();
            st.pathfinder.step_tick();
            (st.clock.tick, st.clock.time())
        };
        self.host.flush_dirty_netvars()?;

        // Step 5: StaticUpdate + authoritative Lua Update(dt32)
        self.host.call_static_update(TICK_DT_F32)?;
        self.host.call_update(TICK_DT_F32)?;

        // Step 6: Native AnimManager step AFTER Update, BEFORE PostUpdate!
        self.host.step_animations(TICK_DT_F32)?;

        // Step 7: Sync Light emitter world positions (including parented lanternlight/torchfire!)
        // and step native LightWatcher transitions (`enterdark` / `enterlight`)
        {
            let mut st = self.host.state().borrow_mut();
            let em_positions: Vec<(Guid, Vec3)> = st
                .lights
                .emitters()
                .iter()
                .filter(|e| e.enabled)
                .filter_map(|e| {
                    st.entities
                        .get(e.guid)
                        .filter(|r| r.valid)
                        .map(|_| (e.guid, st.entities.world_position(e.guid)))
                })
                .collect();
            for (g, pos) in em_positions {
                st.lights.set_emitter_pos(g, pos);
            }
        }
        self.host.step_light_watchers(TICK_DT_F32)?;

        // Step 8: PostUpdate(dt32)
        self.host.call_post_update(TICK_DT_F32)?;

        // Step 9: Native 2D XZ Activation Hysteresis (`R_wake=64.0u`, `R_sleep=76.8u`)
        let (woke_count, slept_count) = if self.config.enable_activation_hysteresis {
            self.step_activation_hysteresis()?
        } else {
            (0, 0)
        };

        // Step 10: Automatic minimap reveal around alive player (`PLAYER_REVEAL_RADIUS = 30.0u`)
        if self.config.auto_reveal_minimap {
            if let Some(pg) = self.player_guid {
                let mut st = self.host.state().borrow_mut();
                if st.entities.is_valid(pg) && st.map_explorer.enabled {
                    let pos = st.entities.world_position(pg);
                    let HostState {
                        ref map,
                        ref mut map_explorer,
                        ..
                    } = *st;
                    map_explorer.reveal_area(map, pos, PLAYER_REVEAL_RADIUS);
                }
            }
        }

        // Step 11: Capture & stream replay frame if recorder is active; advance recorder
        // tile baseline ONLY after `push_frame` succeeds (`F-039`).
        if self.recorder.is_some() {
            let events = self.drain_lua_traced_events(new_tick as u32, sim_time)?;
            let tile_deltas = {
                let st = self.host.state().borrow();
                self.recorder_tile_tracker.peek_deltas(&st.map)
            };
            let frame = capture_frame(&self.host, self.player_guid, events, tile_deltas)?;
            if let Some(ref mut writer) = self.recorder {
                writer.push_frame(&frame)?;
                let st = self.host.state().borrow();
                self.recorder_tile_tracker.commit(&st.map);
            }
        }

        Ok(TickSummary {
            tick: new_tick,
            sim_time,
            rpcs_delivered,
            physics_contacts: contacts.len(),
            woke_count,
            slept_count,
        })
    }

    /// Runs `n` sequential authoritative 30 Hz ticks.
    pub fn step_ticks(&mut self, n: u64) -> Result<(), SimError> {
        for _ in 0..n {
            self.step_tick()?;
        }
        Ok(())
    }

    /// Evaluates DST's exact C++ 2D X/Z sleep/wake hysteresis (`#17` §7.1):
    /// - Asleep -> Awake when `dx^2 + dz^2 <= 4096.0` (`64.0u`)
    /// - Awake -> Asleep when `dx^2 + dz^2 > 5898.24` (`76.8u`) and `can_sleep == true`
    ///
    /// Entities with `sleep_state_pending == true` receive their initial Wake or Sleep event!
    fn step_activation_hysteresis(&self) -> Result<(usize, usize), SimError> {
        let Some(pg) = self.player_guid else {
            return Ok((0, 0));
        };
        let (to_wake, to_sleep) = {
            let st = self.host.state().borrow();
            if !st.entities.is_valid(pg) {
                return Ok((0, 0));
            }
            let player_pos = st.entities.world_position(pg);
            let mut wake = Vec::new();
            let mut sleep = Vec::new();
            let mut candidates: Vec<(Guid, bool, bool, bool, Vec3)> = st
                .entities
                .iter_valid()
                .filter(|r| {
                    r.guid != self.summary.world_guid
                        && r.guid != pg
                        && r.has_transform
                        && r.parent.is_none()
                })
                .map(|r| {
                    (
                        r.guid,
                        r.awake,
                        r.sleep_state_pending,
                        r.can_sleep,
                        st.entities.world_position(r.guid),
                    )
                })
                .collect();
            candidates.sort_unstable_by_key(|c| c.0);

            for (g, awake, pending, can_sleep, pos) in candidates {
                let d2 = pos.dist_sq_xz(player_pos);
                if pending {
                    if !can_sleep || d2 <= WAKE_RADIUS_SQ {
                        wake.push(g);
                    } else {
                        sleep.push(g);
                    }
                } else if !awake && (!can_sleep || d2 <= WAKE_RADIUS_SQ) {
                    wake.push(g);
                } else if awake && can_sleep && d2 > SLEEP_RADIUS_SQ {
                    sleep.push(g);
                }
            }
            (wake, sleep)
        };

        for g in &to_wake {
            self.host.call_on_entity_wake(*g)?;
        }
        for g in &to_sleep {
            self.host.call_on_entity_sleep(*g)?;
        }
        Ok((to_wake.len(), to_sleep.len()))
    }

    /// Enqueues a client RPC for delivery at `deliver_tick` (enforcing FIFO monotonicity).
    pub fn enqueue_rpc(&mut self, deliver_tick: u64, rpc: SimRpc) -> u64 {
        self.rpc_queue.push(deliver_tick, rpc)
    }

    /// Dispatches a [`SimRpc`] immediately onto the active player entity in Lua.
    pub fn dispatch_rpc_now(&mut self, rpc: &SimRpc) -> Result<(), SimError> {
        let lua = self.host.lua();
        match rpc {
            SimRpc::EvalLua(code) => {
                lua.load(code.as_str()).set_name("@sim_rpc_eval").exec()?;
            }
            SimRpc::DirectWalking { dx, dz } => {
                let Some(pg) = self.player_guid else {
                    return Ok(());
                };
                lua.load(
                    r#"
                    local pg, dx, dz = ...
                    local p = Ents[pg]
                    if p and p.components and p.components.locomotor then
                        local angle = math.atan2(-dz, dx) * RADIANS
                        p.components.locomotor:RunInDirection(angle)
                    end
                    "#,
                )
                .call::<()>((pg.0, *dx as f64, *dz as f64))?;
            }
            SimRpc::StopWalking => {
                let Some(pg) = self.player_guid else {
                    return Ok(());
                };
                lua.load(
                    r#"
                    local pg = ...
                    local p = Ents[pg]
                    if p and p.components and p.components.locomotor then
                        p.components.locomotor:Stop()
                    end
                    "#,
                )
                .call::<()>(pg.0)?;
            }
            SimRpc::LeftClick {
                action_name,
                x,
                z,
                target,
            } => {
                let Some(pg) = self.player_guid else {
                    return Ok(());
                };
                let target_guid = target.map(|g| g.0).unwrap_or(0);
                lua.load(
                    r#"
                    local pg, act_name, x, z, tguid = ...
                    local p = Ents[pg]
                    local act = ACTIONS and ACTIONS[act_name]
                    if p and act and p.components and p.components.locomotor then
                        local tgt = tguid > 0 and Ents[tguid] or nil
                        local tool = p.components.inventory and p.components.inventory:GetEquippedItem(EQUIPSLOTS.HANDS) or nil
                        local ba = BufferedAction(p, tgt, act, tool, Vector3(x, 0, z))
                        p.components.locomotor:PushAction(ba, true)
                    end
                    "#,
                )
                .call::<()>((pg.0, action_name.as_str(), *x as f64, *z as f64, target_guid))?;
            }
            SimRpc::RightClick {
                action_name,
                x,
                z,
                target,
            } => {
                let Some(pg) = self.player_guid else {
                    return Ok(());
                };
                let target_guid = target.map(|g| g.0).unwrap_or(0);
                lua.load(
                    r#"
                    local pg, act_name, x, z, tguid = ...
                    local p = Ents[pg]
                    local act = ACTIONS and ACTIONS[act_name]
                    if p and act and p.components and p.components.locomotor then
                        local tgt = tguid > 0 and Ents[tguid] or nil
                        local tool = p.components.inventory and p.components.inventory:GetEquippedItem(EQUIPSLOTS.HANDS) or nil
                        local ba = BufferedAction(p, tgt, act, tool, Vector3(x, 0, z))
                        p.components.locomotor:PushAction(ba, true)
                    end
                    "#,
                )
                .call::<()>((pg.0, action_name.as_str(), *x as f64, *z as f64, target_guid))?;
            }
            SimRpc::AttackButton { target, force } => {
                let Some(pg) = self.player_guid else {
                    return Ok(());
                };
                let target_guid = target.map(|g| g.0).unwrap_or(0);
                lua.load(
                    r#"
                    local pg, tguid, force = ...
                    local p = Ents[pg]
                    local tgt = tguid > 0 and Ents[tguid] or nil
                    if p and tgt and p.components and p.components.locomotor then
                        local ba = BufferedAction(p, tgt, ACTIONS.ATTACK, nil, nil, nil, nil, force)
                        p.components.locomotor:PushAction(ba, true)
                    end
                    "#,
                )
                .call::<()>((pg.0, target_guid, *force))?;
            }
            SimRpc::UseItemFromInvTile { action_name, item } => {
                let Some(pg) = self.player_guid else {
                    return Ok(());
                };
                let script = format!(
                    "{INVENTORY_RPC_ELIGIBILITY_LUA}\n{}",
                    r#"
                    local pg, act_name, iguid = ...
                    local p = Ents[pg]
                    local item = Ents[iguid]
                    local act = ACTIONS and ACTIONS[act_name]
                    if not (act and is_player_alive_and_acting(p) and not is_player_busy(p)) then
                        return
                    end
                    if not is_accessible_item(p, item, true) then
                        return
                    end
                    if act == ACTIONS.EQUIP then
                        local eq = item.components.equippable
                        if eq and not eq:IsEquipped() then
                            local restricted = (eq.IsRestricted ~= nil and eq:IsRestricted(p))
                                or (eq.restrictedtag ~= nil and not p:HasTag(eq.restrictedtag))
                            local heavy_blocked = p.components.inventory.noheavylifting and item:HasTag("heavy")
                            local old_item = p.components.inventory:GetEquippedItem(eq.equipslot)
                            local old_locked = old_item ~= nil
                                and old_item.components.equippable ~= nil
                                and old_item.components.equippable:ShouldPreventUnequipping()
                            if not restricted and not heavy_blocked and not old_locked then
                                p.components.inventory:Equip(item)
                            end
                        end
                    elseif act == ACTIONS.UNEQUIP then
                        local eq = item.components.equippable
                        if eq and eq:IsEquipped() and not eq:ShouldPreventUnequipping() then
                            if item.components.inventoryitem.cangoincontainer
                                and not (GetGameModeProperty and GetGameModeProperty("non_item_equips"))
                            then
                                p.components.inventory:GiveItem(item)
                            else
                                p.components.inventory:DropItem(item, true, true)
                            end
                        end
                    elseif p.components.locomotor then
                        local eligible = false
                        if act == ACTIONS.EAT then
                            eligible = item.components.edible ~= nil
                                and p.components.eater ~= nil
                                and p.components.eater:CanEat(item)
                        elseif act == ACTIONS.HEAL then
                            eligible = (item.components.healer ~= nil or item.components.maxhealer ~= nil)
                                and p.components.health ~= nil
                        elseif act == ACTIONS.PLAY then
                            eligible = item.components.instrument ~= nil
                        elseif act == ACTIONS.READ then
                            eligible = (item.components.book ~= nil and p.components.reader ~= nil)
                                or item.components.simplebook ~= nil
                        elseif act == ACTIONS.CASTSPELL then
                            eligible = item.components.spellcaster ~= nil
                        elseif act == ACTIONS.TURNON or act == ACTIONS.TURNOFF then
                            -- Build 768999 `componentactions.lua:2768-2781`: held equippable machines
                            -- (e.g. lantern) MUST still be equipped at arrival time!
                            local m = item.components.machine
                            local eq = item.components.equippable
                            local can_toggle_held = m ~= nil
                                and m.enabled
                                and not m.oncooldown
                                and not item:HasTag("fueldepleted")
                                and not item:HasTag("groundonlymachine")
                                and (eq == nil or eq:IsEquipped())
                            if can_toggle_held then
                                if act == ACTIONS.TURNON then
                                    eligible = not m:IsOn()
                                else
                                    eligible = m:IsOn()
                                end
                            end
                        elseif act == ACTIONS.USEITEM then
                            eligible = (item.components.toggleableitem ~= nil and item.components.toggleableitem:CanInteract(p))
                                or (item.components.useableitem ~= nil and item.components.useableitem:CanInteract(p))
                        end
                        if eligible then
                            local ba = BufferedAction(p, nil, act, item)
                            p.components.locomotor:PushAction(ba, true)
                        end
                    end
                    "#
                );
                lua.load(&script)
                    .call::<()>((pg.0, action_name.as_str(), item.0))?;
            }
            SimRpc::DropItemFromInvTile { item, single } => {
                let Some(pg) = self.player_guid else {
                    return Ok(());
                };
                let script = format!(
                    "{INVENTORY_RPC_ELIGIBILITY_LUA}\n{}",
                    r#"
                    local pg, iguid, single = ...
                    local p = Ents[pg]
                    local item = Ents[iguid]
                    if not (is_player_alive_and_acting(p) and not is_player_busy(p)) then
                        return
                    end
                    if not is_accessible_item(p, item, true) then
                        return
                    end
                    if item:HasTag("cannotdrop") then
                        return
                    end
                    local eq = item.components.equippable
                    if eq and eq:IsEquipped() and eq:ShouldPreventUnequipping() then
                        return
                    end
                    local wholestack = (not single)
                        and not (item.components.stackable and item.components.stackable.forcedropsingle)
                    if item.components.inventoryitem.islockedinslot
                        and (wholestack or not (item.components.stackable and item.components.stackable:IsStack()))
                    then
                        return
                    end
                    p.components.inventory:DropItem(item, wholestack)
                    "#
                );
                lua.load(&script).call::<()>((pg.0, item.0, *single))?;
            }
            SimRpc::ControllerUseItemOnItemFromInvTile {
                action_name,
                item,
                active_item,
            } => {
                let Some(pg) = self.player_guid else {
                    return Ok(());
                };
                let script = format!(
                    "{INVENTORY_RPC_ELIGIBILITY_LUA}\n{}",
                    r#"
                    local pg, act_name, iguid, aguid = ...
                    local p = Ents[pg]
                    local item = Ents[iguid]
                    local active_item = Ents[aguid]
                    local act = ACTIONS and ACTIONS[act_name]
                    if not (act and p and p.components and p.components.locomotor
                        and is_player_alive_and_acting(p) and not is_player_busy(p))
                    then
                        return
                    end
                    if item == active_item
                        or not is_accessible_item(p, item, true)
                        or not is_accessible_item(p, active_item, true)
                    then
                        return
                    end
                    local riding = is_player_riding(p)
                    local heavy = is_player_heavy_lifting(p)
                    local eligible = false
                    if act == ACTIONS.ADDFUEL then
                        eligible = can_add_fuel_authoritative(p, item, active_item, false)
                    elseif act == ACTIONS.ADDWETFUEL then
                        eligible = can_add_fuel_authoritative(p, item, active_item, true)
                    elseif act == ACTIONS.REPAIR then
                        -- Build 768999 componentactions.lua:1690-1696: mounted allows owned held
                        -- targets; unmounted blocks REPAIR while heavy lifting.
                        eligible = (riding or not heavy) and can_repair_authoritative(item, active_item)
                    elseif act == ACTIONS.SEW then
                        -- Build 768999 componentactions.lua:1717-1723: mounted allows owned held targets.
                        eligible = active_item.components.sewing ~= nil and item:HasTag("needssewing")
                    elseif act == ACTIONS.FEED then
                        eligible = item.components.eater ~= nil
                            and active_item.components.edible ~= nil
                            and item.components.eater:CanEat(active_item)
                    elseif act == ACTIONS.STORE or act == ACTIONS.GIVE then
                        eligible = item.components.container ~= nil
                            and item.components.container:CanTakeItemInSlot(active_item)
                    end
                    if eligible then
                        local ba = BufferedAction(p, item, act, active_item)
                        p.components.locomotor:PushAction(ba, true)
                    end
                    "#
                );
                lua.load(&script)
                    .call::<()>((pg.0, action_name.as_str(), item.0, active_item.0))?;
            }
            SimRpc::ControllerUseItemOnSceneFromInvTile {
                action_name,
                item,
                target,
            } => {
                let Some(pg) = self.player_guid else {
                    return Ok(());
                };
                let script = format!(
                    "{INVENTORY_RPC_ELIGIBILITY_LUA}\n{}",
                    r#"
                    local pg, act_name, iguid, tguid = ...
                    local p = Ents[pg]
                    local item = Ents[iguid]
                    local tgt = Ents[tguid]
                    local act = ACTIONS and ACTIONS[act_name]
                    if not (act and p and p.components and p.components.locomotor
                        and is_player_alive_and_acting(p) and not is_player_busy(p))
                    then
                        return
                    end
                    if not is_accessible_item(p, item, true) then
                        return
                    end
                    if not can_player_see_target(p, tgt) then
                        return
                    end
                    local riding = is_player_riding(p)
                    local heavy = is_player_heavy_lifting(p)
                    local eligible = false
                    if act == ACTIONS.ADDFUEL then
                        eligible = can_add_fuel_authoritative(p, tgt, item, false)
                    elseif act == ACTIONS.ADDWETFUEL then
                        eligible = can_add_fuel_authoritative(p, tgt, item, true)
                    elseif act == ACTIONS.COOK then
                        eligible = tgt.components.cooker ~= nil
                            and item.components.cookable ~= nil
                            and tgt.components.cooker:CanCook(item, p)
                    elseif act == ACTIONS.REPAIR then
                        -- Build 768999 componentactions.lua:1690-1696: world targets are not owned
                        -- in inventory, so both riding and unmounted heavy lifting reject REPAIR.
                        eligible = (not riding) and (not heavy) and can_repair_authoritative(tgt, item)
                    elseif act == ACTIONS.SEW then
                        -- Build 768999 componentactions.lua:1717-1723: riding rejects world SEW.
                        eligible = (not riding) and item.components.sewing ~= nil and tgt:HasTag("needssewing")
                    elseif act == ACTIONS.GIVE then
                        eligible = tgt.components.trader ~= nil
                            and tgt.components.trader:AbleToAccept(item, p)
                    elseif act == ACTIONS.STORE then
                        eligible = tgt.components.container ~= nil
                            and tgt.components.container:CanTakeItemInSlot(item)
                    elseif act == ACTIONS.DEPLOY then
                        eligible = item.components.deployable ~= nil
                            and item.components.deployable:CanDeploy(tgt:GetPosition(), nil, p)
                    elseif act == ACTIONS.HEAL then
                        eligible = (item.components.healer ~= nil or item.components.maxhealer ~= nil)
                            and tgt.components.health ~= nil
                            and not tgt.components.health:IsDead()
                    elseif act == ACTIONS.FEED then
                        eligible = tgt.components.eater ~= nil
                            and item.components.edible ~= nil
                            and tgt.components.eater:CanEat(item)
                    end
                    if eligible then
                        local pos = (act == ACTIONS.DEPLOY) and tgt:GetPosition() or nil
                        local ba = BufferedAction(p, tgt, act, item, pos)
                        p.components.locomotor:PushAction(ba, true)
                    end
                    "#
                );
                lua.load(&script)
                    .call::<()>((pg.0, action_name.as_str(), item.0, target.0))?;
            }
            SimRpc::MakeRecipeFromMenu { recipe_name } => {
                let Some(pg) = self.player_guid else {
                    return Ok(());
                };
                let script = format!(
                    "{INVENTORY_RPC_ELIGIBILITY_LUA}\n{}",
                    r#"
                    local pg, rname = ...
                    local p = Ents[pg]
                    local rec = AllRecipes and AllRecipes[rname]
                    if is_player_alive_and_acting(p) and not is_player_busy(p)
                        and rec and p.components and p.components.builder
                    then
                        p.components.builder:MakeRecipeFromMenu(rec)
                    end
                    "#
                );
                lua.load(&script).call::<()>((pg.0, recipe_name.as_str()))?;
            }
        }
        Ok(())
    }

    fn drain_lua_traced_events(
        &self,
        fallback_tick: u32,
        sim_t: f64,
    ) -> Result<Vec<ReplayEvent>, SimError> {
        let Ok(drain_fn) = self
            .host
            .lua()
            .globals()
            .raw_get::<Function>("_DST_SIM_DRAIN_EVENTS")
        else {
            return Ok(Vec::new());
        };
        let tbl: Table = drain_fn.call(())?;
        let mut out = Vec::with_capacity(tbl.raw_len());
        for row in tbl.sequence_values::<Table>() {
            let row = row?;
            let tick = row.raw_get::<u32>("tick").unwrap_or(fallback_tick);
            let guid = row.raw_get::<u32>("guid").unwrap_or(0);
            let prefab = row.raw_get::<String>("prefab").unwrap_or_default();
            let ev = row.raw_get::<String>("event").unwrap_or_default();
            let detail = row.raw_get::<String>("detail").unwrap_or_default();
            out.push(ReplayEvent {
                tick,
                sim_t,
                kind: classify_event_kind(&ev),
                actor: if guid > 0 { Some(Guid(guid)) } else { None },
                target: None,
                value: 0.0,
                detail: if detail.is_empty() {
                    format!("{prefab}:{ev}")
                } else {
                    format!("{prefab}:{ev} {detail}")
                },
            });
        }
        Ok(out)
    }

    /// Spawns a registered DST prefab at `pos` and wakes it cleanly.
    pub fn spawn_prefab(&mut self, prefab: &str, pos: Vec3) -> Result<Guid, SimError> {
        let guid_raw: u32 = self
            .host
            .lua()
            .load(
                r#"
                local name, x, y, z = ...
                local inst = SpawnPrefab(name)
                if not inst then error("SpawnPrefab returned nil for " .. tostring(name)) end
                if inst.Transform then inst.Transform:SetPosition(x, y, z) end
                return inst.GUID
                "#,
            )
            .call((prefab, pos.x as f64, pos.y as f64, pos.z as f64))?;
        let guid = Guid(guid_raw);
        self.host.call_on_entity_wake(guid)?;
        Ok(guid)
    }

    /// Executes an arbitrary Lua snippet in the authoritative simulation VM.
    pub fn exec_lua(&self, code: &str) -> Result<(), SimError> {
        self.host.lua().load(code).exec()?;
        Ok(())
    }

    /// Captures a one-off [`ReplayFrame`] without mutating the active recorder's tile delta
    /// baseline (`F-039`).
    pub fn capture_replay_frame(&self) -> Result<ReplayFrame, SimError> {
        let (tick, sim_t, tile_deltas) = {
            let st = self.host.state().borrow();
            let deltas = self.manual_tile_tracker.borrow().peek_deltas(&st.map);
            (st.clock.tick as u32, st.clock.time(), deltas)
        };
        let events = self.drain_lua_traced_events(tick, sim_t)?;
        let frame = capture_frame(&self.host, self.player_guid, events, tile_deltas)?;
        let st = self.host.state().borrow();
        self.manual_tile_tracker.borrow_mut().commit(&st.map);
        Ok(frame)
    }

    /// Finalizes and flushes the `.dstreplay` footer seek index (must be called before dropping
    /// a recording simulation to produce a valid seekable `DSTRPL01` file!).
    pub fn finish_replay(&mut self) -> Result<(), SimError> {
        if let Some(writer) = self.recorder.take() {
            writer.finish()?;
        }
        Ok(())
    }

    pub fn wake_entity(&mut self, guid: Guid) -> Result<(), SimError> {
        self.host.call_on_entity_wake(guid)?;
        Ok(())
    }

    pub fn sleep_entity(&mut self, guid: Guid) -> Result<(), SimError> {
        self.host.call_on_entity_sleep(guid)?;
        Ok(())
    }

    #[inline]
    pub fn tick(&self) -> u64 {
        self.host.state().borrow().clock.tick
    }

    #[inline]
    pub fn sim_time(&self) -> f64 {
        self.host.state().borrow().clock.time()
    }

    #[inline]
    pub fn host(&self) -> &DstLuaHost {
        &self.host
    }

    #[inline]
    pub fn player_guid(&self) -> Option<Guid> {
        self.player_guid
    }

    pub fn set_player_guid(&mut self, guid: Option<Guid>) {
        let prev_to_clear = self.player_guid.filter(|&prev| Some(prev) != guid);
        let bound_uid: Option<(Guid, String)> = {
            let mut st = self.host.state().borrow_mut();
            if let Some(prev) = prev_to_clear {
                let prev_uid = st.entities.get(prev).map(|r| r.user_id.clone());
                if let Some(rec) = st.entities.get_mut(prev) {
                    rec.user_id.clear();
                    rec.client_name.clear();
                }
                if let Some(uid) = prev_uid.filter(|u| !u.is_empty()) {
                    st.unregister_client_user(&uid);
                }
            }
            self.player_guid = guid;
            if let Some(pg) = guid {
                let uid = st.net_config.local_user_id.clone();
                let name = st.net_config.local_user_name.clone();
                let prefab = st
                    .entities
                    .get(pg)
                    .map(|r| {
                        if r.prefab.is_empty() {
                            "wilson".to_owned()
                        } else {
                            r.prefab.clone()
                        }
                    })
                    .unwrap_or_else(|| "wilson".to_owned());
                if let Some(rec) = st.entities.get_mut(pg) {
                    rec.user_id = uid.clone();
                    rec.client_name = name.clone();
                }
                st.register_client_user(ClientUserRecord::new(
                    uid.clone(),
                    name,
                    prefab,
                    true,
                    Some(pg),
                ));
                Some((pg, uid))
            } else {
                None
            }
        };
        // Synchronize Lua `Ents[guid].userid` on both displaced and newly bound player entities
        // so `SerializeUserSession` / `DeleteUserSession` native-ownership checks stay 1:1 with
        // Rust `HostState::registered_clients` without requiring manual Lua assignment (`F-070`).
        let lua = self.host.lua();
        if let Ok(ents) = lua.globals().raw_get::<Table>("Ents") {
            if let Some(prev) = prev_to_clear {
                if let Ok(ent_tbl) = ents.raw_get::<Table>(prev.0) {
                    let _ = ent_tbl.raw_set("userid", "");
                }
            }
            if let Some((pg, uid)) = bound_uid {
                if let Ok(ent_tbl) = ents.raw_get::<Table>(pg.0) {
                    let _ = ent_tbl.raw_set("userid", uid.as_str());
                }
            }
        }
    }

    #[inline]
    pub fn world_summary(&self) -> &WorldSummary {
        &self.summary
    }

    #[inline]
    pub fn hydrated_entities(&self) -> &[HydratedEntity] {
        &self.hydrated_entities
    }

    #[inline]
    pub fn hydrated_guids(&self) -> &[Guid] {
        &self.hydrated_guids
    }

    #[inline]
    pub fn pending_rpc_count(&self) -> usize {
        self.rpc_queue.len()
    }

    #[inline]
    pub fn config(&self) -> &SimConfig {
        &self.config
    }
}

impl Drop for Simulation {
    fn drop(&mut self) {
        let _ = self.finish_replay();
    }
}

/// Hydrates loaded world entity descriptors into the live runtime (`EntityStore`, `SpatialIndex`,
/// optional obstacle physics, and Lua `Ents`) so saved worlds and arenas have real participating
/// entities rather than an empty store (`F-015`).
fn hydrate_loaded_entities(
    host: &DstLuaHost,
    entities: &[HydratedEntity],
    spawn_pos: Vec3,
    pop_mode: SimPopulationMode,
) -> Result<(Vec<Guid>, usize, usize), SimError> {
    if entities.is_empty() {
        return Ok((Vec::new(), 0, 0));
    }

    for (idx, he) in entities.iter().enumerate() {
        if he.prefab.is_empty() {
            return Err(SimError::InvalidConfig(format!(
                "hydrated entity[{idx}] has empty prefab name"
            )));
        }
        if !he.pos.x.is_finite() || !he.pos.y.is_finite() || !he.pos.z.is_finite() {
            return Err(SimError::InvalidConfig(format!(
                "hydrated entity[{idx}] ('{}') has non-finite position {:?}",
                he.prefab, he.pos
            )));
        }
    }

    let full_prefab_center = match pop_mode {
        SimPopulationMode::RoiCrop { center, .. } => center,
        SimPopulationMode::FullShard => spawn_pos,
    };
    let allow_all_full =
        matches!(pop_mode, SimPopulationMode::RoiCrop { .. }) || entities.len() <= 256;

    let lua = host.lua();
    let specs = lua.create_table_with_capacity(entities.len(), 0)?;
    for (i, he) in entities.iter().enumerate() {
        let row = lua.create_table_with_capacity(0, 6)?;
        row.raw_set("prefab", he.prefab.as_str())?;
        row.raw_set("x", he.pos.x as f64)?;
        row.raw_set("y", he.pos.y as f64)?;
        row.raw_set("z", he.pos.z as f64)?;
        row.raw_set("radius", he.radius.unwrap_or(0.0) as f64)?;
        let near_active =
            allow_all_full || he.pos.dist_sq_xz(full_prefab_center) <= SLEEP_RADIUS_SQ;
        row.raw_set(
            "try_full",
            near_active && is_full_hydration_prefab(&he.prefab),
        )?;
        specs.raw_set(i + 1, row)?;
    }

    let hydrate_fn: Function = lua
        .load(
            r#"
            local specs = ...
            local guids = {}
            local full_count = 0
            local rec_count = 0
            for i = 1, #specs do
                local s = specs[i]
                local inst = nil
                local is_full = false
                if s.try_full then
                    -- Required active gameplay prefab (`F-015`): propagate any spawn failure cleanly!
                    local ok, spawned = pcall(SpawnPrefab, s.prefab)
                    if not ok then
                        error(string.format(
                            "required gameplay prefab '%s' at (%.2f, %.2f, %.2f) failed to spawn: %s",
                            tostring(s.prefab), s.x, s.y, s.z, tostring(spawned)
                        ))
                    end
                    if spawned == nil or not spawned:IsValid() then
                        error(string.format(
                            "required gameplay prefab '%s' at (%.2f, %.2f, %.2f) returned nil or invalid entity",
                            tostring(s.prefab), s.x, s.y, s.z
                        ))
                    end
                    inst = spawned
                    is_full = true
                else
                    -- Deliberately lightweight background/unregistered entity record
                    inst = CreateEntity(s.prefab)
                    inst:SetPrefabName(s.prefab)
                    inst.entity:AddTransform()
                    if s.radius and s.radius > 0 then
                        MakeObstaclePhysics(inst, s.radius)
                    end
                end
                if inst.Transform then
                    inst.Transform:SetPosition(s.x, s.y, s.z)
                end
                inst.sleepstatepending = true
                guids[#guids + 1] = inst.GUID
                if is_full then
                    full_count = full_count + 1
                else
                    rec_count = rec_count + 1
                end
            end
            return guids, full_count, rec_count
            "#,
        )
        .set_name("@dst_sim_hydrate_entities")
        .into_function()?;

    let (guids_tbl, full_count, rec_count): (Table, usize, usize) = hydrate_fn.call(specs)?;
    let mut guids = Vec::with_capacity(guids_tbl.raw_len());
    for g in guids_tbl.sequence_values::<u32>() {
        guids.push(Guid(g?));
    }

    // Mark hydrated entities as sleep-state-pending in Rust `EntityStore` so the first
    // `step_activation_hysteresis` pass wakes those within 64u of the player and sleeps distant ones.
    {
        let mut st = host.state().borrow_mut();
        for &g in &guids {
            if let Some(rec) = st.entities.get_mut(g) {
                rec.awake = false;
                rec.sleep_state_pending = true;
            }
        }
    }

    Ok((guids, full_count, rec_count))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;
    use std::path::{Path, PathBuf};

    fn require_live_tests() -> bool {
        std::env::var("DST_REQUIRE_LIVE_TESTS")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
    }

    fn resolve_scripts_zip_from(
        env_override: Option<&OsStr>,
        candidates: &[PathBuf],
        require_live: bool,
    ) -> Result<Option<PathBuf>, String> {
        if let Some(raw) = env_override.filter(|s| !s.is_empty()) {
            let pb = PathBuf::from(raw);
            if pb.is_file() {
                return Ok(Some(pb));
            }
            return Err(format!(
                "DST_SCRIPTS_ZIP ({}) does not exist or is not a file",
                pb.display()
            ));
        }
        if let Some(found) = candidates.iter().find(|p| p.is_file()) {
            return Ok(Some(found.clone()));
        }
        if require_live {
            return Err(
                "DST_REQUIRE_LIVE_TESTS=1 requires DST scripts.zip (set DST_SCRIPTS_ZIP)"
                    .to_owned(),
            );
        }
        Ok(None)
    }

    fn find_local_scripts_zip() -> Result<Option<PathBuf>, String> {
        let env_override = std::env::var_os("DST_SCRIPTS_ZIP");
        let candidates = [
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.local/scripts.zip"),
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../../.local/scripts.zip"),
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../dst-mcp/.local/scripts.zip"),
        ];
        resolve_scripts_zip_from(env_override.as_deref(), &candidates, require_live_tests())
    }

    fn build_synthetic_wilson_anim_catalog() -> Arc<AnimCatalog> {
        let make_bank = |bank: &str, clips: &[(&str, u32)]| -> Vec<u8> {
            let bank_hash = dst_core::klei_hash(bank);
            let total_frames: u32 = clips.iter().map(|c| c.1).sum();
            let mut buf = Vec::new();
            buf.extend_from_slice(b"ANIM");
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&total_frames.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&(clips.len() as u32).to_le_bytes());
            for &(name, nframes) in clips {
                buf.extend_from_slice(&(name.len() as u32).to_le_bytes());
                buf.extend_from_slice(name.as_bytes());
                buf.push(0xFFu8); // facing byte (all facings)
                buf.extend_from_slice(&bank_hash.to_le_bytes());
                buf.extend_from_slice(&30.0f32.to_le_bytes());
                buf.extend_from_slice(&nframes.to_le_bytes());
                for _ in 0..nframes {
                    buf.extend_from_slice(&0.0f32.to_le_bytes()); // x
                    buf.extend_from_slice(&0.0f32.to_le_bytes()); // y
                    buf.extend_from_slice(&1.0f32.to_le_bytes()); // w
                    buf.extend_from_slice(&1.0f32.to_le_bytes()); // h
                    buf.extend_from_slice(&0u32.to_le_bytes()); // num_events
                    buf.extend_from_slice(&0u32.to_le_bytes()); // num_elements
                }
            }
            buf.extend_from_slice(&1u32.to_le_bytes()); // 1 hash-table entry
            buf.extend_from_slice(&bank_hash.to_le_bytes());
            buf.extend_from_slice(&(bank.len() as u32).to_le_bytes());
            buf.extend_from_slice(bank.as_bytes());
            buf
        };
        let mut cat = AnimCatalog::empty();
        cat.insert_anim_bin(&make_bank(
            "wilson",
            &[
                ("idle_loop", 66),
                ("idle_wilson", 66),
                ("idle_inaction", 77),
                ("item_in", 16),
                ("item_out", 16),
                ("item_hat", 16),
                ("pickup", 5),
                ("pickup_pst", 10),
                ("give", 12),
                ("give_pst", 6),
                ("quick_eat_pre", 12),
                ("quick_eat", 12),
                ("eat_pre", 8),
                ("eat", 98),
                ("run_pre", 4),
                ("run_loop", 16),
                ("run_pst", 8),
                ("build_pre", 4),
                ("build_loop", 16),
                ("build_pst", 8),
                ("heavy_idle", 20),
                ("heavy_pickup", 5),
                ("heavy_pickup_pst", 10),
                ("heavy_walk_pre", 4),
                ("heavy_walk", 16),
                ("heavy_walk_pst", 8),
            ],
        ))
        .expect("minimal synthetic wilson anim catalog");
        cat.insert_anim_bin(&make_bank(
            "lantern",
            &[
                ("idle_off", 1),
                ("idle_on", 1),
                ("idle_on_carry", 1),
                ("idle_off_carry", 1),
            ],
        ))
        .expect("minimal synthetic lantern anim catalog");
        cat.insert_anim_bin(&make_bank("bulb", &[("idle", 1), ("idle_loop", 1)]))
            .expect("minimal synthetic bulb anim catalog");
        cat.insert_anim_bin(&make_bank("carrot", &[("idle", 1)]))
            .expect("minimal synthetic carrot anim catalog");
        cat.insert_anim_bin(&make_bank("rocks", &[("f1", 1), ("f2", 1), ("f3", 1)]))
            .expect("minimal synthetic rocks anim catalog");
        cat.insert_anim_bin(&make_bank("axe", &[("idle", 1)]))
            .expect("minimal synthetic axe anim catalog");
        cat.insert_anim_bin(&make_bank("armor_wood", &[("anim", 1)]))
            .expect("minimal synthetic armor_wood anim catalog");
        Arc::new(cat)
    }

    fn resolve_anim_catalog_from(
        env_data_dir: Option<&OsStr>,
        default_steam_data_dir: Option<&Path>,
        require_live: bool,
    ) -> Result<Arc<AnimCatalog>, String> {
        let load_real = |dir: &Path, label: &str| -> Result<Arc<AnimCatalog>, String> {
            if !dir.is_dir() {
                return Err(format!(
                    "{label} ({}) does not exist or is not a directory",
                    dir.display()
                ));
            }
            if !dir.join("anim").is_dir() {
                return Err(format!(
                    "{label} ({}) is missing required anim/ directory",
                    dir.display()
                ));
            }
            let cat = AnimCatalog::load_from_dst_data_dir(dir, false)
                .map_err(|e| format!("{label} ({}) failed to load anim catalog: {e}", dir.display()))?;
            if cat.stats().distinct_banks == 0 {
                return Err(format!(
                    "{label} ({}) loaded zero animation banks",
                    dir.display()
                ));
            }
            Ok(Arc::new(cat))
        };

        if let Some(raw) = env_data_dir.filter(|s| !s.is_empty()) {
            return load_real(Path::new(raw), "DST_DATA_DIR");
        }
        if require_live {
            if let Some(dir) = default_steam_data_dir {
                if dir.join("anim").is_dir() {
                    return load_real(dir, "DST_REQUIRE_LIVE_TESTS Steam data dir");
                }
            }
            return Err(
                "DST_REQUIRE_LIVE_TESTS=1 requires a readable DST data/anim directory (set DST_DATA_DIR); refusing synthetic anim fallback"
                    .to_owned(),
            );
        }
        Ok(build_synthetic_wilson_anim_catalog())
    }

    fn load_test_wilson_anim_catalog() -> Result<Arc<AnimCatalog>, String> {
        let env_data_dir = std::env::var_os("DST_DATA_DIR");
        let default_steam = std::env::var_os("HOME")
            .filter(|s| !s.is_empty())
            .map(|h| {
                PathBuf::from(h).join(
                    "Library/Application Support/Steam/steamapps/common/Don't Starve Together/dontstarve_steam.app/Contents/data",
                )
            });
        resolve_anim_catalog_from(
            env_data_dir.as_deref(),
            default_steam.as_deref(),
            require_live_tests(),
        )
    }

    /// Regression for `F-015`: a required active gameplay prefab whose `SpawnPrefab` fails MUST
    /// propagate `Err(SimError)` instead of silently falling back to an inert `CreateEntity` record.
    #[test]
    fn f015_required_gameplay_prefab_failure_propagates_without_fallback() {
        let Some(zip_path) =
            find_local_scripts_zip().expect("F-015 test scripts.zip resolution failed")
        else {
            return;
        };
        let scripts = Arc::new(ScriptsArchive::load_zip(&zip_path).unwrap());
        let anims = Arc::new(AnimCatalog::empty());
        let cfg = SimConfig {
            world: WorldInput::EmptyFlat {
                shard: ShardKind::Surface,
                width: 16,
                height: 16,
                default_tile: dst_world::world_tiles::GRASS,
            },
            seed: 42,
            ..SimConfig::default()
        };
        let sim = Simulation::new(cfg, scripts, anims).expect("boot F-015 test sim");

        // Break `SpawnPrefab` for a required gameplay prefab (`pillar_ruins`)
        sim.exec_lua(
            r#"
            local orig = SpawnPrefab
            SpawnPrefab = function(name, ...)
                if name == "pillar_ruins" then
                    error("injected required prefab spawn failure")
                end
                return orig(name, ...)
            end
            "#,
        )
        .unwrap();

        let ents_before = sim.host().state().borrow().entities.iter_valid().count();
        let req = vec![HydratedEntity {
            prefab: "pillar_ruins".to_owned(),
            pos: Vec3::new(4.0, 0.0, 0.0),
            save_id: Some(101),
            radius: Some(2.35),
            flags: 0,
        }];
        let err = hydrate_loaded_entities(
            sim.host(),
            &req,
            Vec3::ZERO,
            SimPopulationMode::RoiCrop {
                center: Vec3::ZERO,
                radius: 64.0,
            },
        )
        .expect_err("required active gameplay prefab failure must propagate Err without fallback");
        let msg = err.to_string();
        assert!(
            msg.contains("pillar_ruins") && msg.contains("injected required prefab spawn failure"),
            "error should report prefab name and root failure cause, got: {msg}"
        );
        let ents_after = sim.host().state().borrow().entities.iter_valid().count();
        assert_eq!(
            ents_after, ents_before,
            "failed required prefab must not leave behind a fallback CreateEntity record"
        );
    }

    /// Regression for `F-058`: `WorldInput::EmptyFlat` with oversized or zero dimensions MUST
    /// fail cleanly with `Err(SimError::World(_))` instead of panicking inside `WorldMap::new`.
    #[test]
    fn f058_empty_flat_rejects_oversized_and_zero_dimensions_without_panicking() {
        let scripts = Arc::new(ScriptsArchive::from_entries(Default::default()));
        let anims = Arc::new(AnimCatalog::empty());

        for (w, h) in [(1025u32, 1u32), (1, 1025), (0, 16), (16, 0)] {
            let cfg = SimConfig {
                world: WorldInput::EmptyFlat {
                    shard: ShardKind::Surface,
                    width: w,
                    height: h,
                    default_tile: dst_world::world_tiles::GRASS,
                },
                seed: 1,
                ..SimConfig::default()
            };
            let err = Simulation::new(cfg, Arc::clone(&scripts), Arc::clone(&anims))
                .err()
                .unwrap_or_else(|| panic!("EmptyFlat ({w}x{h}) must return Err"));
            assert!(
                matches!(err, SimError::World(_)),
                "EmptyFlat ({w}x{h}) should return SimError::World, got {err:?}"
            );
        }
    }

    /// Regression for `F-032`: strict asset resolution MUST honor `DST_SCRIPTS_ZIP` and
    /// `DST_DATA_DIR`, fail on invalid explicit paths, and refuse synthetic animation fallbacks
    /// when `DST_REQUIRE_LIVE_TESTS=1`.
    #[test]
    fn f032_strict_test_asset_resolution_honors_env_and_refuses_synthetic_fallback() {
        struct OwnedTempDir(PathBuf);
        impl Drop for OwnedTempDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let base = std::env::temp_dir();
        let tmp_guard = loop {
            let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let cand = base.join(format!("dst_sim_f032_{}_{n}", std::process::id()));
            match std::fs::create_dir(&cand) {
                Ok(()) => break OwnedTempDir(cand),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("failed to create unique temp dir {}: {e}", cand.display()),
            }
        };
        let tmp_dir = tmp_guard.0.as_path();
        let fake_zip = tmp_dir.join("env_only_scripts.zip");
        std::fs::write(&fake_zip, b"PK\x05\x06").unwrap();

        // 1. Env-only `DST_SCRIPTS_ZIP` discovery works even with an empty fallback candidate list.
        let found = resolve_scripts_zip_from(Some(fake_zip.as_os_str()), &[], true)
            .expect("valid explicit DST_SCRIPTS_ZIP must succeed");
        assert_eq!(found.as_deref(), Some(fake_zip.as_path()));

        // 2. Invalid explicit `DST_SCRIPTS_ZIP` fails fast even when `require_live == false`.
        let missing_zip = tmp_dir.join("does_not_exist.zip");
        let err_zip = resolve_scripts_zip_from(Some(missing_zip.as_os_str()), &[], false)
            .expect_err("invalid explicit DST_SCRIPTS_ZIP must error");
        assert!(err_zip.contains("DST_SCRIPTS_ZIP"), "got: {err_zip}");

        // 3. Missing scripts archive errors under strict mode and skips cleanly in offline mode.
        assert!(resolve_scripts_zip_from(None, &[], true).is_err());
        assert_eq!(resolve_scripts_zip_from(None, &[], false).unwrap(), None);

        // 4. Invalid or anim-less explicit `DST_DATA_DIR` fails fast even in non-strict mode.
        let err_dir = resolve_anim_catalog_from(Some(tmp_dir.as_os_str()), None, false)
            .expect_err("DST_DATA_DIR without anim/ must error");
        assert!(err_dir.contains("anim/"), "got: {err_dir}");

        // 5. Missing animation data under `require_live == true` MUST refuse synthetic fallback!
        let err_strict = resolve_anim_catalog_from(None, Some(tmp_dir), true)
            .expect_err("strict mode must refuse synthetic anim fallback");
        assert!(
            err_strict.contains("refusing synthetic anim fallback"),
            "got: {err_strict}"
        );

        // 6. Non-strict mode without `DST_DATA_DIR` uses clean-room synthetic fallback.
        let synth = resolve_anim_catalog_from(None, None, false)
            .expect("non-strict mode should allow synthetic fallback");
        assert!(synth.stats().distinct_banks >= 3);
    }

    /// Verifies native GUID-addressed inventory RPCs (`UseItemFromInvTile`, `DropItemFromInvTile`,
    /// `ControllerUseItemOnItemFromInvTile`, `ControllerUseItemOnSceneFromInvTile`) execute real
    /// DST buffered actions (`ADDFUEL`, `UNEQUIP`, equipped `DROP`), enforce arrival-time
    /// visibility/accessibility/busy/eligibility checks (`F-006`), and honor strict asset env vars (`F-032`).
    #[test]
    fn native_v1_inventory_and_controller_use_item_rpcs_and_ownership_guards() {
        let Some(zip_path) =
            find_local_scripts_zip().expect("native SimRpc test scripts.zip resolution failed")
        else {
            return;
        };
        let scripts = Arc::new(ScriptsArchive::load_zip(&zip_path).unwrap());
        let anims = load_test_wilson_anim_catalog()
            .expect("native SimRpc test anim catalog resolution failed");
        let cfg = SimConfig {
            world: WorldInput::EmptyFlat {
                shard: ShardKind::Surface,
                width: 32,
                height: 32,
                default_tile: dst_world::world_tiles::GRASS,
            },
            seed: 77,
            ..SimConfig::default()
        };
        let mut sim = Simulation::new(cfg, scripts, anims).expect("boot native SimRpc test sim");

        let (pg, held_lantern, held_bulb, ground_bulb, ground_lantern, held_carrot, held_rocks): (
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
        ) = sim
            .host()
            .lua()
            .load(
                r#"
                local w = SpawnPrefab("wilson")
                w.Transform:SetPosition(0, 0, 0)
                table.insert(AllPlayers, w)
                ThePlayer = w

                local held_lantern = SpawnPrefab("lantern")
                held_lantern.components.fueled:SetPercent(0.25)
                w.components.inventory:GiveItem(held_lantern)
                w.components.inventory:Equip(held_lantern)

                local bulb = SpawnPrefab("lightbulb")
                bulb.components.stackable:SetStackSize(8)
                w.components.inventory:GiveItem(bulb)

                local carrot = SpawnPrefab("carrot")
                w.components.inventory:GiveItem(carrot)

                local rocks = SpawnPrefab("rocks")
                w.components.inventory:GiveItem(rocks)

                local gbulb = SpawnPrefab("lightbulb")
                gbulb.Transform:SetPosition(12.0, 0, 0)

                local glantern = SpawnPrefab("lantern")
                glantern.components.fueled:SetPercent(0.25)
                glantern.Transform:SetPosition(1.0, 0, 0)

                return w.GUID, held_lantern.GUID, bulb.GUID, gbulb.GUID, glantern.GUID, carrot.GUID, rocks.GUID
                "#,
            )
            .call(())
            .expect("spawn native SimRpc test fixtures");

        sim.set_player_guid(Some(Guid(pg)));
        sim.wake_entity(Guid(pg)).unwrap();
        sim.step_tick().unwrap();

        let fuel_pct = |s: &Simulation, g: u32| -> f64 {
            s.host()
                .lua()
                .load("local e = Ents[...]; return e.components.fueled:GetPercent()")
                .call(g)
                .unwrap()
        };
        let stack_size = |s: &Simulation, g: u32| -> u32 {
            s.host()
                .lua()
                .load("local e = Ents[...]; return (e and e:IsValid() and e.components.stackable) and e.components.stackable:StackSize() or 0")
                .call(g)
                .unwrap()
        };

        // 1. Ownership & compatibility guards: ground bulb, self-refuel, and incompatible rocks
        //    CANNOT refuel held lantern; EAT cannot run on lantern; `cannotdrop` blocks DropItem.
        let before_held = fuel_pct(&sim, held_lantern);
        sim.dispatch_rpc_now(&SimRpc::ControllerUseItemOnItemFromInvTile {
            action_name: "ADDFUEL".to_owned(),
            item: Guid(held_lantern),
            active_item: Guid(ground_bulb),
        })
        .unwrap();
        sim.dispatch_rpc_now(&SimRpc::ControllerUseItemOnItemFromInvTile {
            action_name: "ADDFUEL".to_owned(),
            item: Guid(held_lantern),
            active_item: Guid(held_lantern),
        })
        .unwrap();
        sim.dispatch_rpc_now(&SimRpc::ControllerUseItemOnItemFromInvTile {
            action_name: "ADDFUEL".to_owned(),
            item: Guid(held_lantern),
            active_item: Guid(held_rocks),
        })
        .unwrap();
        sim.dispatch_rpc_now(&SimRpc::UseItemFromInvTile {
            action_name: "EAT".to_owned(),
            item: Guid(held_lantern),
        })
        .unwrap();
        sim.host()
            .lua()
            .load("Ents[...]:AddTag('cannotdrop')")
            .call::<()>(held_rocks)
            .unwrap();
        sim.dispatch_rpc_now(&SimRpc::DropItemFromInvTile {
            item: Guid(held_rocks),
            single: true,
        })
        .unwrap();
        for _ in 0..10 {
            sim.step_tick().unwrap();
        }
        assert!(
            fuel_pct(&sim, held_lantern) <= before_held + 1e-6,
            "unheld, self, or incompatible fuel must not refuel held lantern (before={before_held}, after={})",
            fuel_pct(&sim, held_lantern)
        );
        let rocks_still_held: bool = sim
            .host()
            .lua()
            .load("local p, r = Ents[({ ... })[1]], Ents[({ ... })[2]]; return r:IsValid() and r.components.inventoryitem:IsHeldBy(p)")
            .call((pg, held_rocks))
            .unwrap();
        assert!(rocks_still_held, "cannotdrop item must remain held after DropItemFromInvTile");

        // 2. F-006 delayed visibility change: target plunged into pitch darkness before delayed
        //    ControllerUseItemOnSceneFromInvTile arrives MUST be rejected via CanEntitySeeTarget!
        let before_dark_ground = fuel_pct(&sim, ground_lantern);
        let bulb_before_dark = stack_size(&sim, held_bulb);
        let deliver_dark = sim.tick() + 3;
        sim.enqueue_rpc(
            deliver_dark,
            SimRpc::ControllerUseItemOnSceneFromInvTile {
                action_name: "ADDFUEL".to_owned(),
                item: Guid(held_bulb),
                target: Guid(ground_lantern),
            },
        );
        // Before arrival: extinguish Wilson's lantern + drop world ambient to pitch black (0,0,0).
        sim.host()
            .lua()
            .load("local l = Ents[...]; if l.components.machine and l.components.machine:IsOn() then l.components.machine:TurnOff() end")
            .call::<()>(held_lantern)
            .unwrap();
        sim.host().state().borrow_mut().lights.set_ambient_colour(0.0, 0.0, 0.0);
        let dark_light: f64 = sim
            .host()
            .lua()
            .load("local g = Ents[...]; local x, y, z = g.Transform:GetWorldPosition(); return TheSim:GetLightAtPoint(x, y, z)")
            .call(ground_lantern)
            .unwrap();
        assert!(
            dark_light <= 0.05,
            "test fixture ground_lantern must actually be in darkness, got light={dark_light}"
        );
        for _ in 0..12 {
            sim.step_tick().unwrap();
        }
        assert!(
            fuel_pct(&sim, ground_lantern) <= before_dark_ground + 1e-6,
            "delayed scene ADDFUEL arriving in darkness must be rejected"
        );
        assert_eq!(
            stack_size(&sim, held_bulb),
            bulb_before_dark,
            "rejected dark scene ADDFUEL must not consume lightbulb"
        );
        // Restore daylight for subsequent checks.
        sim.host().state().borrow_mut().lights.set_ambient_colour(1.0, 0.9, 0.62);

        // 3. F-006 delayed busy-state change: player enters `busy` state before delayed EAT and
        //    ADDFUEL arrive -> both MUST be rejected without consuming items!
        let before_busy_fuel = fuel_pct(&sim, held_lantern);
        let deliver_busy = sim.tick() + 2;
        sim.enqueue_rpc(
            deliver_busy,
            SimRpc::UseItemFromInvTile {
                action_name: "EAT".to_owned(),
                item: Guid(held_carrot),
            },
        );
        sim.enqueue_rpc(
            deliver_busy,
            SimRpc::ControllerUseItemOnItemFromInvTile {
                action_name: "ADDFUEL".to_owned(),
                item: Guid(held_lantern),
                active_item: Guid(held_bulb),
            },
        );
        sim.host()
            .lua()
            .load("Ents[...].sg:AddStateTag('busy')")
            .call::<()>(pg)
            .unwrap();
        for _ in 0..10 {
            sim.step_tick().unwrap();
        }
        let carrot_still_valid: bool = sim
            .host()
            .lua()
            .load("local e = Ents[...]; return e ~= nil and e:IsValid()")
            .call(held_carrot)
            .unwrap();
        assert!(carrot_still_valid, "delayed EAT arriving while busy must not consume carrot");
        assert!(
            fuel_pct(&sim, held_lantern) <= before_busy_fuel + 1e-6,
            "delayed inv ADDFUEL arriving while busy must not refuel lantern"
        );
        sim.host()
            .lua()
            .load("Ents[...].sg:RemoveStateTag('busy')")
            .call::<()>(pg)
            .unwrap();

        // 4. F-006 delayed accessibility change: item dropped before delayed inv-on-inv ADDFUEL
        //    arrives -> MUST be rejected!
        let deliver_drop = sim.tick() + 3;
        let before_drop_fuel = fuel_pct(&sim, held_lantern);
        sim.enqueue_rpc(
            deliver_drop,
            SimRpc::ControllerUseItemOnItemFromInvTile {
                action_name: "ADDFUEL".to_owned(),
                item: Guid(held_lantern),
                active_item: Guid(held_bulb),
            },
        );
        sim.dispatch_rpc_now(&SimRpc::DropItemFromInvTile {
            item: Guid(held_bulb),
            single: false,
        })
        .unwrap();
        for _ in 0..10 {
            sim.step_tick().unwrap();
        }
        assert!(
            fuel_pct(&sim, held_lantern) <= before_drop_fuel + 1e-6,
            "delayed inv ADDFUEL whose fuel item was dropped before arrival must be rejected"
        );
        // Pick the dropped bulb stack back up into Wilson's inventory for valid execution checks.
        sim.host()
            .lua()
            .load("Ents[({ ... })[1]].components.inventory:GiveItem(Ents[({ ... })[2]])")
            .call::<()>((pg, held_bulb))
            .unwrap();

        // 5. Valid ControllerUseItemOnItemFromInvTile: held lightbulb refuels equipped lantern.
        let before_refuel = fuel_pct(&sim, held_lantern);
        sim.dispatch_rpc_now(&SimRpc::ControllerUseItemOnItemFromInvTile {
            action_name: "ADDFUEL".to_owned(),
            item: Guid(held_lantern),
            active_item: Guid(held_bulb),
        })
        .unwrap();
        for _ in 0..20 {
            sim.step_tick().unwrap();
        }
        assert!(
            fuel_pct(&sim, held_lantern) > before_refuel + 0.1,
            "held lightbulb must refuel equipped lantern via ControllerUseItemOnItemFromInvTile (before={before_refuel}, after={})",
            fuel_pct(&sim, held_lantern)
        );

        // 6. Valid ControllerUseItemOnSceneFromInvTile: held lightbulb refuels visible ground_lantern.
        let before_ground = fuel_pct(&sim, ground_lantern);
        sim.dispatch_rpc_now(&SimRpc::ControllerUseItemOnSceneFromInvTile {
            action_name: "ADDFUEL".to_owned(),
            item: Guid(held_bulb),
            target: Guid(ground_lantern),
        })
        .unwrap();
        for _ in 0..25 {
            sim.step_tick().unwrap();
        }
        assert!(
            fuel_pct(&sim, ground_lantern) > before_ground + 0.1,
            "held lightbulb must refuel visible world lantern via ControllerUseItemOnSceneFromInvTile"
        );

        // 6b. F-018: Wet fuel (`ADDWETFUEL`) succeeds on both inv-on-inv and inv-on-scene, while
        //     delayed dry `ADDFUEL` arriving wet AND delayed wet `ADDWETFUEL` arriving dry are rejected!
        sim.host()
            .lua()
            .load(
                r#"
                local hl, gl, b = Ents[({ ... })[1]], Ents[({ ... })[2]], Ents[({ ... })[3]]
                hl.components.fueled:SetPercent(0.25)
                gl.components.fueled:SetPercent(0.25)
                b:AddTag("wet")
                "#,
            )
            .call::<()>((held_lantern, ground_lantern, held_bulb))
            .unwrap();
        let before_wet_inv = fuel_pct(&sim, held_lantern);
        sim.dispatch_rpc_now(&SimRpc::ControllerUseItemOnItemFromInvTile {
            action_name: "ADDWETFUEL".to_owned(),
            item: Guid(held_lantern),
            active_item: Guid(held_bulb),
        })
        .unwrap();
        for _ in 0..20 {
            sim.step_tick().unwrap();
        }
        assert!(
            fuel_pct(&sim, held_lantern) > before_wet_inv + 0.05,
            "F-018: wet lightbulb must refuel equipped lantern via ADDWETFUEL"
        );

        let before_wet_scene = fuel_pct(&sim, ground_lantern);
        sim.dispatch_rpc_now(&SimRpc::ControllerUseItemOnSceneFromInvTile {
            action_name: "ADDWETFUEL".to_owned(),
            item: Guid(held_bulb),
            target: Guid(ground_lantern),
        })
        .unwrap();
        for _ in 0..25 {
            sim.step_tick().unwrap();
        }
        assert!(
            fuel_pct(&sim, ground_lantern) > before_wet_scene + 0.05,
            "F-018: wet lightbulb must refuel world lantern via ADDWETFUEL"
        );

        // Delayed dry ADDFUEL -> source becomes wet before arrival -> MUST be rejected!
        sim.host()
            .lua()
            .load(
                r#"
                local hl, gl, b = Ents[({ ... })[1]], Ents[({ ... })[2]], Ents[({ ... })[3]]
                hl.components.fueled:SetPercent(0.25)
                gl.components.fueled:SetPercent(0.25)
                b:RemoveTag("wet")
                "#,
            )
            .call::<()>((held_lantern, ground_lantern, held_bulb))
            .unwrap();
        let stack_before_dry_to_wet = stack_size(&sim, held_bulb);
        let deliver_wet = sim.tick() + 3;
        sim.enqueue_rpc(
            deliver_wet,
            SimRpc::ControllerUseItemOnItemFromInvTile {
                action_name: "ADDFUEL".to_owned(),
                item: Guid(held_lantern),
                active_item: Guid(held_bulb),
            },
        );
        sim.enqueue_rpc(
            deliver_wet,
            SimRpc::ControllerUseItemOnSceneFromInvTile {
                action_name: "ADDFUEL".to_owned(),
                item: Guid(held_bulb),
                target: Guid(ground_lantern),
            },
        );
        sim.host()
            .lua()
            .load("Ents[...]:AddTag('wet')")
            .call::<()>(held_bulb)
            .unwrap();
        for _ in 0..12 {
            sim.step_tick().unwrap();
        }
        assert_eq!(
            stack_size(&sim, held_bulb),
            stack_before_dry_to_wet,
            "F-018: delayed dry ADDFUEL arriving after source became wet must be rejected"
        );

        // Delayed wet ADDWETFUEL -> source dries before arrival -> MUST be rejected!
        let deliver_dry = sim.tick() + 3;
        sim.enqueue_rpc(
            deliver_dry,
            SimRpc::ControllerUseItemOnItemFromInvTile {
                action_name: "ADDWETFUEL".to_owned(),
                item: Guid(held_lantern),
                active_item: Guid(held_bulb),
            },
        );
        sim.enqueue_rpc(
            deliver_dry,
            SimRpc::ControllerUseItemOnSceneFromInvTile {
                action_name: "ADDWETFUEL".to_owned(),
                item: Guid(held_bulb),
                target: Guid(ground_lantern),
            },
        );
        sim.host()
            .lua()
            .load("Ents[...]:RemoveTag('wet')")
            .call::<()>(held_bulb)
            .unwrap();
        for _ in 0..12 {
            sim.step_tick().unwrap();
        }
        assert_eq!(
            stack_size(&sim, held_bulb),
            stack_before_dry_to_wet,
            "F-018: delayed wet ADDWETFUEL arriving after source dried must be rejected"
        );

        // 6c. F-006: Delayed unequip-before-toggle (`TURNON`/`TURNOFF`) on an equippable machine
        //     (lantern) MUST be rejected when no longer equipped at arrival time!
        sim.host()
            .lua()
            .load(
                r#"
                local l = Ents[...]
                l.components.machine.oncooldown = false
                if not l.components.machine:IsOn() then l.components.machine:TurnOn() end
                "#,
            )
            .call::<()>(held_lantern)
            .unwrap();
        let deliver_toggle = sim.tick() + 3;
        sim.enqueue_rpc(
            deliver_toggle,
            SimRpc::UseItemFromInvTile {
                action_name: "TURNOFF".to_owned(),
                item: Guid(held_lantern),
            },
        );
        sim.enqueue_rpc(
            deliver_toggle + 1,
            SimRpc::UseItemFromInvTile {
                action_name: "TURNON".to_owned(),
                item: Guid(held_lantern),
            },
        );
        // Unequip lantern before delayed TURNOFF/TURNON arrive!
        sim.dispatch_rpc_now(&SimRpc::UseItemFromInvTile {
            action_name: "UNEQUIP".to_owned(),
            item: Guid(held_lantern),
        })
        .unwrap();
        for _ in 0..12 {
            sim.step_tick().unwrap();
        }
        let lantern_on_after_unequipped_toggle: bool = sim
            .host()
            .lua()
            .load("return Ents[...].components.machine:IsOn()")
            .call(held_lantern)
            .unwrap();
        assert!(
            !lantern_on_after_unequipped_toggle,
            "F-006: delayed TURNON on unequipped lantern must be rejected"
        );
        // Also verify delayed TURNOFF is rejected on an unequipped equippable machine even if ON!
        sim.host()
            .lua()
            .load(
                r#"
                local l = Ents[...]
                l.components.machine.oncooldown = false
                l.components.machine:TurnOn()
                l.components.machine.oncooldown = false
                "#,
            )
            .call::<()>(held_lantern)
            .unwrap();
        let deliver_off = sim.tick() + 2;
        sim.enqueue_rpc(
            deliver_off,
            SimRpc::UseItemFromInvTile {
                action_name: "TURNOFF".to_owned(),
                item: Guid(held_lantern),
            },
        );
        for _ in 0..8 {
            sim.step_tick().unwrap();
        }
        let still_on_after_unequipped_turnoff: bool = sim
            .host()
            .lua()
            .load("return Ents[...].components.machine:IsOn()")
            .call(held_lantern)
            .unwrap();
        assert!(
            still_on_after_unequipped_turnoff,
            "F-006: delayed TURNOFF on unequipped lantern must be rejected"
        );
        sim.host()
            .lua()
            .load("Ents[...].components.machine:TurnOff()")
            .call::<()>(held_lantern)
            .unwrap();

        // Re-equip lantern and verify F-006 EQUIP guards: protected-slot replacement AND restrictedtag!
        sim.dispatch_rpc_now(&SimRpc::UseItemFromInvTile {
            action_name: "EQUIP".to_owned(),
            item: Guid(held_lantern),
        })
        .unwrap();
        let axe_guid: u32 = sim
            .host()
            .lua()
            .load(
                r#"
                local p, l = Ents[({ ... })[1]], Ents[({ ... })[2]]
                local axe = SpawnPrefab("axe")
                p.components.inventory:GiveItem(axe)
                l.components.equippable:SetPreventUnequipping(true)
                return axe.GUID
                "#,
            )
            .call((pg, held_lantern))
            .unwrap();
        sim.dispatch_rpc_now(&SimRpc::UseItemFromInvTile {
            action_name: "EQUIP".to_owned(),
            item: Guid(axe_guid),
        })
        .unwrap();
        let equipped_guid_1: u32 = sim
            .host()
            .lua()
            .load("local eq = Ents[...].components.inventory:GetEquippedItem(EQUIPSLOTS.HANDS); return eq and eq.GUID or 0")
            .call(pg)
            .unwrap();
        assert_eq!(
            equipped_guid_1, held_lantern,
            "F-006: EQUIP must not replace an equipped item with ShouldPreventUnequipping() == true"
        );

        // Unlock lantern, restrict axe via `restrictedtag`, and verify EQUIP is still rejected.
        sim.host()
            .lua()
            .load(
                r#"
                local l, a = Ents[({ ... })[1]], Ents[({ ... })[2]]
                l.components.equippable:SetPreventUnequipping(false)
                a.components.equippable.restrictedtag = "not_wilson_restricted"
                "#,
            )
            .call::<()>((held_lantern, axe_guid))
            .unwrap();
        sim.dispatch_rpc_now(&SimRpc::UseItemFromInvTile {
            action_name: "EQUIP".to_owned(),
            item: Guid(axe_guid),
        })
        .unwrap();
        let equipped_guid_2: u32 = sim
            .host()
            .lua()
            .load("local eq = Ents[...].components.inventory:GetEquippedItem(EQUIPSLOTS.HANDS); return eq and eq.GUID or 0")
            .call(pg)
            .unwrap();
        assert_eq!(
            equipped_guid_2, held_lantern,
            "F-006: EQUIP must reject items whose restrictedtag the player lacks"
        );

        // 6d. F-060: Build 768999 componentactions.lua:1690-1696,1717-1723 mounted (`is_riding`)
        //     and unmounted heavy-lifting (`is_heavy_lifting`) REPAIR / SEW arrival guards!
        let (sew_guid, heavy_guid): (u32, u32) = sim
            .host()
            .lua()
            .load(
                r#"
                local pg, hl_g, gl_g, rocks_g = ...
                local p, hl, gl, rocks = Ents[pg], Ents[hl_g], Ents[gl_g], Ents[rocks_g]
                -- Configure held & ground lanterns as workable+repairable (STONE) and sewable.
                for _, tgt in ipairs({ hl, gl }) do
                    if tgt.components.workable == nil then
                        tgt:AddComponent("workable")
                    end
                    tgt.components.workable:SetMaxWork(10)
                    tgt.components.workable:SetWorkLeft(2)
                    if tgt.components.repairable == nil then
                        tgt:AddComponent("repairable")
                    end
                    tgt.components.repairable.repairmaterial = MATERIALS.STONE
                    tgt.components.repairable:SetWorkRepairable(true)
                    tgt:AddTag("needssewing")
                    tgt.components.fueled:SetPercent(0.25)
                end
                if rocks.components.repairer == nil then
                    rocks:AddComponent("repairer")
                end
                rocks.components.repairer.repairmaterial = MATERIALS.STONE
                rocks.components.repairer.workrepairvalue = 1
                rocks.components.stackable:SetStackSize(6)
                assert(rocks:HasTag("work_stone"), "rocks repairer must carry work_stone tag")
                -- Reuse an axe as a real sewing kit (finiteuses + sewing) so no extra anim clip is needed.
                local sew = SpawnPrefab("axe")
                sew:AddComponent("sewing")
                sew.components.sewing.repair_value = 40
                p.components.inventory:GiveItem(sew)
                -- Heavy body item to toggle authentic `inventory:IsHeavyLifting()`.
                local heavy = SpawnPrefab("armorwood")
                heavy:AddTag("heavy")
                p.components.inventory:GiveItem(heavy)
                return sew.GUID, heavy.GUID
                "#,
            )
            .call((pg, held_lantern, ground_lantern, held_rocks))
            .unwrap();
        let work_left = |s: &Simulation, g: u32| -> f64 {
            s.host()
                .lua()
                .load("return Ents[...].components.workable.workleft")
                .call(g)
                .unwrap()
        };

        // (a) Mounted (`replica.rider:SetRiding(true)`): blocks world REPAIR & world SEW,
        //     but ALLOWS owned held REPAIR & held SEW!
        sim.host()
            .lua()
            .load("Ents[...].replica.rider:SetRiding(true)")
            .call::<()>(pg)
            .unwrap();
        let gl_work_before_mount = work_left(&sim, ground_lantern);
        let gl_fuel_before_mount = fuel_pct(&sim, ground_lantern);
        sim.dispatch_rpc_now(&SimRpc::ControllerUseItemOnSceneFromInvTile {
            action_name: "REPAIR".to_owned(),
            item: Guid(held_rocks),
            target: Guid(ground_lantern),
        })
        .unwrap();
        sim.dispatch_rpc_now(&SimRpc::ControllerUseItemOnSceneFromInvTile {
            action_name: "SEW".to_owned(),
            item: Guid(sew_guid),
            target: Guid(ground_lantern),
        })
        .unwrap();
        for _ in 0..45 {
            sim.step_tick().unwrap();
        }
        assert!(
            (work_left(&sim, ground_lantern) - gl_work_before_mount).abs() < 1e-6,
            "F-060: mounted world REPAIR must be rejected"
        );
        assert!(
            fuel_pct(&sim, ground_lantern) <= gl_fuel_before_mount + 1e-6,
            "F-060: mounted world SEW must be rejected"
        );

        let hl_work_before_mount = work_left(&sim, held_lantern);
        sim.dispatch_rpc_now(&SimRpc::ControllerUseItemOnItemFromInvTile {
            action_name: "REPAIR".to_owned(),
            item: Guid(held_lantern),
            active_item: Guid(held_rocks),
        })
        .unwrap();
        for _ in 0..45 {
            sim.step_tick().unwrap();
        }
        assert!(
            work_left(&sim, held_lantern) > hl_work_before_mount + 0.1,
            "F-060: mounted held REPAIR on owned item must succeed"
        );

        let hl_fuel_before_mount_sew = fuel_pct(&sim, held_lantern);
        sim.dispatch_rpc_now(&SimRpc::ControllerUseItemOnItemFromInvTile {
            action_name: "SEW".to_owned(),
            item: Guid(held_lantern),
            active_item: Guid(sew_guid),
        })
        .unwrap();
        for _ in 0..45 {
            sim.step_tick().unwrap();
        }
        assert!(
            fuel_pct(&sim, held_lantern) > hl_fuel_before_mount_sew + 0.05,
            "F-060: mounted held SEW on owned item must succeed"
        );

        // (b) Unmounted heavy lifting (`!riding && is_heavy_lifting`): blocks REPAIR on BOTH
        //     held and world targets!
        sim.host()
            .lua()
            .load(
                r#"
                local p, h = Ents[({ ... })[1]], Ents[({ ... })[2]]
                p.replica.rider:SetRiding(false)
                p.components.inventory:Equip(h)
                assert(p.replica.inventory:IsHeavyLifting(), "heavy equip must enable IsHeavyLifting()")
                "#,
            )
            .call::<()>((pg, heavy_guid))
            .unwrap();
        let hl_work_before_heavy = work_left(&sim, held_lantern);
        let gl_work_before_heavy = work_left(&sim, ground_lantern);
        sim.dispatch_rpc_now(&SimRpc::ControllerUseItemOnItemFromInvTile {
            action_name: "REPAIR".to_owned(),
            item: Guid(held_lantern),
            active_item: Guid(held_rocks),
        })
        .unwrap();
        sim.dispatch_rpc_now(&SimRpc::ControllerUseItemOnSceneFromInvTile {
            action_name: "REPAIR".to_owned(),
            item: Guid(held_rocks),
            target: Guid(ground_lantern),
        })
        .unwrap();
        for _ in 0..45 {
            sim.step_tick().unwrap();
        }
        assert!(
            (work_left(&sim, held_lantern) - hl_work_before_heavy).abs() < 1e-6,
            "F-060: unmounted heavy-lifting held REPAIR must be rejected"
        );
        assert!(
            (work_left(&sim, ground_lantern) - gl_work_before_heavy).abs() < 1e-6,
            "F-060: unmounted heavy-lifting world REPAIR must be rejected"
        );

        // (c) Positive control: unmounted & not heavy lifting -> world REPAIR & world SEW succeed!
        sim.host()
            .lua()
            .load(
                r#"
                local p = Ents[...]
                local body = p.components.inventory:Unequip(EQUIPSLOTS.BODY)
                if body then p.components.inventory:GiveItem(body) end
                assert(not p.replica.inventory:IsHeavyLifting())
                "#,
            )
            .call::<()>(pg)
            .unwrap();
        sim.dispatch_rpc_now(&SimRpc::ControllerUseItemOnSceneFromInvTile {
            action_name: "REPAIR".to_owned(),
            item: Guid(held_rocks),
            target: Guid(ground_lantern),
        })
        .unwrap();
        for _ in 0..55 {
            sim.step_tick().unwrap();
        }
        assert!(
            work_left(&sim, ground_lantern) > gl_work_before_heavy + 0.1,
            "F-060: unmounted non-heavy world REPAIR must succeed"
        );
        let gl_fuel_before_sew = fuel_pct(&sim, ground_lantern);
        sim.dispatch_rpc_now(&SimRpc::ControllerUseItemOnSceneFromInvTile {
            action_name: "SEW".to_owned(),
            item: Guid(sew_guid),
            target: Guid(ground_lantern),
        })
        .unwrap();
        for _ in 0..55 {
            sim.step_tick().unwrap();
        }
        assert!(
            fuel_pct(&sim, ground_lantern) > gl_fuel_before_sew + 0.05,
            "F-060: unmounted non-heavy world SEW must succeed"
        );

        // 7. UseItemFromInvTile UNEQUIP moves equipped lantern into itemslots (not limbo), then
        //    EQUIP re-equips it, and DropItemFromInvTile cleanly drops the equipped lantern.
        sim.dispatch_rpc_now(&SimRpc::UseItemFromInvTile {
            action_name: "UNEQUIP".to_owned(),
            item: Guid(held_lantern),
        })
        .unwrap();
        let (hands_after_unequip, still_held): (bool, bool) = sim
            .host()
            .lua()
            .load(
                r#"
                local pg, lg = ...
                local p, l = Ents[pg], Ents[lg]
                return p.components.inventory:GetEquippedItem(EQUIPSLOTS.HANDS) ~= nil,
                       l.components.inventoryitem:IsHeldBy(p)
                "#,
            )
            .call((pg, held_lantern))
            .unwrap();
        assert!(!hands_after_unequip, "UNEQUIP must clear hands slot");
        assert!(still_held, "UNEQUIP must place lantern back into inventory (not lose it)");

        sim.dispatch_rpc_now(&SimRpc::UseItemFromInvTile {
            action_name: "EQUIP".to_owned(),
            item: Guid(held_lantern),
        })
        .unwrap();
        sim.dispatch_rpc_now(&SimRpc::DropItemFromInvTile {
            item: Guid(held_lantern),
            single: true,
        })
        .unwrap();
        let (hands_after_drop, in_limbo, is_held): (bool, bool, bool) = sim
            .host()
            .lua()
            .load(
                r#"
                local pg, lg = ...
                local p, l = Ents[pg], Ents[lg]
                return p.components.inventory:GetEquippedItem(EQUIPSLOTS.HANDS) ~= nil,
                       l:IsInLimbo(),
                       l.components.inventoryitem:IsHeldBy(p)
                "#,
            )
            .call((pg, held_lantern))
            .unwrap();
        assert!(!hands_after_drop, "DropItemFromInvTile must unequip dropped hands item");
        assert!(!in_limbo && !is_held, "dropped lantern must land cleanly in the world");
    }
}
