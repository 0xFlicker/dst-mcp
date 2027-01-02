//! Real-simulation zero-cheat adapter bridging `dst_sim::Simulation` to **DST Native RL v1**
//! (`dst_native_v1` **v1.0 Final**):
//!
//! 1. [`extract_native_zero_cheat_view`]: projects live authoritative `Simulation` state into a
//!    strict client-observable [`ZeroCheatView`] with 32 engine-derived inventory slots
//!    (`hands`/`head`/`body` + 15 main + 14 overflow, Build `768999` `player_classified` &
//!    `inventoryitem_classified` quantization), 2-tier priority-sorted up to 32 strictly
//!    client-visible replicated entities (`<= 34.0u`, excluding `NOCLICK`, strict `CanEntitySeePoint`
//!    visibility with zero dark proximity exception, zero hidden mob HP/timers/brain state/ground
//!    `fuel_pct`), up to 24 menu-craftable dynamic `AllRecipes`/`CRAFTING_FILTERS`/`builder`
//!    recipes, unified 9-verb legal [`NativeActionMasks`], `TaskConditioning`, 20u
//!    `clr8`/`light8`/`web8` rays, and fog-gated `MapExplorer` tiles/POIs.
//! 2. [`client_rpc_to_sim_rpc`] & [`dispatch_client_rpc`]: converts typed, GUID-addressed
//!    [`ClientRpc`] commands (after Lag-Comp-OFF FIFO [`RpcDelayQueue`] delivery and `64.0u`
//!    click clamping) directly into native `dst_sim::SimRpc` commands (ZERO `EvalLua` hacks!).
//! 3. Scenario spawners ([`spawn_native_sim_world`], [`spawn_mapunet_sim_world_with_options`]) with
//!    failure-safe atomic no-clobber [`StagedReplay`] publishing (`F-001`), native rollout driver
//!    ([`run_native_sim_trial`]), MapUNet exploration driver ([`run_mapunet_sim_trial`]), and real
//!    DST Overworld/Caves save loader ([`run_dst_save_session`]).

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use dst_anim::AnimCatalog;
use dst_core::{klei_hash, Guid, TagId, TagInterner, TagSet, Vec3, PLAYER_REVEAL_RADIUS};
use dst_lua::{HostState, ScriptsArchive};
use dst_replay::{ReplayMetadata, ReplayWriter};
use dst_sim::replay_bridge::{build_static_world, shard_to_replay};
use dst_sim::{PhysicsBackendKind, SimConfig, SimPopulationMode, SimRpc, Simulation, WorldInput};
use dst_world::{load_dst_save, lua_table, world_tiles, PopulationMode, ShardKind, WorldSource};
use mlua::Table;
use serde::{Deserialize, Serialize};

use crate::error::RlError;
use crate::latency::{
    translate_native_action, ClientRpc, LatencyConfig, NativeAction, ObsDelayRing, RpcDelayQueue,
    MAX_CLICK_RANGE,
};
use crate::map_oracle::{MapOracle, MapPredictRequest, VisitedBranch};
use crate::zero_cheat::{
    ClientEntitySnap, ClientInvSlot, ClientPlayerSnap, ClientRecipeSnap, ClientWitnessedPoi,
    ClientWorldEnv, EntitySelectMeta, EquipSlotKind, FoodTypeKind, FuelTypeKind, InvSlotKind,
    LocalObstacle, NativeActionMasks, PrimaryActionKind, TaskConditioning, TaskMode, ZeroCheatView,
    DEFAULT_ENTITY_OBS_RANGE, DST_REPAIR_MATERIALS, DST_REPAIR_MODES, NATIVE_V1_LIGHT_CUTOFF,
    NATIVE_V1_MAX_ENT_SLOTS, NATIVE_V1_MAX_INV_SLOTS, NATIVE_V1_MAX_REC_SLOTS,
    NATIVE_V1_SCHEMA_VERSION, SANDSTORM_VISION_RANGE_SQ,
};

/// Client-side memory of static POIs that Wilson actually observed within client vision range
/// on a revealed tile (`F-004`). Never consults authoritative server entity tables outside current
/// client vision and never updates out-of-sight moving entities.
#[derive(Clone, Debug, Default)]
pub struct WitnessedPoiMemory {
    static_pois: BTreeSet<(u16, u16, String)>,
}

impl WitnessedPoiMemory {
    pub fn record(&mut self, tx: u16, ty: u16, prefab: String) {
        self.static_pois.insert((tx, ty, prefab));
    }

    pub fn len(&self) -> usize {
        self.static_pois.len()
    }

    pub fn is_empty(&self) -> bool {
        self.static_pois.is_empty()
    }

    pub fn clear(&mut self) {
        self.static_pois.clear();
    }
}

/// Canonical built-in training & evaluation scenarios for `dst_native_v1`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NativeScenario {
    #[default]
    OverworldSurvival = 0,
    SpiderCombat = 1,
    CavesSurvival = 2,
    AncientGuardian = 3,
}

impl NativeScenario {
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::OverworldSurvival),
            1 => Some(Self::SpiderCombat),
            2 => Some(Self::CavesSurvival),
            3 => Some(Self::AncientGuardian),
            _ => None,
        }
    }

    #[inline]
    pub const fn id(self) -> &'static str {
        match self {
            Self::OverworldSurvival => "overworld_survival",
            Self::SpiderCombat => "spider_combat",
            Self::CavesSurvival => "caves_survival",
            Self::AncientGuardian => "ancient_guardian",
        }
    }

    #[inline]
    pub const fn shard(self) -> ShardKind {
        match self {
            Self::OverworldSurvival | Self::SpiderCombat => ShardKind::Surface,
            Self::CavesSurvival | Self::AncientGuardian => ShardKind::Caves,
        }
    }

    /// Canonical default [`TaskMode`] shared across `SimPool` and authoritative `native-trial` (`F-030`).
    #[inline]
    pub const fn default_task_mode(self) -> TaskMode {
        match self {
            Self::OverworldSurvival | Self::CavesSurvival => TaskMode::ForageSurvive,
            Self::SpiderCombat | Self::AncientGuardian => TaskMode::FightClear,
        }
    }
}

/// Failure-safe, atomic, no-clobber private replay staging handle bound inside [`StagedTrialWorld`] (`F-001`, `F-042`).
pub(crate) struct StagedReplay {
    dest: PathBuf,
    guard: ReplayStagingGuard,
}

impl StagedReplay {
    pub(crate) fn create(
        dest: PathBuf,
        protected_inputs: &[(&str, &Path)],
    ) -> Result<Self, RlError> {
        check_replay_destination_no_clobber(&dest, protected_inputs)?;
        let guard = ReplayStagingGuard::create_for_dest(&dest)?;
        Ok(Self { dest, guard })
    }

    pub(crate) fn staged_path(&self) -> &Path {
        self.guard.staged_path()
    }

    pub(crate) fn dest_path(&self) -> &Path {
        &self.dest
    }

    pub(crate) fn publish(self) -> Result<PathBuf, RlError> {
        let dest = self.dest;
        self.guard.publish_no_clobber(&dest)?;
        Ok(dest)
    }
}

/// Owning handle binding a spawned `dst_sim::Simulation`, its player `Guid`, and any
/// failure-safe private replay staging directory into one non-swappable lifecycle (`F-042`).
///
/// Dropping a [`StagedTrialWorld`] before completion automatically deletes its private staging
/// directory without creating or clobbering the destination replay path. Only
/// [`run_native_sim_trial`] and [`run_mapunet_sim_trial`] consume the handle, finalize the
/// simulation's replay, and atomically publish the bound destination.
pub struct StagedTrialWorld {
    sim: Simulation,
    player_guid: Guid,
    staged_replay: Option<StagedReplay>,
    telemetry: Option<NativeScenario>,
}

impl StagedTrialWorld {
    /// Record a companion .rl.jsonl for the deterministic native-trial policy.
    pub fn enable_telemetry(&mut self, scenario: NativeScenario) -> Result<(), RlError> {
        let replay = self
            .replay_dest()
            .ok_or_else(|| RlError::InvalidArg("telemetry requires a replay".into()))?;
        check_replay_destination_no_clobber(&replay.with_extension("rl.jsonl"), &[])?;
        self.telemetry = Some(scenario);
        Ok(())
    }

    /// Immutable access to the underlying authoritative `Simulation`.
    pub fn sim(&self) -> &Simulation {
        &self.sim
    }

    /// Mutable access to the underlying authoritative `Simulation` for pre-trial setup or
    /// inspection — strictly **disabled (`None`)** whenever this world owns an active
    /// `staged_replay` (`F-042`), preventing safe-Rust `std::mem::swap` or premature
    /// `finish_replay()` from desynchronizing recorder ownership or publishing unfinished replays.
    pub fn sim_mut(&mut self) -> Option<&mut Simulation> {
        self.staged_replay.is_none().then_some(&mut self.sim)
    }

    /// The spawned Wilson survivor's `Guid`.
    pub fn player_guid(&self) -> Guid {
        self.player_guid
    }

    /// The bound final `.dstreplay` destination path, if recording was requested.
    pub fn replay_dest(&self) -> Option<&Path> {
        self.staged_replay.as_ref().map(|s| s.dest_path())
    }
}

/// Strictly resolves `DST_SCRIPTS_ZIP` using lossless `OsString` semantics (`F-043`):
/// - When `explicit` is `Some(raw)` (from `std::env::var_os("DST_SCRIPTS_ZIP")`), the exact OS
///   bytes are preserved without `.trim()` — empty `""`, whitespace-padded, missing, or non-Unicode
///   paths that do not name an existing file ALWAYS fail fast instead of falling back!
/// - Only when `explicit` is `None` (env var unset) are `fallbacks` checked in order.
pub fn resolve_explicit_scripts_zip(
    explicit: Option<std::ffi::OsString>,
    fallbacks: &[&Path],
) -> Result<Option<PathBuf>, String> {
    if let Some(raw) = explicit {
        if raw.is_empty() {
            return Err("explicit DST_SCRIPTS_ZIP is set to an empty value".to_owned());
        }
        let pb = PathBuf::from(&raw);
        if pb.is_file() {
            return Ok(Some(pb));
        }
        return Err(format!(
            "explicit DST_SCRIPTS_ZIP={} does not exist or is not a readable file",
            pb.display()
        ));
    }
    Ok(fallbacks
        .iter()
        .find(|p| p.is_file())
        .map(|p| p.to_path_buf()))
}

/// Summary metrics returned by [`run_native_sim_trial`].
#[derive(Clone, Debug)]
pub struct NativeSimTrialSummary {
    pub schema_version: String,
    pub steps_run: u32,
    pub ticks_run: u64,
    pub rpcs_enqueued: usize,
    pub rpcs_delivered: usize,
    pub player_start_hp: f32,
    pub player_end_hp: f32,
    pub player_start_pos: [f32; 2],
    pub player_end_pos: [f32; 2],
    pub player_alive: bool,
    pub visible_entities_start: usize,
    pub visible_entities_end: usize,
    pub mean_policy_ms: f64,
    pub replay_path: Option<PathBuf>,
}

/// Summary metrics returned by [`run_mapunet_sim_trial`].
#[derive(Clone, Debug)]
pub struct MapUNetSimSummary {
    pub backend: String,
    pub shard: String,
    pub target: String,
    pub steps_run: u32,
    pub ticks_run: u64,
    pub oracle_queries: u32,
    pub revealed_tiles_start: usize,
    pub revealed_tiles_end: usize,
    pub witnessed_pois_end: usize,
    pub player_start_pos: [f32; 2],
    pub player_end_pos: [f32; 2],
    pub travel_distance_u: f32,
    pub last_top_frontier: Option<[f32; 2]>,
    pub replay_path: Option<PathBuf>,
}

/// Exact Build `768999` `FUELTYPE` pairs `(fuel_type_name, replicated_fueled_tag)` excluding
/// `USAGE` (`scripts/constants.lua:1994-2006`, `scripts/components/fueled.lua:45-60`).
const DST_FUEL_TAG_PAIRS: &[(&str, &str)] = &[
    ("BURNABLE", "BURNABLE_fueled"),
    ("CHEMICAL", "CHEMICAL_fueled"),
    ("CAVE", "CAVE_fueled"),
    ("NIGHTMARE", "NIGHTMARE_fueled"),
    ("WORMLIGHT", "WORMLIGHT_fueled"),
    ("ONEMANBAND", "ONEMANBAND_fueled"),
    ("PIGTORCH", "PIGTORCH_fueled"),
    ("LIGHTER", "LIGHTER_fueled"),
    ("MAGIC", "MAGIC_fueled"),
];

/// EntityRecord keeps the first 128 tags inline and the rest in a sorted vector.
/// Expand just the observed record into a reusable bitmap so all fuel, repair,
/// lighting and machine probes are constant time even for late-interned tags.
struct TagBitmap(Vec<u128>);

impl TagBitmap {
    fn for_interner(tags: &TagInterner) -> Self {
        Self(vec![0; tags.len().div_ceil(u128::BITS as usize)])
    }

    fn index(&mut self, tags: &TagSet) -> &Self {
        self.0.fill(0);
        self.0[0] = tags.hot_bits;
        for &id in &tags.overflow {
            let Some(word) = self.0.get_mut((id.raw() / u128::BITS) as usize) else {
                // Later-interned IDs cannot match any of the cached query tags.
                break;
            };
            *word |= 1 << (id.raw() % u128::BITS);
        }
        self
    }

    #[inline]
    fn any(&self, ids: &[TagId]) -> bool {
        ids.iter().any(|&id| self.contains(id))
    }

    #[inline]
    fn contains(&self, id: TagId) -> bool {
        self.0[(id.raw() / u128::BITS) as usize] & (1 << (id.raw() % u128::BITS)) != 0
    }
}

/// Per-VM tag IDs. Keep material names in the same order as the native mask contract.
/// A ground entity's accepted fuel and repair actions use replicated tags exclusively.
struct ExtractionTags {
    fuel: Vec<(&'static str, TagId, TagId)>,
    repairs: Vec<RepairMaterial>,
    work: TagId,
    health: TagId,
    fresh: [TagId; 3],
    finite: TagId,
    cannot_drop: TagId,
    nightvision: TagId,
    can_see_in_dark: TagId,
    wet: TagId,
    moisture_immune: TagId,
    needs_sewing: TagId,
    quick_eat: TagId,
    heavy: TagId,
    enabled: TagId,
    machine_blockers: [TagId; 4],
    ground_only: TagId,
    turned_on: TagId,
    combat: TagId,
    busy: TagId,
    attack: TagId,
    playerghost: TagId,
    frozen: TagId,
    fire: TagId,
    electrocuted: TagId,
    inked: TagId,
    character: TagId,
    monster: TagId,
    shadowcreature: TagId,
    epic: TagId,
    hostile: TagId,
    player: TagId,
    inventoryitem: TagId,
    pickable: TagId,
    chop_workable: TagId,
    mine_workable: TagId,
    dig_workable: TagId,
    hammer_workable: TagId,
    structure: TagId,
    hazard: TagId,
    noattack: TagId,
    notarget: TagId,
    debugnoattack: TagId,
    flight: TagId,
    noplayertarget: TagId,
    invisible: TagId,
    catchable: TagId,
    smolder: TagId,
    lighter: TagId,
    torch: TagId,
    heavylift_lmb: TagId,
    trader: TagId,
    activatable: TagId,
    charge_barrier: TagId,
    obstacles: [TagId; 5],
    dead: [TagId; 2],
    harvest: [TagId; 3],
    container: [TagId; 2],
    web: [TagId; 2],
    cooking: [TagId; 2],
    excluded: [TagId; 5],
}

struct RepairMaterial {
    accepts: TagId,
    modes: [(TagId, String); 4],
}

impl ExtractionTags {
    fn new(tags: &mut TagInterner) -> Self {
        let fuel = DST_FUEL_TAG_PAIRS
            .iter()
            .map(|&(name, accepts)| {
                (
                    name,
                    tags.intern(&format!("{name}_fuel")),
                    tags.intern(accepts),
                )
            })
            .collect();
        let repairs = DST_REPAIR_MATERIALS
            .iter()
            .map(|material| {
                let accepts = tags.intern(&format!("repairable_{material}"));
                let modes = std::array::from_fn(|i| {
                    let name = format!("{}_{material}", DST_REPAIR_MODES[i]);
                    (tags.intern(&name), name)
                });
                RepairMaterial { accepts, modes }
            })
            .collect();
        Self {
            fuel,
            repairs,
            work: tags.intern("workrepairable"),
            health: tags.intern("healthrepairable"),
            fresh: ["fresh", "stale", "spoiled"].map(|s| tags.intern(s)),
            finite: tags.intern("finiteusesrepairable"),
            cannot_drop: tags.intern("cannotdrop"),
            nightvision: tags.intern("nightvision"),
            can_see_in_dark: tags.intern("canseeindark"),
            wet: tags.intern("wet"),
            moisture_immune: tags.intern("moistureimmunity"),
            needs_sewing: tags.intern("needssewing"),
            quick_eat: tags.intern("quickeat"),
            heavy: tags.intern("heavy"),
            enabled: tags.intern("enabled"),
            machine_blockers: ["cooldown", "fueldepleted", "alwayson", "emergency"]
                .map(|s| tags.intern(s)),
            ground_only: tags.intern("groundonlymachine"),
            turned_on: tags.intern("turnedon"),
            combat: tags.intern("_combat"),
            busy: tags.intern("busy"),
            attack: tags.intern("attack"),
            playerghost: tags.intern("playerghost"),
            frozen: tags.intern("frozen"),
            fire: tags.intern("fire"),
            electrocuted: tags.intern("electrocuted"),
            inked: tags.intern("inked"),
            character: tags.intern("character"),
            monster: tags.intern("monster"),
            shadowcreature: tags.intern("shadowcreature"),
            epic: tags.intern("epic"),
            hostile: tags.intern("hostile"),
            player: tags.intern("player"),
            inventoryitem: tags.intern("_inventoryitem"),
            pickable: tags.intern("pickable"),
            chop_workable: tags.intern("chop_workable"),
            mine_workable: tags.intern("mine_workable"),
            dig_workable: tags.intern("dig_workable"),
            hammer_workable: tags.intern("hammer_workable"),
            structure: tags.intern("structure"),
            hazard: tags.intern("hazard"),
            noattack: tags.intern("noattack"),
            notarget: tags.intern("notarget"),
            debugnoattack: tags.intern("debugnoattack"),
            flight: tags.intern("flight"),
            noplayertarget: tags.intern("noplayertarget"),
            invisible: tags.intern("invisible"),
            catchable: tags.intern("catchable"),
            smolder: tags.intern("smolder"),
            lighter: tags.intern("lighter"),
            torch: tags.intern("torch"),
            heavylift_lmb: tags.intern("heavylift_lmb"),
            trader: tags.intern("trader"),
            activatable: tags.intern("activatable"),
            charge_barrier: tags.intern("charge_barrier"),
            obstacles: ["blocker", "wall", "pillar", "tree", "boulder"].map(|s| tags.intern(s)),
            dead: ["isdead", "corpse"].map(|s| tags.intern(s)),
            harvest: ["harvestable", "donecooking", "dried"].map(|s| tags.intern(s)),
            container: ["chest", "container"].map(|s| tags.intern(s)),
            web: ["web", "spiderden"].map(|s| tags.intern(s)),
            cooking: ["cooker", "campfire"].map(|s| tags.intern(s)),
            excluded: ["inlimbo", "classified", "noclick", "fx", "decor"].map(|s| tags.intern(s)),
        }
    }

    fn fuel_source(&self, tags: &TagBitmap) -> Option<&'static str> {
        self.fuel
            .iter()
            .find(|(_, id, _)| tags.contains(*id))
            .map(|&(name, _, _)| name)
    }

    fn accepts_fuel(&self, tags: &TagBitmap) -> Vec<String> {
        self.fuel
            .iter()
            .filter(|(_, _, id)| tags.contains(*id))
            .map(|&(name, _, _)| name.to_owned())
            .collect()
    }

    fn repair_sources(&self, tags: &TagBitmap) -> Vec<String> {
        let mut result: Vec<_> = self
            .repairs
            .iter()
            .flat_map(|material| &material.modes)
            .filter(|(id, _)| tags.contains(*id))
            .map(|(_, name)| name.clone())
            .collect();
        result.sort_unstable();
        result
    }

    fn repair_targets(&self, tags: &TagBitmap) -> Vec<String> {
        let active = [
            tags.contains(self.work),
            tags.contains(self.health),
            tags.any(&self.fresh),
            tags.contains(self.finite),
        ];
        let mut result = Vec::new();
        if active.contains(&true) {
            for mat in &self.repairs {
                if tags.contains(mat.accepts) {
                    for ((_, name), enabled) in mat.modes.iter().zip(active) {
                        if enabled {
                            result.push(name.clone());
                        }
                    }
                }
            }
        }
        result
    }

    fn machine_toggle(&self, tags: &TagBitmap) -> Option<&'static str> {
        if !tags.contains(self.enabled) || tags.any(&self.machine_blockers) {
            return None;
        }
        Some(if tags.contains(self.turned_on) {
            "TURNOFF"
        } else {
            "TURNON"
        })
    }
}

/// Owned by the same VM as its functions and tables. No process-global Lua handles,
/// GUIDs or interner offsets are shared between worker simulations.
struct NativeExtractor {
    run: mlua::Function,
    tags: ExtractionTags,
    tag_bits: TagBitmap,
    menu: Vec<ClientRecipeSnap>,
    builder_tags: Vec<(TagId, mlua::String)>,
    allowed_tags: Table,
    combat_guids: Table,
    candidates: Vec<(u64, Guid, Vec3)>,
}

impl NativeExtractor {
    fn compile(sim: &Simulation) -> Result<Self, RlError> {
        let lua = sim.host().lua();
        let (run, recipes, categories, allowed_tags): (mlua::Function, Table, Table, Table) =
            lua.load(EXTRACT_LUA).set_name("@_DST_RL_EXTRACT").eval()?;
        let mut menu = Vec::with_capacity(recipes.raw_len());
        for recipe in recipes.sequence_values::<Table>() {
            let rec = recipe?;
            let name: String = rec.raw_get("name")?;
            let bits: u8 = categories.raw_get(name.as_str())?;
            let count = rec
                .raw_get::<Option<Table>>("ingredients")?
                .map_or(0, |t| t.raw_len());
            menu.push(ClientRecipeSnap {
                name_hash: klei_hash(&name),
                name,
                can_build: false,
                knows_recipe: false,
                num_ingredients: u8::try_from(count)
                    .map_err(|_| RlError::Lua("recipe ingredient count exceeds 255".into()))?,
                is_light_or_fire: bits & 1 != 0,
                is_tool_or_weapon: bits & 2 != 0,
                is_armor: bits & 4 != 0,
                is_structure_or_survival: bits & 8 != 0,
            });
        }

        let mut st = sim.host().state().borrow_mut();
        let tags = ExtractionTags::new(&mut st.tags);
        let mut builder_tags = Vec::new();
        for pair in allowed_tags.clone().pairs::<mlua::String, bool>() {
            let (name, _) = pair?;
            let id = st.tags.intern(&name.to_str()?);
            builder_tags.push((id, name));
        }
        Ok(Self {
            run,
            tags,
            tag_bits: TagBitmap::for_interner(&st.tags),
            menu,
            builder_tags,
            allowed_tags,
            combat_guids: lua.create_table()?,
            candidates: Vec::with_capacity(NATIVE_V1_MAX_ENT_SLOTS),
        })
    }
}

/// Prepare the per-simulation extractor after recipes.lua loads. Standalone users of
/// Simulation (e.g. save hydration) initialize the same cache on their first observation.
fn native_extractor(sim: &Simulation) -> Result<mlua::AppDataRefMut<'_, NativeExtractor>, RlError> {
    let lua = sim.host().lua();
    let get_cache = || {
        lua.try_app_data_mut::<NativeExtractor>()
            .map_err(|e| RlError::Lua(format!("native extractor is already active: {e}")))
    };
    if let Some(cache) = get_cache()? {
        return Ok(cache);
    }
    lua.try_set_app_data(NativeExtractor::compile(sim)?)
        .map_err(|_| RlError::Lua("Lua data is borrowed during extractor initialization".into()))?;
    get_cache()?.ok_or_else(|| RlError::Lua("missing native extractor after initialization".into()))
}

const EXTRACT_LUA: &str = r#"
-- Build 768999 `CRAFTING_FILTERS` category membership (`F-020`).
local recipe_cats = {}
if CRAFTING_FILTERS and type(CRAFTING_FILTERS) == "table" then
    for fname, fdef in pairs(CRAFTING_FILTERS) do
        if type(fdef) == "table" and type(fdef.recipes) == "table" then
            local uname = string.upper(tostring(fname))
            for _, rn in ipairs(fdef.recipes) do
                local cats = recipe_cats[rn]
                if not cats then
                    cats = {}
                    recipe_cats[rn] = cats
                end
                cats[uname] = true
            end
        end
    end
end

local function classify_recipe(rec)
    local light_fire, tool_weap, armor, struct_surv = false, false, false, false
    local function check_cat(cat)
        local s = string.upper(tostring(cat or ""))
        -- F-020 & F-052: Exact locked 4-bit Build 768999 `CRAFTING_FILTERS` mapping
        -- matching `docs/RL_NATIVE_V1_SPEC.md` §3.3 Block D identically!
        if s == "LIGHT" or s == "FIRES" then light_fire = true end
        if s == "TOOLS" or s == "WEAPONS" then tool_weap = true end
        if s == "ARMOUR" then armor = true end
        if s == "STRUCTURES" or s == "SURVIVAL" or s == "RESTORATION" then
            struct_surv = true
        end
    end
    local fcats = recipe_cats[rec.name]
    if fcats then
        for cname, _ in pairs(fcats) do
            check_cat(cname)
        end
    else
        if rec.tab and type(rec.tab) == "table" and rec.tab.str then
            check_cat(rec.tab.str)
        end
        if rec.filter_defs and type(rec.filter_defs) == "table" then
            for _, fd in ipairs(rec.filter_defs) do
                if type(fd) == "table" and fd.name then check_cat(fd.name)
                else check_cat(fd) end
            end
        end
    end
    return light_fire, tool_weap, armor, struct_surv
end

-- AllRecipes and the filter definitions are static after recipes.lua. Only builder
-- knowledge, available technology, ingredients and inventory state vary across steps.
local MENU_RECIPES, RECIPE_CAT_BITS, allowed_tags = {}, {}, {}
local WATCHED_SKILLS, watched_skill_seen = {}, {}
for _, rec in pairs(AllRecipes or {}) do
    if type(rec) == "table" and rec.name and rec.placer == nil then
        local lf, tw, ar, ss = classify_recipe(rec)
        RECIPE_CAT_BITS[rec.name] = (lf and 1 or 0) + (tw and 2 or 0) + (ar and 4 or 0) + (ss and 8 or 0)
        MENU_RECIPES[#MENU_RECIPES + 1] = rec
        if rec.builder_tag then allowed_tags[rec.builder_tag] = false end
        if rec.no_builder_tag then allowed_tags[rec.no_builder_tag] = false end
        if rec.builder_skill and not watched_skill_seen[rec.builder_skill] then
            watched_skill_seen[rec.builder_skill] = true
            WATCHED_SKILLS[#WATCHED_SKILLS + 1] = rec.builder_skill
        end
        if rec.no_builder_skill and not watched_skill_seen[rec.no_builder_skill] then
            watched_skill_seen[rec.no_builder_skill] = true
            WATCHED_SKILLS[#WATCHED_SKILLS + 1] = rec.no_builder_skill
        end
    end
end
-- Match the Rust integer sort key, including truncation toward zero for negative keys.
local function sort_key(rec)
    return math.modf((tonumber(rec.sortkey) or 0) * 1000)
end
table.sort(MENU_RECIPES, function(a, b)
    local ka, kb = sort_key(a), sort_key(b)
    if ka ~= kb then return ka < kb end
    return a.name < b.name
end)

local ALLOWED_TAG_LIST = {}
for tag_name in pairs(allowed_tags) do
    ALLOWED_TAG_LIST[#ALLOWED_TAG_LIST + 1] = tag_name
end
table.sort(ALLOWED_TAG_LIST)

local _pkg = rawget(_G, "package")
local _loaded = _pkg and _pkg.loaded or nil
local _TechTree = (_loaded and _loaded["techtree"]) or rawget(_G, "TechTree")
if not _TechTree and rawget(_G, "require") then
    local ok_tt, tt = pcall(require, "techtree")
    if ok_tt and type(tt) == "table" then _TechTree = tt end
end
local TECH_NAMES, BONUS_KEYS, TEMPBONUS_KEYS = {}, {}, {}
if _TechTree and type(_TechTree.AVAILABLE_TECH) == "table" then
    for i = 1, #_TechTree.AVAILABLE_TECH do
        local v = _TechTree.AVAILABLE_TECH[i]
        TECH_NAMES[i] = v
        local lv = string.lower(v)
        BONUS_KEYS[i] = (_TechTree.AVAILABLE_TECH_BONUS and _TechTree.AVAILABLE_TECH_BONUS[v]) or (lv .. "_bonus")
        TEMPBONUS_KEYS[i] = (_TechTree.AVAILABLE_TECH_TEMPBONUS and _TechTree.AVAILABLE_TECH_TEMPBONUS[v]) or (lv .. "_tempbonus")
    end
end

-- Inverted index from first ingredient prefab -> sorted MENU_RECIPES indices.
-- Every recipe lives in at most one bucket (either first ingredient or no-ingredient).
local RECIPES_BY_FIRST_ING, RECIPES_NO_ING = {}, {}
for i = 1, #MENU_RECIPES do
    local rec = MENU_RECIPES[i]
    local ings = rec.ingredients
    local first = type(ings) == "table" and ings[1] or nil
    if first and type(first.type) == "string" and first.type ~= "" and first.amount ~= nil then
        local bucket = RECIPES_BY_FIRST_ING[first.type]
        if not bucket then
            bucket = {}
            RECIPES_BY_FIRST_ING[first.type] = bucket
        end
        bucket[#bucket + 1] = i
    else
        RECIPES_NO_ING[#RECIPES_NO_ING + 1] = i
    end
end

-- Per-VM dirty-checked recipe eligibility cache (rebuilt only when player/tech/tag/
-- recipe/skill/freebuild state changes) + zero-alloc stamp tables for buildability.
local elig_valid = false
local elig_pguid, elig_userid, elig_builder = nil, nil, nil
local elig_knows_fn, elig_canlearn_fn, elig_canproto_fn = nil, nil, nil
local elig_freebuild, elig_trees, elig_stu = nil, nil, nil
local elig_tree_vals, elig_bonus_vals, elig_tempbonus_vals = {}, {}, {}
local elig_tag_vals, elig_skill_vals = {}, {}
local elig_recipes, elig_recipes_n = {}, 0
local elig_station, elig_station_n = {}, 0
local elig_known, elig_proto, elig_kind = {}, {}, {}

local call_stamp = 0
local present_stamp = {}
local present_list = {}
local cand_build = {}
local buildable_stamp = {}

-- Build 768999 `player_classified.lua:11-14, 197-245` client vital quantization (`F-005`).
local function q_ushort(v)
    v = tonumber(v) or 0
    if v <= 0 then return 0 end
    if v >= 65535 then return 65535 end
    return math.ceil(v)
end
local function q_temp(t)
    t = tonumber(t) or 25
    local max_p, min_p, pf, cf = 6, -11, 4, 1
    local pivot = math.floor((256 - (max_p + min_p) * pf) / 2)
    local raw
    if t >= max_p then
        raw = pivot + max_p * pf + math.floor((t - max_p) * cf + 0.5)
    elseif t <= min_p then
        raw = pivot + min_p * pf + math.floor((t - min_p) * cf + 0.5)
    else
        raw = pivot + math.floor(t * pf + 0.5)
    end
    raw = math.max(0, math.min(255, raw))
    if raw >= pivot + max_p * pf then
        return (raw - pivot - max_p * pf) / cf + max_p
    elseif raw <= pivot + min_p * pf then
        return (raw - pivot - min_p * pf) / cf + min_p
    else
        return (raw - pivot) / pf
    end
end

-- Build 768999 `inventoryitem_classified.lua:23-46` quantization (`F-005`):
-- 100 buckets for `percentused` (`armor`/`finiteuses`/`fueled`), 62 buckets for `perish`.
local function q_percentused(frac)
    if frac <= 0 then return 0.0 end
    local b = math.floor(frac * 100 + 0.5)
    if b < 1 then b = 1 elseif b > 100 then b = 100 end
    return b / 100.0
end
local function q_perish(frac)
    local b = math.floor(frac * 62 + 0.5)
    if b < 0 then b = 0 elseif b > 62 then b = 62 end
    return b / 62.0
end

local function read_pct(it)
    local ic = it.components or {}
    if ic.armor and ic.armor.maxcondition and ic.armor.maxcondition > 0 then
        return q_percentused((ic.armor.condition or 0) / ic.armor.maxcondition)
    end
    if ic.finiteuses and ic.finiteuses.total and ic.finiteuses.total > 0 then
        return q_percentused((ic.finiteuses.current or 0) / ic.finiteuses.total)
    end
    if ic.fueled and ic.fueled.maxfuel and ic.fueled.maxfuel > 0 then
        return q_percentused((ic.fueled.currentfuel or 0) / ic.fueled.maxfuel)
    end
    if ic.perishable and ic.perishable.perishtime and ic.perishable.perishtime > 0 then
        return q_perish((ic.perishable.perishremainingtime or 0) / ic.perishable.perishtime)
    end
    return 1.0
end

local function extract_item(p, cmps, it, slot_idx, has_torch_toss, has_active_item)
    if not (it and it:IsValid()) then return nil end
    local ic = it.components or {}
    local count = 1
    local max_stack = 1
    if ic.stackable then
        count = tonumber(ic.stackable.stacksize) or 1
        max_stack = tonumber(ic.stackable.maxsize) or 1
    end

    local is_edible = false
    local food_type = ""
    local is_meat_aggro = false
    local is_fast_eat = false
    local eat_hp, eat_hunger, eat_sanity = 0, 0, 0
    local can_eat = false
    if ic.edible then
        is_edible = true
        local ed = ic.edible
        food_type = tostring(ed.foodtype or "")
        is_meat_aggro = (FOODTYPE and ed.foodtype == FOODTYPE.MEAT) or (food_type == "MEAT")
        is_fast_eat = (FOODTYPE and ed.foodtype == FOODTYPE.GOODIES)
            or (food_type == "GOODIES")
        local ok_h, vh = pcall(ed.GetHealth, ed, p)
        local ok_u, vu = pcall(ed.GetHunger, ed, p)
        local ok_s, vs = pcall(ed.GetSanity, ed, p)
        eat_hp = (ok_h and tonumber(vh)) or tonumber(ed.healthvalue) or 0
        eat_hunger = (ok_u and tonumber(vu)) or tonumber(ed.hungervalue) or 0
        eat_sanity = (ok_s and tonumber(vs)) or tonumber(ed.sanityvalue) or 0
        if cmps.eater and cmps.eater.CanEat then
            local ok_ce, ce = pcall(cmps.eater.CanEat, cmps.eater, it)
            can_eat = ok_ce and (ce == true)
        else
            can_eat = true
        end
    end

    local healer_hp = 0
    if ic.healer then
        healer_hp = tonumber(ic.healer.health) or 0
    end

    local item_pct = read_pct(it)
    local is_equippable = false
    local equip_slot = ""
    local speed_mult = 1.0
    local prevent_unequipping = false
    local equip_restricted = false
    local restricted_tag
    if ic.equippable then
        is_equippable = true
        equip_slot = tostring(ic.equippable.equipslot or "")
        speed_mult = tonumber(ic.equippable.walkspeedmult) or 1.0
        if ic.equippable.ShouldPreventUnequipping then
            local ok_pu, pu = pcall(ic.equippable.ShouldPreventUnequipping, ic.equippable)
            prevent_unequipping = ok_pu and (pu == true)
        elseif ic.equippable.preventunequipping == true then
            prevent_unequipping = true
        end
        -- Build 768999 `inventory.lua:1270` & `equippable.lua:147-161` (`F-008`).
        if ic.equippable.IsRestricted then
            local ok_r, r_val = pcall(ic.equippable.IsRestricted, ic.equippable, p)
            equip_restricted = ok_r and (r_val == true)
        elseif ic.equippable.restrictedtag and ic.equippable.restrictedtag ~= "" then
            restricted_tag = ic.equippable.restrictedtag
        end
    end

    local weapon_dmg, weapon_range = 0, 0
    if ic.weapon then
        -- F-005: `hambat` scales damage continuously with perish on server (`prefabs/hambat.lua:9-10`);
        -- reconstruct strictly from client-observable 62-bucket quantized `item_pct` so two
        -- hambats in the same replicated perish bin produce bit-identical `inv_obs[21]`.
        if it.prefab == "hambat" and TUNING and TUNING.HAMBAT_DAMAGE and TUNING.HAMBAT_MIN_DAMAGE_MODIFIER then
            local min_mod = tonumber(TUNING.HAMBAT_MIN_DAMAGE_MODIFIER) or 0.5
            local max_dmg = tonumber(TUNING.HAMBAT_DAMAGE) or 59.5
            weapon_dmg = max_dmg * (min_mod + (1.0 - min_mod) * item_pct)
        elseif type(ic.weapon.damage) == "number" then
            weapon_dmg = ic.weapon.damage
        elseif ic.weapon.GetDamage then
            local ok_d, vd = pcall(ic.weapon.GetDamage, ic.weapon, p, nil)
            if ok_d and type(vd) == "number" then weapon_dmg = vd end
        end
        weapon_range = tonumber(ic.weapon.hitrange or ic.weapon.attackrange) or 0
    end

    local armor_absorb = 0
    if ic.armor then
        armor_absorb = tonumber(ic.armor.absorb_percent) or 0
    end

    local tool_mask = 0
    if ic.tool and ic.tool.actions and ACTIONS then
        if ACTIONS.CHOP and ic.tool.actions[ACTIONS.CHOP] then tool_mask = tool_mask + 1 end
        if ACTIONS.MINE and ic.tool.actions[ACTIONS.MINE] then tool_mask = tool_mask + 2 end
        if ACTIONS.DIG and ic.tool.actions[ACTIONS.DIG] then tool_mask = tool_mask + 4 end
        if ACTIONS.HAMMER and ic.tool.actions[ACTIONS.HAMMER] then tool_mask = tool_mask + 8 end
        if ACTIONS.NET and ic.tool.actions[ACTIONS.NET] then tool_mask = tool_mask + 16 end
    end

    local light_active = false
    local light_radius = 0
    local l_comp = it.Light
    if (not l_comp or not l_comp:IsEnabled()) and it._light and it._light:IsValid() and it._light.Light then
        l_comp = it._light.Light
    end
    if l_comp and l_comp:IsEnabled() then
        light_active = true
        light_radius = tonumber(l_comp:GetCalculatedRadius()) or 0
    end

    -- Tag overrides to replica wetness are handled in Rust (F-055).
    local replica = it.replica and (it.replica.inventoryitem or it.replica.moisture)
    local replica_wet = false
    if replica and replica.IsWet then
        local ok, wet = pcall(replica.IsWet, replica)
        replica_wet = ok and wet == true
    end

    -- Instant equip/unequip action (`INV_EQUIP`, move active; respects `ShouldPreventUnequipping`
    -- & `IsRestricted`; destination slot lock is checked after all slots are extracted).
    local equip_action = ""
    if slot_idx < 3 and is_equippable then
        if not prevent_unequipping then
            equip_action = "UNEQUIP"
        end
    elseif is_equippable and not equip_restricted then
        equip_action = "EQUIP"
    end

    local can_toss_torch = it:HasTag("torch")
        and it:HasTag("special_action_toss")
        and ic.complexprojectile ~= nil
        and not it:HasTag("fueldepleted")
    local toss_x, toss_z = false, false

    -- Buffered item use/toggle action (`INV_USE`, move inactive), mirroring
    -- `componentactions.lua:2768-2781` for toggleable held machines (`lantern`) and
    -- `wilson.lua:29-43` for point-special `ACTIONS.TOSS` (`wilson_torch_7`).
    local use_action = ""
    if is_edible and can_eat then
        use_action = "EAT"
    elseif healer_hp > 0 then
        use_action = "HEAL"
    elseif ic.instrument then
        use_action = "PLAY"
    elseif ic.book then
        use_action = "READ"
    elseif ic.spellcaster then
        if it:HasTag("castfrominventory") then
            use_action = "CASTSPELL"
        elseif slot_idx == 0
            and not has_active_item
            and it:HasTag("castonpoint")
            and not it:HasTag("nomagiccast")
            and item_pct > 0
        then
            local px, _, pz = p.Transform:GetWorldPosition()
            local rot = (p.Transform:GetRotation() or 0) * DEGREES
            local tx, tz = px + 1.5 * math.cos(rot), pz - 1.5 * math.sin(rot)
            local map = TheWorld and TheWorld.Map
            if map == nil or map:IsPassableAtPoint(tx, 0, tz) then
                use_action = "CASTSPELL"
                toss_x, toss_z = tx, tz
            elseif map:IsPassableAtPoint(px, 0, pz) then
                use_action = "CASTSPELL"
                toss_x, toss_z = px, pz
            end
        end
    elseif slot_idx == 0
        and has_torch_toss == true
        and not has_active_item
        and is_equippable
        and equip_slot == ((EQUIPSLOTS and EQUIPSLOTS.HANDS) or "hands")
        and not prevent_unequipping
        and not equip_restricted
        and can_toss_torch
        and item_pct > 0
    then
        local px, _, pz = p.Transform:GetWorldPosition()
        local rot = (p.Transform:GetRotation() or 0) * DEGREES
        local tx, tz = px + 1.5 * math.cos(rot), pz - 1.5 * math.sin(rot)
        local map = TheWorld and TheWorld.Map
        if map == nil or map:IsPassableAtPoint(tx, 0, tz) then
            use_action = "TOSS"
            toss_x, toss_z = tx, tz
        elseif map:IsPassableAtPoint(px, 0, pz) then
            use_action = "TOSS"
            toss_x, toss_z = px, pz
        end
    end

    local flags = (is_edible and 1 or 0)
        + (is_meat_aggro and 2 or 0)
        + (is_fast_eat and 4 or 0)
        + (is_equippable and 8 or 0)
        + (light_active and 16 or 0)
        + (replica_wet and 32 or 0)
        + ((ic.machine ~= nil and (not is_equippable or slot_idx < 3)) and 64 or 0)
        + ((is_equippable and cmps.inventory.noheavylifting == true) and 128 or 0)
        + (prevent_unequipping and 256 or 0)
        + (equip_restricted and 512 or 0)
        + ((ic.cookable ~= nil) and 1024 or 0)
        + ((ic.repairer ~= nil) and 2048 or 0)
        + ((ic.repairable ~= nil) and 4096 or 0)
        + ((ic.sewing ~= nil) and 8192 or 0)
        + ((ic.deployable ~= nil) and 16384 or 0)
        + (can_toss_torch and 32768 or 0)

    return {
        slot_idx,
        it.GUID,
        tostring(it.prefab or ""),
        count,
        max_stack,
        item_pct,
        food_type,
        eat_hp,
        eat_hunger,
        eat_sanity,
        healer_hp,
        equip_slot,
        weapon_dmg,
        weapon_range,
        armor_absorb,
        speed_mult,
        tool_mask,
        light_radius,
        ic.fuel and tonumber(ic.fuel.fuelvalue) or 0,
        restricted_tag or false,
        equip_action,
        use_action,
        flags,
        toss_x,
        toss_z,
    }
end

-- F-007 (R4): Match Build 768999 `builder_replica.lua:440-452` pending classified
-- inventory/overflow busy gate (`components/builder.lua` has no `IsBusy` method;
-- on mastersim `inventory_classified`/`container_classified` leave raw `_busy=true`
-- without registering client `:IsBusy()`, so call `:IsBusy()` ONLY when present
-- on `replica.builder`, `inventory.classified`, or `overflow.classified`!).
local function is_classified_busy(cl)
    if cl == nil then return false end
    if cl.IsBusy then
        local ok_b, b = pcall(cl.IsBusy, cl)
        return ok_b and (b == true)
    end
    return false
end

local function _DST_RL_EXTRACT(pguid, combat, combat_count, can_act, inked_tag)
    local p = Ents[pguid]
    local out = {
        hp = 150, hp_max = 150, alive = true,
        hunger = 150, hunger_max = 150,
        sanity = 200, sanity_max = 200,
        wet_pct = 0, temp = 25,
        inked = false, in_storm_without_vision = false,
        is_riding = false, is_heavy_lifting = false,
        has_torch_toss = false,
        builder_busy = false,
        has_active_item = false,
        free_main = 15, free_overflow = 0, has_overflow = false,
        is_day = true, is_dusk = false, is_night = false,
        time_in_phase = 0, cycles = 0, season_idx = 0, is_raining = false,
        inv = {},
        recipes = {{}, {}, {}, {}},
        aggro_set = {},
        cannot_pickup_set = {},
    }

    if TheWorld and TheWorld.state then
        local ws = TheWorld.state
        local phase = tostring(ws.phase or "day")
        out.is_day = (phase == "day" or phase == "caveday")
        out.is_dusk = (phase == "dusk" or phase == "cavedusk")
        out.is_night = (phase == "night" or phase == "cavenight")
        out.time_in_phase = tonumber(ws.timeinphase) or 0
        out.cycles = tonumber(ws.cycles) or 0
        local season = tostring(ws.season or "autumn")
        if season == "winter" then out.season_idx = 1
        elseif season == "spring" then out.season_idx = 2
        elseif season == "summer" then out.season_idx = 3
        else out.season_idx = 0 end
        out.is_raining = (ws.israining == true)
    end

    if not (p and p:IsValid()) then
        return out
    end

    local cmps = p.components or {}
    local stu_init = cmps.skilltreeupdater
    local has_torch_toss = (stu_init ~= nil and stu_init.IsActivated ~= nil and stu_init:IsActivated("wilson_torch_7") == true)
    out.has_torch_toss = has_torch_toss

    if cmps.health then
        local raw_hp = tonumber(cmps.health.currenthealth) or 0
        local is_dead = (cmps.health.IsDead and cmps.health:IsDead()) or raw_hp <= 0
        out.alive = not is_dead
        out.hp = is_dead and 0 or q_ushort(raw_hp)
        out.hp_max = math.max(1, q_ushort(cmps.health.maxhealth or 150))
    end
    if cmps.hunger then
        out.hunger = q_ushort(cmps.hunger.current or 0)
        out.hunger_max = math.max(1, q_ushort(cmps.hunger.max or 150))
    end
    if cmps.sanity then
        out.sanity = q_ushort(cmps.sanity.current or 0)
        out.sanity_max = math.max(1, q_ushort(cmps.sanity.max or 200))
    end
    if cmps.moisture then
        local m = q_ushort(cmps.moisture.moisture or 0)
        local mm = q_ushort(cmps.moisture.maxmoisture or 100)
        if mm > 0 then out.wet_pct = math.max(0, math.min(1, m / mm)) end
    end
    if cmps.temperature then
        out.temp = q_temp(cmps.temperature.current or 25)
    end

    -- Build 768999 `simutil.lua:502-549` (`CanEntitySeeInDark` / `CanEntitySeePoint`, `F-004`):
    -- Use `playervision:HasNightVision()` whenever `components.playervision` exists (covers
    -- `molehat` AND forced buffs like `ancienttree_fruits`, while NOT granting ghosts dark sight),
    -- reproducing the native fallback ONLY when `components.playervision == nil`!
    if cmps.playervision and cmps.playervision.HasNightVision then
        local ok_nv, nv = pcall(cmps.playervision.HasNightVision, cmps.playervision)
        out.has_nightvision = ok_nv and (nv == true)
    end
    out.inked = ((cmps.inkable and cmps.inkable.inked == true)
        or inked_tag)
    local in_storm = false
    if p.IsInAnyStormOrCloud then
        local ok_st, st_val = pcall(p.IsInAnyStormOrCloud, p)
        in_storm = ok_st and (st_val == true)
    elseif cmps.stormwatcher and cmps.stormwatcher.GetStormLevel then
        local ok_sl, sl = pcall(cmps.stormwatcher.GetStormLevel, cmps.stormwatcher)
        local full_lvl = (TUNING and TUNING.SANDSTORM_FULL_LEVEL) or 0.7
        in_storm = ok_sl and type(sl) == "number" and sl >= full_lvl
    end
    if not in_storm and cmps.miasmawatcher and cmps.miasmawatcher.IsInMiasma then
        local ok_m, m_val = pcall(cmps.miasmawatcher.IsInMiasma, cmps.miasmawatcher)
        in_storm = ok_m and (m_val == true)
    end
    local can_see_storm = false
    if cmps.playervision and cmps.playervision.HasGoggleVision then
        local ok_gv, gv = pcall(cmps.playervision.HasGoggleVision, cmps.playervision)
        can_see_storm = ok_gv and (gv == true)
    elseif p.replica and p.replica.inventory and p.replica.inventory.EquipHasTag then
        local ok_gt, gt = pcall(p.replica.inventory.EquipHasTag, p.replica.inventory, "goggles")
        can_see_storm = ok_gt and (gt == true)
    end
    out.in_storm_without_vision = in_storm and not can_see_storm
    -- Build 768999 `componentactions.lua:1690-1696, 1719-1720` mounted & heavy-lifting state (`F-060`).
    if p.replica and p.replica.rider and p.replica.rider.IsRiding then
        out.is_riding = p.replica.rider:IsRiding() == true
    elseif cmps.rider and cmps.rider.IsRiding then
        out.is_riding = cmps.rider:IsRiding() == true
    end
    if p.replica and p.replica.inventory and p.replica.inventory.IsHeavyLifting then
        out.is_heavy_lifting = p.replica.inventory:IsHeavyLifting() == true
    elseif cmps.inventory and cmps.inventory.IsHeavyLifting then
        out.is_heavy_lifting = cmps.inventory:IsHeavyLifting() == true
    end

    local inv = cmps.inventory
    local inv_open = false
    if inv then
        inv_open = true
        if inv.IsOpenedBy then
            local ok_io, io_res = pcall(inv.IsOpenedBy, inv, p)
            if ok_io then inv_open = (io_res == true) end
        end
        out.has_active_item = (inv.GetActiveItem and inv:GetActiveItem() ~= nil) or false
        local eq = inv.equipslots or {}
        local hands_key = (EQUIPSLOTS and EQUIPSLOTS.HANDS) or "hands"
        local head_key = (EQUIPSLOTS and EQUIPSLOTS.HEAD) or "head"
        local body_key = (EQUIPSLOTS and EQUIPSLOTS.BODY) or "body"
        local h_rec = extract_item(p, cmps, eq[hands_key], 0, has_torch_toss, out.has_active_item)
        if h_rec then out.inv[#out.inv + 1] = h_rec end
        local hd_rec = extract_item(p, cmps, eq[head_key], 1)
        if hd_rec then out.inv[#out.inv + 1] = hd_rec end
        local bd_rec = extract_item(p, cmps, eq[body_key], 2)
        if bd_rec then out.inv[#out.inv + 1] = bd_rec end

        local max_main = math.min(tonumber(inv.maxslots) or 15, 15)
        local items = inv.itemslots or {}
        local free_main = 0
        for s = 1, max_main do
            local it = items[s]
            if it and it:IsValid() then
                local rec = extract_item(p, cmps, it, 2 + s)
                if rec then out.inv[#out.inv + 1] = rec end
            else
                free_main = free_main + 1
            end
        end
        out.free_main = free_main

        local ov = inv.GetOverflowContainer and inv:GetOverflowContainer() or nil
        if ov and ov.slots then
            out.has_overflow = true
            local ov_max = math.min(tonumber(ov.numslots) or 14, 14)
            local free_ov = 0
            for s = 1, ov_max do
                local it = ov.slots[s]
                if it and it:IsValid() then
                    local rec = extract_item(p, cmps, it, 17 + s)
                    if rec then out.inv[#out.inv + 1] = rec end
                else
                    free_ov = free_ov + 1
                end
            end
            out.free_overflow = free_ov
        end
    end

    local builder = cmps.builder
    if builder then
        local builder_busy = false
        if p.replica and p.replica.builder and p.replica.builder.IsBusy then
            local ok_bb, bb = pcall(p.replica.builder.IsBusy, p.replica.builder)
            if ok_bb and bb == true then builder_busy = true end
        end
        if not builder_busy then
            local rinv = p.replica and p.replica.inventory or nil
            local icl = rinv and rinv.classified or nil
            if is_classified_busy(icl) then
                builder_busy = true
            else
                local ov = nil
                if icl and icl.GetOverflowContainer then
                    local ok_ov, o = pcall(icl.GetOverflowContainer, icl)
                    if ok_ov then ov = o end
                end
                if ov == nil and rinv and rinv.GetOverflowContainer then
                    local ok_ov, o = pcall(rinv.GetOverflowContainer, rinv)
                    if ok_ov then ov = o end
                end
                if ov == nil and inv and inv.GetOverflowContainer then
                    local ok_ov, o = pcall(inv.GetOverflowContainer, inv)
                    if ok_ov then ov = o end
                end
                local ocl = ov and (ov.classified or (ov.replica and ov.replica.container and ov.replica.container.classified)) or nil
                if is_classified_busy(ocl) then
                    builder_busy = true
                end
            end
        end

        out.builder_busy = builder_busy

        -- Distribute the pre-sorted menu into the four rank groups (top 24 total).
        -- Pending operations are overlaid after selection and cannot change which
        -- recipes enter the top 24.
        local trees = builder.accessible_tech_trees
        local freebuild = (builder.freebuildmode == true)
        local stu = cmps.skilltreeupdater
        local br = builder.recipes
        local sr = builder.station_recipes

        local dirty = not elig_valid
            or elig_pguid ~= pguid
            or elig_userid ~= p.userid
            or elig_builder ~= builder
            or elig_knows_fn ~= builder.KnowsRecipe
            or elig_canlearn_fn ~= builder.CanLearn
            or elig_canproto_fn ~= CanPrototypeRecipe
            or elig_freebuild ~= freebuild
            or elig_trees ~= trees
            or elig_stu ~= stu
            or (#TECH_NAMES == 0 and trees ~= nil)

        if not dirty then
            for i = 1, #TECH_NAMES do
                local k = TECH_NAMES[i]
                if elig_tree_vals[i] ~= (trees and trees[k] or 0)
                    or elig_bonus_vals[i] ~= (builder[BONUS_KEYS[i]] or 0)
                    or elig_tempbonus_vals[i] ~= (builder[TEMPBONUS_KEYS[i]] or 0)
                then
                    dirty = true
                    break
                end
            end
        end
        if not dirty then
            for i = 1, #ALLOWED_TAG_LIST do
                if elig_tag_vals[i] ~= (allowed_tags[ALLOWED_TAG_LIST[i]] == true) then
                    dirty = true
                    break
                end
            end
        end
        if not dirty then
            local br_n = type(br) == "table" and #br or 0
            if br_n ~= elig_recipes_n then
                dirty = true
            else
                for i = 1, br_n do
                    if br[i] ~= elig_recipes[i] then
                        dirty = true
                        break
                    end
                end
            end
        end
        if not dirty then
            local sr_n = 0
            if type(sr) == "table" then
                for k, v in pairs(sr) do
                    sr_n = sr_n + 1
                    if elig_station[k] ~= v then
                        dirty = true
                        break
                    end
                end
            end
            if not dirty and sr_n ~= elig_station_n then
                dirty = true
            end
        end
        if not dirty and stu ~= nil then
            if stu.IsActivated then
                for i = 1, #WATCHED_SKILLS do
                    local ok_sk, act = pcall(stu.IsActivated, stu, WATCHED_SKILLS[i])
                    if elig_skill_vals[i] ~= (ok_sk and act == true) then
                        dirty = true
                        break
                    end
                end
            else
                dirty = true
            end
        end

        if dirty then
            elig_pguid = pguid
            elig_userid = p.userid
            elig_builder = builder
            elig_knows_fn = builder.KnowsRecipe
            elig_canlearn_fn = builder.CanLearn
            elig_canproto_fn = CanPrototypeRecipe
            elig_freebuild = freebuild
            elig_trees = trees
            elig_stu = stu
            for i = 1, #TECH_NAMES do
                local k = TECH_NAMES[i]
                elig_tree_vals[i] = trees and trees[k] or 0
                elig_bonus_vals[i] = builder[BONUS_KEYS[i]] or 0
                elig_tempbonus_vals[i] = builder[TEMPBONUS_KEYS[i]] or 0
            end
            for i = 1, #ALLOWED_TAG_LIST do
                elig_tag_vals[i] = (allowed_tags[ALLOWED_TAG_LIST[i]] == true)
            end
            elig_recipes = {}
            elig_recipes_n = type(br) == "table" and #br or 0
            for i = 1, elig_recipes_n do
                elig_recipes[i] = br[i]
            end
            elig_station = {}
            elig_station_n = 0
            if type(sr) == "table" then
                for k, v in pairs(sr) do
                    elig_station[k] = v
                    elig_station_n = elig_station_n + 1
                end
            end
            if stu ~= nil and stu.IsActivated then
                for i = 1, #WATCHED_SKILLS do
                    local ok_sk, act = pcall(stu.IsActivated, stu, WATCHED_SKILLS[i])
                    elig_skill_vals[i] = (ok_sk and act == true)
                end
            else
                for i = 1, #WATCHED_SKILLS do
                    elig_skill_vals[i] = false
                end
            end

            elig_known = {}
            elig_proto = {}
            elig_kind = {}
            local known_levels, prototype_levels = {}, {}
            for i = 1, #MENU_RECIPES do
                local rec = MENU_RECIPES[i]
                if rec.builder_tag == nil or allowed_tags[rec.builder_tag] then
                    local ok_k, knows = pcall(builder.KnowsRecipe, builder, rec, false, known_levels)
                    local known = ok_k and knows == true
                    local eligible = known
                    if not eligible and trees and CanPrototypeRecipe and rec.level then
                        local prototype = prototype_levels[rec.level]
                        if prototype == nil then
                            local ok, cp = pcall(CanPrototypeRecipe, rec.level, trees)
                            prototype = ok and cp == true
                            prototype_levels[rec.level] = prototype
                        end
                        if prototype then
                            if builder.CanLearn then
                                local ok_cl, cl = pcall(builder.CanLearn, builder, rec.name)
                                eligible = ok_cl and cl == true
                            else
                                eligible = true
                            end
                        end
                    end
                    if eligible then
                        if known then
                            elig_known[#elig_known + 1] = i
                            elig_kind[i] = 1
                        else
                            elig_proto[#elig_proto + 1] = i
                            elig_kind[i] = 2
                        end
                    end
                end
            end
            elig_valid = true
        end

        local g1, g2, g3, g4 = out.recipes[1], out.recipes[2], out.recipes[3], out.recipes[4]
        call_stamp = call_stamp + 1
        local stamp = call_stamp

        if can_act and out.alive and inv_open then
            local has_fn = builder.HasIngredients
            local can_fn = builder.CanBuild
            local BuilderClass = _loaded and _loaded["components/builder"] or nil
            local InventoryClass = _loaded and _loaded["components/inventory"] or nil
            local ContainerClass = _loaded and _loaded["components/container"] or nil
            local use_ing_index = (not freebuild)
                and has_fn ~= nil
                and BuilderClass ~= nil and has_fn == BuilderClass.HasIngredients
                and InventoryClass ~= nil and inv ~= nil and inv.Has == InventoryClass.Has

            local present_n = 0
            if use_ing_index then
                local function mark_prefab(pf)
                    if pf and present_stamp[pf] ~= stamp then
                        present_stamp[pf] = stamp
                        present_n = present_n + 1
                        present_list[present_n] = pf
                    end
                end
                local visited_ctrs = {}
                local function collect_container(ctr, is_inventory)
                    if ctr == nil or visited_ctrs[ctr] then return true end
                    visited_ctrs[ctr] = true
                    if is_inventory then
                        if ctr.Has ~= InventoryClass.Has then return false end
                        if ctr.itemslots then
                            for _, it in pairs(ctr.itemslots) do
                                if it and it.prefab then mark_prefab(it.prefab) end
                            end
                        end
                        if ctr.activeitem and ctr.activeitem.prefab then
                            mark_prefab(ctr.activeitem.prefab)
                        end
                        local ov = ctr.GetOverflowContainer and ctr:GetOverflowContainer() or nil
                        if ov and not collect_container(ov, false) then return false end
                        if ctr.opencontainers then
                            for c_inst in pairs(ctr.opencontainers) do
                                local c_cmp = c_inst and c_inst.components
                                local child_ctr = c_cmp and (c_cmp.container or c_cmp.inventory) or nil
                                if child_ctr and child_ctr ~= ov
                                    and not child_ctr.excludefromcrafting
                                    and not child_ctr.readonlycontainer
                                then
                                    local child_is_inv = (c_cmp.container == nil and c_cmp.inventory ~= nil)
                                    if not collect_container(child_ctr, child_is_inv) then
                                        return false
                                    end
                                end
                            end
                        end
                        return true
                    else
                        if ContainerClass == nil or ctr.Has ~= ContainerClass.Has then return false end
                        if ctr.slots then
                            for _, it in pairs(ctr.slots) do
                                if it and it.prefab then mark_prefab(it.prefab) end
                            end
                        end
                        return true
                    end
                end
                if not collect_container(inv, true) then
                    use_ing_index = false
                end
            end

            if use_ing_index then

                local cand_n = 0
                for p_i = 1, present_n do
                    local bucket = RECIPES_BY_FIRST_ING[present_list[p_i]]
                    if bucket then
                        for b_i = 1, #bucket do
                            local idx = bucket[b_i]
                            if elig_kind[idx] ~= nil then
                                cand_n = cand_n + 1
                                cand_build[cand_n] = idx
                            end
                        end
                    end
                end
                for b_i = 1, #RECIPES_NO_ING do
                    local idx = RECIPES_NO_ING[b_i]
                    if elig_kind[idx] ~= nil then
                        cand_n = cand_n + 1
                        cand_build[cand_n] = idx
                    end
                end
                -- Clear any stale tail elements so table.sort only sorts 1..cand_n.
                for k = cand_n + 1, #cand_build do
                    cand_build[k] = nil
                end
                if cand_n > 1 then
                    table.sort(cand_build)
                end
                for k = 1, cand_n do
                    if #g1 >= 24 then break end
                    local idx = cand_build[k]
                    local kind = elig_kind[idx]
                    if kind == 1 or (#g1 + #g2) < 24 then
                        local ok, has = pcall(has_fn, builder, MENU_RECIPES[idx])
                        if ok and has == true then
                            buildable_stamp[idx] = stamp
                            if kind == 1 then
                                g1[#g1 + 1] = idx
                            else
                                g2[#g2 + 1] = idx
                            end
                        end
                    end
                end
            else
                -- Freebuild or custom mocked HasIngredients/CanBuild: scan eligible lists directly
                -- and stop as soon as 24 buildable recipes are collected.
                for k = 1, #elig_known do
                    if #g1 >= 24 then break end
                    local idx = elig_known[k]
                    local rec = MENU_RECIPES[idx]
                    local can_build = false
                    if has_fn then
                        local ok, has = pcall(has_fn, builder, rec)
                        can_build = ok and has == true
                    elseif can_fn then
                        local ok, has = pcall(can_fn, builder, rec.name)
                        can_build = ok and has == true
                    end
                    if can_build then
                        buildable_stamp[idx] = stamp
                        g1[#g1 + 1] = idx
                    end
                end
                for k = 1, #elig_proto do
                    if (#g1 + #g2) >= 24 then break end
                    local idx = elig_proto[k]
                    local rec = MENU_RECIPES[idx]
                    local can_build = false
                    if has_fn then
                        local ok, has = pcall(has_fn, builder, rec)
                        can_build = ok and has == true
                    elseif can_fn then
                        local ok, has = pcall(can_fn, builder, rec.name)
                        can_build = ok and has == true
                    end
                    if can_build then
                        buildable_stamp[idx] = stamp
                        g2[#g2 + 1] = idx
                    end
                end
            end
        end

        local need = 24 - (#g1 + #g2)
        if need > 0 then
            for k = 1, #elig_known do
                local idx = elig_known[k]
                if buildable_stamp[idx] ~= stamp then
                    g3[#g3 + 1] = idx
                    need = need - 1
                    if need == 0 then break end
                end
            end
        end
        if need > 0 then
            for k = 1, #elig_proto do
                local idx = elig_proto[k]
                if buildable_stamp[idx] ~= stamp then
                    g4[#g4 + 1] = idx
                    need = need - 1
                    if need == 0 then break end
                end
            end
        end
    end

    -- Candidates are networked, unparented, within 34u and tagged _combat or
    -- _inventoryitem. Read only replicated combat target and pickup eligibility.
    -- Rust applies the same vision gate to all output.
    if not out.inked then
        for i = 1, combat_count * 3, 3 do
            local guid = combat[i]
            local lit, inside_storm_range = combat[i+1], combat[i+2]
            if (lit or out.has_nightvision ~= false)
                and (inside_storm_range or not out.in_storm_without_vision) then
                local ent = Ents[guid]
                local replica = ent and ent:IsValid() and ent.replica or nil
                if replica then
                    local c_rep = replica.combat
                    if c_rep and c_rep.GetTarget then
                        local ok, target = pcall(c_rep.GetTarget, c_rep)
                        if ok and target == p then out.aggro_set[guid] = true end
                    end
                    local i_rep = replica.inventoryitem
                    if i_rep ~= nil then
                        if type(i_rep.CanBePickedUp) ~= "function" then
                            error("inventoryitem replica missing CanBePickedUp for guid " .. tostring(guid))
                        end
                        local ok, can = pcall(i_rep.CanBePickedUp, i_rep, p)
                        if not ok then
                            error("inventoryitem replica CanBePickedUp failed for guid " .. tostring(guid) .. ": " .. tostring(can))
                        end
                        if can ~= true then out.cannot_pickup_set[guid] = true end
                    end
                end
            end
        end
    end
    return out
end

return _DST_RL_EXTRACT, MENU_RECIPES, RECIPE_CAT_BITS, allowed_tags
"#;

#[inline]
fn is_client_attack_anim(anim: &str) -> bool {
    anim.starts_with("atk")
        || anim.starts_with("jump_atk")
        || anim == "gore"
        || anim == "bite"
        || anim == "leap_attack"
}

/// Auxiliary engine-derived world entity capabilities used strictly to compute exact legal
/// `WORLD_*` / `INV_APPLY_WORLD` masks and overflow candidate selection metadata (NEVER actor
/// tensor features!).
#[derive(Clone, Copy, Debug, Default)]
struct EntAuxCaps {
    is_trader: bool,
    is_charge_barrier: bool,
    has_inventoryitem_tag: bool,
}

fn is_verified_light_owner_prefab(prefab: &str) -> bool {
    matches!(
        prefab,
        "lantern"
            | "torch"
            | "campfire"
            | "firepit"
            | "coldfire"
            | "coldfirepit"
            | "nightlight"
            | "pigtorch"
            | "deluxe_firepit"
            | "cotl_tabernacle_level1"
            | "cotl_tabernacle_level2"
            | "cotl_tabernacle_level3"
            | "mushlight"
            | "mushroom_light"
            | "mushroom_light2"
            | "dragonflyfurnace"
            | "endothermic_fire"
            | "endothermic_firepit"
            | "minerhat"
            | "molehat"
            | "pumpkin_lantern"
            | "yellowamulet"
            | "redlantern"
            | "lighter"
            | "starstaff_light"
            | "stafflight"
            | "staffcoldlight"
            | "yellowstaff_light"
            | "opalstaff_light"
            | "wormlight_plant"
            | "fireflies"
            | "fissure"
            | "fissure_lower"
            | "nightmarefissure"
            | "nightmarelight"
            | "lava_pond"
    ) || prefab.starts_with("flower_cave")
        || prefab.starts_with("mushtree_")
        || prefab.starts_with("cavelight")
}

/// Projects authoritative `dst_sim::Simulation` state into a strict zero-cheat [`ZeroCheatView`]
/// conforming 100% to **DST Native RL v1 (`dst_native_v1` v1.0 Final)**.
///
/// # Anti-Cheat Guarantees
/// - Only reads Wilson's own Build `768999` quantized vitals (`player_classified` integer/temp
///   buckets, `F-005`), status flags, `has_nightvision` (`playervision:HasNightVision()`), 32
///   inventory slots (`hands`/`head`/`body` + 15 main + 14 overflow, 100-bucket `percentused` /
///   62-bucket `perish` quantization), and menu-craftable dynamic recipes (`AllRecipes` +
///   `CRAFTING_FILTERS` + `builder`, `F-007`, `F-020`, `F-052`).
///   Because authoritative mastersim `inventory_classified`/`container_classified` leave their
///   construction-time `_busy = true` unset by client net listeners and omit `:IsBusy()`, the
///   adapter checks `replica.builder:IsBusy()`, `inventory.classified:IsBusy()`,
///   `overflow.classified:IsBusy()`, and (inside [`run_native_sim_trial`]) in-flight client
///   inventory/craft RPCs in [`RpcDelayQueue`] (`F-007`).
/// - Excludes non-networked (`!rec.has_network`), hidden (`!rec.visible`), `INLIMBO`, `CLASSIFIED`,
///   `NOCLICK`, `FX`, and `DECOR` entities before any entity record or POI is produced (`F-004`,
///   `F-024`).
/// - Every world entity is gated strictly by [`DEFAULT_ENTITY_OBS_RANGE`] (`34.0u` 3D Euclidean
///   sphere matching `TheSim:FindEntities`, `F-024`) AND [`ZeroCheatView::can_see_point_with_vision`]
///   (`CanEntitySeePoint`: `!inked`, storm `dist_sq < 25.0`, and `has_nightvision || light > 0.0`
///   via Build `768999` `playervision:HasNightVision()`, ZERO dark proximity exception and ZERO
///   unconditional ghost dark sight, `F-004`), ranked by 2-tier engine-native priority
///   (`ZeroCheatView::entity_priority_tier`), then ascending 3D distance and deterministic GUID
///   tie-break, before truncating to `32`.
/// - `is_aggroed` comes strictly from replicated `replica.combat:GetTarget() == ThePlayer`
///   (`combat._target` net_entity), and ground `accepts_fuel_tags` comes strictly from replicated
///   `<FUELTYPE>_fueled` network tags (`F-018`).
/// - **NEVER** reads mob `components.health`, combat cooldowns, `components.combat.target`,
///   ground `components.fueled` (`fuel_pct`), internal StateGraph timers, Brain state, or raw
///   `sim.hydrated_entities()`.
/// - `revealed_tiles` and `witnessed_pois` are gated strictly by `MapExplorer::is_tile_seeable`
///   and actual client entity visibility (`F-004`).
pub fn extract_native_zero_cheat_view(
    sim: &Simulation,
    player_guid: Guid,
    poi_memory: Option<&mut WitnessedPoiMemory>,
    darkness_ticks: u32,
    task: TaskConditioning,
) -> Result<ZeroCheatView, RlError> {
    extract_view(sim, player_guid, poi_memory, darkness_ticks, task, &[], true)
}

/// Local native observation. The fixed actor buffers have no map tile or POI channels.
pub fn extract_native_actor_view(
    sim: &Simulation,
    player_guid: Guid,
    darkness_ticks: u32,
    task: TaskConditioning,
) -> Result<ZeroCheatView, RlError> {
    extract_view(sim, player_guid, None, darkness_ticks, task, &[], false)
}

/// Local native observation with optional planner-designated target GUIDs (`TargetMobs`).
pub fn extract_native_actor_view_with_targets(
    sim: &Simulation,
    player_guid: Guid,
    darkness_ticks: u32,
    task: TaskConditioning,
    designated_targets: &[Guid],
) -> Result<ZeroCheatView, RlError> {
    extract_view(
        sim,
        player_guid,
        None,
        darkness_ticks,
        task,
        designated_targets,
        false,
    )
}

fn extract_view(
    sim: &Simulation,
    player_guid: Guid,
    mut poi_memory: Option<&mut WitnessedPoiMemory>,
    darkness_ticks: u32,
    task: TaskConditioning,
    designated_targets: &[Guid],
    include_fog_tiles: bool,
) -> Result<ZeroCheatView, RlError> {
    let mut cache = native_extractor(sim)?;
    let NativeExtractor {
        run,
        tags,
        tag_bits,
        menu,
        builder_tags,
        allowed_tags,
        combat_guids,
        candidates,
    } = &mut *cache;
    let st = sim.host().state().borrow();

    let Some(p_rec) = st.entities.get(player_guid).filter(|r| r.valid) else {
        return Err(RlError::InvalidArg(format!(
            "player guid {} is invalid or removed",
            player_guid.0
        )));
    };

    let tick = st.clock.tick;
    let world_guid = sim.world_summary().world_guid;
    let player_pos = st.entities.world_position(player_guid);
    let player_vel = p_rec
        .physics_body
        .map(|bh| st.physics.get_velocity(bh))
        .unwrap_or(Vec3::ZERO);
    let player_rot_deg = p_rec.rotation_deg;
    let player_light_val = st.lights.get_light_at_point(player_pos);
    let player_in_light = st
        .lights
        .watcher(player_guid)
        .map(|w| w.in_light)
        .unwrap_or(player_light_val > NATIVE_V1_LIGHT_CUTOFF);
    let player_on_web = st.creep.on_creep(&st.map, player_pos.x, player_pos.z);
    let player_on_road = st.roads.is_on_road(&st.map, player_pos.x, player_pos.z);
    let player_moving = player_vel.length_sq_xz() > 0.04;
    let player_tags = tag_bits.index(&p_rec.tags);
    let player_busy = player_tags.contains(tags.busy);
    let player_attacking = player_tags.contains(tags.attack);
    let player_is_ghost = player_tags.contains(tags.playerghost);
    let player_frozen = player_tags.contains(tags.frozen);
    let player_fire_dmg = player_tags.contains(tags.fire);
    let player_electrocuted = player_tags.contains(tags.electrocuted);
    let is_caves = sim.world_summary().shard == ShardKind::Caves;

    // Gather cheap spatial and network predicates before crossing into Lua. Reuse both
    // input buffers and send only _combat GUIDs (plus their light and storm gates).
    let range_sq = f64::from(DEFAULT_ENTITY_OBS_RANGE).powi(2);
    candidates.clear();
    let mut combat_count = 0usize;
    for rec in st.entities.iter_valid() {
        if rec.guid == player_guid
            || rec.guid == world_guid
            || !rec.has_transform
            || !rec.has_network
            || !rec.visible
            || rec.parent.is_some()
            || tags.excluded.iter().any(|&id| rec.tags.contains(id))
            || matches!(
                rec.prefab.as_str(),
                "" | "world"
                    | "forest"
                    | "cave"
                    | "forest_network"
                    | "cave_network"
                    | "shard_network"
            )
        {
            continue;
        }
        let pos = st.entities.world_position(rec.guid);
        let d2 = ZeroCheatView::dist_sq_3d_f64(
            player_pos.x,
            player_pos.y,
            player_pos.z,
            pos.x,
            pos.y,
            pos.z,
        );
        if !d2.is_finite() || d2 > range_sq {
            continue;
        }
        candidates.push((d2.sqrt().to_bits(), rec.guid, pos));
        if rec.tags.contains(tags.combat) || rec.tags.contains(tags.inventoryitem) {
            let index = combat_count * 3 + 1;
            let close = ZeroCheatView::dist_sq_xz_f64(player_pos.x, player_pos.z, pos.x, pos.z)
                < f64::from(SANDSTORM_VISION_RANGE_SQ);
            combat_guids.raw_set(index, rec.guid.0)?;
            combat_guids.raw_set(
                index + 1,
                st.lights.get_light_at_point(pos) > NATIVE_V1_LIGHT_CUTOFF,
            )?;
            combat_guids.raw_set(index + 2, close)?;
            combat_count += 1;
        }
    }
    let can_see_in_dark = player_tags.contains(tags.can_see_in_dark);
    for (id, name) in builder_tags.iter() {
        allowed_tags.raw_set(name, player_tags.contains(*id))?;
    }
    let can_act = !player_is_ghost && !player_busy && !player_frozen && !player_electrocuted;
    let inked_tag = player_tags.contains(tags.inked);
    let lua_batch: Table = run.call((
        player_guid.0,
        &*combat_guids,
        combat_count,
        can_act,
        inked_tag,
    ))?;
    let aggro_set: Table = lua_batch.raw_get("aggro_set")?;
    let cannot_pickup_set: Table = lua_batch.raw_get("cannot_pickup_set")?;

    let mut inv_slots: Vec<Option<ClientInvSlot>> = vec![None; NATIVE_V1_MAX_INV_SLOTS];

    let inv_tbl: Table = lua_batch.raw_get("inv")?;
    for row in inv_tbl.sequence_values::<Table>() {
        let row = row?;
        let slot_idx: usize = row.raw_get(1)?;
        let slot_kind = match slot_idx {
            0 => InvSlotKind::Hands,
            1 => InvSlotKind::Head,
            2 => InvSlotKind::Body,
            3..=17 => InvSlotKind::Main,
            18..NATIVE_V1_MAX_INV_SLOTS => InvSlotKind::Overflow,
            _ => return Err(RlError::Lua(format!("invalid inventory slot {slot_idx}"))),
        };
        let guid = Guid(row.raw_get(2)?);
        let prefab = row.raw_get::<String>(3)?;
        let prefab_hash = if prefab.is_empty() {
            0
        } else {
            klei_hash(&prefab)
        };
        let flags: u32 = row.raw_get(23)?;
        let is_edible = (flags & 1) != 0;
        let is_meat_aggro = (flags & 2) != 0;
        let is_fast_eat_flag = (flags & 4) != 0;
        let is_equippable = (flags & 8) != 0;
        let light_active = (flags & 16) != 0;
        let replica_wet = (flags & 32) != 0;
        let can_toggle = (flags & 64) != 0;
        let no_heavy = (flags & 128) != 0;
        let prevent_unequipping = (flags & 256) != 0;
        let equip_restricted_flag = (flags & 512) != 0;
        let can_cook_item = (flags & 1024) != 0;
        let can_repair = (flags & 2048) != 0;
        let is_repairable = (flags & 4096) != 0;
        let can_sew = (flags & 8192) != 0;
        let can_deploy = (flags & 16384) != 0;
        let can_toss_torch = (flags & 32768) != 0;
        let num_f64 = |v: mlua::Value| -> Option<f64> {
            match v {
                mlua::Value::Number(x) => Some(x),
                mlua::Value::Integer(x) => Some(x as f64),
                _ => None,
            }
        };
        let toss_target = match (
            num_f64(row.raw_get::<mlua::Value>(24)?),
            num_f64(row.raw_get::<mlua::Value>(25)?),
        ) {
            (Some(tx), Some(tz)) if tx.is_finite() && tz.is_finite() => {
                Some([tx as f32, tz as f32])
            }
            _ => None,
        };

        let equip_act_str = row.raw_get::<String>(21)?;
        let equip_action = (!equip_act_str.is_empty()).then_some(equip_act_str);
        let item =
            st.entities.get(guid).filter(|r| r.valid).ok_or_else(|| {
                RlError::Lua(format!("inventory item {} has no live entity", guid.0))
            })?;
        let item_tags = tag_bits.index(&item.tags);
        let restricted = match row.raw_get::<mlua::Value>(20)? {
            mlua::Value::String(name) => !st
                .tags
                .lookup(&name.to_str()?)
                .is_some_and(|id| p_rec.tags.contains(id)),
            _ => false,
        };
        let equip_restricted =
            equip_restricted_flag || (no_heavy && item_tags.contains(tags.heavy)) || restricted;
        let use_act_str: String = row.raw_get(22)?;
        let use_action = if !use_act_str.is_empty() {
            if use_act_str == "TOSS" && (equip_restricted || toss_target.is_none()) {
                None
            } else {
                Some(use_act_str)
            }
        } else if can_toggle && !item_tags.contains(tags.ground_only) {
            tags.machine_toggle(item_tags).map(str::to_owned)
        } else {
            None
        };
        let fuel_tag = tags.fuel_source(item_tags);
        let accepts_fuel_tags = tags.accepts_fuel(item_tags);
        let repair_source_tags = tags.repair_sources(item_tags);
        let mut repair_target_tags = tags.repair_targets(item_tags);
        repair_target_tags.sort_unstable();
        let is_wet_fuel =
            item_tags.contains(tags.wet) || (!item_tags.contains(tags.moisture_immune) && replica_wet);
        inv_slots[slot_idx] = Some(ClientInvSlot {
            guid,
            slot_kind,
            prefab,
            prefab_hash,
            count: row.raw_get::<u32>(4)?,
            max_stack: row.raw_get::<u32>(5)?,
            pct: row.raw_get::<f64>(6)? as f32,
            is_edible,
            food_type: FoodTypeKind::from_dst_name(&row.raw_get::<String>(7)?),
            is_meat_aggro,
            is_fast_eat: is_fast_eat_flag || (is_edible && item_tags.contains(tags.quick_eat)),
            eat_hp: row.raw_get::<f64>(8)? as f32,
            eat_hunger: row.raw_get::<f64>(9)? as f32,
            eat_sanity: row.raw_get::<f64>(10)? as f32,
            healer_hp: row.raw_get::<f64>(11)? as f32,
            is_equippable,
            equip_slot: EquipSlotKind::from_dst_name(&row.raw_get::<String>(12)?),
            weapon_dmg: row.raw_get::<f64>(13)? as f32,
            weapon_range: row.raw_get::<f64>(14)? as f32,
            armor_absorb: row.raw_get::<f64>(15)? as f32,
            speed_mult: row.raw_get::<f64>(16)? as f32,
            tool_mask: row.raw_get::<u8>(17)?,
            light_active,
            light_radius: row.raw_get::<f64>(18)? as f32,
            fuel_type: fuel_tag.map_or(FuelTypeKind::None, FuelTypeKind::from_dst_name),
            fuel_value: if fuel_tag.is_some() {
                row.raw_get::<f32>(19)?
            } else {
                0.0
            },
            accepts_fuel_type: accepts_fuel_tags
                .first()
                .map_or(FuelTypeKind::None, |s| FuelTypeKind::from_dst_name(s)),
            fuel_tag: fuel_tag.map(str::to_owned),
            accepts_fuel_tags,
            is_wet_fuel,
            cannot_drop: item_tags.contains(tags.cannot_drop),
            prevent_unequipping,
            equip_restricted,
            has_nightvision: item_tags.contains(tags.nightvision),
            can_repair,
            repair_source_tags,
            is_repairable,
            repair_target_tags,
            can_sew,
            is_sewable: item_tags.contains(tags.needs_sewing),
            can_cook_item,
            can_deploy,
            can_toss_torch,
            toss_target: if matches!(use_action.as_deref(), Some("TOSS" | "CASTSPELL")) {
                toss_target
            } else {
                None
            },
            equip_action,
            use_action,
        });
    }

    // F-008: Clear stowed `EQUIP` if destination equipped slot is locked (`ShouldPreventUnequipping`).
    let locked_equip_slots = [
        inv_slots[0].as_ref().is_some_and(|s| s.prevent_unequipping),
        inv_slots[1].as_ref().is_some_and(|s| s.prevent_unequipping),
        inv_slots[2].as_ref().is_some_and(|s| s.prevent_unequipping),
    ];
    for slot in inv_slots.iter_mut().skip(3).flatten() {
        if slot.equip_restricted
            || slot
                .equip_slot
                .equipped_slot_index()
                .is_some_and(|dst_idx| locked_equip_slots[dst_idx])
        {
            slot.equip_action = None;
        }
    }

    let equipped_tool_mask = inv_slots[0].as_ref().map(|s| s.tool_mask).unwrap_or(0);
    // Build 768999 `simutil.lua:502-515` (`playervision:HasNightVision()`, `F-004`).
    let player_has_nightvision = lua_batch
        .raw_get::<Option<bool>>("has_nightvision")?
        .unwrap_or_else(|| {
            can_see_in_dark
                || inv_slots
                    .iter()
                    .take(3)
                    .flatten()
                    .any(|it| it.has_nightvision)
        });
    let player_inked = lua_batch.raw_get::<bool>("inked")?;
    let player_in_storm_without_vision = lua_batch.raw_get::<bool>("in_storm_without_vision")?;
    let player_is_riding = lua_batch.raw_get::<bool>("is_riding")?;
    let player_is_heavy_lifting = lua_batch.raw_get::<bool>("is_heavy_lifting")?;
    let player_has_torch_toss = lua_batch.raw_get::<bool>("has_torch_toss")?;
    let builder_busy = lua_batch.raw_get::<bool>("builder_busy")?;
    let alive = lua_batch.raw_get::<bool>("alive")?;
    let can_act = can_act && alive;

    // Menu entries are sorted by (sortkey, name) at VM initialization. Concatenating
    // (buildable first, then known first) buckets preserves the exact pre-overlay rank.
    let groups: Table = lua_batch.raw_get("recipes")?;
    let mut recipes = Vec::with_capacity(NATIVE_V1_MAX_REC_SLOTS);
    for (group, (can_build, knows_recipe)) in
        [(true, true), (true, false), (false, true), (false, false)]
            .into_iter()
            .enumerate()
    {
        if recipes.len() == NATIVE_V1_MAX_REC_SLOTS {
            break;
        }
        let indices: Table = groups.raw_get(group + 1)?;
        for idx in indices
            .sequence_values::<usize>()
            .take(NATIVE_V1_MAX_REC_SLOTS - recipes.len())
        {
            let mut snap = menu[idx? - 1].clone();
            snap.can_build = can_build;
            snap.knows_recipe = knows_recipe;
            recipes.push(snap);
        }
    }

    // -------------------------------------------------------------------------
    // 2. Collect strictly client-visible replicated entities (ZERO hidden server state!),
    //    apply 2-tier engine-native priority sort BEFORE truncating to 32!
    // -------------------------------------------------------------------------
    let mut own_light_radius: HashMap<Guid, f32> = HashMap::new();
    let mut owner_child_light_radius: HashMap<Guid, f32> = HashMap::new();
    for em in st.lights.emitters() {
        if !em.enabled {
            continue;
        }
        let r = em.calculated_radius();
        if r <= 0.0 {
            continue;
        }
        if em.luminance_at_dist(0.0) > 0.01 {
            own_light_radius
                .entry(em.guid)
                .and_modify(|cur| *cur = cur.max(r))
                .or_insert(r);
        }
        if let Some(parent_guid) = st.entities.get(em.guid).and_then(|rec| rec.parent) {
            if let Some(parent_rec) = st.entities.get(parent_guid) {
                if is_verified_light_owner_prefab(&parent_rec.prefab) {
                    let child_pos = st.entities.world_position(em.guid);
                    let parent_pos = st.entities.world_position(parent_guid);
                    let d_xz = child_pos.dist_sq_xz(parent_pos).sqrt();
                    if child_pos.dist_sq(parent_pos) <= 0.25 && em.luminance_at_dist(d_xz) > 0.01 {
                        owner_child_light_radius
                            .entry(parent_guid)
                            .and_modify(|cur| *cur = cur.max(r))
                            .or_insert(r);
                    }
                }
            }
        }
    }

    let mut creep_radius_by_guid: HashMap<Guid, f32> = HashMap::new();
    for circle in &st.creep.circles {
        if circle.radius > 0.0 {
            creep_radius_by_guid
                .entry(circle.guid)
                .and_modify(|cur| *cur = cur.max(circle.radius))
                .or_insert(circle.radius);
            if let Some(spawner) = circle.spawner_guid {
                creep_radius_by_guid
                    .entry(spawner)
                    .and_modify(|cur| *cur = cur.max(circle.radius))
                    .or_insert(circle.radius);
            }
        }
    }

    let mut local_obstacles: Vec<LocalObstacle> = Vec::new();
    let mut witnessed_poi_set: BTreeSet<(u16, u16, String)> = BTreeSet::new();

    let mut ranked_entities: Vec<(u8, u64, Guid, ClientEntitySnap, EntAuxCaps)> =
        Vec::with_capacity(candidates.len());
    let mut hazard_circles: Vec<(f32, f32, f32)> = Vec::new();
    for &(d3_bits, g, pos) in candidates.iter() {
        let Some(rec) = st.entities.get(g) else {
            continue;
        };
        // Strict Build 768999 `CanEntitySeePoint` visibility (`F-004`, `F-024`, `F-054`):
        // zero dark proximity exception, `playervision:HasNightVision()` (NO unconditional ghost
        // dark sight!), `light > 0.0`, ink blindness & horizontal XZ storm gate (`< 5.0u`).
        if !ZeroCheatView::can_see_point_with_vision(
            &st.lights,
            player_pos,
            pos,
            player_has_nightvision,
            player_inked,
            player_in_storm_without_vision,
        ) {
            continue;
        }

        let entity_tags = tag_bits.index(&rec.tags);
        let body_radius = rec.physics_body.map(|bh| st.physics.get_radius(bh));
        let phys_radius = body_radius.unwrap_or(0.5);
        let is_obstacle = entity_tags.any(&tags.obstacles);
        if is_obstacle && body_radius.is_some() && phys_radius > 0.0 {
            local_obstacles.push(LocalObstacle {
                x: pos.x,
                z: pos.z,
                radius: phys_radius.max(0.5),
            });
        }

        // F-004: Record client-witnessed POI ONLY for currently visible entities on a seeable tile.
        if let Some((tx, ty)) = include_fog_tiles
            .then(|| st.map.point_to_tile_xy_checked(pos.x, pos.z))
            .flatten()
        {
            if st.map_explorer.is_tile_seeable(tx as i32, ty as i32) {
                let tx_u16 = tx as u16;
                let ty_u16 = ty as u16;
                witnessed_poi_set.insert((tx_u16, ty_u16, rec.prefab.clone()));
                let is_mobile = entity_tags.contains(tags.combat)
                    || entity_tags.contains(tags.character)
                    || entity_tags.contains(tags.monster)
                    || entity_tags.contains(tags.shadowcreature);
                if !is_mobile {
                    if let Some(mem) = poi_memory.as_deref_mut() {
                        mem.record(tx_u16, ty_u16, rec.prefab.clone());
                    }
                }
            }
        }

        let prefab = rec.prefab.clone();
        let prefab_hash = klei_hash(&prefab);
        let vel = rec
            .physics_body
            .map(|bh| st.physics.get_velocity(bh))
            .unwrap_or(Vec3::ZERO);
        let (anim, anim_hash, anim_frame) = match rec.anim_state.as_ref() {
            Some(a) => {
                // F-048 (R4): Strictly bank-scoped `AnimCatalog` lookup matching live client
                // `catalog.anim_names_by_bank_hash[ent.AnimState:GetBankHash()]` across BOTH
                // `data/anim/*.zip` and `data/databundles/anim_dynamic.zip`!
                let name = st
                    .anim_catalog
                    .resolve_clip_name_in_bank(a.bank_hash, a.current_anim_hash)
                    .unwrap_or("")
                    .to_owned();
                let hash = if name.is_empty() { 0 } else { klei_hash(&name) };
                (
                    name,
                    hash,
                    a.get_current_animation_frame(&st.anim_catalog).max(0) as u32,
                )
            }
            None => (String::new(), 0, 0),
        };
        let light_radius = own_light_radius
            .get(&g)
            .copied()
            .unwrap_or(0.0)
            .max(owner_child_light_radius.get(&g).copied().unwrap_or(0.0));

        let moving = vel.length_sq_xz() > 0.04;
        let attacking = entity_tags.contains(tags.attack)
            || is_client_attack_anim(&anim)
            || (prefab == "spore_moon" && matches!(anim.as_str(), "rumble" | "explode"));
        let is_dead_or_corpse = entity_tags.any(&tags.dead) || anim == "death";
        let is_monster = entity_tags.contains(tags.monster);
        let is_epic = entity_tags.contains(tags.epic);
        let is_hostile = entity_tags.contains(tags.hostile) || is_monster || is_epic;
        let has_combat = entity_tags.contains(tags.combat);
        let is_aggroed = has_combat && aggro_set.raw_get::<bool>(g.0)?;
        let is_character_or_player =
            entity_tags.contains(tags.character) || entity_tags.contains(tags.player);
        // Build 768999 `componentactions.lua:479-489`: living insects/critters like `bee`,
        // `butterfly`, `rabbit`, `mole`, and `spider` carry `_inventoryitem` with
        // `canbepickedup = false`, so `replica.inventoryitem:CanBePickedUp(player)` gates
        // pickupable item identity and left-click `PICKUP` eligibility.
        let has_inventoryitem_tag = entity_tags.contains(tags.inventoryitem);
        let is_inventoryitem = has_inventoryitem_tag && !cannot_pickup_set.raw_get::<bool>(g.0)?;
        let is_pickable = entity_tags.contains(tags.pickable);
        let ready_harvest = entity_tags.any(&tags.harvest);
        let can_chop = entity_tags.contains(tags.chop_workable);
        let can_mine = entity_tags.contains(tags.mine_workable);
        let can_dig = entity_tags.contains(tags.dig_workable);
        let can_hammer = entity_tags.contains(tags.hammer_workable);
        let is_workable = can_chop || can_mine || can_dig || can_hammer;
        let is_structure = entity_tags.contains(tags.structure);
        let is_container = entity_tags.any(&tags.container);
        let is_cooker = entity_tags.any(&tags.cooking);
        let is_fire = entity_tags.contains(tags.fire);
        let is_cooker_or_fire = is_cooker || is_fire;
        let is_hazard_or_web = entity_tags.any(&tags.web)
            || entity_tags.contains(tags.hazard)
            || prefab == "dropperweb"
            || prefab == "sporecloud"
            || prefab == "spore_moon"
            || (is_fire && !is_cooker);
        let has_noattack = entity_tags.contains(tags.noattack)
            || entity_tags.contains(tags.notarget)
            || entity_tags.contains(tags.debugnoattack)
            || entity_tags.contains(tags.flight)
            || entity_tags.contains(tags.noplayertarget);
        let has_invisible = entity_tags.contains(tags.invisible);
        let can_pickup = is_inventoryitem
            && !is_structure
            && !entity_tags.contains(tags.catchable)
            && !entity_tags.contains(tags.smolder)
            && !(is_fire
                && !entity_tags.contains(tags.lighter)
                && !entity_tags.contains(tags.torch))
            && !(entity_tags.contains(tags.heavy) && !entity_tags.contains(tags.heavylift_lmb));
        let is_trader = entity_tags.contains(tags.trader);
        let is_activatable = entity_tags.contains(tags.activatable);
        let is_charge_barrier = entity_tags.contains(tags.charge_barrier);

        let accepts_fuel_tags = tags.accepts_fuel(entity_tags);
        let accepts_fuel_type = accepts_fuel_tags
            .first()
            .map(|s| FuelTypeKind::from_dst_name(s))
            .unwrap_or(FuelTypeKind::None);
        let repair_target_tags = tags.repair_targets(entity_tags);
        let is_sewable = entity_tags.contains(tags.needs_sewing);

        // Client-observable hazard / GroundCreep / AoE effect radius (`ent_obs` idx `27`).
        let effect_radius = if let Some(&cr) = creep_radius_by_guid.get(&g) {
            cr
        } else if prefab == "sporecloud" {
            3.5
        } else if prefab == "spore_moon" {
            3.0
        } else if anim.starts_with("cocoon_medium")
            || anim.starts_with("cocoon_large")
            || prefab == "spiderden_2"
            || prefab == "spiderden_3"
        {
            9.0
        } else if entity_tags.any(&tags.web) || prefab == "dropperweb" {
            5.0
        } else {
            phys_radius
        };

        if is_hazard_or_web && effect_radius > 0.0 {
            hazard_circles.push((pos.x, pos.z, effect_radius));
        }

        // Derive native WORLD_PRIMARY (`LeftClick`) action from entity tags + equipped tool.
        // Mirror live `native_rl_host.lua` parity: expose `ATTACK` only when the entity is
        // explicitly designated, hostile (`hostile`/`monster`/`epic`), or actively aggroed.
        let is_designated_target = designated_targets.contains(&g);
        let attackable = has_combat && !is_dead_or_corpse && !has_noattack && !has_invisible;
        let allow_attack = is_designated_target || is_hostile || is_aggroed;
        let (primary_action, primary_kind) = if attackable && allow_attack {
            (Some("ATTACK".to_owned()), PrimaryActionKind::Attack)
        } else if can_pickup {
            (Some("PICKUP".to_owned()), PrimaryActionKind::Pickup)
        } else if is_pickable {
            (Some("PICK".to_owned()), PrimaryActionKind::PickOrHarvest)
        } else if ready_harvest {
            (Some("HARVEST".to_owned()), PrimaryActionKind::PickOrHarvest)
        } else if can_chop && (equipped_tool_mask & 1) != 0 {
            (Some("CHOP".to_owned()), PrimaryActionKind::Work)
        } else if can_mine && (equipped_tool_mask & 2) != 0 {
            (Some("MINE".to_owned()), PrimaryActionKind::Work)
        } else if can_dig && (equipped_tool_mask & 4) != 0 {
            (Some("DIG".to_owned()), PrimaryActionKind::Work)
        } else if can_hammer && (equipped_tool_mask & 8) != 0 {
            (Some("HAMMER".to_owned()), PrimaryActionKind::Work)
        } else if is_container {
            (Some("RUMMAGE".to_owned()), PrimaryActionKind::Other)
        } else {
            (None, PrimaryActionKind::None)
        };

        // Derive native WORLD_SECONDARY (`RightClick`) action (only if non-empty & != primary).
        let raw_secondary = if can_hammer && (equipped_tool_mask & 8) != 0 {
            Some("HAMMER".to_owned())
        } else if can_dig && (equipped_tool_mask & 4) != 0 {
            Some("DIG".to_owned())
        } else if let Some(toggle_act) = tags.machine_toggle(entity_tags) {
            Some(toggle_act.to_owned())
        } else if is_activatable {
            Some("ACTIVATE".to_owned())
        } else {
            None
        };
        let secondary_action =
            raw_secondary.filter(|s| primary_action.as_deref() != Some(s.as_str()));

        let snap = ClientEntitySnap {
            guid: g,
            prefab,
            prefab_hash,
            anim,
            anim_hash,
            anim_frame,
            x: pos.x,
            z: pos.z,
            vx: vel.x,
            vz: vel.z,
            rot_deg: rec.rotation_deg,
            phys_radius,
            moving,
            attacking,
            is_dead_or_corpse,
            is_hostile,
            is_aggroed,
            has_combat,
            is_monster,
            is_epic,
            is_character_or_player,
            is_inventoryitem,
            is_pickable,
            is_workable,
            is_structure,
            is_container,
            is_cooker_or_fire,
            accepts_fuel_type,
            accepts_fuel_tags,
            repair_target_tags,
            is_sewable,
            light_radius,
            effect_radius,
            is_obstacle,
            is_hazard_or_web,
            primary_action,
            primary_kind,
            secondary_action,
            is_designated_target,
        };
        let tier = ZeroCheatView::entity_priority_tier(&snap);
        ranked_entities.push((
            tier,
            d3_bits,
            g,
            snap,
            EntAuxCaps {
                is_trader,
                is_charge_barrier,
                has_inventoryitem_tag,
            },
        ));
    }

    // 2-Tier Engine-Native Entity Priority Sort: Tier 0 (threats/lights/hazards/loot/fuel/cookers)
    // before Tier 1 (background clutter), each sorted by ascending 3D distance then GUID,
    // followed by shared deterministic overflow correction (`<= 32` slots, moving `EntAuxCaps`
    // together with every selected entity in exact ascending candidate order).
    ranked_entities.sort_unstable_by_key(|(tier, d3_bits, g, _, _)| (*tier, *d3_bits, g.0));
    let chosen = ZeroCheatView::select_entity_slots(&ranked_entities, |(_, _, _, snap, aux)| {
        (
            snap,
            EntitySelectMeta {
                is_charge_barrier: aux.is_charge_barrier,
                has_inventoryitem_tag: aux.has_inventoryitem_tag,
            },
        )
    });

    let mut entities: Vec<ClientEntitySnap> = Vec::with_capacity(chosen.len());
    let mut ent_aux: Vec<EntAuxCaps> = Vec::with_capacity(chosen.len());
    let mut next_pick = chosen.into_iter().peekable();
    for (idx, (_, _, _, snap, aux)) in ranked_entities.into_iter().enumerate() {
        if next_pick.peek() == Some(&idx) {
            next_pick.next();
            entities.push(snap);
            ent_aux.push(aux);
        }
    }

    // -------------------------------------------------------------------------
    // 3. Compute exact 9-verb legal `NativeActionMasks`, 20u rays & fog-gated map state
    // -------------------------------------------------------------------------
    let mut masks = NativeActionMasks::default();

    let click_range_sq = MAX_CLICK_RANGE * MAX_CLICK_RANGE;
    if can_act {
        for (j, ent) in entities.iter().enumerate() {
            let dx = ent.x - player_pos.x;
            let dz = ent.z - player_pos.z;
            if dx * dx + dz * dz <= click_range_sq {
                if ent.primary_action.is_some() {
                    masks.world_primary_mask[j] = 1;
                }
                if ent.secondary_action.is_some() && ent.secondary_action != ent.primary_action {
                    masks.world_secondary_mask[j] = 1;
                }
            }
        }

        for (i, slot_opt) in inv_slots.iter().enumerate() {
            let Some(slot) = slot_opt.as_ref() else {
                continue;
            };
            let equip_blocked = if i < 3 {
                slot.prevent_unequipping
            } else {
                slot.equip_restricted
                    || slot
                        .equip_slot
                        .equipped_slot_index()
                        .is_some_and(|dst_idx| locked_equip_slots[dst_idx])
            };
            if !equip_blocked {
                if let Some(ref eq_act) = slot.equip_action {
                    masks.inv_equip_mask[i] = 1;
                    masks.inv_equip_actions[i] = Some(eq_act.clone());
                }
            }
            if let Some(ref u_act) = slot.use_action {
                masks.inv_use_mask[i] = 1;
                masks.inv_use_actions[i] = Some(u_act.clone());
            }
            if !slot.cannot_drop && !(i < 3 && slot.prevent_unequipping) {
                masks.inv_drop_mask[i] = 1;
            }
        }

        // `INV_APPLY_INV` legal pairs (`src != dst`): exact fuel-tag `ADDFUEL`/`ADDWETFUEL`
        // (`F-018`) on Build 768999 quantized `dst_it.pct < 1.0` (`F-005`), `REPAIR`, and `SEW`.
        // Held-to-held `COMBINESTACK` is omitted (`F-019`).
        for src in 0..NATIVE_V1_MAX_INV_SLOTS {
            let Some(src_it) = inv_slots[src].as_ref() else {
                continue;
            };
            for dst in 0..NATIVE_V1_MAX_INV_SLOTS {
                if src == dst {
                    continue;
                }
                let Some(dst_it) = inv_slots[dst].as_ref() else {
                    continue;
                };

                let action: Option<&'static str> = if (0.0..1.0).contains(&dst_it.pct) {
                    if let Some(fuel_act) = src_it.fuel_action_for_tags(&dst_it.accepts_fuel_tags) {
                        Some(fuel_act)
                    } else if (player_is_riding || !player_is_heavy_lifting)
                        && dst_it.is_repairable
                        && src_it.can_repair_target_tags(&dst_it.repair_target_tags)
                    {
                        Some("REPAIR")
                    } else if src_it.can_sew && dst_it.is_sewable {
                        Some("SEW")
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(act) = action {
                    masks.inv_apply_inv_mask[src * NATIVE_V1_MAX_INV_SLOTS + dst] = 1;
                    masks
                        .inv_apply_inv_actions
                        .insert((src as u8, dst as u8), act.to_owned());
                }
            }
        }

        // `INV_APPLY_WORLD` legal pairs (`src_inv × dst_ent`): exact replicated fuel-tag
        // `ADDFUEL`/`ADDWETFUEL` (`F-018`, ZERO unreplicated ground `fuel_pct` reads!), COOK,
        // STORE (stowed `src >= 3` only), GIVE.
        for src in 0..NATIVE_V1_MAX_INV_SLOTS {
            let Some(src_it) = inv_slots[src].as_ref() else {
                continue;
            };
            let src_equipped = src < 3
                || matches!(
                    src_it.slot_kind,
                    InvSlotKind::Hands | InvSlotKind::Head | InvSlotKind::Body
                );
            for (j, ent) in entities.iter().enumerate() {
                let dx = ent.x - player_pos.x;
                let dz = ent.z - player_pos.z;
                if dx * dx + dz * dz > click_range_sq {
                    continue;
                }
                let action: Option<&'static str> =
                    if let Some(fuel_act) = src_it.fuel_action_for_tags(&ent.accepts_fuel_tags) {
                        Some(fuel_act)
                    } else if src_it.can_cook_item && ent.is_cooker_or_fire {
                        Some("COOK")
                    } else if !player_is_riding
                        && !player_is_heavy_lifting
                        && src_it.can_repair_target_tags(&ent.repair_target_tags)
                    {
                        Some("REPAIR")
                    } else if !player_is_riding && src_it.can_sew && ent.is_sewable {
                        Some("SEW")
                    } else if !src_equipped && ent.is_container {
                        Some("STORE")
                    } else if ent_aux[j].is_trader {
                        Some("GIVE")
                    } else {
                        None
                    };
                if let Some(act) = action {
                    masks.inv_apply_world_mask[src * NATIVE_V1_MAX_ENT_SLOTS + j] = 1;
                    masks
                        .inv_apply_world_actions
                        .insert((src as u8, j as u8), act.to_owned());
                }
            }
        }

        for (r, rec) in recipes.iter().enumerate() {
            if rec.can_build {
                masks.craft_mask[r] = 1;
            }
        }
    }

    let clr8 = ZeroCheatView::compute_clr8(&st.map, player_pos.x, player_pos.z, &local_obstacles);
    // F-004 & F-023: Unified light8 predicate shared identically across bridge, pool, and spec:
    // `is_lit = !inked && (has_nightvision || light > 0.0)` (no unconditional ghost dark sight!).
    let light8 = ZeroCheatView::compute_light8_with_vision(
        &st.lights,
        player_pos.x,
        player_pos.z,
        player_has_nightvision,
        player_inked,
    );
    let web8 = ZeroCheatView::compute_web8(
        &st.map,
        &st.creep,
        player_pos.x,
        player_pos.z,
        &hazard_circles,
    );

    // Strictly fog-gated revealed tiles + witnessed POIs (for MapOracle compatibility).
    let revealed_tiles = if include_fog_tiles {
        ZeroCheatView::collect_fog_gated_map_state(&st.map, &st.roads, &st.map_explorer, &[]).0
    } else {
        Vec::new()
    };
    if let Some(mem) = poi_memory.as_deref() {
        for (tx, ty, pf) in &mem.static_pois {
            if st
                .map_explorer
                .is_tile_seeable(i32::from(*tx), i32::from(*ty))
            {
                witnessed_poi_set.insert((*tx, *ty, pf.clone()));
            }
        }
    }
    let witnessed_pois: Vec<ClientWitnessedPoi> = witnessed_poi_set
        .into_iter()
        .map(|(tx, ty, prefab)| ClientWitnessedPoi { tx, ty, prefab })
        .collect();

    // F-050: Shared vis_radius calculation across bridge, pool & spec (inked -> 0.0, storm -> <= 5.0).
    let vis_radius = ZeroCheatView::compute_vis_radius(
        player_inked,
        player_in_storm_without_vision,
        player_has_nightvision,
        player_in_light,
        player_light_val,
    );

    let player = ClientPlayerSnap {
        guid: player_guid,
        x: player_pos.x,
        z: player_pos.z,
        vx: player_vel.x,
        vz: player_vel.z,
        rot_deg: player_rot_deg,
        hp: lua_batch.raw_get::<f64>("hp")? as f32,
        hp_max: lua_batch.raw_get::<f64>("hp_max")? as f32,
        hunger: lua_batch.raw_get::<f64>("hunger")? as f32,
        hunger_max: lua_batch.raw_get::<f64>("hunger_max")? as f32,
        sanity: lua_batch.raw_get::<f64>("sanity")? as f32,
        sanity_max: lua_batch.raw_get::<f64>("sanity_max")? as f32,
        wet_pct: lua_batch.raw_get::<f64>("wet_pct")? as f32,
        temperature: lua_batch.raw_get::<f64>("temp")? as f32,
        alive,
        is_ghost: player_is_ghost,
        moving: player_moving,
        busy: player_busy,
        attacking: player_attacking,
        electrocuted: player_electrocuted,
        frozen: player_frozen,
        on_web: player_on_web,
        on_road: player_on_road,
        fire_dmg: player_fire_dmg,
        has_active_item: lua_batch.raw_get::<bool>("has_active_item")?,
        free_main_slots: lua_batch.raw_get::<u8>("free_main")?,
        free_overflow_slots: lua_batch.raw_get::<u8>("free_overflow")?,
        has_overflow_container: lua_batch.raw_get::<bool>("has_overflow")?,
        in_light: player_in_light,
        light_val: player_light_val,
        vis_radius,
        darkness_ticks,
        has_nightvision: player_has_nightvision,
        inked: player_inked,
        in_storm_without_vision: player_in_storm_without_vision,
        is_riding: player_is_riding,
        is_heavy_lifting: player_is_heavy_lifting,
        has_torch_toss: player_has_torch_toss,
        task,
    };
    masks.apply_player_state_gates(&player);
    masks.recompute_verb_mask();

    let env = ClientWorldEnv {
        is_day: lua_batch.raw_get::<bool>("is_day")?,
        is_dusk: lua_batch.raw_get::<bool>("is_dusk")?,
        is_night: lua_batch.raw_get::<bool>("is_night")?,
        time_in_phase: lua_batch.raw_get::<f64>("time_in_phase")? as f32,
        cycles: lua_batch.raw_get::<u32>("cycles")?,
        is_caves,
        season_index: lua_batch.raw_get::<u8>("season_idx")?,
        is_raining: lua_batch.raw_get::<bool>("is_raining")?,
        clr8,
        light8,
        web8,
    };

    let mut view = ZeroCheatView {
        tick,
        player,
        env,
        inv: inv_slots,
        entities,
        recipes,
        masks,
        revealed_tiles,
        witnessed_pois,
        local_obstacles,
    };
    // F-059: Apply pending classified inventory/overflow busy state strictly as a post-selection
    // overlay AFTER ranking & truncating top-24 recipes so slot identities & order stay stable!
    view.apply_client_pending_inventory_gate(builder_busy);
    Ok(view)
}

/// Converts a typed, GUID-addressed [`ClientRpc`] into its exact 1:1 authoritative
/// `dst_sim::SimRpc` command (ZERO `SimRpc::EvalLua` string hacks!).
pub fn client_rpc_to_sim_rpc(rpc: &ClientRpc) -> SimRpc {
    match rpc {
        ClientRpc::DirectWalking { dx, dz } => SimRpc::DirectWalking { dx: *dx, dz: *dz },
        ClientRpc::StopWalking => SimRpc::StopWalking,
        ClientRpc::LeftClick {
            action,
            x,
            z,
            target,
        } => SimRpc::LeftClick {
            action_name: action.clone(),
            x: *x,
            z: *z,
            target: *target,
        },
        ClientRpc::RightClick {
            action,
            x,
            z,
            target,
        } => SimRpc::RightClick {
            action_name: action.clone(),
            x: *x,
            z: *z,
            target: *target,
        },
        ClientRpc::UseItemFromInvTile { action, item_guid } => SimRpc::UseItemFromInvTile {
            action_name: action.clone(),
            item: *item_guid,
        },
        ClientRpc::DropItemFromInvTile { item_guid, single } => SimRpc::DropItemFromInvTile {
            item: *item_guid,
            single: *single,
        },
        ClientRpc::ControllerUseItemOnItemFromInvTile {
            action,
            dst_guid,
            src_guid,
        } => SimRpc::ControllerUseItemOnItemFromInvTile {
            action_name: action.clone(),
            item: *dst_guid,
            active_item: *src_guid,
        },
        ClientRpc::ControllerUseItemOnSceneFromInvTile {
            action,
            src_guid,
            target_guid,
        } => SimRpc::ControllerUseItemOnSceneFromInvTile {
            action_name: action.clone(),
            item: *src_guid,
            target: *target_guid,
        },
        ClientRpc::MakeRecipeFromMenu { recipe } => SimRpc::MakeRecipeFromMenu {
            recipe_name: recipe.clone(),
        },
    }
}

/// Immediately dispatches a due [`ClientRpc`] onto `sim` via its exact typed `dst_sim::SimRpc`.
pub fn dispatch_client_rpc(sim: &mut Simulation, rpc: &ClientRpc) -> Result<(), RlError> {
    let sim_rpc = client_rpc_to_sim_rpc(rpc);
    sim.dispatch_rpc_now(&sim_rpc)
        .map_err(|e| RlError::Sim(e.to_string()))
}

/// Advance the client darkness counter on each 30 Hz tick, including ticks between decisions.
pub fn update_darkness_ticks(sim: &Simulation, player_guid: Guid, previous: u32) -> u32 {
    let st = sim.host().state().borrow();
    let lit = st
        .lights
        .watcher(player_guid)
        .map(|w| w.in_light)
        .unwrap_or_else(|| {
            st.lights
                .get_light_at_point(st.entities.world_position(player_guid))
                > NATIVE_V1_LIGHT_CUTOFF
        });
    if lit {
        0
    } else {
        previous.saturating_add(1)
    }
}

pub(crate) fn frame_extras(
    view: &ZeroCheatView,
    action: NativeAction,
) -> Result<dst_sim::replay_bridge::FrameReplayExtras, RlError> {
    use crate::NativeVerb;
    let verb =
        NativeVerb::from_u8(action.verb).ok_or_else(|| RlError::Policy("invalid verb".into()))?;
    let (move_dx, move_dz) = crate::latency::move_dir_to_vec(action.move_dir);
    let target_guid = match verb {
        NativeVerb::WorldPrimary | NativeVerb::WorldSecondary => {
            view.entities.get(action.arg1 as usize)
        }
        NativeVerb::InvApplyWorld => view.entities.get(action.arg2 as usize),
        _ => None,
    }
    .map(|e| e.guid);
    let verb_mask = view
        .masks
        .verb_mask
        .iter()
        .enumerate()
        .fold(0, |bits, (i, &b)| bits | ((b as u64) << i));
    Ok(dst_sim::replay_bridge::FrameReplayExtras {
        rl_step: Some(dst_replay::RlStepSnap {
            move_dir: action.move_dir,
            move_dx,
            move_dz,
            verb_id: action.verb.into(),
            verb_name: verb.name().into(),
            target_guid,
            verb_mask,
            ..Default::default()
        }),
        ent_slots: view
            .entities
            .iter()
            .take(crate::NATIVE_V1_MAX_ENT_SLOTS)
            .enumerate()
            .map(|(i, e)| (e.guid.0, i as u8))
            .collect(),
        ..Default::default()
    })
}

pub(crate) fn decision(
    queue: &RpcDelayQueue,
    step: u32,
    tick: u64,
    view: &ZeroCheatView,
    action: NativeAction,
) -> serde_json::Value {
    use crate::zero_cheat::*;
    use serde_json::{json, Value};
    let NativeV1Encoded { obs, ids, masks } = view.encode_native_v1();
    let offsets = [
        NATIVE_V1_MASK_WORLD_PRIMARY_OFFSET,
        NATIVE_V1_MASK_WORLD_SECONDARY_OFFSET,
        NATIVE_V1_MASK_INV_EQUIP_OFFSET,
        NATIVE_V1_MASK_INV_USE_OFFSET,
        NATIVE_V1_MASK_INV_DROP_OFFSET,
        NATIVE_V1_MASK_INV_APPLY_INV_OFFSET,
        NATIVE_V1_MASK_INV_APPLY_WORLD_OFFSET,
        NATIVE_V1_MASK_CRAFT_OFFSET,
        NATIVE_V1_FLAT_MASK_DIM,
    ];
    let mut slots = serde_json::Map::new();
    let moves = &masks[NATIVE_V1_MASK_MOVE_OFFSET..NATIVE_V1_MASK_VERB_OFFSET];
    let mut counts = vec![moves.iter().filter(|&&b| b == 1).count()];
    for (i, bounds) in offsets.windows(2).enumerate() {
        let verb = crate::NativeVerb::from_u8(i as u8 + 1).unwrap();
        let pair = matches!(
            verb,
            crate::NativeVerb::InvApplyInv | crate::NativeVerb::InvApplyWorld
        );
        let args: Vec<_> = masks[bounds[0]..bounds[1]]
            .iter()
            .enumerate()
            .filter(|(_, b)| **b == 1)
            .map(|(k, _)| {
                if pair {
                    json!([k / 32, k % 32])
                } else {
                    json!(k)
                }
            })
            .collect();
        counts.push(args.len());
        slots.insert(verb.name().into(), Value::Array(args));
    }
    let legal = json!({
        "move_mask":moves, "verb_mask":&masks[NATIVE_V1_MASK_VERB_OFFSET..offsets[0]],
        "legal_counts":counts,
    });
    let vision = json!({
        "in_light":obs[25] != 0.0, "light_val":obs[26]*2.0,
        "vis_radius":obs[27]*20.0, "darkness_ticks":(obs[28]*30.0).round_ties_even() as u32,
        "has_nightvision":obs[29] != 0.0,
    });
    let task = json!({
        "mode":obs[41..46].iter().position(|&b| b != 0.0).unwrap_or(0),
        "waypoint_active":obs[46] != 0.0, "dx":obs[47]*32.0, "dz":obs[48]*32.0,
        "dist":obs[49]*32.0,
    });
    let ray_off = NATIVE_V1_SELF_DIM - 24;
    let rays = json!({
        "clr8": &obs[ray_off..ray_off + 8],
        "light8": &obs[ray_off + 8..ray_off + 16],
        "web8": &obs[ray_off + 16..ray_off + 24],
    });
    let pending_inv_gate = queue.has_pending_inventory_rpc();
    let recipes: Vec<_> = obs[NATIVE_V1_OBS_REC_OFFSET..]
        .as_chunks::<NATIVE_V1_REC_FEAT_DIM>()
        .0
        .iter()
        .enumerate()
        .filter(|(_, r)| r[0] != 0.0)
        .map(|(i, r)| {
            let hash = ids[NATIVE_V1_ID_REC_NAME_OFFSET + i];
            json!({
                "slot":i, "prefab":view.recipes[i].name, "name":format!("{hash:08x}"), "name_hash":hash,
                "pending_inv_gate":pending_inv_gate,
                "can_build":r[1] != 0.0, "knows":r[2] != 0.0,
                "num_ingredients_norm":r[3], "categories":&r[4..],
            })
        })
        .collect();
    let entities: Vec<_> = obs[NATIVE_V1_OBS_ENT_OFFSET..NATIVE_V1_OBS_REC_OFFSET]
            .as_chunks::<NATIVE_V1_ENT_FEAT_DIM>().0.iter().enumerate()
            .filter(|(_, e)| e[0] != 0.0).map(|(i,e)| json!({
                "slot":i, "guid":view.entities[i].guid.0, "prefab_hash":ids[NATIVE_V1_ID_ENT_PREFAB_OFFSET+i],
                "anim_hash":ids[NATIVE_V1_ID_ENT_ANIM_OFFSET+i],
                "dx":e[1]*32.0, "dz":e[2]*32.0, "dist":e[3]*32.0,
                "cos_rot":e[6], "sin_rot":e[7], "anim_frame":(e[9]*30.0).round_ties_even() as u32,
                "is_aggroed":e[14] != 0.0, "effect_radius":e[27]*10.0, "is_hazard_or_web":e[29] != 0.0,
                "is_designated_target":e[32] != 0.0,
            })).collect();

    let pending: Vec<_> = queue.pending().map(|q| {
        let eta = q.deliver_tick.saturating_sub(tick);
        json!({
            "rpc":q.rpc.rpc_name(), "deliver_tick":q.deliver_tick,
            "eta_ticks":eta, "eta_ms":eta as f64 * 1000.0/30.0,
        })
    }).collect();
    let mut row = json!({
        "type":"step", "tick":tick, "step":step, "action":action, "task":task, "rays":rays,
        "vision":vision, "masks":legal, "recipes":recipes, "entities_obs":entities,
        "obs_x":view.player.x, "obs_z":view.player.z,
        "in_storm_without_vision":view.player.in_storm_without_vision,
        "pending_rpcs":pending,
    });
    // The viewer also reads flattened scalar fields for its time series.
    for key in ["action", "rays", "vision", "masks"] {
        let fields = row[key].as_object().unwrap().clone();
        row.as_object_mut().unwrap().extend(fields);
    }
    row["masks"]["arg_slots"] = Value::Object(slots);
    row
}

/// Compact Telemetry v2 decision record:
/// - No duplicate top-level copies of `action`/`rays`/`vision`/`masks` (the viewer hydrates them).
/// - Delta-encodes `recipes` (emitted on step 0 and whenever the recipe table changes).
/// - Keeps `entities_obs` compact for the viewer inspector without duplicating `.dstreplay` kinematics.
pub(crate) fn decision_v2(
    queue: &RpcDelayQueue,
    step: u32,
    tick: u64,
    view: &ZeroCheatView,
    action: NativeAction,
    prev_recipes: &mut Option<serde_json::Value>,
) -> serde_json::Value {
    use crate::zero_cheat::*;
    use serde_json::{json, Value};
    let NativeV1Encoded { obs, ids, masks } = view.encode_native_v1();
    let offsets = [
        NATIVE_V1_MASK_WORLD_PRIMARY_OFFSET,
        NATIVE_V1_MASK_WORLD_SECONDARY_OFFSET,
        NATIVE_V1_MASK_INV_EQUIP_OFFSET,
        NATIVE_V1_MASK_INV_USE_OFFSET,
        NATIVE_V1_MASK_INV_DROP_OFFSET,
        NATIVE_V1_MASK_INV_APPLY_INV_OFFSET,
        NATIVE_V1_MASK_INV_APPLY_WORLD_OFFSET,
        NATIVE_V1_MASK_CRAFT_OFFSET,
        NATIVE_V1_FLAT_MASK_DIM,
    ];
    let mut slots = serde_json::Map::new();
    let moves = &masks[NATIVE_V1_MASK_MOVE_OFFSET..NATIVE_V1_MASK_VERB_OFFSET];
    let mut counts = vec![moves.iter().filter(|&&b| b == 1).count()];
    for (i, bounds) in offsets.windows(2).enumerate() {
        let verb = crate::NativeVerb::from_u8(i as u8 + 1).unwrap();
        let pair = matches!(
            verb,
            crate::NativeVerb::InvApplyInv | crate::NativeVerb::InvApplyWorld
        );
        let args: Vec<_> = masks[bounds[0]..bounds[1]]
            .iter()
            .enumerate()
            .filter(|(_, b)| **b == 1)
            .map(|(k, _)| {
                if pair {
                    json!([k / 32, k % 32])
                } else {
                    json!(k)
                }
            })
            .collect();
        counts.push(args.len());
        slots.insert(verb.name().into(), Value::Array(args));
    }
    let legal = json!({
        "move_mask": moves,
        "verb_mask": &masks[NATIVE_V1_MASK_VERB_OFFSET..offsets[0]],
        "legal_counts": counts,
        "arg_slots": Value::Object(slots),
    });
    let vision = json!({
        "in_light": obs[25] != 0.0,
        "light_val": obs[26] * 2.0,
        "vis_radius": obs[27] * 20.0,
        "darkness_ticks": (obs[28] * 30.0).round_ties_even() as u32,
        "has_nightvision": obs[29] != 0.0,
    });
    let task = json!({
        "mode": obs[41..46].iter().position(|&b| b != 0.0).unwrap_or(0),
        "waypoint_active": obs[46] != 0.0,
        "dx": obs[47] * 32.0,
        "dz": obs[48] * 32.0,
        "dist": obs[49] * 32.0,
    });
    let ray_off = NATIVE_V1_SELF_DIM - 24;
    let rays = json!({
        "clr8": &obs[ray_off..ray_off + 8],
        "light8": &obs[ray_off + 8..ray_off + 16],
        "web8": &obs[ray_off + 16..ray_off + 24],
    });
    let pending_inv_gate = queue.has_pending_inventory_rpc();
    let recipes_vec: Vec<_> = obs[NATIVE_V1_OBS_REC_OFFSET..]
        .as_chunks::<NATIVE_V1_REC_FEAT_DIM>()
        .0
        .iter()
        .enumerate()
        .filter(|(_, r)| r[0] != 0.0)
        .map(|(i, r)| {
            let hash = ids[NATIVE_V1_ID_REC_NAME_OFFSET + i];
            json!({
                "slot": i,
                "prefab": view.recipes[i].name,
                "name": format!("{hash:08x}"),
                "name_hash": hash,
                "pending_inv_gate": pending_inv_gate,
                "can_build": r[1] != 0.0,
                "knows": r[2] != 0.0,
                "num_ingredients_norm": r[3],
                "categories": &r[4..],
            })
        })
        .collect();
    let recipes_val = Value::Array(recipes_vec);
    let entities: Vec<_> = obs[NATIVE_V1_OBS_ENT_OFFSET..NATIVE_V1_OBS_REC_OFFSET]
        .as_chunks::<NATIVE_V1_ENT_FEAT_DIM>()
        .0
        .iter()
        .enumerate()
        .filter(|(_, e)| e[0] != 0.0)
        .map(|(i, e)| {
            let ent = &view.entities[i];
            let can_p_or_s = masks[NATIVE_V1_MASK_WORLD_PRIMARY_OFFSET + i] == 1
                || masks[NATIVE_V1_MASK_WORLD_SECONDARY_OFFSET + i] == 1;
            let round2 = |x: f32| (f64::from(x) * 100.0).round() / 100.0;
            json!({
                "slot": i,
                "guid": ent.guid.0,
                "prefab": ent.prefab,
                "dist": round2(e[3] * 32.0),
                "is_designated_target": e[32] != 0.0,
                "is_hostile": ent.is_hostile,
                "is_aggroed": e[14] != 0.0,
                "effect_radius": round2(e[27] * 10.0),
                "can_primary_or_secondary": can_p_or_s,
            })
        })
        .collect();

    let pending: Vec<_> = queue
        .pending()
        .map(|q| {
            let eta = q.deliver_tick.saturating_sub(tick);
            json!({
                "rpc": q.rpc.rpc_name(),
                "deliver_tick": q.deliver_tick,
                "eta_ticks": eta,
                "eta_ms": eta as f64 * 1000.0 / 30.0,
            })
        })
        .collect();
    let mut row = json!({
        "type": "step",
        "tick": tick,
        "step": step,
        "action": action,
        "task": task,
        "rays": rays,
        "vision": vision,
        "masks": legal,
        "entities_obs": entities,
        "obs_x": view.player.x,
        "obs_z": view.player.z,
        "in_storm_without_vision": view.player.in_storm_without_vision,
        "pending_rpcs": pending,
    });
    if step == 0 || prev_recipes.as_ref() != Some(&recipes_val) {
        row["recipes"] = recipes_val.clone();
        *prev_recipes = Some(recipes_val);
    }
    row
}

pub(crate) fn recording_id(seed: u64) -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let time = std::time::UNIX_EPOCH
        .elapsed()
        .unwrap_or_default()
        .as_nanos();
    format!(
        "{time}-{}-{}-{seed}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    )
}

/// Optional native-v1 decision stream. The actor receives only the delayed
/// client view. The score and RPC timings are collected for the viewer.
struct TrialTelemetry {
    stage: StagedReplay,
    writer: std::io::BufWriter<std::fs::File>,
    score: crate::real_lua_env::TrialScore,
    total: f64,
}

impl TrialTelemetry {
    fn start(
        world: &StagedTrialWorld,
        recording_id: Option<&str>,
        latency: LatencyConfig,
        seed: u64,
        ticks_per_step: u64,
    ) -> Result<Option<Self>, RlError> {
        use serde_json::json;
        let Some(scenario) = world.telemetry else {
            return Ok(None);
        };
        let replay = world
            .replay_dest()
            .ok_or_else(|| RlError::InvalidArg("telemetry requires a replay".into()))?;
        let stage =
            StagedReplay::create(replay.with_extension("rl.jsonl"), &[("--replay", replay)])?;
        let file = std::fs::File::create_new(stage.staged_path())
            .map_err(|e| RlError::io(stage.staged_path(), e))?;
        let mut out = Self {
            writer: std::io::BufWriter::new(file),
            score: crate::real_lua_env::TrialScore::new(world.sim(), world.player_guid())?,
            stage,
            total: 0.0,
        };
        out.line(&json!({
            "type":"header", "recording_id":recording_id, "schema":"dst_native_v1_telemetry", "version":1,
            "tick_rate_hz":30, "ticks_per_step":ticks_per_step,
            "scenario":scenario.id(), "seed":seed, "checkpoint_step":null,
            "rtt_ms":latency.rtt_mean_ms, "obs_delay_ticks":latency.obs_delay_ticks,
            "policy_kind":"deterministic", "value_baseline":0.0,
        }))?;
        Ok(Some(out))
    }

    fn line(&mut self, row: &serde_json::Value) -> Result<(), RlError> {
        use std::io::Write;
        serde_json::to_writer(&mut self.writer, row)?;
        self.writer
            .write_all(b"\n")
            .map_err(|e| RlError::io(self.stage.staged_path(), e))
    }

    fn transition(
        &mut self,
        mut row: serde_json::Value,
        mode: TaskMode,
        timeout: bool,
    ) -> Result<(), RlError> {
        use serde_json::json;
        let reward = self.score.step(mode, timeout)?;
        self.total += f64::from(reward);
        if !self.total.is_finite() {
            return Err(RlError::Sim("non-finite telemetry reward".into()));
        }
        // A deterministic baseline has a one-hot policy, log p = 0, entropy
        // zero and no trained value estimate. Use the declared zero baseline.
        let one_hot = |value: &serde_json::Value| {
            let chosen = value.as_u64().unwrap() as usize;
            std::array::from_fn::<_, 9, _>(|i| if i == chosen { 1.0 } else { 0.0 })
        };
        row["policy"] = json!({
            "reward":reward, "cum_reward":self.total, "value":0.0, "entropy":0.0, "log_prob":0.0,
            "move_probs":one_hot(&row["move_dir"]), "verb_probs":one_hot(&row["verb"]),
        });
        for key in ["reward", "cum_reward", "value", "entropy"] {
            row[key] = row["policy"][key].clone();
        }
        self.line(&row)
    }

    fn finish(mut self) -> Result<StagedReplay, RlError> {
        use std::io::Write;
        self.writer
            .flush()
            .map_err(|e| RlError::io(self.stage.staged_path(), e))?;
        Ok(self.stage)
    }
}

/// Runs a zero-cheat **DST Native RL v1** rollout on an owned [`StagedTrialWorld`] using a
/// caller-supplied policy closure `FnMut(&ZeroCheatView) -> NativeAction`, Lag-Comp-OFF FIFO
/// [`RpcDelayQueue`] + [`ObsDelayRing`], optional [`TaskConditioning`], and atomic no-clobber
/// publishing of the bound replay (`F-001`, `F-042`).
#[allow(clippy::too_many_arguments)]
pub fn run_native_sim_trial<F>(
    mut world: StagedTrialWorld,
    latency: LatencyConfig,
    seed: u64,
    steps: u32,
    ticks_per_step: u64,
    task: TaskConditioning,
    mut policy_fn: F,
) -> Result<NativeSimTrialSummary, RlError>
where
    F: FnMut(&ZeroCheatView) -> NativeAction,
{
    let ticks_per_step = ticks_per_step.max(1);
    if world.telemetry.is_some() && steps == 0 {
        return Err(RlError::InvalidArg(
            "telemetry requires at least one decision".into(),
        ));
    }
    let id = world.replay_dest().map(|_| recording_id(seed));
    if let Some(id) = &id {
        world.sim.set_recording_id(id.clone())?;
    }
    let mut telemetry =
        TrialTelemetry::start(&world, id.as_deref(), latency, seed, ticks_per_step)?;
    let player_guid = world.player_guid;
    let sim = &mut world.sim;
    sim.set_player_guid(Some(player_guid));

    let mut darkness_ticks = 0u32;
    let init_view = extract_native_actor_view(sim, player_guid, darkness_ticks, task)?;
    let player_start_hp = init_view.player.hp;
    let player_start_pos = [init_view.player.x, init_view.player.z];
    let visible_entities_start = init_view.entities.len();

    let mut rpc_queue = RpcDelayQueue::new(latency, seed);
    let mut obs_ring = ObsDelayRing::new(latency.obs_delay_ticks);
    let delayed = latency.obs_delay_ticks > 0;
    let mut latest_live_view = init_view;
    let mut rpcs_enqueued = 0usize;
    let mut rpcs_delivered = 0usize;
    let mut ticks_run = 0u64;
    let mut steps_run = 0u32;
    let mut lat_sum_ms = 0.0f64;
    let mut due_buf = Vec::new();

    for _ in 0..steps {
        let cur_tick = sim.tick();
        let mut obs =
            std::borrow::Cow::Borrowed(obs_ring.read_at(cur_tick).unwrap_or(&latest_live_view));
        // F-007 (R5): Apply current client-local pending inventory/craft RPC gating AFTER
        // popping from `ObsDelayRing`, keeping `rec.can_build`, `craft_mask`, and `verb_mask[8]`
        // synchronized under both 0-tick and nonzero observation delay!
        if rpc_queue.has_pending_inventory_rpc() {
            obs.to_mut().apply_client_pending_inventory_gate(true);
        }

        let t0 = Instant::now();
        let action = policy_fn(&obs);
        lat_sum_ms += t0.elapsed().as_secs_f64() * 1000.0;
        steps_run += 1;

        let rpcs = translate_native_action(&action, &obs)?;
        let row = telemetry.as_ref().map(|_| {
            let mut row = decision(&rpc_queue, steps_run - 1, cur_tick, &obs, action);
            // `sim.step_tick()` writes frames at `cur_tick + 1 ..= cur_tick + ticks_per_step`.
            // Align telemetry timestamps with the first recorded frame of each decision interval
            // while preserving the actual decision tick `cur_tick` for RPC ETAs & obs delay lookup.
            row["decision_tick"] = serde_json::json!(cur_tick);
            row["tick"] = serde_json::json!(cur_tick + 1);
            row
        });
        let step_extras = if world.staged_replay.is_some() {
            Some(frame_extras(&obs, action)?)
        } else {
            None
        };
        for rpc in rpcs {
            rpc_queue.enqueue(cur_tick, rpc);
            rpcs_enqueued += 1;
        }

        for sub_tick in 1..=ticks_per_step {
            if let Some(extras) = &step_extras {
                if sub_tick == 1 {
                    sim.set_next_frame_extras(extras.clone());
                } else {
                    sim.set_next_frame_extras(dst_sim::replay_bridge::FrameReplayExtras {
                        ent_slots: extras.ent_slots.clone(),
                        ..Default::default()
                    });
                }
            }
            let t = sim.tick();
            due_buf.clear();
            rpc_queue.drain_due(t, &mut due_buf);
            for queued in due_buf.drain(..) {
                dispatch_client_rpc(sim, &queued.rpc)?;
                rpcs_delivered += 1;
            }
            sim.step_tick().map_err(|e| RlError::Sim(e.to_string()))?;
            ticks_run += 1;

            darkness_ticks = update_darkness_ticks(sim, player_guid, darkness_ticks);
            if let Some(t) = &mut telemetry {
                if darkness_ticks > 0 && !latest_live_view.player.has_nightvision {
                    t.score.dark_tick();
                }
            }
            if delayed || sub_tick == ticks_per_step {
                // Positive delays can select any prior 30 Hz tick, including odd ticks.
                // The latest live snapshot stays outside the ring until it becomes history.
                if delayed {
                    obs_ring.push(t, latest_live_view);
                }
                latest_live_view =
                    extract_native_actor_view(sim, player_guid, darkness_ticks, task)?;
            }
        }

        if let (Some(t), Some(row)) = (&mut telemetry, row) {
            t.transition(row, task.mode, steps_run == steps)?;
        }
        if !latest_live_view.player.alive || latest_live_view.player.is_ghost {
            break;
        }
    }

    let end_view = latest_live_view;
    sim.finish_replay()
        .map_err(|e| RlError::Sim(e.to_string()))?;
    let sidecar = telemetry.map(TrialTelemetry::finish).transpose()?;
    if let Some(side) = &sidecar {
        check_replay_destination_no_clobber(side.dest_path(), &[])?;
    }
    if let Some(stage) = &world.staged_replay {
        check_replay_destination_no_clobber(stage.dest_path(), &[])?;
    }
    // Publish the gallery-visible replay last so readers can load its sidecar immediately.
    if let Some(sidecar) = sidecar {
        sidecar.publish()?;
    }
    let replay_path = world.staged_replay.map(StagedReplay::publish).transpose()?;

    Ok(NativeSimTrialSummary {
        schema_version: NATIVE_V1_SCHEMA_VERSION.to_owned(),
        steps_run,
        ticks_run,
        rpcs_enqueued,
        rpcs_delivered,
        player_start_hp,
        player_end_hp: end_view.player.hp,
        player_start_pos,
        player_end_pos: [end_view.player.x, end_view.player.z],
        player_alive: end_view.player.alive && !end_view.player.is_ghost,
        visible_entities_start,
        visible_entities_end: end_view.entities.len(),
        mean_policy_ms: if steps_run > 0 {
            lat_sum_ms / f64::from(steps_run)
        } else {
            0.0
        },
        replay_path,
    })
}

/// Drives Wilson through an owned [`StagedTrialWorld`] Overworld or Caves shard using strictly
/// fog-gated [`MapOracle`] frontier predictions (`LuaMobileUNetOracle` / `HttpMapUNetOracle` /
/// `HeuristicFrontierOracle`), steering solely via [`ClientRpc::DirectWalking`] through the
/// Lag-Comp-OFF [`RpcDelayQueue`] and atomically publishing any bound replay (`F-001`, `F-042`).
#[allow(clippy::too_many_arguments)]
pub fn run_mapunet_sim_trial(
    mut world: StagedTrialWorld,
    oracle: &mut dyn MapOracle,
    target: &str,
    latency: LatencyConfig,
    seed: u64,
    steps: u32,
    ticks_per_step: u64,
    replan_every_steps: u32,
) -> Result<MapUNetSimSummary, RlError> {
    let player_guid = world.player_guid;
    let sim = &mut world.sim;
    sim.set_player_guid(Some(player_guid));
    let ticks_per_step = ticks_per_step.max(1);
    let replan_every = replan_every_steps.max(1);
    let shard = sim.world_summary().shard;

    let (map_w, map_h) = {
        let st = sim.host().state().borrow();
        (st.map.width, st.map.height)
    };

    // Step 1 initial tick so `MapExplorer::reveal_area(spawn, 30.0)` populates Wilson's spawn vision.
    sim.step_tick().map_err(|e| RlError::Sim(e.to_string()))?;

    let mut poi_memory = WitnessedPoiMemory::default();
    let init_view = extract_native_zero_cheat_view(
        sim,
        player_guid,
        Some(&mut poi_memory),
        0,
        TaskConditioning::default(),
    )?;
    let revealed_tiles_start = init_view.revealed_tiles.len();
    let player_start_pos = [init_view.player.x, init_view.player.z];

    let mut rpc_queue = RpcDelayQueue::new(latency, seed);
    let mut obs_ring = ObsDelayRing::new(latency.obs_delay_ticks);
    obs_ring.push(sim.tick(), init_view.clone());
    let mut latest_live_view = init_view;
    let mut visited_branches: Vec<VisitedBranch> = Vec::new();
    let mut last_backend = String::new();
    let mut last_shard = String::new();
    let mut last_top_frontier: Option<[f32; 2]> = None;
    let mut walking_to_frontier = false;
    let mut oracle_queries = 0u32;
    let mut ticks_run = 1u64;
    let mut due_buf = Vec::new();

    for step in 0..steps {
        let cur_tick = sim.tick();
        let obs = obs_ring
            .read_at(cur_tick)
            .cloned()
            .unwrap_or_else(|| latest_live_view.clone());
        if step % replan_every == 0 || last_top_frontier.is_none() {
            let req = MapPredictRequest::from_delayed_view(
                shard,
                map_w,
                map_h,
                &obs,
                vec![target.to_owned()],
            )
            .with_visited_branches(visited_branches.clone())
            .with_top_k(5);
            let resp = oracle.predict(&req)?;
            oracle_queries += 1;
            last_backend = resp.backend.clone();
            last_shard = resp.shard.clone();
            let pred = resp.predictions.get(target).ok_or_else(|| {
                RlError::MapOracle(format!(
                    "oracle response missing requested target '{target}'"
                ))
            })?;
            last_top_frontier = if let Some(best) = pred.ranked_frontiers.first() {
                Some([best.x, best.z])
            } else {
                pred.peaks.first().map(|peak| [peak.x, peak.z])
            };
        }

        if let Some([fx, fz]) = last_top_frontier {
            let dx = fx - obs.player.x;
            let dz = fz - obs.player.z;
            let dist = dx.hypot(dz);
            if dist > 1.5 {
                rpc_queue.enqueue(
                    cur_tick,
                    ClientRpc::DirectWalking {
                        dx: dx / dist,
                        dz: dz / dist,
                    },
                );
                walking_to_frontier = true;
            } else {
                visited_branches.push(VisitedBranch {
                    branch_id: None,
                    x: Some(fx),
                    z: Some(fz),
                    visits: Some(1.0),
                    radius: Some(12.0),
                });
                last_top_frontier = None;
                walking_to_frontier = false;
                rpc_queue.enqueue(cur_tick, ClientRpc::StopWalking);
            }
        } else if walking_to_frontier {
            walking_to_frontier = false;
            rpc_queue.enqueue(cur_tick, ClientRpc::StopWalking);
        }

        for _ in 0..ticks_per_step {
            let t = sim.tick();
            due_buf.clear();
            rpc_queue.drain_due(t, &mut due_buf);
            for queued in due_buf.drain(..) {
                dispatch_client_rpc(sim, &queued.rpc)?;
            }
            sim.step_tick().map_err(|e| RlError::Sim(e.to_string()))?;
            ticks_run += 1;
            latest_live_view = extract_native_zero_cheat_view(
                sim,
                player_guid,
                Some(&mut poi_memory),
                0,
                TaskConditioning::default(),
            )?;
            obs_ring.push(sim.tick(), latest_live_view.clone());
        }
    }

    let end_view = extract_native_zero_cheat_view(
        sim,
        player_guid,
        Some(&mut poi_memory),
        0,
        TaskConditioning::default(),
    )?;
    let player_end_pos = [end_view.player.x, end_view.player.z];
    let travel_distance_u = (player_end_pos[0] - player_start_pos[0])
        .hypot(player_end_pos[1] - player_start_pos[1]);
    sim.finish_replay().map_err(|e| RlError::Sim(e.to_string()))?;
    let replay_path = match world.staged_replay {
        Some(staged) => Some(staged.publish()?),
        None => None,
    };

    Ok(MapUNetSimSummary {
        backend: last_backend,
        shard: last_shard,
        target: target.to_owned(),
        steps_run: steps,
        ticks_run,
        oracle_queries,
        revealed_tiles_start,
        revealed_tiles_end: end_view.revealed_tiles.len(),
        witnessed_pois_end: end_view.witnessed_pois.len(),
        player_start_pos,
        player_end_pos,
        travel_distance_u,
        last_top_frontier,
        replay_path,
    })
}

/// Clean-room synthetic `anim.bin` v4 builder encoding exact build-`768999` clip durations
/// (no Klei assets or textures) for real `dst_sim::Simulation` rollouts without Steam data dirs.
pub fn build_synthetic_anim_bin(bank: &str, clips: &[(&str, u8, f32, u32)]) -> Vec<u8> {
    let bank_hash = klei_hash(bank);
    let total_frames: u32 = clips.iter().map(|c| c.3).sum();
    let mut buf = Vec::new();
    buf.extend_from_slice(b"ANIM");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&total_frames.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&(clips.len() as u32).to_le_bytes());
    for &(name, facing_mask, fps, num_frames) in clips {
        let nb = name.as_bytes();
        buf.extend_from_slice(&(nb.len() as u32).to_le_bytes());
        buf.extend_from_slice(nb);
        buf.push(facing_mask);
        buf.extend_from_slice(&bank_hash.to_le_bytes());
        buf.extend_from_slice(&fps.to_le_bytes());
        buf.extend_from_slice(&num_frames.to_le_bytes());
        for _ in 0..num_frames {
            buf.extend_from_slice(&0.0f32.to_le_bytes());
            buf.extend_from_slice(&0.0f32.to_le_bytes());
            buf.extend_from_slice(&100.0f32.to_le_bytes());
            buf.extend_from_slice(&100.0f32.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
        }
    }
    buf.extend_from_slice(&1u32.to_le_bytes());
    buf.extend_from_slice(&bank_hash.to_le_bytes());
    buf.extend_from_slice(&(bank.len() as u32).to_le_bytes());
    buf.extend_from_slice(bank.as_bytes());
    buf
}

pub(crate) fn populate_default_gameplay_anims(
    host_state: &mut HostState,
) -> Result<(), RlError> {
    let cat = Arc::get_mut(&mut host_state.anim_catalog)
        .ok_or_else(|| RlError::Sim("unique AnimCatalog expected".to_owned()))?;
    type ClipDef = (&'static str, u8, f32, u32);
    // Clean-room build-768999 clip durations covering SGwilson, SGwilsonghost, SGspider,
    // SGminotaur, and ground items/FX for offline mode without Steam `data/anim/` (#104).
    let banks: &[(&str, &[ClipDef])] = &[
        (
            "wilson",
            &[
                ("idle_loop", 0xff, 30.0, 66),
                ("idle_wilson", 0xff, 30.0, 66),
                ("hungry", 0xff, 30.0, 42),
                ("idle_sanity_pre", 0xff, 30.0, 16),
                ("idle_sanity_loop", 0xff, 30.0, 77),
                ("idle_sanity_pst", 0xff, 30.0, 14),
                ("idle_inaction", 0xff, 30.0, 77),
                ("idle_inaction_sanity", 0xff, 30.0, 77),
                ("idle_inaction_lunacy", 0xff, 30.0, 77),
                ("idle_shiver_pre", 0xff, 30.0, 10),
                ("idle_shiver_loop", 0xff, 30.0, 40),
                ("idle_shiver_pst", 0xff, 30.0, 10),
                ("idle_hot_pre", 0xff, 30.0, 10),
                ("idle_hot_loop", 0xff, 30.0, 40),
                ("idle_hot_pst", 0xff, 30.0, 10),
                ("idle_groggy01_pre", 0xff, 30.0, 10),
                ("idle_groggy01_loop", 0xff, 30.0, 40),
                ("idle_groggy01_pst", 0xff, 30.0, 10),
                ("yawn", 0xff, 30.0, 30),
                ("spooked", 0xff, 30.0, 20),
                ("shudder", 0xff, 30.0, 20),
                ("run_pre", 0xff, 30.0, 4),
                ("run_loop", 0xff, 30.0, 16),
                ("run_pst", 0xff, 30.0, 8),
                ("walk_pre", 0xff, 30.0, 4),
                ("walk_loop", 0xff, 30.0, 16),
                ("walk_pst", 0xff, 30.0, 8),
                ("atk_pre", 0xff, 30.0, 6),
                ("atk", 0xff, 30.0, 19),
                ("atk_recoil", 0xff, 30.0, 12),
                ("punch", 0xff, 30.0, 31),
                ("punch_a", 0xff, 30.0, 18),
                ("punch_b", 0xff, 30.0, 18),
                ("punch_c", 0xff, 30.0, 18),
                ("toolpunch", 0xff, 30.0, 18),
                ("chop_pre", 0xff, 30.0, 14),
                ("chop_loop", 0xff, 30.0, 26),
                ("pickaxe_pre", 0xff, 30.0, 14),
                ("pickaxe_loop", 0xff, 30.0, 20),
                ("pickaxe_pst", 0xff, 30.0, 10),
                ("pickaxe_recoil", 0xff, 30.0, 12),
                ("shovel_pre", 0xff, 30.0, 12),
                ("shovel_loop", 0xff, 30.0, 20),
                ("shovel_pst", 0xff, 30.0, 10),
                ("whip_pre", 0xff, 30.0, 6),
                ("whip", 0xff, 30.0, 20),
                ("quick_eat_pre", 0xff, 30.0, 12),
                ("quick_eat", 0xff, 30.0, 12),
                ("eat_pre", 0xff, 30.0, 8),
                ("eat", 0xff, 30.0, 98),
                ("item_hat", 0xff, 30.0, 16),
                ("item_in", 0xff, 30.0, 16),
                ("item_out", 0xff, 30.0, 16),
                ("pickup", 0xff, 30.0, 5),
                ("pickup_pst", 0xff, 30.0, 10),
                ("give", 0xff, 30.0, 10),
                ("give_pst", 0xff, 30.0, 10),
                ("give_equipped", 0xff, 30.0, 10),
                ("give_equipped_pst", 0xff, 30.0, 10),
                ("doshortaction", 0xff, 30.0, 12),
                ("dolongaction", 0xff, 30.0, 24),
                ("action_uniqueitem_pre", 0xff, 30.0, 8),
                ("useitem_pre", 0xff, 30.0, 8),
                ("useitem_pst", 0xff, 30.0, 10),
                ("useitem_dir_pre", 0xff, 30.0, 8),
                ("useitem_dir_pst", 0xff, 30.0, 10),
                ("build_pre", 0xff, 30.0, 10),
                ("build_loop", 0xff, 30.0, 24),
                ("build_pst", 0xff, 30.0, 12),
                ("dial_loop", 0xff, 30.0, 52),
                ("flute", 0xff, 30.0, 36),
                ("staff_pre", 0xff, 30.0, 20),
                ("staff", 0xff, 30.0, 50),
                ("throw_pre", 0xff, 30.0, 8),
                ("throw", 0xff, 30.0, 16),
                ("deploytoss_pre", 0xff, 30.0, 8),
                ("deploytoss", 0xff, 30.0, 16),
                ("light_fire", 0xff, 30.0, 16),
                ("light_fire_pst", 0xff, 30.0, 12),
                ("research", 0xff, 30.0, 24),
                ("hit", 0xff, 30.0, 21),
                ("hit_darkness", 0xff, 30.0, 21),
                ("hit_goo", 0xff, 30.0, 20),
                ("frozen", 0xff, 30.0, 20),
                ("frozen_loop_pst", 0xff, 30.0, 12),
                ("shock", 0xff, 30.0, 16),
                ("shock_pst", 0xff, 30.0, 12),
                ("death", 0xff, 30.0, 55),
                ("death2", 0xff, 30.0, 55),
                ("death2_idle", 0xff, 30.0, 20),
                ("corpse", 0xff, 30.0, 20),
                ("corpse_hit", 0xff, 30.0, 12),
                ("corpse_revive", 0xff, 30.0, 24),
                ("wakeup", 0xff, 30.0, 24),
                ("rebirth", 0xff, 30.0, 30),
                ("abyss_fall", 0xff, 30.0, 45),
                ("abyss_drop", 0xff, 30.0, 30),
                ("fall_high", 0xff, 30.0, 28),
            ],
        ),
        (
            "ghost",
            &[
                ("appear", 0xff, 30.0, 22),
                ("idle", 0xff, 30.0, 40),
                ("hit", 0xff, 30.0, 14),
                ("dissipate", 0xff, 30.0, 20),
            ],
        ),
        (
            "spider",
            &[
                ("idle", 0xff, 30.0, 2),
                ("walk_pre", 0xff, 30.0, 6),
                ("walk_loop", 0xff, 30.0, 17),
                ("walk_pst", 0xff, 30.0, 7),
                ("atk", 0xff, 30.0, 43),
                ("warrior_atk", 0xff, 30.0, 43),
                ("jump", 0xff, 30.0, 20),
                ("hit", 0xff, 30.0, 16),
                ("death", 0xff, 30.0, 27),
                ("taunt", 0xff, 30.0, 31),
                ("cower", 0xff, 30.0, 20),
                ("cower_pre", 0xff, 30.0, 8),
                ("cower_loop", 0xff, 30.0, 20),
                ("cower_pst", 0xff, 30.0, 8),
                ("hide", 0xff, 30.0, 12),
                ("hide_loop", 0xff, 30.0, 20),
                ("unhide", 0xff, 30.0, 12),
                ("hit_shield", 0xff, 30.0, 10),
                ("heal", 0xff, 30.0, 20),
                ("sleep_pre", 0xff, 30.0, 12),
                ("sleep_loop", 0xff, 30.0, 24),
                ("sleep_pst", 0xff, 30.0, 12),
                ("eat", 0xff, 30.0, 12),
                ("eat_pre", 0xff, 30.0, 8),
                ("eat_loop", 0xff, 30.0, 18),
                ("eat_pst", 0xff, 30.0, 8),
            ],
        ),
        (
            "rook",
            &[
                ("idle", 0xff, 30.0, 68),
                ("walk_pre", 0xff, 30.0, 4),
                ("walk_loop", 0xff, 30.0, 20),
                ("walk_pst", 0xff, 30.0, 9),
                ("run_pre", 0xff, 30.0, 4),
                ("run_loop", 0xff, 30.0, 16),
                ("run_pst", 0xff, 30.0, 8),
                ("atk_pre", 0xff, 30.0, 7),
                ("paw_loop", 0xff, 30.0, 19),
                ("atk", 0xff, 30.0, 7),
                ("gore", 0xff, 30.0, 18),
                ("bite", 0xff, 30.0, 31),
                ("hit", 0xff, 30.0, 11),
                ("taunt", 0xff, 30.0, 40),
                ("jump_atk_pre", 0xff, 30.0, 44),
                ("jump_atk_loop", 0xff, 30.0, 15),
                ("jump_atk_pst", 0xff, 30.0, 22),
                ("stun_pre", 0xff, 30.0, 15),
                ("stun_jump_pre", 0xff, 30.0, 14),
                ("stun_loop", 0xff, 30.0, 28),
                ("stun_hit", 0xff, 30.0, 11),
                ("stun_pst", 0xff, 30.0, 74),
                ("sleep_pre", 0xff, 30.0, 12),
                ("sleep_loop", 0xff, 30.0, 24),
                ("sleep_pst", 0xff, 30.0, 12),
                ("death", 0xff, 30.0, 18),
            ],
        ),
        (
            "pillar_ruins",
            &[("idle", 0xff, 30.0, 3), ("hit", 0xff, 30.0, 40)],
        ),
        (
            "pillar_cave",
            &[("idle", 0xff, 30.0, 3), ("hit", 0xff, 30.0, 40)],
        ),
        (
            "pillar_cave_rock",
            &[("idle", 0xff, 30.0, 3), ("hit", 0xff, 30.0, 40)],
        ),
        (
            "pillar_algae",
            &[("idle", 0xff, 30.0, 3), ("hit", 0xff, 30.0, 40)],
        ),
        (
            "pillar_stalactite",
            &[("idle", 0xff, 30.0, 3), ("hit", 0xff, 30.0, 40)],
        ),
        (
            "evergreen_short",
            &[
                ("sway1_loop_short", 0xff, 30.0, 79),
                ("sway2_loop_short", 0xff, 30.0, 79),
                ("chop_short", 0xff, 30.0, 14),
                ("fallleft_short", 0xff, 30.0, 37),
                ("fallright_short", 0xff, 30.0, 37),
                ("stump_short", 0xff, 30.0, 5),
                ("sway1_loop_normal", 0xff, 30.0, 79),
                ("sway2_loop_normal", 0xff, 30.0, 79),
                ("sway1_loop_tall", 0xff, 30.0, 79),
                ("sway2_loop_tall", 0xff, 30.0, 79),
                ("idle_old", 0xff, 30.0, 10),
            ],
        ),
        (
            "evergreen_new",
            &[
                ("sway1_loop_short", 0xff, 30.0, 79),
                ("sway2_loop_short", 0xff, 30.0, 79),
                ("sway1_loop_normal", 0xff, 30.0, 79),
                ("sway2_loop_normal", 0xff, 30.0, 79),
                ("sway1_loop_tall", 0xff, 30.0, 79),
                ("sway2_loop_tall", 0xff, 30.0, 79),
                ("idle_old", 0xff, 30.0, 10),
            ],
        ),
        (
            "evergreen_new_2",
            &[
                ("sway1_loop_short", 0xff, 30.0, 79),
                ("sway2_loop_short", 0xff, 30.0, 79),
                ("sway1_loop_normal", 0xff, 30.0, 79),
                ("sway2_loop_normal", 0xff, 30.0, 79),
                ("sway1_loop_tall", 0xff, 30.0, 79),
                ("sway2_loop_tall", 0xff, 30.0, 79),
                ("idle_old", 0xff, 30.0, 10),
            ],
        ),
        ("lantern", &[("idle_off", 0xff, 30.0, 2), ("idle_on", 0xff, 30.0, 10)]),
        ("axe", &[("idle", 0xff, 30.0, 2)]),
        ("log", &[("idle", 0xff, 30.0, 4)]),
        ("carrot", &[("idle", 0xff, 30.0, 4)]),
        ("monstermeat", &[("idle", 0xff, 30.0, 4)]),
        ("monster_meat", &[("idle", 0xff, 30.0, 4)]),
        ("meat_monster", &[("idle", 0xff, 30.0, 4)]),
        ("silk", &[("idle", 0xff, 30.0, 4)]),
        ("spider_gland", &[("idle", 0xff, 30.0, 4)]),
        ("pinecone", &[("idle", 0xff, 30.0, 4)]),
        ("twigs", &[("idle", 0xff, 30.0, 4)]),
        ("cutgrass", &[("idle", 0xff, 30.0, 4)]),
        ("goldnugget", &[("idle", 0xff, 30.0, 4), ("sparkle", 0xff, 30.0, 12)]),
        ("groundpound_fx", &[("idle", 0xff, 30.0, 16)]),
        ("bearger_ring_fx", &[("idle", 0xff, 30.0, 16)]),
        ("bearger_ground_fx", &[("idle", 0xff, 30.0, 12)]),
        ("rook_rhino_blood_big_fx", &[("blood_drop", 0xff, 30.0, 12)]),
        ("pine_needles", &[("chop", 0xff, 30.0, 12)]),
        ("small_puff", &[("puff", 0xff, 30.0, 12)]),
        ("minotaur_horn", &[("idle", 0xff, 30.0, 4)]),
        ("chest", &[("closed", 0xff, 30.0, 4), ("open", 0xff, 30.0, 4)]),
        ("flint", &[("idle", 0xff, 30.0, 4), ("sparkle", 0xff, 30.0, 12)]),
        ("rocks", &[("f1", 0xff, 30.0, 4), ("f2", 0xff, 30.0, 4), ("f3", 0xff, 30.0, 4), ("idle", 0xff, 30.0, 4)]),
        ("grass", &[("idle", 0xff, 30.0, 30), ("picked", 0xff, 30.0, 4), ("picking", 0xff, 30.0, 12), ("rustle", 0xff, 30.0, 12)]),
        ("sapling", &[("sway", 0xff, 30.0, 30), ("empty", 0xff, 30.0, 4), ("picked", 0xff, 30.0, 12), ("rustle", 0xff, 30.0, 12)]),
        ("flint", &[("idle", 0xff, 30.0, 4), ("sparkle", 0xff, 30.0, 12)]),
        ("rocks", &[("f1", 0xff, 30.0, 4), ("f2", 0xff, 30.0, 4), ("f3", 0xff, 30.0, 4), ("idle", 0xff, 30.0, 4)]),
        ("rock", &[("full", 0xff, 30.0, 4), ("med", 0xff, 30.0, 4), ("low", 0xff, 30.0, 4), ("f1", 0xff, 30.0, 4), ("f2", 0xff, 30.0, 4), ("f3", 0xff, 30.0, 4), ("idle", 0xff, 30.0, 4)]),
        ("pig_house", &[("idle", 0xff, 30.0, 4), ("lit", 0xff, 30.0, 4)]),
        ("pig_king", &[("idle", 0xff, 30.0, 40), ("sleep_loop", 0xff, 30.0, 40)]),
        // Small fixture set for the active roster. Keep missing clips strict for all other banks.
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
        // Guardian measured cave rooms & native quake/cavein debris fixtures (offline mode without Steam data/anim/).
        (
            "wall",
            &[
                ("idle", 0xff, 30.0, 1),
                ("broken", 0xff, 30.0, 1),
                ("onequarter", 0xff, 30.0, 1),
                ("half", 0xff, 30.0, 1),
                ("threequarter", 0xff, 30.0, 1),
                ("fullA", 0xff, 30.0, 1),
                ("fullB", 0xff, 30.0, 1),
                ("fullC", 0xff, 30.0, 1),
                ("onequarter_hit", 0xff, 30.0, 8),
                ("half_hit", 0xff, 30.0, 8),
                ("threequarter_hit", 0xff, 30.0, 8),
                ("fullA_hit", 0xff, 30.0, 8),
                ("fullB_hit", 0xff, 30.0, 8),
                ("fullC_hit", 0xff, 30.0, 8),
            ],
        ),
        (
            "rock_ruins",
            &[
                ("full1", 0xff, 30.0, 4),
                ("full2", 0xff, 30.0, 4),
                ("full3", 0xff, 30.0, 4),
                ("full4", 0xff, 30.0, 4),
                ("med1", 0xff, 30.0, 4),
                ("med2", 0xff, 30.0, 4),
                ("med3", 0xff, 30.0, 4),
                ("med4", 0xff, 30.0, 4),
                ("low1", 0xff, 30.0, 4),
                ("low2", 0xff, 30.0, 4),
                ("low3", 0xff, 30.0, 4),
                ("low4", 0xff, 30.0, 4),
                ("fall1", 0xff, 30.0, 12),
                ("fall2", 0xff, 30.0, 12),
                ("fall3", 0xff, 30.0, 12),
                ("fall4", 0xff, 30.0, 12),
                ("hit1", 0xff, 30.0, 8),
                ("hit2", 0xff, 30.0, 8),
                ("hit3", 0xff, 30.0, 8),
                ("hit4", 0xff, 30.0, 8),
                ("break_big", 0xff, 30.0, 16),
                ("break_small", 0xff, 30.0, 16),
            ],
        ),
        ("warning_shadow", &[("idle", 0xff, 30.0, 4)]),
        ("collapse", &[("collapse_small", 0xff, 30.0, 16), ("collapse_large", 0xff, 30.0, 16)]),
        ("thulecite_pieces", &[("anim", 0xff, 30.0, 2)]),
        ("nitre", &[("idle", 0xff, 30.0, 2)]),
        ("marble", &[("anim", 0xff, 30.0, 2)]),
        (
            "gems",
            &[
                ("redgem_idle", 0xff, 30.0, 4),
                ("redgem_sparkle", 0xff, 30.0, 12),
                ("bluegem_idle", 0xff, 30.0, 4),
                ("bluegem_sparkle", 0xff, 30.0, 12),
            ],
        ),
        (
            "rabbit",
            &[
                ("idle", 0xff, 30.0, 20),
                ("fall", 0xff, 30.0, 8),
                ("stunned_loop", 0xff, 30.0, 16),
                ("stunned_pst", 0xff, 30.0, 10),
                ("hop", 0xff, 30.0, 12),
                ("run_pre", 0xff, 30.0, 4),
                ("run_loop", 0xff, 30.0, 12),
                ("run_pst", 0xff, 30.0, 6),
                ("look", 0xff, 30.0, 20),
                ("eat_pre", 0xff, 30.0, 8),
                ("eat_loop", 0xff, 30.0, 16),
                ("eat_pst", 0xff, 30.0, 8),
                ("hit", 0xff, 30.0, 10),
                ("death", 0xff, 30.0, 18),
            ],
        ),
        (
            "mole",
            &[
                ("idle", 0xff, 30.0, 20),
                ("idle_under", 0xff, 30.0, 20),
                ("fall", 0xff, 30.0, 8),
                ("stunned_loop", 0xff, 30.0, 16),
                ("stunned_pst", 0xff, 30.0, 10),
                ("walk_pre", 0xff, 30.0, 6),
                ("walk_loop", 0xff, 30.0, 14),
                ("walk_pst", 0xff, 30.0, 6),
                ("peek", 0xff, 30.0, 16),
                ("exit", 0xff, 30.0, 12),
                ("enter", 0xff, 30.0, 12),
                ("hit", 0xff, 30.0, 10),
                ("death", 0xff, 30.0, 18),
            ],
        ),
    ];
    for &(bank, clips) in banks.iter().chain(dst_sim::simulation::ROSTER_ANIM_BANKS) {
        let bin = build_synthetic_anim_bin(bank, clips);
        cat.insert_anim_bin(&bin)
            .map_err(|e| RlError::Sim(e.to_string()))?;
    }
    // Additional 30 Hz timings for the named encounters, measured in local
    // trials. The fixtures supply a uniform facing mask and retain strict
    // missing-clip errors for everything outside this roster.
    type TimingBank = (&'static str, &'static [(&'static str, u32)]);
    let encounter_timings: &[TimingBank] = &[
        ("bat", &[("atk", 21), ("hit", 12), ("taunt", 48)]),
        ("bee", &[
            ("atk", 27), ("death", 26), ("hit", 24), ("walk_loop", 30), ("walk_pre", 6), ("walk_pst", 7),
        ]),
        ("beefalo", &[
            ("atk", 21), ("atk_pre", 5), ("bellow", 51), ("death", 34), ("graze2_loop", 28),
            ("graze2_pre", 13), ("graze2_pst", 9), ("graze_loop", 28), ("hit", 15), ("run_loop", 12),
            ("run_pre", 3), ("run_pst", 21), ("shake", 24), ("sleep_loop", 72), ("sleep_pre", 34),
            ("sleep_pst", 33), ("walk_loop", 56), ("walk_pre", 12), ("walk_pst", 9),
        ]),
        ("bishop", &[
            ("atk", 37), ("atk2_loop", 16), ("atk2_pre", 9), ("atk2_pst", 19), ("death", 43), ("hit", 17),
            ("reticule_loop", 12), ("reticule_pre", 8), ("reticule_pst", 7), ("taunt", 42),
            ("walk_loop", 20), ("walk_pre", 4), ("walk_pst", 9),
        ]),
        ("bulb_plant_double", &[("idle", 84), ("picked", 2), ("picking", 14)]),
        ("bulb_plant_single", &[("idle", 84), ("picked", 2), ("picking", 14)]),
        ("bulb_plant_springy", &[("idle", 50), ("picked", 2), ("picking", 18)]),
        ("bulb_plant_triple", &[("idle", 73), ("picked", 2), ("picking", 35)]),
        ("frog", &[
            ("atk", 28), ("atk_pre", 17), ("death", 27), ("hit", 11), ("jump", 17), ("jump_pre", 4),
            ("jump_pst", 6), ("sleep_loop", 30), ("sleep_pre", 16), ("sleep_pst", 15),
        ]),
        ("frog_legs", &[("idle", 3)]),
        ("hound", &[
            ("atk", 9), ("atk_pre", 14), ("atk_pst", 4), ("death", 25), ("hit", 13), ("idle", 10),
            ("run_loop", 8), ("run_pre", 3), ("run_pst", 8), ("sleep_loop", 47), ("sleep_pre", 17),
            ("sleep_pst", 27),
        ]),
        ("kiki", &[
            ("atk", 34), ("death", 32), ("eat", 43), ("hit", 12), ("sleep_loop", 55), ("sleep_pre", 17),
            ("sleep_pst", 14), ("taunt", 41), ("throw", 29), ("walk_loop", 12), ("walk_pre", 4),
            ("walk_pst", 4),
        ]),
        ("knight", &[
            ("atk", 30), ("death", 27), ("hit", 17), ("taunt", 54), ("walk_loop", 20), ("walk_pre", 4),
            ("walk_pst", 9),
        ]),
        ("lightning_goat", &[
            ("atk", 30), ("death", 43), ("death_2", 43), ("hit", 17), ("sleep_loop", 56),
            ("sleep_pre", 79), ("sleep_pst", 56), ("taunt", 78), ("taunt_pre", 12),
            ("taunt_pst", 12), ("walk", 17), ("walk_pre", 7), ("walk_pst", 14),
        ]),
        ("manrabbit", &[
            ("atk", 34), ("death", 31), ("eat", 48), ("hit", 10), ("idle_angry", 49), ("run_loop", 10),
            ("run_pre", 3), ("run_pst", 3), ("sleep_loop", 61), ("sleep_pre", 20), ("sleep_pst", 32),
            ("walk_loop", 15), ("walk_pre", 4), ("walk_pst", 4),
        ]),
        ("manrabbit_tail", &[("idle", 4)]),
        ("pigman", &[
            ("atk", 32), ("death", 31), ("eat", 47), ("hit", 14), ("idle_angry", 48), ("run_loop", 16),
            ("run_pre", 6), ("run_pst", 6), ("sleep_loop", 61), ("sleep_pre", 20), ("sleep_pst", 32),
            ("walk_loop", 20), ("walk_pre", 6), ("walk_pst", 5),
        ]),
        ("rook", &[("atk_collide", 18), ("atk_skid", 18)]),
        ("shadowcreature1", &[
            ("atk", 17), ("atk_pre", 9), ("disappear", 13), ("taunt", 59), ("walk_loop", 20),
            ("walk_pre", 12), ("walk_pst", 9),
        ]),
        ("shadowcreature2", &[
            ("atk", 16), ("atk_pre", 6), ("disappear", 13), ("taunt", 40), ("walk_loop", 25),
            ("walk_pre", 6), ("walk_pst", 9),
        ]),
        ("slurper", &[
            ("atk", 37), ("burp", 43), ("death", 43), ("headslurp", 24), ("headslurpmiss", 17),
            ("hit", 12), ("idle_rumble", 56), ("roll_loop", 12), ("roll_pre", 7), ("roll_pst", 7),
            ("sleep_loop", 31), ("sleep_pre", 7), ("sleep_pst", 26), ("taunt", 53),
        ]),
        ("slurtle", &[
            ("atk", 25), ("death", 33), ("hide_loop", 6), ("hit_out", 12), ("taunt", 47),
            ("walk_loop", 21), ("walk_pre", 1), ("walk_pst", 5),
        ]),
        ("spider", &[("enter", 79)]),
        ("spider_hider", &[
            ("atk", 43), ("death", 36), ("hide", 18), ("hide_loop", 1), ("hit", 16), ("hit_shield", 10),
            ("idle", 2), ("taunt", 31), ("walk_loop", 17), ("walk_pre", 6), ("walk_pst", 7),
        ]),
        ("stinger", &[("idle", 1)]),
        ("tallbird", &[
            ("atk", 21), ("atk_pre", 10), ("death", 30), ("hit", 16), ("idle", 40), ("sleep_loop", 2),
            ("sleep_pre", 48), ("taunt", 64), ("walk_loop", 24), ("walk_pre", 5), ("walk_pst", 7),
        ]),
        ("tentacle", &[
            ("atk_idle", 30), ("atk_loop", 22), ("atk_pre", 25), ("atk_pst", 43), ("breach_loop", 21),
            ("breach_pre", 18), ("breach_pst", 37), ("death", 43), ("ground_loop", 30),
            ("ground_pre", 13), ("ground_pst", 28), ("hit", 17),
        ]),
        ("tentaclespots", &[("idle", 1)]),
        ("worm", &[
            ("atk", 64), ("death", 48), ("hit", 43), ("mound", 36), ("taunt", 62), ("walk_loop", 27),
            ("walk_pre", 7), ("walk_pst", 7),
        ]),
        ("wx78_taser_blast_fx", &[("crackle_hit", 25)]),
    ];
    for &(bank, durations) in encounter_timings {
        let clips: Vec<_> = durations.iter().map(|&(name, n)| (name, 0xff, 30.0, n)).collect();
        cat.insert_anim_bin(&build_synthetic_anim_bin(bank, &clips))
            .map_err(|e| RlError::Sim(e.to_string()))?;
    }
    Ok(())
}

fn load_real_anim_catalog_from_dir(dir: &Path, label: &str) -> Result<Arc<AnimCatalog>, RlError> {
    if !dir.is_dir() {
        return Err(RlError::Sim(format!(
            "{label} ({}) does not exist or is not a directory",
            dir.display()
        )));
    }
    let cat = AnimCatalog::load_from_dst_data_dir(dir, false).map_err(|e| {
        RlError::Sim(format!(
            "failed loading real DST anim catalog from {label} ({}): {e}",
            dir.display()
        ))
    })?;
    if cat.stats().total_clips == 0 {
        return Err(RlError::Sim(format!(
            "no DST animation clips found under {label} ({}) — expected <data_dir>/anim/*.zip or databundles/anim_dynamic.zip",
            dir.display()
        )));
    }
    Ok(Arc::new(cat))
}

pub(crate) fn steam_anim_dir() -> Option<PathBuf> {
    let home = std::env::var_os("HOME").filter(|s| !s.is_empty())?;
    let dir = PathBuf::from(home).join(
        "Library/Application Support/Steam/steamapps/common/Don't Starve Together/dontstarve_steam.app/Contents/data",
    );
    dir.join("anim").is_dir().then_some(dir)
}

/// Resolves an [`AnimCatalog`] for `dst-rl` simulation trials (`#104`, `F-053`).
///
/// Priority:
/// 1. Explicit `data_dir` (`--data-dir`) — loads real Steam `data/anim/` and fails loudly on error
///    or if zero animation clips are found.
/// 2. `DST_DATA_DIR` environment variable — loads real Steam `data/anim/` and fails loudly on error
///    or if zero animation clips are found.
/// 3. If `require_real_anims` is `true` (e.g., `DST_REQUIRE_LIVE_TESTS=1`), tries the standard
///    macOS Steam install directory under `HOME`, and returns `Err` instead of falling back to
///    synthetic fixtures if no readable `data/anim/` directory is available.
/// 4. Offline clean-room fixture catalog covering `SGwilson`, `SGwilsonghost`, `SGspider`,
///    `SGminotaur`, and common items/FX.
pub fn load_rl_anim_catalog(
    data_dir: Option<&Path>,
    require_real_anims: bool,
    seed: u64,
    shard: ShardKind,
) -> Result<Arc<AnimCatalog>, RlError> {
    if let Some(dir) = data_dir {
        return load_real_anim_catalog_from_dir(dir, "--data-dir");
    }
    if let Some(env_dir) = std::env::var_os("DST_DATA_DIR").filter(|s| !s.is_empty()) {
        let pb = PathBuf::from(env_dir);
        return load_real_anim_catalog_from_dir(&pb, "DST_DATA_DIR");
    }
    if require_real_anims {
        if let Some(mac_data) = steam_anim_dir() {
            return load_real_anim_catalog_from_dir(&mac_data, "Steam data dir");
        }
        return Err(RlError::Sim(
            "DST_REQUIRE_LIVE_TESTS=1 requires a readable DST data/anim directory (set DST_DATA_DIR); refusing synthetic anim fallback"
                .to_owned(),
        ));
    }
    let mut anim_holder = HostState::new(seed, shard);
    populate_default_gameplay_anims(&mut anim_holder)?;
    Ok(anim_holder.anim_catalog)
}

/// Boots a real authoritative `dst_sim::Simulation` for one of the four built-in
/// [`NativeScenario`] environments (`OverworldSurvival`, `SpiderCombat`, `CavesSurvival`,
/// `AncientGuardian`) from unmodified `scripts.zip`, returning an owning [`StagedTrialWorld`]
/// that binds replay staging to this exact simulation lifecycle (`F-001`, `F-031`, `F-042`).
pub fn spawn_native_sim_world(
    scenario: NativeScenario,
    scripts_zip: &Path,
    data_dir: Option<&Path>,
    require_real_anims: bool,
    seed: u64,
    replay_path: Option<PathBuf>,
) -> Result<StagedTrialWorld, RlError> {
    // F-001: Validate replay destination BEFORE opening/loading anything or creating staging dirs.
    let mut protected_inputs: Vec<(&str, &Path)> = vec![("--scripts-zip", scripts_zip)];
    if let Some(dd) = data_dir {
        protected_inputs.push(("--data-dir", dd));
    }
    if let Some(ref dest) = replay_path {
        check_replay_destination_no_clobber(dest, &protected_inputs)?;
    }

    let shard = scenario.shard();
    let scripts = Arc::new(
        ScriptsArchive::load_zip(scripts_zip).map_err(|e| RlError::Sim(e.to_string()))?,
    );
    let anim_catalog = load_rl_anim_catalog(data_dir, require_real_anims, seed, shard)?;

    let staged_replay = match replay_path {
        Some(dest) => Some(StagedReplay::create(dest, &protected_inputs)?),
        None => None,
    };

    let (default_tile, ambient_rgb) = match shard {
        ShardKind::Caves => (world_tiles::TILES, Some([0.0, 0.0, 0.0])),
        _ => (world_tiles::GRASS, Some([0.84524, 0.84524, 0.84524])),
    };
    let cfg = SimConfig {
        world: WorldInput::EmptyFlat {
            shard,
            width: 128,
            height: 128,
            default_tile,
        },
        seed,
        physics_backend: PhysicsBackendKind::FastDst,
        ambient_rgb,
        auto_reveal_minimap: true,
        record_replay: staged_replay.as_ref().map(|s| s.staged_path().to_path_buf()),
        replay_label: format!("native_v1_{}", scenario.id()),
        scenario_id: scenario.id().to_owned(),
        ..SimConfig::default()
    };

    let mut sim = Simulation::new(cfg, scripts, anim_catalog)?;
    native_extractor(&sim)?;
    let (wilson_guid, wake_guids, ground_light_guid): (u32, Vec<u32>, u32) = match scenario {
        NativeScenario::OverworldSurvival => sim
            .host()
            .lua()
            .load(
                r#"
                local function req(pref)
                    local e = SpawnPrefab(pref)
                    assert(e and e:IsValid(), "overworld_survival failed to spawn required prefab '" .. pref .. "'")
                    return e
                end
                local w = req("wilson")
                w.Transform:SetPosition(0, 0, 0)
                if w.components.inventory and not w.components.inventory.isopen then
                    w.components.inventory:Open()
                end
                w.components.health:SetCurrentHealth(150)
                w.components.hunger:SetCurrent(150)
                w.components.sanity:SetCurrent(200)
                table.insert(AllPlayers, w)
                ThePlayer = w

                local axe = req("axe")
                assert(w.components.inventory:GiveItem(axe), "overworld_survival failed to give axe")
                w.components.inventory:Equip(axe)
                assert(w.components.inventory:GetEquippedItem(EQUIPSLOTS.HANDS) == axe, "overworld_survival failed to equip axe")
                assert(w.components.inventory:GiveItem(req("twigs")), "overworld_survival failed to give twigs")
                assert(w.components.inventory:GiveItem(req("cutgrass")), "overworld_survival failed to give cutgrass")

                local wake = {}
                local function put(pref, x, z)
                    local e = req(pref)
                    e.Transform:SetPosition(x, 0, z)
                    wake[#wake + 1] = e.GUID
                    return e
                end
                put("evergreen", 6.0, 2.0)
                put("sapling", -5.0, 3.0)
                put("grass", -4.0, -4.0)
                put("flint", 3.0, -3.0)
                put("carrot", 2.5, 2.5)
                put("rocks", -8.0, 1.0)
                put("spider", 18.0, 6.0)
                return w.GUID, wake, 0
                "#,
            )
            .call(())?,
        NativeScenario::SpiderCombat => sim
            .host()
            .lua()
            .load(
                r#"
                local function req(pref)
                    local e = SpawnPrefab(pref)
                    assert(e and e:IsValid(), "spider_combat failed to spawn required prefab '" .. pref .. "'")
                    return e
                end
                local w = req("wilson")
                w.Transform:SetPosition(0, 0, 0)
                if w.components.inventory and not w.components.inventory.isopen then
                    w.components.inventory:Open()
                end
                w.components.health:SetCurrentHealth(150)
                w.components.hunger:SetCurrent(150)
                w.components.sanity:SetCurrent(200)
                table.insert(AllPlayers, w)
                ThePlayer = w

                local axe = req("axe")
                local armor = req("armorwood")
                local hat = req("footballhat")
                local carrot = req("carrot")
                assert(w.components.inventory:GiveItem(axe), "spider_combat failed to give axe")
                w.components.inventory:Equip(axe)
                assert(w.components.inventory:GetEquippedItem(EQUIPSLOTS.HANDS) == axe, "spider_combat failed to equip axe")
                assert(w.components.inventory:GiveItem(armor), "spider_combat failed to give armorwood")
                w.components.inventory:Equip(armor)
                assert(w.components.inventory:GetEquippedItem(EQUIPSLOTS.BODY) == armor, "spider_combat failed to equip armorwood")
                assert(w.components.inventory:GiveItem(hat), "spider_combat failed to give footballhat")
                w.components.inventory:Equip(hat)
                assert(w.components.inventory:GetEquippedItem(EQUIPSLOTS.HEAD) == hat, "spider_combat failed to equip footballhat")
                assert(w.components.inventory:GiveItem(carrot), "spider_combat failed to give carrot")

                local spider = req("spider")
                spider.Transform:SetPosition(7.0, 0, 0.5)
                spider.components.combat:SetTarget(w)

                w:ListenForEvent("attacked", function()
                    _DST_SIM_TRACE_EVENT(w.GUID, "wilson", "attacked", string.format("hp=%.1f", w.components.health.currenthealth))
                end)
                spider:ListenForEvent("attacked", function()
                    _DST_SIM_TRACE_EVENT(spider.GUID, "spider", "attacked", string.format("hp=%.1f", spider.components.health.currenthealth))
                end)
                spider:ListenForEvent("death", function()
                    _DST_SIM_TRACE_EVENT(spider.GUID, "spider", "death", "")
                end)
                return w.GUID, { spider.GUID }, 0
                "#,
            )
            .call(())?,
        NativeScenario::CavesSurvival => sim
            .host()
            .lua()
            .load(
                r#"
                local function req(pref)
                    local e = SpawnPrefab(pref)
                    assert(e and e:IsValid(), "caves_survival failed to spawn required prefab '" .. pref .. "'")
                    return e
                end
                local w = req("wilson")
                w.Transform:SetPosition(0, 0, 0)
                if w.components.inventory and not w.components.inventory.isopen then
                    w.components.inventory:Open()
                end
                w.components.health:SetCurrentHealth(150)
                w.components.hunger:SetCurrent(150)
                w.components.sanity:SetCurrent(200)
                table.insert(AllPlayers, w)
                ThePlayer = w

                local lantern = req("lantern")
                assert(w.components.inventory:GiveItem(lantern), "caves_survival failed to give lantern")
                w.components.inventory:Equip(lantern)
                assert(w.components.inventory:GetEquippedItem(EQUIPSLOTS.HANDS) == lantern, "caves_survival failed to equip lantern")
                assert(lantern.components.machine, "caves_survival lantern missing machine component")
                if not lantern.components.machine:IsOn() then
                    lantern.components.machine:TurnOn()
                end
                assert(w.components.inventory:GiveItem(req("lightbulb")), "caves_survival failed to give lightbulb")
                assert(w.components.inventory:GiveItem(req("axe")), "caves_survival failed to give axe")

                local wake = {}
                for _, spec in ipairs({ {"pillar_cave", 7.0, 7.0}, {"rocks", -6.0, 2.0}, {"spider", 16.0, 0.0} }) do
                    local e = req(spec[1])
                    e.Transform:SetPosition(spec[2], 0, spec[3])
                    wake[#wake + 1] = e.GUID
                end
                return w.GUID, wake, 0
                "#,
            )
            .call(())?,
        NativeScenario::AncientGuardian => sim
            .host()
            .lua()
            .load(
                r#"
                local function req(pref)
                    local e = SpawnPrefab(pref)
                    assert(e and e:IsValid(), "ancient_guardian failed to spawn required prefab '" .. pref .. "'")
                    return e
                end
                local w = req("wilson")
                w.Transform:SetPosition(0, 0, 0)
                if w.components.inventory and not w.components.inventory.isopen then
                    w.components.inventory:Open()
                end
                w.components.health:SetCurrentHealth(150)
                w.components.hunger:SetCurrent(150)
                w.components.sanity:SetCurrent(200)
                table.insert(AllPlayers, w)
                ThePlayer = w

                local hambat = req("hambat")
                local hat = req("footballhat")
                local lantern_inv = req("lantern")
                local bulb = req("lightbulb")
                assert(w.components.inventory:GiveItem(hambat), "ancient_guardian failed to give hambat")
                w.components.inventory:Equip(hambat)
                assert(w.components.inventory:GetEquippedItem(EQUIPSLOTS.HANDS) == hambat, "ancient_guardian failed to equip hambat")
                assert(w.components.inventory:GiveItem(hat), "ancient_guardian failed to give footballhat")
                w.components.inventory:Equip(hat)
                assert(w.components.inventory:GetEquippedItem(EQUIPSLOTS.HEAD) == hat, "ancient_guardian failed to equip footballhat")
                assert(w.components.inventory:GiveItem(lantern_inv), "ancient_guardian failed to give lantern")
                assert(w.components.inventory:GiveItem(bulb), "ancient_guardian failed to give lightbulb")

                local ground_lantern = req("lantern")
                ground_lantern.Transform:SetPosition(-2.0, 0, 0)
                assert(ground_lantern.components.machine, "ancient_guardian ground lantern missing machine component")
                if not ground_lantern.components.machine:IsOn() then
                    ground_lantern.components.machine:TurnOn()
                end
                local gl_light = (ground_lantern._light and ground_lantern._light:IsValid() and ground_lantern._light.GUID) or ground_lantern.GUID

                local ag = req("minotaur")
                ag.Transform:SetPosition(11.0, 0, 0)
                ag.components.combat:SetTarget(w)

                local wake = { ag.GUID, ground_lantern.GUID }
                for _, pt in ipairs({ {8, 8}, {8, -8}, {-8, 8}, {-8, -8} }) do
                    local p = req("pillar_ruins")
                    p.Transform:SetPosition(pt[1], 0, pt[2])
                    wake[#wake + 1] = p.GUID
                end

                w:ListenForEvent("attacked", function()
                    _DST_SIM_TRACE_EVENT(w.GUID, "wilson", "attacked", string.format("hp=%.1f", w.components.health.currenthealth))
                end)
                ag:ListenForEvent("attacked", function()
                    _DST_SIM_TRACE_EVENT(ag.GUID, "minotaur", "attacked", string.format("hp=%.1f", ag.components.health.currenthealth))
                end)
                return w.GUID, wake, gl_light
                "#,
            )
            .call(())?,
    };

    let pg = Guid(wilson_guid);
    sim.set_player_guid(Some(pg));
    sim.wake_entity(pg)?;
    for g in wake_guids {
        sim.wake_entity(Guid(g))?;
    }
    sync_enabled_light_emitters(&sim);

    // F-031: Verify essential scenario light emitters are genuinely enabled in Rust LightWorld.
    if scenario == NativeScenario::CavesSurvival {
        let (lit, lguid) = observe_wilson_lantern_state(&sim, pg)?;
        if !lit || lguid.is_none() {
            return Err(RlError::Sim(
                "caves_survival equipped lantern failed to enable a positive-radius Rust light emitter"
                    .to_owned(),
            ));
        }
    } else if scenario == NativeScenario::AncientGuardian {
        let glg = Guid(ground_light_guid);
        let st = sim.host().state().borrow();
        let has_gl = st.lights.emitters().iter().any(|em| {
            em.enabled
                && em.calculated_radius() > 0.0
                && (em.guid == glg
                    || st
                        .entities
                        .get(em.guid)
                        .is_some_and(|r| r.valid && r.parent == Some(glg)))
        });
        if !has_gl {
            return Err(RlError::Sim(
                "ancient_guardian ground lantern failed to enable a positive-radius Rust light emitter"
                    .to_owned(),
            ));
        }
    }

    Ok(StagedTrialWorld {
        sim,
        player_guid: pg,
        staged_replay,
        telemetry: None,
    })
}

/// Boots a real Overworld/Caves `.npz` `dst_sim::Simulation` with `wilson` at world spawn and
/// `auto_reveal_minimap = true` for fog-gated MapUNet exploration trials (`F-001`, `F-042`).
pub fn spawn_mapunet_sim_world(
    scripts_zip: &Path,
    npz_path: &Path,
    seed: u64,
    replay_path: Option<PathBuf>,
) -> Result<StagedTrialWorld, RlError> {
    spawn_mapunet_sim_world_with_options(scripts_zip, None, false, npz_path, seed, replay_path)
}

/// Same as [`spawn_mapunet_sim_world`], accepting an optional real DST `data/` directory and
/// strict `require_real_anims` flag (`#104`, `F-053`, `F-001`, `F-042`).
pub fn spawn_mapunet_sim_world_with_options(
    scripts_zip: &Path,
    data_dir: Option<&Path>,
    require_real_anims: bool,
    npz_path: &Path,
    seed: u64,
    replay_path: Option<PathBuf>,
) -> Result<StagedTrialWorld, RlError> {
    // F-001: Protect --scripts-zip, --npz, optional --data-dir, and any existing destination BEFORE opening anything.
    let mut protected_inputs: Vec<(&str, &Path)> = vec![
        ("--scripts-zip", scripts_zip),
        ("--npz", npz_path),
    ];
    if let Some(dd) = data_dir {
        protected_inputs.push(("--data-dir", dd));
    }
    if let Some(ref dest) = replay_path {
        check_replay_destination_no_clobber(dest, &protected_inputs)?;
    }

    let scripts = Arc::new(
        ScriptsArchive::load_zip(scripts_zip).map_err(|e| RlError::Sim(e.to_string()))?,
    );
    let anim_catalog = load_rl_anim_catalog(data_dir, require_real_anims, seed, ShardKind::Surface)?;

    let staged_replay = match replay_path {
        Some(dest) => Some(StagedReplay::create(dest, &protected_inputs)?),
        None => None,
    };

    let cfg = SimConfig {
        world: WorldInput::Source(WorldSource::MapDatasetNpz {
            npz_path: npz_path.to_path_buf(),
            seed,
        }),
        seed,
        physics_backend: PhysicsBackendKind::FastDst,
        population_mode: SimPopulationMode::FullShard,
        auto_reveal_minimap: true,
        record_replay: staged_replay.as_ref().map(|s| s.staged_path().to_path_buf()),
        replay_label: "rl_mapunet_explore".to_owned(),
        scenario_id: "mapunet_frontier".to_owned(),
        ..SimConfig::default()
    };

    let mut sim = Simulation::new(cfg, scripts, anim_catalog)?;
    native_extractor(&sim)?;
    let spawn = sim.world_summary().spawn_pos;
    let is_caves = matches!(sim.world_summary().shard, ShardKind::Caves);
    let wilson_guid: u32 = sim
        .host()
        .lua()
        .load(
            r#"
            local sx, sz, is_caves = ...
            local w = SpawnPrefab("wilson")
            assert(w, "failed to spawn wilson")
            w.Transform:SetPosition(sx, 0, sz)
            if w.components.inventory and not w.components.inventory.isopen then
                w.components.inventory:Open()
            end
            table.insert(AllPlayers, w)
            ThePlayer = w
            -- #61 Bug #2: Equip a lit lantern in Caves exploration so Charlie does not kill Wilson.
            if is_caves then
                local lantern = SpawnPrefab("lantern")
                assert(lantern and lantern:IsValid(), "mapunet caves exploration failed to spawn lantern")
                assert(w.components.inventory:GiveItem(lantern), "mapunet caves exploration failed to give lantern")
                w.components.inventory:Equip(lantern)
                assert(lantern.components.machine, "mapunet caves lantern missing machine component")
                if not lantern.components.machine:IsOn() then
                    lantern.components.machine:TurnOn()
                end
            end
            return w.GUID
            "#,
        )
        .call((spawn.x as f64, spawn.z as f64, is_caves))?;

    let pg = Guid(wilson_guid);
    sim.set_player_guid(Some(pg));
    sim.wake_entity(pg)?;
    sync_enabled_light_emitters(&sim);
    Ok(StagedTrialWorld {
        sim,
        player_guid: pg,
        staged_replay,
        telemetry: None,
    })
}

/// Entity hydration scope when loading a real DST Overworld or Caves session save.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SavePopulationMode {
    /// Crop saved entities to a circular bubble of `roi_radius` around the spawn/player anchor.
    Roi,
    /// Hydrate all saved entities across the entire shard.
    Full,
}

/// Configuration for [`run_dst_save_session`], opening a real DST world snapshot (and optional
/// `SerializeUserSession` player file) strictly read-only inside `dst_sim::Simulation`.
#[derive(Clone, Debug)]
pub struct DstSaveRunConfig {
    pub save_path: PathBuf,
    pub player_path: Option<PathBuf>,
    pub shard: ShardKind,
    pub scripts_zip: PathBuf,
    pub data_dir: Option<PathBuf>,
    pub require_real_anims: bool,
    pub population: SavePopulationMode,
    pub roi_radius: f32,
    pub steps: u32,
    pub seed: u64,
    pub equip_lantern: bool,
    pub replay_path: Option<PathBuf>,
}

/// Structured report returned by [`run_dst_save_session`].
#[derive(Clone, Debug)]
pub struct DstSaveRunSummary {
    pub shard: ShardKind,
    pub width: u32,
    pub height: u32,
    pub session_identifier: String,
    pub world_cycles: u32,
    pub world_phase: String,
    pub world_season: String,
    pub total_source_entities: usize,
    pub cropped_source_entities: usize,
    pub hydrated_entities: usize,
    pub full_prefabs: usize,
    pub lightweight_records: usize,
    pub player_session_loaded: bool,
    /// `true` only when the world snapshot has a non-empty `session_identifier` AND at least one
    /// `MapExplorer` record in the player file matched it (`F-003`, `F-004`).
    pub player_session_identity_verified: bool,
    /// Decoded source prefab from the player session Lua record (e.g. `"wilson"`, `"wendy"`).
    pub player_prefab: Option<String>,
    /// Actual actor prefab spawned in `Simulation` for read-only inspection (currently `"wilson"`).
    pub spawned_prefab: String,
    /// Finite `data.health.health` value decoded from the player session, if present.
    pub player_saved_hp: Option<f32>,
    /// `true` when the player session indicates a dead/ghost survivor (`is_ghost == true` or
    /// `player_saved_hp <= 0.0`). Inspection falls back to a fresh alive Wilson and sets
    /// `player_hp_restored = false` (`F-012`).
    pub player_saved_is_ghost: bool,
    /// `true` when a positive finite saved HP was applied to Wilson (clamped to `maxhealth`).
    pub player_hp_restored: bool,
    pub recorded_maps_total: usize,
    pub recorded_maps_matched: usize,
    pub recorded_maps_unmatched: usize,
    pub recorded_map_inflated_bytes: usize,
    pub restored_fog_tiles: u32,
    pub seeable_tiles_start: u32,
    pub seeable_tiles_end: u32,
    pub player_start_pos: [f32; 3],
    pub player_end_pos: [f32; 3],
    pub player_start_hp: f32,
    pub player_end_hp: f32,
    /// Final observed state at the end of the run: `true` iff Wilson's `EQUIPSLOTS.HANDS` holds a
    /// valid `"lantern"` AND an enabled Rust light emitter with positive radius is attached to
    /// that lantern (`F-009`).
    pub lantern_equipped: bool,
    /// Final observed GUID of Wilson's active lantern light emitter (the lantern itself or its
    /// attached `_light` child), if active (`F-009`).
    pub lantern_light_guid: Option<Guid>,
    pub ticks_run: u32,
    pub replay_path: Option<PathBuf>,
}

struct ParsedPlayerMeta {
    prefab: String,
    pos: Option<Vec3>,
    health: Option<f32>,
    is_ghost: bool,
}

fn parse_strict_finite_lua_f32(val: &str, field: &str) -> Result<f32, RlError> {
    let parsed = lua_table::parse_lua_f32(val)
        .filter(|v| v.is_finite())
        .ok_or_else(|| {
            RlError::InvalidArg(format!(
                "player session field '{field}' must be a finite number, got {val:?}"
            ))
        })?;
    Ok(parsed)
}

/// If `src[start..]` begins with a Lua long-bracket string opener (`[[` or `[=[`...), returns
/// `Ok(Some(end_index))` right after the matching closing bracket, or `Err` if unterminated.
/// Returns `Ok(None)` if `src[start..]` is not a long-bracket opener (e.g. `[1]` or `["k"]`) (`F-026`).
fn skip_lua_long_string(src: &str, start: usize, ctx: &str) -> Result<Option<usize>, RlError> {
    let bytes = src.as_bytes();
    if bytes.get(start) != Some(&b'[') {
        return Ok(None);
    }
    let mut eq_count = 0usize;
    let mut k = start + 1;
    while bytes.get(k) == Some(&b'=') {
        eq_count += 1;
        k += 1;
    }
    if bytes.get(k) != Some(&b'[') {
        return Ok(None);
    }
    let close_pat = format!("]{}]", "=".repeat(eq_count));
    let body_start = k + 1;
    let Some(rel_end) = src[body_start..].find(&close_pat) else {
        return Err(RlError::InvalidArg(format!(
            "{ctx}: unterminated long-bracket string literal"
        )));
    };
    Ok(Some(body_start + rel_end + close_pat.len()))
}

/// Strips Lua line (`-- ...`) and long-bracket (`--[[ ... ]]`, `--[=[ ... ]=]`) comments outside
/// BOTH quoted string literals AND long-bracket string literals (`[[...]]`, `[=[...]=]`), while
/// rejecting unterminated block comments or long-bracket strings (`F-006`, `F-026`).
fn strip_lua_comments(src: &str) -> Result<String, RlError> {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
    let mut in_str = false;
    let mut quote = b'"';
    let mut esc = false;

    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            let ch = src[i..].chars().next().unwrap();
            out.push(ch);
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == quote {
                in_str = false;
            }
            i += ch.len_utf8();
            continue;
        }
        if b == b'"' || b == b'\'' {
            in_str = true;
            quote = b;
            out.push(b as char);
            i += 1;
            continue;
        }
        // F-026: Preserve Lua long-bracket strings verbatim so `--` inside `[[...]]` never
        // starts a comment and swallows subsequent fields!
        if b == b'[' {
            if let Some(end_idx) =
                skip_lua_long_string(src, i, "player session Lua payload")?
            {
                out.push_str(&src[i..end_idx]);
                i = end_idx;
                continue;
            }
        }
        if b == b'-' && bytes.get(i + 1) == Some(&b'-') {
            let after_dashes = i + 2;
            // Check for long-bracket block comment `--[=[ ... ]=]`.
            if bytes.get(after_dashes) == Some(&b'[') {
                if let Some(end_idx) =
                    skip_lua_long_string(src, after_dashes, "player session Lua block comment")?
                {
                    out.push(' ');
                    i = end_idx;
                    continue;
                }
            }
            // Single-line comment: consume until newline (preserving `\n`).
            i = after_dashes;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let ch = src[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    Ok(out)
}

/// Maximum nested Lua table depth allowed in non-executing player session validation (`F-026`).
const MAX_PLAYER_LUA_DEPTH: usize = 64;

/// Strictly parses a single quoted Lua string literal (`"..."` or `'...'`), handling standard
/// escapes and Lua `%q` 1-3 digit decimal escapes (`\0`..`\255`), while rejecting unclosed quotes,
/// unescaped newlines, or ANY trailing tokens such as concatenation (`"wilson" .. "extra"`) (`F-006`).
fn parse_strict_lua_string(val: &str, field: &str) -> Result<String, RlError> {
    let t = val.trim();
    let bytes = t.as_bytes();
    let Some(&quote) = bytes.first() else {
        return Err(RlError::InvalidArg(format!(
            "{field} must be a quoted string literal, got empty value"
        )));
    };
    if quote != b'"' && quote != b'\'' {
        return Err(RlError::InvalidArg(format!(
            "{field} must be a quoted string literal, got {val:?}"
        )));
    }
    let mut out = String::new();
    let mut i = 1usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\n' || b == b'\r' {
            return Err(RlError::InvalidArg(format!(
                "{field} string literal contains an unescaped newline"
            )));
        }
        if b == b'\\' {
            i += 1;
            let Some(&next_b) = bytes.get(i) else {
                return Err(RlError::InvalidArg(format!(
                    "{field} string literal has a dangling escape"
                )));
            };
            if next_b.is_ascii_digit() {
                let mut code: u32 = u32::from(next_b - b'0');
                i += 1;
                for _ in 0..2 {
                    if let Some(&d) = bytes.get(i) {
                        if d.is_ascii_digit() {
                            code = code * 10 + u32::from(d - b'0');
                            i += 1;
                            continue;
                        }
                    }
                    break;
                }
                if code > 255 {
                    return Err(RlError::InvalidArg(format!(
                        "{field} string literal contains out-of-range decimal escape '\\{code}'"
                    )));
                }
                out.push(char::from(code as u8));
                continue;
            }
            match next_b {
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'\\' => out.push('\\'),
                b'"' => out.push('"'),
                b'\'' => out.push('\''),
                b'a' => out.push('\x07'),
                b'b' => out.push('\x08'),
                b'f' => out.push('\x0c'),
                b'v' => out.push('\x0b'),
                b'\n' => out.push('\n'),
                _ => {
                    return Err(RlError::InvalidArg(format!(
                        "{field} string literal contains unsupported escape '\\{}'",
                        next_b as char
                    )));
                }
            }
            i += 1;
            continue;
        }
        if b == quote {
            let trailing = t[i + 1..].trim();
            if !trailing.is_empty() {
                return Err(RlError::InvalidArg(format!(
                    "{field} has unexpected trailing tokens after string literal: {trailing:?}"
                )));
            }
            return Ok(out);
        }
        let ch = t[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    Err(RlError::InvalidArg(format!(
        "{field} contains an unterminated string literal"
    )))
}

fn is_valid_lua_number_literal(raw: &str) -> bool {
    let t = raw.trim();
    if t.is_empty() {
        return false;
    }
    let s = t
        .strip_prefix('-')
        .or_else(|| t.strip_prefix('+'))
        .unwrap_or(t);
    if s.is_empty() {
        return false;
    }
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        return !hex.is_empty() && hex.bytes().all(|b| b.is_ascii_hexdigit());
    }
    let bytes = s.as_bytes();
    let mut i = 0usize;
    let mut int_digits = 0usize;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        int_digits += 1;
        i += 1;
    }
    let mut frac_digits = 0usize;
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            frac_digits += 1;
            i += 1;
        }
    }
    if int_digits == 0 && frac_digits == 0 {
        return false;
    }
    if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
        i += 1;
        if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
            i += 1;
        }
        let mut exp_digits = 0usize;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            exp_digits += 1;
            i += 1;
        }
        if exp_digits == 0 {
            return false;
        }
    }
    i == bytes.len() && t.parse::<f64>().is_ok_and(|v| v.is_finite())
}

fn validate_strict_lua_long_string(val: &str, ctx: &str) -> Result<(), RlError> {
    let t = val.trim();
    let bytes = t.as_bytes();
    if bytes.first() != Some(&b'[') {
        return Err(RlError::InvalidArg(format!("{ctx}: invalid long string")));
    }
    let mut eq_count = 0usize;
    let mut k = 1usize;
    while bytes.get(k) == Some(&b'=') {
        eq_count += 1;
        k += 1;
    }
    if bytes.get(k) != Some(&b'[') {
        return Err(RlError::InvalidArg(format!(
            "{ctx}: malformed long-bracket string opener"
        )));
    }
    let close_pat = format!("]{}]", "=".repeat(eq_count));
    let body_start = k + 1;
    let Some(rel_end) = t[body_start..].find(&close_pat) else {
        return Err(RlError::InvalidArg(format!(
            "{ctx}: unterminated long-bracket string literal"
        )));
    };
    let trailing = t[body_start + rel_end + close_pat.len()..].trim();
    if !trailing.is_empty() {
        return Err(RlError::InvalidArg(format!(
            "{ctx}: unexpected trailing tokens after long-bracket string: {trailing:?}"
        )));
    }
    Ok(())
}

/// Splits top-level comma/semicolon-separated entries of a Lua table body, skipping both quoted
/// strings AND long-bracket strings (`[[...]]`, `[=[...]=]`), while rejecting unbalanced
/// delimiters and empty separators (`F-006`, `F-026`).
fn split_strict_lua_table_entries<'a>(
    table_inner: &'a str,
    ctx: &str,
) -> Result<Vec<&'a str>, RlError> {
    let trimmed = table_inner.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let bytes = trimmed.as_bytes();
    let mut entries: Vec<&'a str> = Vec::new();
    let mut brace_depth = 0usize;
    let mut bracket_depth = 0usize;
    let mut paren_depth = 0usize;
    let mut in_str = false;
    let mut quote = b'"';
    let mut esc = false;
    let mut start = 0usize;
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == quote {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if b == b'[' {
            if let Some(end_idx) = skip_lua_long_string(trimmed, i, ctx)? {
                i = end_idx;
                continue;
            }
        }
        match b {
            b'"' | b'\'' => {
                in_str = true;
                quote = b;
            }
            b'{' => brace_depth += 1,
            b'}' => {
                if brace_depth == 0 {
                    return Err(RlError::InvalidArg(format!(
                        "{ctx}: unexpected closing brace"
                    )));
                }
                brace_depth -= 1;
            }
            b'[' => bracket_depth += 1,
            b']' => {
                if bracket_depth == 0 {
                    return Err(RlError::InvalidArg(format!(
                        "{ctx}: unexpected closing bracket"
                    )));
                }
                bracket_depth -= 1;
            }
            b'(' => paren_depth += 1,
            b')' => {
                if paren_depth == 0 {
                    return Err(RlError::InvalidArg(format!(
                        "{ctx}: unexpected closing parenthesis"
                    )));
                }
                paren_depth -= 1;
            }
            b',' | b';' if brace_depth == 0 && bracket_depth == 0 && paren_depth == 0 => {
                let seg = trimmed[start..i].trim();
                if seg.is_empty() {
                    return Err(RlError::InvalidArg(format!(
                        "{ctx}: malformed empty table entry near separator"
                    )));
                }
                entries.push(seg);
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    if in_str || brace_depth != 0 || bracket_depth != 0 || paren_depth != 0 {
        return Err(RlError::InvalidArg(format!(
            "{ctx}: unbalanced delimiters or unterminated string literal"
        )));
    }
    let last = trimmed[start..].trim();
    if !last.is_empty() {
        entries.push(last);
    }
    Ok(entries)
}

fn find_top_level_assign(entry: &str, ctx: &str) -> Result<Option<usize>, RlError> {
    let eb = entry.as_bytes();
    let mut bd = 0usize;
    let mut brd = 0usize;
    let mut pd = 0usize;
    let mut instr = false;
    let mut q = b'"';
    let mut es = false;
    let mut i = 0usize;

    while i < eb.len() {
        let b = eb[i];
        if instr {
            if es {
                es = false;
            } else if b == b'\\' {
                es = true;
            } else if b == q {
                instr = false;
            }
            i += 1;
            continue;
        }
        if b == b'[' {
            if let Some(end_idx) = skip_lua_long_string(entry, i, ctx)? {
                i = end_idx;
                continue;
            }
        }
        match b {
            b'"' | b'\'' => {
                instr = true;
                q = b;
            }
            b'{' => bd += 1,
            b'}' => bd = bd.saturating_sub(1),
            b'[' => brd += 1,
            b']' => brd = brd.saturating_sub(1),
            b'(' => pd += 1,
            b')' => pd = pd.saturating_sub(1),
            b'=' if bd == 0 && brd == 0 && pd == 0 => {
                if eb.get(i + 1) == Some(&b'=') {
                    return Err(RlError::InvalidArg(format!(
                        "{ctx}: unexpected '==' operator in literal entry {entry:?}"
                    )));
                }
                return Ok(Some(i));
            }
            _ => {}
        }
        i += 1;
    }
    Ok(None)
}

fn parse_strict_lua_table_key(raw_k: &str, ctx: &str) -> Result<String, RlError> {
    if raw_k.starts_with('[') && raw_k.ends_with(']') && raw_k.len() >= 2 {
        let inner_k = raw_k[1..raw_k.len() - 1].trim();
        if inner_k.starts_with('"') || inner_k.starts_with('\'') {
            parse_strict_lua_string(inner_k, ctx)
        } else if inner_k.parse::<i64>().is_ok() || is_valid_lua_number_literal(inner_k) {
            Ok(inner_k.to_owned())
        } else {
            Err(RlError::InvalidArg(format!(
                "{ctx}: unsupported bracketed key {raw_k:?}"
            )))
        }
    } else if is_valid_lua_ident(raw_k) {
        Ok(raw_k.to_owned())
    } else {
        Err(RlError::InvalidArg(format!(
            "{ctx}: invalid table key {raw_k:?}"
        )))
    }
}

/// Validates complete non-executing Lua literal value grammar (`nil`, `true`, `false`, finite
/// number literal, quoted/long string literal, or recursively valid table literal) for EVERY
/// field — including ignored fields — so missing commas like `data={other=1 health={health=12}}`
/// fail fast instead of swallowing adjacent fields (`F-026`).
fn validate_strict_lua_value(val: &str, ctx: &str, depth: usize) -> Result<(), RlError> {
    if depth > MAX_PLAYER_LUA_DEPTH {
        return Err(RlError::InvalidArg(format!(
            "{ctx}: Lua literal nesting exceeded max depth {MAX_PLAYER_LUA_DEPTH}"
        )));
    }
    let t = val.trim();
    if t.is_empty() {
        return Err(RlError::InvalidArg(format!("{ctx}: empty Lua literal value")));
    }
    if matches!(t, "nil" | "true" | "false") {
        return Ok(());
    }
    if is_valid_lua_number_literal(t) {
        return Ok(());
    }
    if t.starts_with('"') || t.starts_with('\'') {
        let _ = parse_strict_lua_string(t, ctx)?;
        return Ok(());
    }
    if t.starts_with('[') {
        return validate_strict_lua_long_string(t, ctx);
    }
    if t.starts_with('{') {
        let inner = strip_balanced_table_exact(t, ctx)?;
        let entries = split_strict_lua_table_entries(inner, ctx)?;
        for entry in entries {
            if let Some(eq_idx) = find_top_level_assign(entry, ctx)? {
                let raw_k = entry[..eq_idx].trim();
                let raw_v = entry[eq_idx + 1..].trim();
                let _ = parse_strict_lua_table_key(raw_k, ctx)?;
                validate_strict_lua_value(raw_v, ctx, depth + 1)?;
            } else {
                validate_strict_lua_value(entry, ctx, depth + 1)?;
            }
        }
        return Ok(());
    }
    Err(RlError::InvalidArg(format!(
        "{ctx}: malformed or non-literal Lua value {t:?}"
    )))
}

/// Extracts the inner body of a single balanced `{ ... }` table literal, skipping both quoted
/// strings AND long-bracket strings (`[[...]]`, `[=[...]=]`), and rejecting trailing tokens (`F-006`, `F-026`).
fn strip_balanced_table_exact<'a>(val: &'a str, ctx: &str) -> Result<&'a str, RlError> {
    let t = val.trim();
    if !t.starts_with('{') {
        return Err(RlError::InvalidArg(format!(
            "{ctx} must be a table literal"
        )));
    }
    let bytes = t.as_bytes();
    let mut depth = 0usize;
    let mut in_str = false;
    let mut quote = b'"';
    let mut esc = false;
    let mut i = 0usize;
    let mut close_idx: Option<usize> = None;

    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == quote {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if b == b'[' {
            if let Some(end_idx) = skip_lua_long_string(t, i, ctx)? {
                i = end_idx;
                continue;
            }
        }
        match b {
            b'"' | b'\'' => {
                in_str = true;
                quote = b;
            }
            b'{' => depth += 1,
            b'}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    close_idx = Some(i);
                    break;
                }
            }
            _ => {}
        }
        i += 1;
    }
    let Some(end_brace) = close_idx else {
        return Err(RlError::InvalidArg(format!(
            "{ctx} has unbalanced table braces"
        )));
    };
    let trailing = t[end_brace + 1..].trim();
    if !trailing.is_empty() {
        return Err(RlError::InvalidArg(format!(
            "{ctx} has unexpected trailing tokens after table literal: {trailing:?}"
        )));
    }
    Ok(&t[1..end_brace])
}

fn is_valid_lua_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Strictly splits a Lua key-value table body into `(key, value)` pairs AND validates complete
/// non-executing Lua literal value grammar on EVERY entry (`F-006`, `F-026`).
fn parse_strict_kv_table<'a>(
    table_inner: &'a str,
    ctx: &str,
) -> Result<Vec<(String, &'a str)>, RlError> {
    let entries = split_strict_lua_table_entries(table_inner, ctx)?;
    let mut out = Vec::with_capacity(entries.len());
    for entry in entries {
        let Some(eq_idx) = find_top_level_assign(entry, ctx)? else {
            return Err(RlError::InvalidArg(format!(
                "{ctx}: malformed entry {entry:?} (expected key=value)"
            )));
        };
        let raw_k = entry[..eq_idx].trim();
        let raw_v = entry[eq_idx + 1..].trim();
        if raw_v.is_empty() {
            return Err(RlError::InvalidArg(format!(
                "{ctx}: missing value for key {raw_k:?}"
            )));
        }
        let key = parse_strict_lua_table_key(raw_k, ctx)?;
        validate_strict_lua_value(raw_v, ctx, 0)?;
        out.push((key, raw_v));
    }
    Ok(out)
}

/// Strictly validates a `SerializeUserSession` Lua player record WITHOUT executing Lua (`F-006`).
///
/// Strips Lua comments cleanly outside string literals, requires a single top-level
/// `return { ... }` key-value table with no unexpected trailing tokens, strictly parses nested
/// `data` and `data.health` tables without dropping malformed entries, requires a non-empty
/// complete string literal `prefab`, paired finite `(x, z)` (and optional `y`), optional boolean
/// `is_ghost`, and optional finite `data.health.health`.
fn parse_and_validate_player_lua(lua_src: &str) -> Result<ParsedPlayerMeta, RlError> {
    if lua_src.trim().is_empty() {
        return Err(RlError::InvalidArg(
            "player session file contains an empty Lua payload".to_owned(),
        ));
    }
    let cleaned = strip_lua_comments(lua_src)?;
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return Err(RlError::InvalidArg(
            "player session file contains an empty Lua payload".to_owned(),
        ));
    }
    let Some(after_kw) = trimmed.strip_prefix("return") else {
        return Err(RlError::InvalidArg(
            "player session Lua payload must start with 'return { ... }'".to_owned(),
        ));
    };
    if !after_kw
        .as_bytes()
        .first()
        .is_some_and(|b| b.is_ascii_whitespace() || *b == b'{')
    {
        return Err(RlError::InvalidArg(
            "player session Lua payload must start with 'return { ... }'".to_owned(),
        ));
    }
    let table_src = after_kw.trim_start();
    let table_trimmed = table_src.trim_end();
    let table_no_semi = table_trimmed.strip_suffix(';').unwrap_or(table_trimmed);
    let inner = strip_balanced_table_exact(table_no_semi, "player session Lua payload")?;

    let fields = parse_strict_kv_table(inner, "player session Lua table")?;
    if fields.is_empty() {
        return Err(RlError::InvalidArg(
            "player session Lua table is empty".to_owned(),
        ));
    }

    let mut prefab: Option<String> = None;
    let mut x_val: Option<f32> = None;
    let mut y_val: Option<f32> = None;
    let mut z_val: Option<f32> = None;
    let mut health: Option<f32> = None;
    let mut is_ghost = false;

    for (k, v) in fields {
        match k.as_str() {
            "prefab" => {
                let s = parse_strict_lua_string(v, "player session field 'prefab'")?;
                if s.is_empty() {
                    return Err(RlError::InvalidArg(
                        "player session field 'prefab' must be a non-empty string literal"
                            .to_owned(),
                    ));
                }
                prefab = Some(s);
            }
            "x" => x_val = Some(parse_strict_finite_lua_f32(v, "x")?),
            "y" => y_val = Some(parse_strict_finite_lua_f32(v, "y")?),
            "z" => z_val = Some(parse_strict_finite_lua_f32(v, "z")?),
            "is_ghost" => {
                is_ghost = lua_table::parse_lua_bool(v).ok_or_else(|| {
                    RlError::InvalidArg(format!(
                        "player session field 'is_ghost' must be a boolean, got {v:?}"
                    ))
                })?;
            }
            "data" if v.trim() != "nil" => {
                let data_inner =
                    strip_balanced_table_exact(v, "player session field 'data'")?;
                let data_fields =
                    parse_strict_kv_table(data_inner, "player session field 'data'")?;
                for (dk, dv) in data_fields {
                    if dk == "health" && dv.trim() != "nil" {
                        let hp_inner = strip_balanced_table_exact(
                            dv,
                            "player session field 'data.health'",
                        )?;
                        let hp_fields = parse_strict_kv_table(
                            hp_inner,
                            "player session field 'data.health'",
                        )?;
                        for (hk, hv) in hp_fields {
                            if hk == "health" && hv.trim() != "nil" {
                                health =
                                    Some(parse_strict_finite_lua_f32(hv, "data.health.health")?);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    let prefab = prefab.ok_or_else(|| {
        RlError::InvalidArg(
            "player session Lua table is missing required string field 'prefab'".to_owned(),
        )
    })?;

    let pos = match (x_val, y_val, z_val) {
        (Some(x), y, Some(z)) => Some(Vec3::new(x, y.unwrap_or(0.0), z)),
        (None, None, None) => None,
        _ => {
            return Err(RlError::InvalidArg(
                "player session must supply both 'x' and 'z' coordinates together (and never 'y' alone)"
                    .to_owned(),
            ));
        }
    };

    let is_ghost = is_ghost || health.is_some_and(|h| h <= 0.0);
    Ok(ParsedPlayerMeta {
        prefab,
        pos,
        health,
        is_ghost,
    })
}

/// Validates that a world spawn position has finite `(x, y, z)` and lies within the map's
/// `[0..width) × [0..height)` tile bounds via the shared [`dst_world::WorldMap::point_to_tile_xy_checked`]
/// transform (`F-002`, `F-017`).
fn validate_spawn_pos_in_map(
    pos: Vec3,
    map: &dst_world::WorldMap,
    origin: &str,
) -> Result<(), RlError> {
    if !pos.x.is_finite() || !pos.y.is_finite() || !pos.z.is_finite() {
        return Err(RlError::InvalidArg(format!(
            "{origin} spawn position has non-finite coordinate(s): ({}, {}, {})",
            pos.x, pos.y, pos.z
        )));
    }
    if map.point_to_tile_xy_checked(pos.x, pos.z).is_none() {
        return Err(RlError::InvalidArg(format!(
            "{origin} spawn position ({:.3}, {:.3}, {:.3}) lies outside {}x{} world map bounds",
            pos.x, pos.y, pos.z, map.width, map.height
        )));
    }
    Ok(())
}

fn paths_alias_existing_file(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    if let (Ok(ca), Ok(cb)) = (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        if ca == cb {
            return true;
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let (Ok(ma), Ok(mb)) = (std::fs::metadata(a), std::fs::metadata(b)) {
            if ma.dev() == mb.dev() && ma.ino() == mb.ino() {
                return true;
            }
        }
    }
    false
}

/// Pre-flight no-clobber & read-only input alias protection for `--replay` (`F-001`).
pub(crate) fn check_replay_destination_no_clobber(
    dest: &Path,
    protected_inputs: &[(&str, &Path)],
) -> Result<(), RlError> {
    if dest.as_os_str().is_empty() {
        return Err(RlError::InvalidArg(
            "replay output path must not be empty".to_owned(),
        ));
    }
    match std::fs::symlink_metadata(dest) {
        Ok(_) => {
            for &(label, inp) in protected_inputs {
                if paths_alias_existing_file(dest, inp) {
                    return Err(RlError::InvalidArg(format!(
                        "replay output path {} aliases read-only input {label} ({}); refusing to overwrite",
                        dest.display(),
                        inp.display()
                    )));
                }
            }
            Err(RlError::InvalidArg(format!(
                "replay output path {} already exists (refusing to overwrite; choose a new path)",
                dest.display()
            )))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(RlError::io(dest, e)),
    }
}

/// Exclusively created private staging directory for failure-safe, atomic, no-clobber replay
/// publishing (`F-001`, `F-005`). Always deletes itself + any unfinalized staged replay on `Drop`.
struct ReplayStagingGuard {
    dir: PathBuf,
    staged_file: PathBuf,
}

impl ReplayStagingGuard {
    fn create_for_dest(dest: &Path) -> Result<Self, RlError> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static STAGE_SEQ: AtomicU64 = AtomicU64::new(0);

        let parent = dest
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        if !parent.exists() {
            std::fs::create_dir_all(parent).map_err(|e| RlError::io(parent, e))?;
        }
        let pid = std::process::id();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);

        for _ in 0..64 {
            let seq = STAGE_SEQ.fetch_add(1, Ordering::Relaxed);
            let candidate = parent.join(format!(".dst_replay_stage_{pid}_{nanos}_{seq}"));
            let mut builder = std::fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                builder.mode(0o700);
            }
            match builder.create(&candidate) {
                Ok(()) => {
                    let staged_file = candidate.join("replay.dstreplay");
                    return Ok(Self {
                        dir: candidate,
                        staged_file,
                    });
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(RlError::io(candidate, e)),
            }
        }
        Err(RlError::InvalidArg(format!(
            "exhausted unique staging directory names under {}",
            parent.display()
        )))
    }

    fn staged_path(&self) -> &Path {
        &self.staged_file
    }

    /// Publishes the finalized staged replay at `dest` atomically without clobbering any existing
    /// file, directory, symlink, or dangling symlink (`hard_link` returns `AlreadyExists`).
    fn publish_no_clobber(self, dest: &Path) -> Result<(), RlError> {
        std::fs::hard_link(&self.staged_file, dest).map_err(|e| {
            if e.kind() == std::io::ErrorKind::AlreadyExists {
                RlError::InvalidArg(format!(
                    "replay output path {} already exists (refusing to overwrite)",
                    dest.display()
                ))
            } else {
                RlError::io(dest, e)
            }
        })
        // `self` drops here and deletes `self.dir` + `self.staged_file`, leaving only `dest`.
    }
}

impl Drop for ReplayStagingGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn read_sim_player_pos_and_hp(sim: &Simulation, pg: Guid) -> Result<([f32; 3], f32), RlError> {
    let pos = sim.host().state().borrow().entities.world_position(pg);
    let hp: f64 = sim
        .host()
        .lua()
        .load(
            r#"
            local g = ...
            local p = Ents[g]
            if p and p.components and p.components.health and p.components.health.currenthealth then
                return tonumber(p.components.health.currenthealth) or 0.0
            end
            return 0.0
            "#,
        )
        .call(pg.0)?;
    Ok(([pos.x, pos.y, pos.z], hp as f32))
}

/// Observes Wilson's real equipped `"lantern"` in `EQUIPSLOTS.HANDS` AND verifies an enabled Rust
/// light emitter with positive radius belongs to that lantern (either `lantern.Light`, its
/// `lantern._light` entity which DST reparents onto `owner` while equipped, or any valid child of
/// `lantern`) (`F-009`).
fn observe_wilson_lantern_state(
    sim: &Simulation,
    pg: Guid,
) -> Result<(bool, Option<Guid>), RlError> {
    let (lantern_guid_raw, child_light_guid_raw): (u32, u32) = sim
        .host()
        .lua()
        .load(
            r#"
            local g = ...
            local p = Ents[g]
            if not (p and p:IsValid() and p.components and p.components.inventory) then
                return 0, 0
            end
            local eq = p.components.inventory:GetEquippedItem(EQUIPSLOTS.HANDS)
            if eq and eq:IsValid() and eq.prefab == "lantern" then
                local lg = (eq._light and eq._light:IsValid() and eq._light.GUID) or 0
                return eq.GUID, lg
            end
            return 0, 0
            "#,
        )
        .call(pg.0)?;
    if lantern_guid_raw == 0 {
        return Ok((false, None));
    }
    let lantern_guid = Guid(lantern_guid_raw);
    let child_light_guid = (child_light_guid_raw != 0).then_some(Guid(child_light_guid_raw));
    let st = sim.host().state().borrow();
    let light_guid = st
        .lights
        .emitters()
        .iter()
        .find(|em| {
            em.enabled
                && em.calculated_radius() > 0.0
                && (em.guid == lantern_guid
                    || child_light_guid == Some(em.guid)
                    || st
                        .entities
                        .get(em.guid)
                        .is_some_and(|r| r.valid && r.parent == Some(lantern_guid)))
        })
        .map(|em| em.guid);
    Ok((light_guid.is_some(), light_guid))
}

pub(crate) fn sync_enabled_light_emitters(sim: &Simulation) {
    let mut st = sim.host().state().borrow_mut();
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

/// Opens a real DST Overworld or Caves save snapshot (and optional `SerializeUserSession` player
/// file) strictly read-only, validates player & session identity, restores session- and
/// dimension-matching `MapExplorer` fog tiles, hydrates the world inside `dst_sim::Simulation`,
/// spawns Wilson (with optional verified lit lantern), advances `cfg.steps` 30 Hz ticks (with
/// `--steps 0` capturing the initial tick-0 snapshot frame), and atomically publishes any
/// `DSTRPL01` v2 `.dstreplay` without clobbering existing files or inputs.
pub fn run_dst_save_session(cfg: &DstSaveRunConfig) -> Result<DstSaveRunSummary, RlError> {
    run_dst_save_session_inner(cfg, None, None)
}

type StagingHook<'a> = &'a dyn Fn(&mut Simulation, Option<&Path>) -> Result<(), RlError>;

fn run_dst_save_session_inner(
    cfg: &DstSaveRunConfig,
    post_boot_hook: Option<StagingHook<'_>>,
    post_observe_hook: Option<StagingHook<'_>>,
) -> Result<DstSaveRunSummary, RlError> {
    if !matches!(cfg.shard, ShardKind::Surface | ShardKind::Caves) {
        return Err(RlError::InvalidArg(format!(
            "load-save only supports surface or caves shards, got {:?}",
            cfg.shard
        )));
    }
    if !cfg.roi_radius.is_finite() || cfg.roi_radius <= 0.0 {
        return Err(RlError::InvalidArg(format!(
            "roi_radius must be finite and > 0.0, got {}",
            cfg.roi_radius
        )));
    }

    // F-001: Enforce no-clobber & read-only input alias protection BEFORE opening/creating anything.
    if let Some(ref replay_dest) = cfg.replay_path {
        let mut protected: Vec<(&str, &Path)> = vec![
            ("--save", cfg.save_path.as_path()),
            ("--scripts-zip", cfg.scripts_zip.as_path()),
        ];
        if let Some(ref p) = cfg.player_path {
            protected.push(("--player", p.as_path()));
        }
        check_replay_destination_no_clobber(replay_dest, &protected)?;
    }

    // Read snapshot (+ optional player save) strictly read-only once to obtain exact pre-crop
    // entity count, spawn/player anchor position, and validated player session metadata.
    let mut parsed = load_dst_save(
        &cfg.save_path,
        cfg.player_path.as_deref(),
        Some(cfg.shard),
        PopulationMode::FullWorld,
    )
    .map_err(RlError::World)?;

    let session_identifier = parsed.meta.session_identifier.trim().to_owned();
    let has_snap_sid = !session_identifier.is_empty();

    let mut player_prefab: Option<String> = None;
    let mut player_saved_hp: Option<f32> = None;
    let mut player_saved_is_ghost = false;
    let mut player_session_identity_verified = false;
    let mut player_supplied_pos = false;

    if cfg.player_path.is_some() {
        let ps = parsed.player_session.as_ref().ok_or_else(|| {
            RlError::InvalidArg("player session could not be decoded".to_owned())
        })?;
        // F-006: Strict non-executing validation of player Lua structure & fields.
        let meta = parse_and_validate_player_lua(&ps.lua_source)?;
        if ps.raw_tail.is_some() && ps.recorded_maps.is_empty() {
            return Err(RlError::InvalidArg(
                "player session contains an unreadable MapExplorer tail".to_owned(),
            ));
        }
        for rec in &ps.recorded_maps {
            if rec.inflated_payload.is_none() {
                return Err(RlError::InvalidArg(format!(
                    "player session MapExplorer record {:?} failed Klei zlib decompression",
                    rec.session_id
                )));
            }
        }

        // F-003 / F-004: Strict session identity check BEFORE accepting player pos/HP/fog!
        // Never treat an empty snapshot `session_identifier` as matching any fog record.
        let matched_count = if has_snap_sid {
            ps.recorded_maps
                .iter()
                .filter(|r| !r.session_id.is_empty() && r.session_id == session_identifier)
                .count()
        } else {
            0
        };
        if has_snap_sid && !ps.recorded_maps.is_empty() && matched_count == 0 {
            let found_ids: Vec<&str> = ps
                .recorded_maps
                .iter()
                .map(|r| r.session_id.as_str())
                .collect();
            return Err(RlError::InvalidArg(format!(
                "player session mismatch: snapshot session_identifier is {:?}, but player MapExplorer records belong to {:?} (0 matching records)",
                session_identifier, found_ids
            )));
        }
        player_session_identity_verified = has_snap_sid && matched_count > 0;
        player_prefab = Some(meta.prefab);
        player_saved_hp = meta.health;
        player_saved_is_ghost = meta.is_ghost;
        if let Some(ppos) = meta.pos {
            parsed.spawn_pos = ppos;
            player_supplied_pos = true;
        }
    }

    // F-002: Validate final spawn position (player-supplied OR fallback portal/world anchor) for
    // finiteness and XZ tile bounds BEFORE cropping, loading scripts, or creating staging dirs.
    let anchor_pos = parsed.spawn_pos;
    let spawn_origin = if player_supplied_pos {
        "player session"
    } else {
        "world snapshot anchor"
    };
    validate_spawn_pos_in_map(anchor_pos, &parsed.map, spawn_origin)?;

    let total_source_entities = parsed.entities.len();
    let sim_population_mode = match cfg.population {
        SavePopulationMode::Roi => {
            let r2 = f64::from(cfg.roi_radius) * f64::from(cfg.roi_radius);
            parsed.entities.retain(|e| {
                let dx = f64::from(e.x) - f64::from(anchor_pos.x);
                let dz = f64::from(e.z) - f64::from(anchor_pos.z);
                dx.is_finite() && dz.is_finite() && dx * dx + dz * dz <= r2
            });
            SimPopulationMode::RoiCrop {
                center: anchor_pos,
                radius: cfg.roi_radius,
            }
        }
        SavePopulationMode::Full => SimPopulationMode::FullShard,
    };
    let cropped_source_entities = parsed.entities.len();

    let mut loaded = parsed.into_loaded_world();

    // F-003: Import a `MapExplorer` fog record ONLY when snapshot `session_identifier` is
    // non-empty AND strictly equals `rec.session_id` AND dimensions match. Clear `dirty_revealed`
    // after restoration so initial fog lives solely in `ReplayStaticWorld.initial_fog_bitset`
    // (never duplicated in tick-0 or tick-1 `fog_deltas`).
    let mut recorded_maps_total = 0usize;
    let mut recorded_maps_matched = 0usize;
    let mut recorded_maps_unmatched = 0usize;
    let mut recorded_map_inflated_bytes = 0usize;
    if let Some(ref ps) = loaded.player_session {
        recorded_maps_total = ps.recorded_maps.len();
        for rec in &ps.recorded_maps {
            let session_matches =
                has_snap_sid && !rec.session_id.is_empty() && rec.session_id == session_identifier;
            if !session_matches {
                recorded_maps_unmatched += 1;
                continue;
            }
            recorded_maps_matched += 1;
            if let Some(ref inf) = rec.inflated_payload {
                recorded_map_inflated_bytes =
                    recorded_map_inflated_bytes.saturating_add(inf.len());
            }
            let _learned = loaded
                .map_explorer
                .learn_recorded_map(&rec.raw_payload)
                .map_err(RlError::World)?;
        }
        loaded.map_explorer.dirty_revealed.clear();
    }
    let restored_fog_tiles = loaded.map_explorer.get_seeable_tile_count();

    let scripts = Arc::new(
        ScriptsArchive::load_zip(&cfg.scripts_zip).map_err(|e| RlError::Sim(e.to_string()))?,
    );
    let anim_catalog = load_rl_anim_catalog(
        cfg.data_dir.as_deref(),
        cfg.require_real_anims,
        cfg.seed,
        cfg.shard,
    )?;

    // F-001 / F-005: Create exclusively owned private staging directory ONLY after all input
    // validations & script/anim loads pass; publish atomically with no-clobber ONLY after full
    // simulation + replay finalization succeeds.
    let staging_guard = match cfg.replay_path {
        Some(ref dest) => Some(ReplayStagingGuard::create_for_dest(dest)?),
        None => None,
    };

    let world_source = WorldSource::DstSave {
        snapshot_path: cfg.save_path.clone(),
        user_session_path: cfg.player_path.clone(),
        shard: cfg.shard,
    };
    // F-008: Path-free descriptor safe to store in replay metadata (zero paths / usernames / KU_ IDs).
    let world_source_desc = world_source.sanitized_desc();
    let world_input = WorldInput::Source(world_source);
    let replay_label = match cfg.shard {
        ShardKind::Caves => "dst_save_caves".to_owned(),
        _ => "dst_save_surface".to_owned(),
    };
    let scenario_id = "load_save".to_owned();

    let sim_cfg = SimConfig {
        world: world_input,
        seed: cfg.seed,
        physics_backend: PhysicsBackendKind::FastDst,
        population_mode: sim_population_mode,
        ambient_rgb: None,
        auto_reveal_minimap: true,
        // For `steps > 0`, stream into the private staged file via Simulation's native
        // ReplayWriter; for `steps == 0`, snapshot tick 0 into the staged file after Wilson spawn.
        record_replay: if cfg.steps > 0 {
            staging_guard.as_ref().map(|g| g.staged_path().to_path_buf())
        } else {
            None
        },
        replay_label: replay_label.clone(),
        scenario_id: scenario_id.clone(),
        ..SimConfig::default()
    };

    let mut sim = Simulation::from_loaded_world(sim_cfg, loaded, scripts, anim_catalog)?;
    if let Some(hook) = post_boot_hook {
        hook(&mut sim, staging_guard.as_ref().map(|g| g.staged_path()))?;
    }

    let initial_static_world = if cfg.steps == 0 && staging_guard.is_some() {
        Some(build_static_world(&sim.host().state().borrow()))
    } else {
        None
    };

    let spawn = sim.world_summary().spawn_pos;
    // F-012: Only restore positive saved HP for alive survivors; dead/ghost saves fall back cleanly
    // to fresh Wilson (150 HP) while transparently reporting `player_saved_is_ghost = true` and
    // `player_hp_restored = false`.
    let apply_saved_hp = if !player_saved_is_ghost {
        player_saved_hp.filter(|h| h.is_finite() && *h > 0.0)
    } else {
        None
    };
    let saved_hp_arg: f64 = apply_saved_hp.map(f64::from).unwrap_or(-1.0);

    let (wilson_guid, hp_applied): (u32, bool) = sim
        .host()
        .lua()
        .load(
            r#"
            local sx, sy, sz, saved_hp, equip_lantern = ...
            local w = SpawnPrefab("wilson")
            assert(w, "failed to spawn wilson")
            w.Transform:SetPosition(sx, sy, sz)
            local hp_applied = false
            if saved_hp > 0 and w.components and w.components.health then
                local max_hp = w.components.health.maxhealth or 150
                w.components.health:SetCurrentHealth(math.min(saved_hp, max_hp))
                hp_applied = true
            end
            table.insert(AllPlayers, w)
            ThePlayer = w
            if equip_lantern then
                local lantern = SpawnPrefab("lantern")
                assert(lantern, "failed to spawn lantern")
                assert(w.components.inventory:GiveItem(lantern), "failed to add lantern to Wilson inventory")
                w.components.inventory:Equip(lantern)
                local eq = w.components.inventory:GetEquippedItem(EQUIPSLOTS.HANDS)
                assert(eq == lantern and eq.prefab == "lantern", "failed to equip lantern in Wilson hands slot")
                if lantern.components.machine and not lantern.components.machine:IsOn() then
                    lantern.components.machine:TurnOn()
                end
                local lit = (lantern.Light and lantern.Light:IsEnabled())
                    or (lantern._light and lantern._light:IsValid() and lantern._light.Light and lantern._light.Light:IsEnabled())
                assert(lit, "equipped lantern failed to enable its light emitter")
            end
            return w.GUID, hp_applied
            "#,
        )
        .call((
            spawn.x as f64,
            spawn.y as f64,
            spawn.z as f64,
            saved_hp_arg,
            cfg.equip_lantern,
        ))?;

    let pg = Guid(wilson_guid);
    sim.set_player_guid(Some(pg));
    sim.wake_entity(pg)?;
    sync_enabled_light_emitters(&sim);

    // F-009: Independently verify equipped lantern + active Rust light emitter right after init.
    if cfg.equip_lantern {
        let (init_lit, init_guid) = observe_wilson_lantern_state(&sim, pg)?;
        if !init_lit || init_guid.is_none() {
            return Err(RlError::Sim(
                "equipped lantern does not have an active enabled Rust light emitter after initialization"
                    .to_owned(),
            ));
        }
    }

    let (player_start_pos, player_start_hp) = read_sim_player_pos_and_hp(&sim, pg)?;
    let seeable_tiles_start = sim.host().state().borrow().map_explorer.get_seeable_tile_count();

    if cfg.steps == 0 {
        // Reveal Wilson's initial vision radius at tick 0 so inspection + initial snapshot match
        // live spawn visibility even without advancing simulation ticks.
        {
            let mut st = sim.host().state().borrow_mut();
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
        if let (Some(guard), Some(static_world)) = (staging_guard.as_ref(), initial_static_world) {
            let frame0 = sim.capture_replay_frame()?;
            let meta = ReplayMetadata {
                label: replay_label,
                world_source: world_source_desc,
                shard: shard_to_replay(cfg.shard),
                scenario_id,
                seed: cfg.seed,
                ..ReplayMetadata::default()
            };
            let mut writer = ReplayWriter::create(guard.staged_path(), meta, static_world)?;
            writer.push_frame(&frame0)?;
            writer.finish()?;
        }
    } else {
        for _ in 0..cfg.steps {
            sim.step_tick()?;
        }
        sim.finish_replay()?;
    }

    // F-018: Keep `staging_guard` alive through ALL fallible final observations & summary prep
    // and publish ONCE at the very end only after every fallible operation has succeeded.
    let (player_end_pos, player_end_hp) = read_sim_player_pos_and_hp(&sim, pg)?;
    let (lantern_equipped, lantern_light_guid) = observe_wilson_lantern_state(&sim, pg)?;
    let seeable_tiles_end = sim.host().state().borrow().map_explorer.get_seeable_tile_count();
    let ws = sim.world_summary().clone();
    if let Some(hook) = post_observe_hook {
        hook(&mut sim, staging_guard.as_ref().map(|g| g.staged_path()))?;
    }

    let summary = DstSaveRunSummary {
        shard: ws.shard,
        width: ws.width,
        height: ws.height,
        session_identifier,
        world_cycles: ws.world_cycles,
        world_phase: ws.world_phase,
        world_season: ws.world_season,
        total_source_entities,
        cropped_source_entities,
        hydrated_entities: ws.hydrated_entity_count,
        full_prefabs: ws.hydrated_prefab_count,
        lightweight_records: ws.hydrated_record_count,
        player_session_loaded: cfg.player_path.is_some(),
        player_session_identity_verified,
        player_prefab,
        spawned_prefab: "wilson".to_owned(),
        player_saved_hp,
        player_saved_is_ghost,
        player_hp_restored: hp_applied,
        recorded_maps_total,
        recorded_maps_matched,
        recorded_maps_unmatched,
        recorded_map_inflated_bytes,
        restored_fog_tiles,
        seeable_tiles_start,
        seeable_tiles_end,
        player_start_pos,
        player_end_pos,
        player_start_hp,
        player_end_hp,
        lantern_equipped,
        lantern_light_guid,
        ticks_run: cfg.steps,
        replay_path: cfg.replay_path.clone(),
    };

    if let (Some(guard), Some(dest)) = (staging_guard, cfg.replay_path.as_deref()) {
        guard.publish_no_clobber(dest)?;
    }

    Ok(summary)
}

#[cfg(test)]
mod load_save_unit_tests {
    use super::*;

    #[test]
    fn telemetry_names_pending_rpc_and_recipe_gate() {
        let mut queue = RpcDelayQueue::new(LatencyConfig::headless_zero(), 1);
        let mut view = ZeroCheatView::default();
        view.recipes.push(crate::zero_cheat::ClientRecipeSnap {
            name: "torch".into(),
            ..Default::default()
        });
        let row = decision(&queue, 0, 0, &view, NativeAction::default());
        assert_eq!(row["recipes"][0]["prefab"], "torch");
        assert_eq!(row["recipes"][0]["pending_inv_gate"], false);
        queue.enqueue(
            0,
            ClientRpc::MakeRecipeFromMenu {
                recipe: "torch".into(),
            },
        );
        let row = decision(&queue, 0, 0, &view, NativeAction::default());
        assert_eq!(row["pending_rpcs"][0]["rpc"], "MakeRecipeFromMenu");
        assert_eq!(row["recipes"][0]["pending_inv_gate"], true);
    }

    struct UnitTempDir(PathBuf);

    impl UnitTempDir {
        fn create(prefix: &str) -> Self {
            use std::sync::atomic::{AtomicU64, Ordering};
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let pid = std::process::id();
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            for _ in 0..64 {
                let s = SEQ.fetch_add(1, Ordering::Relaxed);
                let p = std::env::temp_dir().join(format!("{prefix}_{pid}_{nanos}_{s}"));
                match std::fs::create_dir(&p) {
                    Ok(()) => return Self(p),
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                    Err(e) => panic!("failed creating unit temp dir {}: {e}", p.display()),
                }
            }
            panic!("exhausted unit temp dir names");
        }
    }

    impl Drop for UnitTempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// F-019: Matches `rl_tests.rs` strict live-test policy (`DST_REQUIRE_LIVE_TESTS=1` forbids skip).
    fn require_live_tests() -> bool {
        std::env::var("DST_REQUIRE_LIVE_TESTS")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
    }

    fn find_scripts_zip() -> Option<PathBuf> {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()?
            .parent()?
            .to_path_buf();
        let f1 = root.join(".local/scripts.zip");
        let f2 = root.join("../../.local/scripts.zip");
        let f3 = root.join("../dst-mcp/.local/scripts.zip");
        let explicit = std::env::var_os("DST_SCRIPTS_ZIP");
        match resolve_explicit_scripts_zip(explicit, &[f1.as_path(), f2.as_path(), f3.as_path()]) {
            Ok(opt) => opt,
            Err(msg) => panic!("F-043: {msg}"),
        }
    }

    fn write_minimal_synth_save(dir: &Path, name: &str, sid: &str) -> PathBuf {
        let tiles = vec![world_tiles::GRASS; 16 * 16];
        let tiles_b64 = dst_world::save_codec::encode_vrsn_u16_grid(&tiles);
        let td_b64 = dst_world::save_codec::encode_vrsn_u16_grid(&vec![0u16; 16 * 16]);
        let lua = format!(
            r#"local tablefunctions = {{}}
tablefunctions["meta_fn"] = function() return {{ session_identifier="{sid}" }} end
tablefunctions["map_fn"] = function() return {{
    prefab="forest", width=16, height=16, has_ocean=true, hideminimap=false,
    tiles="{tiles_b64}", tiledata="{td_b64}", roads={{}},
    topology={{ ids={{}}, nodes={{}}, edges={{}}, overrides={{}} }},
}} end
tablefunctions["ents_multiplayer_portal_fn"] = function() return {{ {{ x=0.0, y=0.0, z=0.0, id=1 }} }} end
return {{ meta=tablefunctions["meta_fn"](), map=tablefunctions["map_fn"]() }}
"#
        );
        let save_path = dir.join(name);
        std::fs::write(
            &save_path,
            dst_world::save_codec::encode_envelope(lua.as_bytes()).unwrap(),
        )
        .unwrap();
        save_path
    }

    fn assert_no_leftover_staging_dirs(dir: &Path, context: &str) {
        let leftover: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| {
                e.file_name()
                    .to_string_lossy()
                    .starts_with(".dst_replay_stage_")
            })
            .collect();
        assert!(
            leftover.is_empty(),
            "{context}: staging directory must be cleaned up on failure, found: {leftover:?}"
        );
    }

    /// Regression for `F-005` + `F-019`: an error occurring AFTER `Simulation::from_loaded_world`
    /// opens and flushes the streaming replay header MUST NOT create `dest` or leave staging dirs.
    #[test]
    fn f005_streaming_failure_after_recorder_open_publishes_nothing_and_cleans_staging() {
        let tmp = UnitTempDir::create("dst_rl_f005_stage");
        let dest = tmp.0.join("must_not_be_published.dstreplay");

        // 1. Offline staging guard drop-on-error / panic check (always runs).
        {
            let guard = ReplayStagingGuard::create_for_dest(&dest).unwrap();
            let stage_dir = guard.dir.clone();
            std::fs::write(guard.staged_path(), b"partial unfinalized header").unwrap();
            assert!(stage_dir.is_dir());
            drop(guard);
            assert!(
                !stage_dir.exists(),
                "ReplayStagingGuard Drop must remove staging directory"
            );
            assert!(
                !dest.exists(),
                "dropping ReplayStagingGuard without publish must not create dest"
            );
        }

        // 2. Full streaming `Simulation::from_loaded_world` failure right after ReplayWriter::create!
        let Some(zip_path) = find_scripts_zip() else {
            if require_live_tests() {
                panic!("DST_REQUIRE_LIVE_TESTS=1 forbids skipping F-005 streaming failure test: scripts.zip not found");
            }
            return;
        };
        let save_path = write_minimal_synth_save(&tmp.0, "f005_save", "F005TESTSID00001");
        let cfg = DstSaveRunConfig {
            save_path,
            player_path: None,
            shard: ShardKind::Surface,
            scripts_zip: zip_path,
            data_dir: None,
            require_real_anims: require_live_tests(),
            population: SavePopulationMode::Roi,
            roi_radius: 32.0,
            steps: 5,
            seed: 42,
            equip_lantern: false,
            replay_path: Some(dest.clone()),
        };

        let hook = |_sim: &mut Simulation, staged: Option<&Path>| -> Result<(), RlError> {
            let sp = staged.expect("F-019: staged replay path must be present");
            let meta = std::fs::metadata(sp)
                .expect("F-019: streaming ReplayWriter must create staged file before hook");
            assert!(
                meta.is_file() && meta.len() >= 64,
                "F-019: staged streaming replay must contain flushed header (>=64B), got {}B",
                meta.len()
            );
            Err(RlError::Sim(
                "injected post-recorder streaming init failure".to_owned(),
            ))
        };
        let err = run_dst_save_session_inner(&cfg, Some(&hook), None).unwrap_err();
        assert!(
            matches!(err, RlError::Sim(ref m) if m.contains("injected post-recorder")),
            "expected injected failure, got {err:?}"
        );
        assert!(
            !dest.exists(),
            "F-005: destination replay must NOT exist after post-recorder streaming failure"
        );
        assert_no_leftover_staging_dirs(&tmp.0, "F-005");
    }

    /// Regression for `F-018` + `F-019`: a failure during final player/lantern observation AFTER
    /// replay finalization MUST leave `dest` absent and clean up the staging dir for BOTH
    /// streaming (`steps > 0`) and tick-0 (`steps == 0`) branches so retries stay no-clobber!
    #[test]
    fn f018_final_observation_failure_after_replay_finalize_publishes_nothing_and_cleans_staging() {
        let Some(zip_path) = find_scripts_zip() else {
            if require_live_tests() {
                panic!("DST_REQUIRE_LIVE_TESTS=1 forbids skipping F-018 final observation test: scripts.zip not found");
            }
            return;
        };
        let tmp = UnitTempDir::create("dst_rl_f018_final_obs");
        let save_path = write_minimal_synth_save(&tmp.0, "f018_save", "F018TESTSID00001");

        for steps in [0u32, 3u32] {
            let dest = tmp.0.join(format!("f018_steps_{steps}.dstreplay"));
            let dest_for_hook = dest.clone();
            let cfg = DstSaveRunConfig {
                save_path: save_path.clone(),
                player_path: None,
                shard: ShardKind::Surface,
                scripts_zip: zip_path.clone(),
                data_dir: None,
                require_real_anims: require_live_tests(),
                population: SavePopulationMode::Roi,
                roi_radius: 32.0,
                steps,
                seed: 42,
                equip_lantern: false,
                replay_path: Some(dest.clone()),
            };

            let obs_hook = |_sim: &mut Simulation, staged: Option<&Path>| -> Result<(), RlError> {
                let sp = staged.expect("F-018: staged path must remain alive until after final observations");
                let rdr = dst_replay::ReplayReader::open(sp)
                    .expect("F-018: staged replay must already be finalized before final observation hook");
                assert!(rdr.total_ticks() >= 1);
                assert!(
                    !dest_for_hook.exists(),
                    "F-018 (steps={steps}): dest must NOT be published before final observations finish"
                );
                Err(RlError::Lua(format!(
                    "injected final observation failure at steps={steps}"
                )))
            };

            let err = run_dst_save_session_inner(&cfg, None, Some(&obs_hook)).unwrap_err();
            assert!(
                matches!(err, RlError::Lua(ref m) if m.contains("injected final observation failure")),
                "F-018 (steps={steps}): expected injected final observation error, got {err:?}"
            );
            assert!(
                !dest.exists(),
                "F-018 (steps={steps}): destination replay must NOT exist after final observation failure"
            );
            assert_no_leftover_staging_dirs(&tmp.0, &format!("F-018 steps={steps}"));
        }
    }

    /// Regression for `F-026`: malformed values in ignored player fields (such as missing commas
    /// `data={other=1 health={health=12}}`) MUST fail fast instead of swallowing adjacent fields.
    #[test]
    fn f026_player_lua_parser_rejects_malformed_ignored_field_values_and_accepts_valid_tables() {
        let missing_comma = r#"return { prefab="wilson", x=0, z=0, data={ other=1 health={ health=12 } } }"#;
        let err = parse_and_validate_player_lua(missing_comma).err().unwrap();
        assert!(
            matches!(err, RlError::InvalidArg(_)),
            "F-026: missing comma swallowing health must be rejected, got {err:?}"
        );

        let expr_val = r#"return { prefab="wilson", x=0, z=0, extra=1+2 }"#;
        assert!(parse_and_validate_player_lua(expr_val).is_err());

        let call_val = r#"return { prefab="wilson", x=0, z=0, extra=os.execute("x") }"#;
        assert!(parse_and_validate_player_lua(call_val).is_err());

        let valid = r#"return {
            prefab="wilson", x=1.5, y=0, z=-2.25,
            data={
                other=1,
                recipes={"torch", "axe"},
                inventory={ items={ [1]={ prefab="twigs", count=2 } }, desc="ok\065" },
                health={ health=88.5 },
            },
        }"#;
        let parsed = parse_and_validate_player_lua(valid).unwrap();
        assert_eq!(parsed.prefab, "wilson");
        assert_eq!(parsed.health, Some(88.5));
        assert!(!parsed.is_ghost);

        // F-026 (R2): `--` inside a long-bracket string MUST NOT start a comment or swallow `health`!
        let long_str_dash = "return { prefab=\"wilson\", x=0, z=0, data={ a=[[x--]], health={ health=12 }, b=[[\n]] } }";
        let parsed_ls = parse_and_validate_player_lua(long_str_dash).unwrap();
        assert_eq!(
            parsed_ls.health,
            Some(12.0),
            "F-026: long-bracket string containing '--' must not swallow adjacent health field"
        );
        // Unterminated long-bracket string rejected cleanly.
        assert!(parse_and_validate_player_lua(
            r#"return { prefab="wilson", x=0, z=0, data={ a=[[unterminated } }"#
        )
        .is_err());

        // F-043 (R3): Lossless OS-string `resolve_explicit_scripts_zip` with an existing fallback
        // archive MUST reject empty `""`, whitespace-padded `" <valid> "`, missing UTF-8, AND
        // non-Unicode explicit paths instead of silently falling through to the fallback!
        let tmp = UnitTempDir::create("dst_rl_f043_explicit");
        let fallback_zip = tmp.0.join("fallback_scripts.zip");
        std::fs::write(&fallback_zip, b"FALLBACK_SENTINEL").unwrap();
        let fallbacks = [fallback_zip.as_path()];

        // Unset env (`None`) resolves to fallback.
        assert_eq!(
            resolve_explicit_scripts_zip(None, &fallbacks).unwrap(),
            Some(fallback_zip.clone())
        );
        // Exact valid explicit path succeeds.
        assert_eq!(
            resolve_explicit_scripts_zip(Some(fallback_zip.as_os_str().to_os_string()), &fallbacks)
                .unwrap(),
            Some(fallback_zip.clone())
        );
        // Empty `""` fails fast!
        assert!(resolve_explicit_scripts_zip(Some(std::ffi::OsString::new()), &fallbacks).is_err());
        // Whitespace-only `"   "` fails fast!
        assert!(
            resolve_explicit_scripts_zip(Some(std::ffi::OsString::from("   ")), &fallbacks)
                .is_err()
        );
        // Padded valid path `" <fallback> "` MUST fail fast (no trimming!).
        let padded = format!(" {} ", fallback_zip.display());
        assert!(
            resolve_explicit_scripts_zip(Some(std::ffi::OsString::from(padded)), &fallbacks)
                .is_err()
        );
        // Missing UTF-8 path fails fast!
        let missing = tmp.0.join("does_not_exist.zip");
        let err = resolve_explicit_scripts_zip(
            Some(missing.as_os_str().to_os_string()),
            &fallbacks,
        )
        .unwrap_err();
        assert!(err.contains("explicit DST_SCRIPTS_ZIP"));
        // Non-Unicode OS string fails fast (NEVER discarded via `.ok()`!).
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStringExt;
            let non_utf8 = std::ffi::OsString::from_vec(vec![b'/', b't', b'm', b'p', b'/', 0xFF, 0xFE]);
            assert!(resolve_explicit_scripts_zip(Some(non_utf8), &fallbacks).is_err());
        }
    }

    /// Regression for `F-001`: `spawn_native_sim_world` and `spawn_mapunet_sim_world_with_options`
    /// MUST reject `--replay` aliasing `--scripts-zip`, `.npz`, existing files, hard links, or
    /// symlinks BEFORE opening/truncating any file, and drop-on-error MUST clean up staging dirs.
    #[test]
    fn f001_trial_replay_staging_blocks_aliases_existing_files_and_symlinks() {
        let tmp = UnitTempDir::create("dst_rl_f001_trial_replay");
        let fake_zip = tmp.0.join("scripts.zip");
        let fake_npz = tmp.0.join("map.npz");
        let existing = tmp.0.join("existing.dstreplay");
        std::fs::write(&fake_zip, b"SENTINEL_SCRIPTS_ZIP").unwrap();
        std::fs::write(&fake_npz, b"SENTINEL_MAP_NPZ").unwrap();
        std::fs::write(&existing, b"SENTINEL_EXISTING_REPLAY").unwrap();

        let hardlink_zip = tmp.0.join("scripts_hardlink.dstreplay");
        std::fs::hard_link(&fake_zip, &hardlink_zip).unwrap();

        #[cfg(unix)]
        let symlink_npz = {
            let p = tmp.0.join("npz_symlink.dstreplay");
            std::os::unix::fs::symlink(&fake_npz, &p).unwrap();
            p
        };

        for bad_dest in [fake_zip.clone(), hardlink_zip.clone(), existing.clone()] {
            let err = spawn_native_sim_world(
                NativeScenario::OverworldSurvival,
                &fake_zip,
                None,
                false,
                42,
                Some(bad_dest),
            )
            .err()
            .unwrap();
            assert!(
                matches!(err, RlError::InvalidArg(_)),
                "F-001 native-trial must reject protected/existing replay path, got {err:?}"
            );
        }

        let mut mapunet_bad = vec![fake_zip.clone(), fake_npz.clone(), existing.clone()];
        #[cfg(unix)]
        mapunet_bad.push(symlink_npz);
        for bad_dest in mapunet_bad {
            let err = spawn_mapunet_sim_world_with_options(
                &fake_zip,
                None,
                false,
                &fake_npz,
                42,
                Some(bad_dest),
            )
            .err()
            .unwrap();
            assert!(
                matches!(err, RlError::InvalidArg(_)),
                "F-001 mapunet-trial must reject protected/existing/symlink replay path, got {err:?}"
            );
        }

        // Verify ALL sentinel inputs remained byte-for-byte intact and zero staging dirs leaked.
        assert_eq!(std::fs::read(&fake_zip).unwrap(), b"SENTINEL_SCRIPTS_ZIP");
        assert_eq!(std::fs::read(&fake_npz).unwrap(), b"SENTINEL_MAP_NPZ");
        assert_eq!(
            std::fs::read(&existing).unwrap(),
            b"SENTINEL_EXISTING_REPLAY"
        );
        assert_no_leftover_staging_dirs(&tmp.0, "F-001");
    }

    /// Real-DST-Lua regression for `F-004`, `F-005`, `F-007`, `F-008`, `F-018`, `F-019`, `F-020`, `F-024`:
    /// verifies quantization, menu-only CRAFT (`torch` light filter, no locked/placer recipes),
    /// zero 2u dark visibility, 34u/`NOCLICK` exclusion, exact fuel-tag matching (`ADDWETFUEL` &
    /// `CHEMICAL` vs `BURNABLE`), no held-to-held `COMBINESTACK`, and busy/cannotdrop mask gates.
    #[test]
    fn f004_to_f024_real_dst_zero_cheat_contract_regression() {
        let Some(zip_path) = find_scripts_zip() else {
            if require_live_tests() {
                panic!("DST_REQUIRE_LIVE_TESTS=1 forbids skipping real-DST zero-cheat regression");
            }
            return;
        };

        // 1. Overworld: CRAFTING_FILTERS (`torch` light=true, no placer `campfire`, no locked recipes),
        //    F-005 quantization parity (0.998 vs 0.9995 lantern -> identical pct=1.0 & no ADDFUEL),
        //    F-018 exact fuel tags (`CHEMICAL` vs `BURNABLE` & wet fuel `ADDWETFUEL`),
        //    F-019 no held-to-held `COMBINESTACK`, F-024 34u cutoff + `NOCLICK` exclusion,
        //    F-008 `cannotdrop` + `busy` mask gating.
        let world = spawn_native_sim_world(
            NativeScenario::OverworldSurvival,
            &zip_path,
            None,
            require_live_tests(),
            42,
            None,
        )
        .unwrap();
        let sim = world.sim();
        let pg = world.player_guid();
        sim.host()
            .lua()
            .load(
                r#"
                local w = ThePlayer
                -- Give 2 twigs + 2 cutgrass so `torch` is buildable, plus 2 separate log stacks
                -- (to prove F-019 omits held-to-held COMBINESTACK).
                local tw2 = SpawnPrefab("twigs"); tw2.components.stackable:SetStackSize(2); w.components.inventory:GiveItem(tw2)
                local cg2 = SpawnPrefab("cutgrass"); cg2.components.stackable:SetStackSize(2); w.components.inventory:GiveItem(cg2)
                local log1 = SpawnPrefab("log"); w.components.inventory:GiveItem(log1, 6)
                local log2 = SpawnPrefab("log"); w.components.inventory:GiveItem(log2, 7)
                local locked_spear = SpawnPrefab("spear")
                locked_spear:AddTag("cannotdrop")
                w.components.inventory:GiveItem(locked_spear, 8)
                -- Give 2 lanterns at 0.998 and 0.9995 + lightbulb (`CAVE_fuel`).
                local l1 = SpawnPrefab("lantern")
                l1.components.fueled:SetPercent(0.998)
                w.components.inventory:GiveItem(l1)
                local l2 = SpawnPrefab("lantern")
                l2.components.fueled:SetPercent(0.9995)
                w.components.inventory:GiveItem(l2)
                local bulb = SpawnPrefab("lightbulb")
                w.components.inventory:GiveItem(bulb)
                -- F-005 (R2): Two hambats in the same 62-bucket perish bin (0.998 vs 0.994 -> bucket 62)
                -- MUST produce identical `weapon_dmg`!
                local hb1 = SpawnPrefab("hambat")
                hb1.components.perishable:SetPercent(0.998)
                hb1.components.weapon:SetDamage(59.5 * (0.5 + 0.5 * 0.998))
                w.components.inventory:GiveItem(hb1)
                local hb2 = SpawnPrefab("hambat")
                hb2.components.perishable:SetPercent(0.994)
                hb2.components.weapon:SetDamage(59.5 * (0.5 + 0.5 * 0.994))
                w.components.inventory:GiveItem(hb2)
                -- Spawn NOCLICK spider at 5u, far spider at 40u, and elevated 3D-outside spider at
                -- (34.0, 1.0, 0.0) (`d2_3d = 1157 > 1156` -> MUST be excluded by F-024 R3!).
                local nc = SpawnPrefab("spider"); nc.Transform:SetPosition(5.0, 0, 0.0); nc:AddTag("NOCLICK")
                local far = SpawnPrefab("spider"); far.Transform:SetPosition(40.0, 0, 0.0)
                local high_edge = SpawnPrefab("spider"); high_edge.Transform:SetPosition(34.0, 1.0, 0.0)
                -- Spawn campfire at 4u (`BURNABLE_fueled`) and give nitre (`CHEMICAL_fuel` only -> MUST NOT match campfire!).
                local cf = SpawnPrefab("campfire"); cf.Transform:SetPosition(4.0, 0, 0.0)
                local nitre = SpawnPrefab("nitre"); w.components.inventory:GiveItem(nitre)
                -- Unlock armorwood, grass_umbrella, heatrock, and healingsalve to verify F-020 & F-052!
                w.components.builder:AddRecipe("armorwood")
                w.components.builder:AddRecipe("grass_umbrella")
                w.components.builder:AddRecipe("heatrock")
                w.components.builder:AddRecipe("healingsalve")
                -- Set non-integer health 141.2 to verify Build 768999 ceil quantization -> 142.
                w.components.health.currenthealth = 141.2
                "#,
            )
            .exec()
            .unwrap();

        let view = extract_native_zero_cheat_view(
            sim,
            pg,
            None,
            0,
            TaskConditioning::default(),
        )
        .unwrap();
        crate::zero_cheat::validate_native_masks(&view).unwrap();
        assert_eq!(view.player.hp, 142.0, "F-005: health must quantize via ceil");

        // F-005 (R2): Two hambats in the same 62-bucket perish bin MUST produce identical weapon_dmg!
        let hambats: Vec<_> = view
            .inv
            .iter()
            .filter_map(|o| o.as_ref().filter(|s| s.prefab == "hambat"))
            .collect();
        assert_eq!(hambats.len(), 2);
        assert_eq!(hambats[0].pct, hambats[1].pct);
        assert_eq!(
            hambats[0].weapon_dmg, hambats[1].weapon_dmg,
            "F-005 (R2): two hambats in same 62-bucket perish bin must not leak sub-bucket weapon_dmg"
        );

        // F-007, F-020 & F-052: Assert ALL 4 category bits `(lf, tw, ar, ss)` on `torch`, `axe`,
        // `armorwood`, `grass_umbrella`, `heatrock`, and `healingsalve` (`RESTORATION`)!
        let rec_bits = |name: &str| -> (bool, bool, bool, bool) {
            let r = view
                .recipes
                .iter()
                .find(|r| r.name == name)
                .unwrap_or_else(|| panic!("expected menu recipe {name:?}"));
            (
                r.is_light_or_fire,
                r.is_tool_or_weapon,
                r.is_armor,
                r.is_structure_or_survival,
            )
        };
        let torch_rec = view
            .recipes
            .iter()
            .find(|r| r.name == "torch")
            .expect("torch must appear in buildable menu recipes");
        assert!(torch_rec.can_build);
        assert_eq!(rec_bits("torch"), (true, false, false, false), "F-052: torch bits");
        assert_eq!(rec_bits("axe"), (false, true, false, false), "F-052: axe bits");
        assert_eq!(rec_bits("armorwood"), (false, false, true, false), "F-052: armorwood bits");
        assert_eq!(
            rec_bits("grass_umbrella"),
            (false, false, false, false),
            "F-020/F-052: grass_umbrella (CLOTHING/RAIN/SUMMER) must set all 4 bits false"
        );
        assert_eq!(
            rec_bits("heatrock"),
            (false, false, false, false),
            "F-020/F-052: heatrock (WINTER/SUMMER) must set all 4 bits false"
        );
        assert_eq!(
            rec_bits("healingsalve"),
            (false, false, false, true),
            "F-052: healingsalve (RESTORATION) must set is_structure_or_survival only"
        );
        assert!(
            !view.recipes.iter().any(|r| r.name == "campfire" || r.name == "firepit"),
            "F-007: placement-only structures must not appear in MakeRecipeFromMenu recipes"
        );

        // F-005: both lanterns (0.998 & 0.9995) quantize to 1.00 and neither enables ADDFUEL.
        let lanterns: Vec<_> = view
            .inv
            .iter()
            .enumerate()
            .filter_map(|(i, o)| o.as_ref().filter(|s| s.prefab == "lantern").map(|s| (i, s)))
            .collect();
        assert_eq!(lanterns.len(), 2);
        assert_eq!(lanterns[0].1.pct, 1.0);
        assert_eq!(lanterns[1].1.pct, 1.0);
        let bulb_slot = view
            .inv
            .iter()
            .position(|o| o.as_ref().is_some_and(|s| s.prefab == "lightbulb"))
            .unwrap();
        for &(li, _) in &lanterns {
            assert_eq!(
                view.masks.inv_apply_inv_mask[bulb_slot * NATIVE_V1_MAX_INV_SLOTS + li],
                0,
                "F-005: 0.998/0.9995 quantized-full lanterns must not enable ADDFUEL"
            );
        }

        // F-019: zero COMBINESTACK entries in inv_apply_inv_actions.
        assert!(
            !view
                .masks
                .inv_apply_inv_actions
                .values()
                .any(|a| a == "COMBINESTACK"),
            "F-019: held-to-held COMBINESTACK must be omitted"
        );

        // F-008: `cannotdrop` spear has inv_drop_mask == 0.
        let locked_log_slot = view
            .inv
            .iter()
            .position(|o| o.as_ref().is_some_and(|s| s.cannot_drop))
            .unwrap();
        assert_eq!(view.masks.inv_drop_mask[locked_log_slot], 0);

        // F-018: `nitre` (`CHEMICAL`) must NOT fuel `campfire` (`BURNABLE`), while `log` (`BURNABLE`) MUST!
        let cf_idx = view
            .entities
            .iter()
            .position(|e| e.prefab == "campfire")
            .unwrap();
        let nitre_slot = view
            .inv
            .iter()
            .position(|o| o.as_ref().is_some_and(|s| s.prefab == "nitre"))
            .unwrap();
        let log_slot = view
            .inv
            .iter()
            .position(|o| o.as_ref().is_some_and(|s| s.prefab == "log"))
            .unwrap();
        assert_eq!(
            view.masks.inv_apply_world_mask[nitre_slot * NATIVE_V1_MAX_ENT_SLOTS + cf_idx],
            0,
            "F-018: CHEMICAL fuel must not match BURNABLE campfire"
        );
        assert_eq!(
            view.masks.inv_apply_world_mask[log_slot * NATIVE_V1_MAX_ENT_SLOTS + cf_idx],
            1,
            "F-018: BURNABLE log must match BURNABLE campfire"
        );

        // F-024 (R3): NOCLICK spider at 5u, far spider at 40u, AND elevated 3D-outside spider at
        // (34.0, 1.0, 0.0) MUST all be absent!
        assert!(
            !view.entities.iter().any(|e| e.prefab == "spider"
                && ((e.x - 5.0).abs() < 0.5
                    || (e.x - 40.0).abs() < 0.5
                    || (e.x - 34.0).abs() < 0.5)),
            "F-024 (R3): NOCLICK, >34u XZ, and >34u 3D-sphere (34,1,0) entities must be excluded"
        );

        // F-018 & F-055 (R4): Conflicting `wet`/`moistureimmunity` tags vs `replica.inventoryitem:IsWet()`
        // MUST unconditionally require `replica.inventoryitem:SetIsWet`, verify raw `IsWet()` opposes
        // `GetIsWet()` BEFORE extraction, and obey Build 768999 `EntityScript:GetIsWet()` precedence!
        sim.host()
            .lua()
            .load(
                r#"
                local log_wet_tag = ThePlayer.components.inventory.itemslots[6]
                local log_immune = ThePlayer.components.inventory.itemslots[7]
                assert(log_wet_tag and log_wet_tag.prefab == "log")
                assert(log_immune and log_immune.prefab == "log")
                assert(log_wet_tag.replica and log_wet_tag.replica.inventoryitem and log_wet_tag.replica.inventoryitem.SetIsWet,
                    "F-055: log_wet_tag must expose replica.inventoryitem:SetIsWet")
                assert(log_immune.replica and log_immune.replica.inventoryitem and log_immune.replica.inventoryitem.SetIsWet,
                    "F-055: log_immune must expose replica.inventoryitem:SetIsWet")
                -- Case A: replica reports dry (false), `"wet"` tag set -> GetIsWet() == true -> ADDWETFUEL!
                log_wet_tag.replica.inventoryitem:SetIsWet(false)
                log_wet_tag:AddTag("wet")
                assert(log_wet_tag.replica.inventoryitem:IsWet() == false, "F-055: raw replica IsWet must be false")
                assert(log_wet_tag:GetIsWet() == true, "F-055: GetIsWet must oppose dry replica when wet tag is set")
                -- Case B: replica reports wet (true), `"moistureimmunity"` tag set -> GetIsWet() == false -> ADDFUEL!
                log_immune.replica.inventoryitem:SetIsWet(true)
                log_immune:RemoveTag("wet")
                log_immune:AddTag("moistureimmunity")
                assert(log_immune.replica.inventoryitem:IsWet() == true, "F-055: raw replica IsWet must be true")
                assert(log_immune:GetIsWet() == false, "F-055: GetIsWet must oppose wet replica when moistureimmunity is set")
                "#,
            )
            .exec()
            .unwrap();
        let wet_conflict_view = extract_native_zero_cheat_view(
            sim,
            pg,
            None,
            0,
            TaskConditioning::default(),
        )
        .unwrap();
        crate::zero_cheat::validate_native_masks(&wet_conflict_view).unwrap();
        let cf_w_idx = wet_conflict_view
            .entities
            .iter()
            .position(|e| e.prefab == "campfire")
            .unwrap() as u8;
        let slot6 = wet_conflict_view.inv[8].as_ref().expect("main tile 6 at inv[8]");
        let slot7 = wet_conflict_view.inv[9].as_ref().expect("main tile 7 at inv[9]");
        assert!(slot6.is_wet_fuel, "F-018 (R3): wet tag overrides dry replica");
        assert!(!slot7.is_wet_fuel, "F-018 (R3): moistureimmunity tag overrides wet replica");
        assert_eq!(
            wet_conflict_view
                .masks
                .inv_apply_world_actions
                .get(&(8, cf_w_idx))
                .map(String::as_str),
            Some("ADDWETFUEL")
        );
        assert_eq!(
            wet_conflict_view
                .masks
                .inv_apply_world_actions
                .get(&(9, cf_w_idx))
                .map(String::as_str),
            Some("ADDFUEL")
        );

        // F-007 (R4): Idle player with sufficient torch ingredients + pending classified inventory
        // or overflow busy op (mirroring client `inventory_classified.lua:89,1647` /
        // `container_classified.lua:78,1096`) MUST suppress BOTH `rec.can_build` AND `craft_mask`!
        sim.host()
            .lua()
            .load(
                r#"
                assert(not ThePlayer:HasTag("busy"), "F-007 (R4): player must be idle")
                local rinv = ThePlayer.replica and ThePlayer.replica.inventory
                assert(rinv and rinv.classified, "F-007 (R4): replica.inventory.classified required")
                rinv.classified._busy = true
                rinv.classified.IsBusy = function(inst) return inst._busy == true end
                "#,
            )
            .exec()
            .unwrap();
        let pending_inv_view = extract_native_zero_cheat_view(
            sim,
            pg,
            None,
            0,
            TaskConditioning::default(),
        )
        .unwrap();
        crate::zero_cheat::validate_native_masks(&pending_inv_view).unwrap();
        assert!(!pending_inv_view.player.busy);
        assert!(
            pending_inv_view.recipes.iter().all(|r| !r.can_build),
            "F-007 (R4): pending inventory classified op must set every rec.can_build == false"
        );
        assert_eq!(
            pending_inv_view.masks.craft_mask,
            [0u8; NATIVE_V1_MAX_REC_SLOTS],
            "F-007 (R4): pending inventory classified op must zero craft_mask"
        );
        // Clear inventory pending op & verify overflow classified pending op also gates crafting!
        sim.host()
            .lua()
            .load(
                r#"
                ThePlayer.replica.inventory.classified._busy = false
                local bp = SpawnPrefab("backpack")
                assert(bp and ThePlayer.components.inventory:GiveItem(bp))
                ThePlayer.components.inventory:Equip(bp)
                assert(bp.replica and bp.replica.container and bp.replica.container.classified,
                    "F-007 (R4): equipped backpack must expose replica.container.classified")
                bp.replica.container.classified._busy = true
                bp.replica.container.classified.IsBusy = function(inst) return inst._busy == true end
                "#,
            )
            .exec()
            .unwrap();
        let pending_ov_view = extract_native_zero_cheat_view(
            sim,
            pg,
            None,
            0,
            TaskConditioning::default(),
        )
        .unwrap();
        crate::zero_cheat::validate_native_masks(&pending_ov_view).unwrap();
        assert!(
            pending_ov_view.recipes.iter().all(|r| !r.can_build),
            "F-007 (R4): pending overflow classified op must set every rec.can_build == false"
        );
        assert_eq!(pending_ov_view.masks.craft_mask, [0u8; NATIVE_V1_MAX_REC_SLOTS]);
        // Clear overflow pending op -> torch becomes buildable again!
        sim.host()
            .lua()
            .load(
                r#"
                local bp = ThePlayer.components.inventory:GetEquippedItem(EQUIPSLOTS.BODY)
                if bp and bp.replica and bp.replica.container and bp.replica.container.classified then
                    bp.replica.container.classified._busy = false
                end
                "#,
            )
            .exec()
            .unwrap();
        let cleared_ov_view = extract_native_zero_cheat_view(
            sim,
            pg,
            None,
            0,
            TaskConditioning::default(),
        )
        .unwrap();
        assert!(
            cleared_ov_view
                .recipes
                .iter()
                .any(|r| r.name == "torch" && r.can_build),
            "F-007 (R4): clearing pending classified op restores torch can_build == true"
        );

        // F-007 & F-008: `busy` tag clears all verbs 1..=8 AND sets every `rec.can_build = false`!
        sim.host().lua().load(r#"ThePlayer:AddTag("busy")"#).exec().unwrap();
        let busy_view = extract_native_zero_cheat_view(
            sim,
            pg,
            None,
            0,
            TaskConditioning::default(),
        )
        .unwrap();
        crate::zero_cheat::validate_native_masks(&busy_view).unwrap();
        assert_eq!(busy_view.masks.verb_mask, [1, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert!(
            busy_view.recipes.iter().all(|r| !r.can_build),
            "F-007 (R2): busy player must have rec.can_build == false matching craft_mask == 0"
        );

        // F-008 (R2): restrictedtag and locked equipped slot prevent stowed EQUIP!
        sim.host()
            .lua()
            .load(
                r#"
                ThePlayer:RemoveTag("busy")
                local eq = ThePlayer.components.inventory:GetEquippedItem(EQUIPSLOTS.HANDS)
                if eq and eq.components.equippable then eq.components.equippable.preventunequipping = true end
                "#,
            )
            .exec()
            .unwrap();
        let locked_eq_view = extract_native_zero_cheat_view(
            sim,
            pg,
            None,
            0,
            TaskConditioning::default(),
        )
        .unwrap();
        crate::zero_cheat::validate_native_masks(&locked_eq_view).unwrap();
        assert_eq!(locked_eq_view.masks.inv_equip_mask[0], 0);
        for (i, slot_opt) in locked_eq_view.inv.iter().enumerate().skip(3) {
            if slot_opt
                .as_ref()
                .is_some_and(|s| s.equip_slot == EquipSlotKind::Hands)
            {
                assert_eq!(
                    locked_eq_view.masks.inv_equip_mask[i], 0,
                    "F-008 (R2): stowed HANDS item must not advertise EQUIP when HANDS is locked"
                );
            }
        }

        // F-048 (R4): Bank-scoped `AnimCatalog` lookup resolves `minotaur` (`bank="rook"`)
        // `"jump_atk_loop"` to `klei_hash("jump_atk_loop")`, while an out-of-bank clip (playing
        // `"jump_atk_loop"` on `spider` whose bank is `"spider"`) AND an unknown clip emit `0`!
        sim.host()
            .lua()
            .load(
                r#"
                local sp = SpawnPrefab("spider")
                sp.Transform:SetPosition(3.0, 0, 0.0)
                sp.AnimState:PlayAnimation("nonexistent_unresolved_clip_xyz")
                local sp_oob = SpawnPrefab("spider")
                sp_oob.Transform:SetPosition(3.0, 0, 3.0)
                sp_oob.AnimState:PlayAnimation("jump_atk_loop", true)
                local ag = SpawnPrefab("minotaur")
                ag.Transform:SetPosition(-3.0, 0, 0.0)
                ag.AnimState:PlayAnimation("jump_atk_loop", true)
                "#,
            )
            .exec()
            .unwrap();
        let unk_view = extract_native_zero_cheat_view(
            sim,
            pg,
            None,
            0,
            TaskConditioning::default(),
        )
        .unwrap();
        let unk_sp = unk_view
            .entities
            .iter()
            .find(|e| e.prefab == "spider" && (e.x - 3.0).abs() < 0.5 && e.z.abs() < 0.5)
            .expect("unresolved-anim spider at (3,0) must be visible");
        assert!(unk_sp.anim.is_empty());
        assert_eq!(
            unk_sp.anim_hash, 0,
            "F-048: unresolved animation must emit anim_hash == 0 matching live client"
        );
        let oob_sp = unk_view
            .entities
            .iter()
            .find(|e| e.prefab == "spider" && (e.x - 3.0).abs() < 0.5 && (e.z - 3.0).abs() < 0.5)
            .expect("out-of-bank-anim spider at (3,3) must be visible");
        assert!(
            oob_sp.anim.is_empty() && oob_sp.anim_hash == 0,
            "F-048 (R4): clip from bank 'rook' played on bank 'spider' must emit 0 (bank-scoped parity)"
        );
        let ag_ent = unk_view
            .entities
            .iter()
            .find(|e| e.prefab == "minotaur")
            .expect("minotaur at -3u must be visible");
        assert_eq!(ag_ent.anim, "jump_atk_loop");
        assert_eq!(
            ag_ent.anim_hash,
            klei_hash("jump_atk_loop"),
            "F-048 (R4): in-bank clip outside short probe list must resolve to klei_hash"
        );

        // F-018 (R2): Removing replicated `BURNABLE_fuel` tag clears `fuel_tag` & ADDFUEL (no server-component reconstruction!).
        sim.host()
            .lua()
            .load(
                r#"
                for _, it in pairs(ThePlayer.components.inventory.itemslots) do
                    if it and it.prefab == "log" then it:RemoveTag("BURNABLE_fuel") end
                end
                "#,
            )
            .exec()
            .unwrap();
        let stripped_view = extract_native_zero_cheat_view(
            sim,
            pg,
            None,
            0,
            TaskConditioning::default(),
        )
        .unwrap();
        for slot in stripped_view
            .inv
            .iter()
            .flatten()
            .filter(|s| s.prefab == "log")
        {
            assert!(
                slot.fuel_tag.is_none(),
                "F-018 (R2): held fuel_tag must not be reconstructed from server components when tag is absent"
            );
        }

        // F-004 & F-050 (R3): Inked daylight player sees 0 entities, light8 == [0.0; 8], AND vis_radius == 0.0!
        sim.host()
            .lua()
            .load(r#"ThePlayer:AddTag("inked")"#)
            .exec()
            .unwrap();
        let inked_view = extract_native_zero_cheat_view(
            sim,
            pg,
            None,
            0,
            TaskConditioning::default(),
        )
        .unwrap();
        let inked_enc = crate::zero_cheat::encode_native_v1(&inked_view);
        assert!(inked_view.entities.is_empty(), "F-004: inked player must see 0 entities");
        assert_eq!(inked_view.env.light8, [0.0; 8], "F-004/F-023: inked player must have light8 == [0.0; 8]");
        assert_eq!(inked_view.player.vis_radius, 0.0, "F-050: inked player must have vis_radius == 0.0");
        assert_eq!(inked_enc.obs[27], 0.0, "F-050: encoded self_obs[27] must be 0.0 when inked");

        // F-042 (R3): Recording `StagedTrialWorld` MUST return `None` from `sim_mut()`, preventing
        // safe-Rust `std::mem::swap` or premature `finish_replay()`, while non-recording returns `Some`.
        let mut non_rec_world = world;
        assert!(non_rec_world.sim_mut().is_some());
        let tmp_rec = UnitTempDir::create("dst_rl_f042_rec_sim_mut");
        let rec_dest = tmp_rec.0.join("recording_locked.dstreplay");
        let mut rec_world = spawn_native_sim_world(
            NativeScenario::OverworldSurvival,
            &zip_path,
            None,
            require_live_tests(),
            43,
            Some(rec_dest.clone()),
        )
        .unwrap();
        assert!(
            rec_world.sim_mut().is_none(),
            "F-042 (R3): recording StagedTrialWorld must deny mutable Simulation access"
        );
        drop(rec_world);
        assert!(!rec_dest.exists());
        assert_no_leftover_staging_dirs(&tmp_rec.0, "F-042");

        // 2. Caves pitch darkness (`F-004` R3): turn off lantern & place spider at 1.0u -> MUST be invisible!
        let cave_world = spawn_native_sim_world(
            NativeScenario::CavesSurvival,
            &zip_path,
            None,
            require_live_tests(),
            77,
            None,
        )
        .unwrap();
        let cave_sim = cave_world.sim();
        let cpg = cave_world.player_guid();
        cave_sim
            .host()
            .lua()
            .load(
                r#"
                local eq = ThePlayer.components.inventory:GetEquippedItem(EQUIPSLOTS.HANDS)
                if eq and eq.components.machine then eq.components.machine:TurnOff() end
                local sp = SpawnPrefab("spider")
                sp.Transform:SetPosition(1.0, 0, 0.0)
                "#,
            )
            .exec()
            .unwrap();
        let dark_view = extract_native_zero_cheat_view(
            cave_sim,
            cpg,
            None,
            0,
            TaskConditioning::default(),
        )
        .unwrap();
        assert!(!dark_view.player.has_nightvision);
        assert!(
            dark_view.entities.is_empty(),
            "F-004: pitch-dark 1.0u spider without nightvision must be invisible, saw: {:?}",
            dark_view.entities.iter().map(|e| &e.prefab).collect::<Vec<_>>()
        );
        // F-004 (R3): Ghost WITHOUT nightvision (`playerghost` + `SetGhostVision(true)`) does NOT
        // get dark sight in Build 768999 (`playervision:HasNightVision() == false`)!
        cave_sim
            .host()
            .lua()
            .load(
                r#"
                ThePlayer:AddTag("playerghost")
                if ThePlayer.components.playervision then
                    ThePlayer.components.playervision:SetGhostVision(true)
                end
                "#,
            )
            .exec()
            .unwrap();
        let ghost_view = extract_native_zero_cheat_view(
            cave_sim,
            cpg,
            None,
            0,
            TaskConditioning::default(),
        )
        .unwrap();
        assert!(!ghost_view.player.has_nightvision, "F-004 (R3): ghost without nightvision has_nightvision == false");
        assert!(
            ghost_view.entities.is_empty(),
            "F-004 (R3): ghost without nightvision must NOT see pitch-dark 1.0u spider"
        );
        assert_eq!(
            ghost_view.env.light8,
            [0.0; 8],
            "F-004 (R3): ghost without nightvision must receive light8 == [0.0; 8]"
        );

        // F-004 (R3): Forced nightvision (`PushForcedNightVision`, e.g. `ancienttree_fruits` buff)
        // MUST grant `has_nightvision == true`, `light8 == [1.0; 8]`, `vis_radius == 34.0`, AND reveal dark spider!
        cave_sim
            .host()
            .lua()
            .load(
                r#"
                ThePlayer:RemoveTag("playerghost")
                if ThePlayer.components.playervision then
                    ThePlayer.components.playervision:SetGhostVision(false)
                    ThePlayer.components.playervision:PushForcedNightVision("ancientfruit_test", 1)
                end
                "#,
            )
            .exec()
            .unwrap();
        let forced_nv_view = extract_native_zero_cheat_view(
            cave_sim,
            cpg,
            None,
            0,
            TaskConditioning::default(),
        )
        .unwrap();
        assert!(forced_nv_view.player.has_nightvision, "F-004 (R3): PushForcedNightVision sets has_nightvision == true");
        assert_eq!(forced_nv_view.env.light8, [1.0; 8], "F-004 (R3): forced nightvision sets light8 == [1.0; 8]");
        assert_eq!(forced_nv_view.player.vis_radius, DEFAULT_ENTITY_OBS_RANGE, "F-050: forced NV vis_radius == 34.0");
        assert!(
            forced_nv_view.entities.iter().any(|e| e.prefab == "spider"),
            "F-004 (R3): forced nightvision must reveal 1.0u pitch-dark spider"
        );
    }

    fn crc32_ieee(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in data {
            crc ^= u32::from(b);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        !crc
    }

    fn make_stored_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut cd = Vec::new();
        for &(name, data) in entries {
            let nb = name.as_bytes();
            let crc = crc32_ieee(data);
            let len = data.len() as u32;
            let offset = out.len() as u32;
            // Local file header
            out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
            out.extend_from_slice(&20u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes()); // STORED
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&crc.to_le_bytes());
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(nb);
            out.extend_from_slice(data);
            // Central directory header
            cd.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes()); // STORED
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&crc.to_le_bytes());
            cd.extend_from_slice(&len.to_le_bytes());
            cd.extend_from_slice(&len.to_le_bytes());
            cd.extend_from_slice(&(nb.len() as u16).to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&offset.to_le_bytes());
            cd.extend_from_slice(nb);
        }
        let cd_offset = out.len() as u32;
        let cd_size = cd.len() as u32;
        out.extend_from_slice(&cd);
        let count = entries.len() as u16;
        // End of central directory record
        out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&cd_size.to_le_bytes());
        out.extend_from_slice(&cd_offset.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }

    /// Regression for `F-048` (R4): A clip present ONLY inside nested
    /// `data/databundles/anim_dynamic.zip` resolves in-bank via `extract_native_zero_cheat_view`
    /// and emits `0` when played on an entity with a different bank!
    #[test]
    fn f048_dynamic_bundle_only_clip_resolves_in_bank_and_emits_zero_out_of_bank() {
        let Some(zip_path) = find_scripts_zip() else {
            if require_live_tests() {
                panic!("DST_REQUIRE_LIVE_TESTS=1 forbids skipping F-048 dynamic bundle regression");
            }
            return;
        };

        let tmp = UnitTempDir::create("dst_rl_f048_dyn_bundle");
        let anim_dir = tmp.0.join("anim");
        let bundles_dir = tmp.0.join("databundles");
        std::fs::create_dir_all(&anim_dir).unwrap();
        std::fs::create_dir_all(&bundles_dir).unwrap();

        // Put `wilson` + `spider` in `anim/`, and put `"dyn_bundle_only_clip"` ONLY inside
        // nested `databundles/anim_dynamic.zip` under bank `"rook"`!
        let wilson_bin = build_synthetic_anim_bin("wilson", &[("idle_loop", 0xff, 30.0, 10)]);
        let spider_bin = build_synthetic_anim_bin("spider", &[("idle", 0xff, 30.0, 10)]);
        let rook_dyn_bin = build_synthetic_anim_bin(
            "rook",
            &[("idle", 0xff, 30.0, 10), ("dyn_bundle_only_clip", 0xff, 30.0, 12)],
        );
        std::fs::write(
            anim_dir.join("wilson.zip"),
            make_stored_zip(&[("anim.bin", &wilson_bin)]),
        )
        .unwrap();
        std::fs::write(
            anim_dir.join("spider.zip"),
            make_stored_zip(&[("anim.bin", &spider_bin)]),
        )
        .unwrap();
        let nested_rook_zip = make_stored_zip(&[("anim.bin", &rook_dyn_bin)]);
        let anim_dynamic_zip = make_stored_zip(&[("rook_dyn_pack.zip", &nested_rook_zip)]);
        std::fs::write(bundles_dir.join("anim_dynamic.zip"), &anim_dynamic_zip).unwrap();

        let world = spawn_native_sim_world(
            NativeScenario::SpiderCombat,
            &zip_path,
            Some(&tmp.0),
            false,
            99,
            None,
        )
        .unwrap();
        let sim = world.sim();
        let pg = world.player_guid();
        sim.host()
            .lua()
            .load(
                r#"
                local ag = SpawnPrefab("minotaur")
                ag.Transform:SetPosition(4.0, 0, 0.0)
                ag.AnimState:PlayAnimation("dyn_bundle_only_clip", true)
                local sp = SpawnPrefab("spider")
                sp.Transform:SetPosition(-4.0, 0, 0.0)
                sp.AnimState:PlayAnimation("dyn_bundle_only_clip", true)
                "#,
            )
            .exec()
            .unwrap();

        let view = extract_native_zero_cheat_view(
            sim,
            pg,
            None,
            0,
            TaskConditioning::default(),
        )
        .unwrap();
        let ag = view
            .entities
            .iter()
            .find(|e| e.prefab == "minotaur")
            .expect("minotaur must be visible");
        assert_eq!(ag.anim, "dyn_bundle_only_clip");
        assert_eq!(
            ag.anim_hash,
            klei_hash("dyn_bundle_only_clip"),
            "F-048 (R4): dynamic-bundle-only clip must resolve in-bank for minotaur (bank 'rook')"
        );
        let sp = view
            .entities
            .iter()
            .find(|e| e.prefab == "spider" && (e.x + 4.0).abs() < 0.5)
            .expect("spider at -4u must be visible");
        assert!(
            sp.anim.is_empty() && sp.anim_hash == 0,
            "F-048 (R4): dynamic-bundle-only clip from bank 'rook' must emit 0 on bank 'spider'"
        );
    }

    /// Real-DST regression for `F-007` (R5): exercises ACTUAL `run_native_sim_trial`
    /// (`RpcDelayQueue` + `ObsDelayRing`) under BOTH `obs_delay_ticks = 0` AND `obs_delay_ticks = 2`
    /// with 180 ms uplink RTT (6-tick delay, `ticks_per_step = 2`). A torch craft submitted at
    /// tick 0 MUST immediately suppress `rec.can_build`, `craft_mask`, and `verb_mask[Craft]`
    /// on ticks 2 & 4 while in-flight (even when `ObsDelayRing` delivers a pre-send snapshot!),
    /// and MUST recover to buildable once delivered with spare ingredients!
    #[test]
    fn f007_run_native_sim_trial_pending_craft_gate_zero_and_nonzero_obs_delay() {
        let Some(zip_path) = find_scripts_zip() else {
            if require_live_tests() {
                panic!("DST_REQUIRE_LIVE_TESTS=1 forbids skipping F-007 queued craft regression");
            }
            return;
        };

        for obs_delay_ticks in [0u32, 2u32] {
            let world = spawn_native_sim_world(
                NativeScenario::OverworldSurvival,
                &zip_path,
                None,
                require_live_tests(),
                707 + u64::from(obs_delay_ticks),
                None,
            )
            .unwrap();
            // Give 4 twigs + 4 cutgrass so Wilson can build TWO torches (spares remain after craft #1).
            world
                .sim()
                .host()
                .lua()
                .load(
                    r#"
                    local tw = SpawnPrefab("twigs"); tw.components.stackable:SetStackSize(4)
                    assert(ThePlayer.components.inventory:GiveItem(tw))
                    local cg = SpawnPrefab("cutgrass"); cg.components.stackable:SetStackSize(4)
                    assert(ThePlayer.components.inventory:GiveItem(cg))
                    "#,
                )
                .exec()
                .unwrap();

            let latency = LatencyConfig {
                rtt_mean_ms: 180.0, // round(180 / 33.333) == 5 ticks -> delivers at tick 5
                rtt_jitter_ms: 0.0,
                obs_delay_ticks,
            };
            let mut step_idx = 0usize;
            let mut saw_suppressed_while_inflight = false;
            let mut saw_recovered_after_delivery = false;
            let mut crafted_torch_observed = false;
            let summary = run_native_sim_trial(
                world,
                latency,
                42,
                25,
                2,
                TaskConditioning::default(),
                |obs| {
                    crate::zero_cheat::validate_native_masks(obs)
                        .expect("F-007: delivered obs masks must always be self-consistent");
                    let cur = step_idx;
                    step_idx += 1;
                    if obs.inv.iter().flatten().any(|s| s.prefab == "torch") {
                        crafted_torch_observed = true;
                    }
                    if cur == 0 {
                        let torch_slot = obs
                            .recipes
                            .iter()
                            .position(|r| r.name == "torch" && r.can_build)
                            .expect("F-007: torch must be buildable on step 0");
                        assert_eq!(obs.masks.craft_mask[torch_slot], 1);
                        assert_eq!(obs.masks.verb_mask[crate::latency::NativeVerb::Craft as usize], 1);
                        return NativeAction {
                            move_dir: 0,
                            verb: crate::latency::NativeVerb::Craft as u8,
                            arg1: torch_slot as u8,
                            arg2: 0,
                        };
                    }
                    // Steps 1 & 2 (ticks 2 & 4): RPC delivering at tick 5 is STILL in flight!
                    if cur == 1 || cur == 2 {
                        assert!(
                            obs.recipes.iter().all(|r| !r.can_build),
                            "F-007 (obs_delay={obs_delay_ticks}, step={cur}): in-flight craft must set rec.can_build=false"
                        );
                        assert_eq!(
                            obs.masks.craft_mask,
                            [0u8; NATIVE_V1_MAX_REC_SLOTS],
                            "F-007 (obs_delay={obs_delay_ticks}, step={cur}): in-flight craft must zero craft_mask"
                        );
                        assert_eq!(
                            obs.masks.verb_mask[crate::latency::NativeVerb::Craft as usize],
                            0,
                            "F-007 (obs_delay={obs_delay_ticks}, step={cur}): in-flight craft must zero verb_mask[Craft]"
                        );
                        saw_suppressed_while_inflight = true;
                    } else if cur >= 5 {
                        // Delivered at tick 5; by tick 10+ even 2-tick delayed obs sees recovery!
                        if obs.recipes.iter().any(|r| r.name == "torch" && r.can_build)
                            && obs.masks.verb_mask[crate::latency::NativeVerb::Craft as usize] == 1
                        {
                            saw_recovered_after_delivery = true;
                        }
                    }
                    NativeAction::move_only(0)
                },
            )
            .unwrap();
            assert!(summary.rpcs_delivered >= 1);
            assert!(
                saw_suppressed_while_inflight,
                "F-007 (obs_delay={obs_delay_ticks}): must observe suppression while craft RPC in flight"
            );
            assert!(
                saw_recovered_after_delivery,
                "F-007 (obs_delay={obs_delay_ticks}): must observe craft recovery after delivery"
            );
            assert!(
                crafted_torch_observed,
                "F-007 (obs_delay={obs_delay_ticks}): crafted torch must actually appear in inventory"
            );
        }
    }

    #[test]
    fn tag_scratch_covers_overflow_and_clears_between_records() {
        let mut interner = TagInterner::new();
        let first = interner.intern("nightvision");
        for i in 0..260 {
            interner.intern(&format!("other{i}"));
        }
        let tags = ExtractionTags::new(&mut interner);
        let mut bitmap = TagBitmap::for_interner(&interner);
        let mut item = TagSet::new();
        item.insert(first);
        for name in [
            "CAVE_fuel",
            "CAVE_fueled",
            "enabled",
            "turnedon",
            "cannotdrop",
            "repairable_WOOD",
            "workrepairable",
            "work_WOOD",
        ] {
            item.insert(interner.intern(name));
        }
        // Gameplay can intern additional tags after the extractor has been initialized.
        for i in 0..140 {
            item.insert(interner.intern(&format!("later{i}")));
        }
        let lit = bitmap.index(&item);
        assert!(lit.contains(tags.nightvision));
        assert!(lit.contains(tags.cannot_drop));
        assert_eq!(tags.fuel_source(lit), Some("CAVE"));
        assert_eq!(tags.accepts_fuel(lit), ["CAVE"]);
        assert_eq!(tags.machine_toggle(lit), Some("TURNOFF"));
        assert_eq!(tags.repair_sources(lit), ["work_wood"]);
        assert_eq!(tags.repair_targets(lit), ["work_wood"]);
        let empty = bitmap.index(&TagSet::new());
        assert!(!empty.contains(first));
        assert!(!empty.contains(tags.cannot_drop));
        assert!(tags.machine_toggle(empty).is_none());
        assert!(tags.accepts_fuel(empty).is_empty());
        assert!(tags.repair_sources(empty).is_empty());
        assert!(tags.repair_targets(empty).is_empty());
    }

    #[test]
    fn cached_actor_buffers_match_fresh_extraction_and_skip_fog_work() {
        let Some(zip) = find_scripts_zip() else {
            assert!(!require_live_tests(), "missing scripts.zip");
            return;
        };
        let mut world = spawn_native_sim_world(
            NativeScenario::CavesSurvival,
            &zip,
            None,
            require_live_tests(),
            42,
            None,
        )
        .unwrap();
        let pg = world.player_guid();
        let sim = world.sim_mut().unwrap();
        let task = TaskConditioning::default();
        for i in 0..4 {
            if i == 1 {
                sim.exec_lua(
                    r#"
                    local inv = ThePlayer.components.inventory
                    inv:GetEquippedItem(EQUIPSLOTS.HANDS).components.machine:TurnOff()
                    assert(inv:GiveItem(assert(SpawnPrefab("berries"))))
                    assert(inv:GiveItem(assert(SpawnPrefab("panflute"))))
                "#,
                )
                .unwrap();
            } else if i == 2 {
                sim.exec_lua(
                    r#"
                    local inv = ThePlayer.components.inventory
                    inv:GetEquippedItem(EQUIPSLOTS.HANDS).components.machine:TurnOn()
                    assert(inv:Equip(assert(SpawnPrefab("molehat"))))
                "#,
                )
                .unwrap();
            }
            sim.step_ticks(2).unwrap();
            let lua = sim.host().lua();
            let ptr = lua
                .app_data_ref::<NativeExtractor>()
                .unwrap()
                .run
                .to_pointer();
            let actor = extract_native_actor_view(sim, pg, 0, task).unwrap();
            assert!(actor.revealed_tiles.is_empty() && actor.witnessed_pois.is_empty());
            assert_eq!(actor.inv[0].as_ref().unwrap().light_active, i != 1);
            crate::validate_native_masks(&actor).unwrap();
            let cached = actor.encode_native_v1();
            let cache = lua.remove_app_data::<NativeExtractor>().unwrap();
            assert_eq!(
                cache.run.to_pointer(),
                ptr,
                "must reuse the initialized Lua function"
            );
            let full = extract_native_zero_cheat_view(sim, pg, None, 0, task).unwrap();
            assert!(!full.revealed_tiles.is_empty());
            crate::validate_native_masks(&full).unwrap();
            let fresh = full.encode_native_v1();
            assert_eq!(cached.ids, fresh.ids);
            assert_eq!(cached.masks, fresh.masks);
            assert!(cached
                .obs
                .iter()
                .map(|x| x.to_bits())
                .eq(fresh.obs.iter().map(|x| x.to_bits())));
        }
    }

    #[test]
    fn native_trial_preserves_half_step_delay_and_darkness_ticks() {
        let Some(zip) = find_scripts_zip() else {
            assert!(!require_live_tests(), "missing scripts.zip");
            return;
        };
        for delay in [0, 1, 2, 3] {
            let world = spawn_native_sim_world(
                NativeScenario::CavesSurvival,
                &zip,
                None,
                require_live_tests(),
                42,
                None,
            )
            .unwrap();
            world
                .sim()
                .exec_lua(
                    r#"
                local lamp = ThePlayer.components.inventory:GetEquippedItem(EQUIPSLOTS.HANDS)
                lamp.components.machine:TurnOff()
            "#,
                )
                .unwrap();
            let initial_tick = world.sim().tick();
            let mut observed = Vec::new();
            let summary = run_native_sim_trial(
                world,
                LatencyConfig {
                    obs_delay_ticks: delay,
                    ..LatencyConfig::headless_zero()
                },
                42,
                6,
                2,
                TaskConditioning::default(),
                |view| {
                    observed.push((view.tick - initial_tick, view.player.darkness_ticks));
                    assert!(view.revealed_tiles.is_empty() && view.witnessed_pois.is_empty());
                    NativeAction::move_only(0)
                },
            )
            .unwrap();
            assert_eq!(summary.ticks_run, 12);
            for (i, (tick, dark)) in observed.into_iter().enumerate() {
                let expected = (2 * i as u32).saturating_sub(delay);
                assert_eq!(
                    (tick, dark),
                    (u64::from(expected), expected),
                    "delay {delay}, step {i}"
                );
            }
        }
    }

    #[test]
    fn f069_repair_gate_getter_errors_propagate() {
        let Some(zip) = find_scripts_zip() else {
            assert!(!require_live_tests(), "missing scripts.zip");
            return;
        };
        let world = spawn_native_sim_world(
            NativeScenario::OverworldSurvival,
            &zip,
            None,
            require_live_tests(),
            42,
            None,
        )
        .unwrap();
        for (replica, getter) in [("rider", "IsRiding"), ("inventory", "IsHeavyLifting")] {
            let obj: Table = world
                .sim()
                .host()
                .lua()
                .load("return ThePlayer.replica[...]")
                .call(replica)
                .unwrap();
            let original: mlua::Function = obj.get(getter).unwrap();
            let fail = world
                .sim()
                .host()
                .lua()
                .create_function(move |_, _: Table| Err::<(), _>(mlua::Error::runtime(getter)))
                .unwrap();
            obj.set(getter, fail).unwrap();
            let err = extract_native_zero_cheat_view(
                world.sim(),
                world.player_guid(),
                None,
                0,
                TaskConditioning::default(),
            )
            .unwrap_err();
            assert!(
                matches!(&err, RlError::Lua(msg) if msg.contains(getter)),
                "{err}"
            );
            obj.set(getter, original).unwrap();
        }
    }

    /// Real-DST regression for `F-016` (R5): Build `768999` exact repair material & mode tag
    /// matching (`componentactions.lua:1697-1707`). A `WOOD` `log` MUST NOT advertise or pass
    /// validation for `REPAIR` on a damaged `ICE` `icehat`, while `ICE` `ice` MUST advertise
    /// `REPAIR`, pass validation, translate, and actually repair the `icehat` on execution!
    #[test]
    fn f016_real_dst_repair_material_log_vs_ice_on_damaged_icehat() {
        let Some(zip_path) = find_scripts_zip() else {
            if require_live_tests() {
                panic!("DST_REQUIRE_LIVE_TESTS=1 forbids skipping F-016 repair material regression");
            }
            return;
        };

        let mut world = spawn_native_sim_world(
            NativeScenario::OverworldSurvival,
            &zip_path,
            None,
            require_live_tests(),
            1616,
            None,
        )
        .unwrap();
        let pg = world.player_guid();
        let sim = world.sim_mut().expect("non-recording world allows setup");
        sim.host()
            .lua()
            .load(
                r#"
                if not Prefabs["ice"] and LoadPrefabFile then
                    RegisterPrefabs(LoadPrefabFile("prefabs/inv_rocks_ice"))
                end
                if not Prefabs["icehat"] and LoadPrefabFile then
                    RegisterPrefabs(LoadPrefabFile("prefabs/hats"))
                end
                local w = ThePlayer
                local log_item = SpawnPrefab("log")
                local ice_item = SpawnPrefab("ice")
                local hat = SpawnPrefab("icehat")
                assert(log_item, "spawn log")
                assert(ice_item, "spawn ice")
                assert(hat, "spawn icehat")
                hat.components.perishable:SetPercent(0.5)
                assert(w.components.inventory:GiveItem(log_item))
                assert(w.components.inventory:GiveItem(ice_item))
                assert(w.components.inventory:GiveItem(hat))
                "#,
            )
            .exec()
            .unwrap();

        let view = extract_native_zero_cheat_view(
            sim,
            pg,
            None,
            0,
            TaskConditioning::default(),
        )
        .unwrap();
        crate::zero_cheat::validate_native_masks(&view).unwrap();

        let log_slot = view
            .inv
            .iter()
            .position(|o| o.as_ref().is_some_and(|s| s.prefab == "log"))
            .expect("log slot");
        let ice_slot = view
            .inv
            .iter()
            .position(|o| o.as_ref().is_some_and(|s| s.prefab == "ice"))
            .expect("ice slot");
        let hat_slot = view
            .inv
            .iter()
            .position(|o| o.as_ref().is_some_and(|s| s.prefab == "icehat"))
            .expect("icehat slot");
        // F-064 (R6): Explicitly assert real `log`'s extracted repair capability and canonical
        // source tags (`health_wood`) BEFORE testing `log` -> `icehat` rejection!
        let log_rec = view.inv[log_slot].as_ref().unwrap();
        assert!(
            log_rec.can_repair,
            "F-064: real Build 768999 log must extract can_repair == true"
        );
        assert!(
            log_rec.repair_source_tags.iter().any(|t| t == "health_wood"),
            "F-064: real Build 768999 log must extract health_wood tag, got {:?}",
            log_rec.repair_source_tags
        );
        let ice_rec = view.inv[ice_slot].as_ref().unwrap();
        assert!(ice_rec.can_repair && ice_rec.repair_source_tags.iter().any(|t| t == "freshen_ice"));
        let hat_rec = view.inv[hat_slot].as_ref().unwrap();
        assert!(hat_rec.is_repairable && hat_rec.repair_target_tags.iter().any(|t| t == "freshen_ice"));
        let hat_pct_before = hat_rec.pct;
        assert!((0.0..1.0).contains(&hat_pct_before));

        // Incompatible `log` (WOOD `health_wood`) -> `icehat` (ICE `freshen_ice`) MUST NOT be advertised!
        assert_eq!(
            view.masks.inv_apply_inv_mask[log_slot * NATIVE_V1_MAX_INV_SLOTS + hat_slot],
            0,
            "F-016: WOOD log must NOT advertise REPAIR on ICE icehat"
        );
        // Forcing log -> icehat REPAIR into masks MUST be rejected by `validate_native_masks`!
        let mut forced_bad = view.clone();
        forced_bad.masks.inv_apply_inv_mask[log_slot * NATIVE_V1_MAX_INV_SLOTS + hat_slot] = 1;
        forced_bad
            .masks
            .inv_apply_inv_actions
            .insert((log_slot as u8, hat_slot as u8), "REPAIR".to_owned());
        forced_bad.masks.recompute_verb_mask();
        assert!(
            crate::zero_cheat::validate_native_masks(&forced_bad).is_err(),
            "F-016: validate_native_masks must reject WOOD log REPAIR on ICE icehat"
        );

        // Compatible `ice` (ICE `freshen_ice`) -> `icehat` (ICE `freshen_ice`) MUST be advertised,
        // pass validation, translate, and actually increase `icehat` perish pct when executed!
        assert_eq!(
            view.masks.inv_apply_inv_mask[ice_slot * NATIVE_V1_MAX_INV_SLOTS + hat_slot],
            1,
            "F-016: ICE ice must advertise REPAIR on damaged ICE icehat"
        );
        assert_eq!(
            view.masks
                .inv_apply_inv_actions
                .get(&(ice_slot as u8, hat_slot as u8))
                .map(String::as_str),
            Some("REPAIR")
        );

        // F-060 (R6): Real-DST mounted (`is_riding`) & unmounted heavy-lifting (`is_heavy_lifting`)
        // extraction & mask gating against a world `repairable_wood`+`healthrepairable` target!
        sim.host()
            .lua()
            .load(
                r#"
                local w = ThePlayer
                local wt = SpawnPrefab("rocks")
                wt.Transform:SetPosition(2.0, 0, 0.0)
                wt:AddTag("repairable_wood")
                wt:AddTag("healthrepairable")
                wt:AddTag("needssewing")
                -- 1) Unmounted heavy lifting suppresses BOTH held ice->icehat & world log->wt REPAIR!
                w._orig_hl = w.replica.inventory.IsHeavyLifting
                w.replica.inventory.IsHeavyLifting = function() return true end
                "#,
            )
            .exec()
            .unwrap();
        let heavy_view = extract_native_zero_cheat_view(
            sim,
            pg,
            None,
            0,
            TaskConditioning::default(),
        )
        .unwrap();
        crate::zero_cheat::validate_native_masks(&heavy_view).unwrap();
        assert!(heavy_view.player.is_heavy_lifting && !heavy_view.player.is_riding);
        let wt_idx_h = heavy_view
            .entities
            .iter()
            .position(|e| e.prefab == "rocks" && (e.x - 2.0).abs() < 0.5)
            .expect("repairable world rock at (2,0)");
        assert_eq!(
            heavy_view.masks.inv_apply_inv_mask[ice_slot * NATIVE_V1_MAX_INV_SLOTS + hat_slot],
            0,
            "F-060: unmounted heavy lifting must suppress held ice->icehat REPAIR"
        );
        assert_eq!(
            heavy_view.masks.inv_apply_world_mask[log_slot * NATIVE_V1_MAX_ENT_SLOTS + wt_idx_h],
            0,
            "F-060: unmounted heavy lifting must suppress world log->rock REPAIR"
        );

        // 2) Mounted (`is_riding=true`, not heavy): held ice->icehat REPAIR ALLOWED, world log->wt REPAIR BLOCKED!
        sim.host()
            .lua()
            .load(
                r#"
                local w = ThePlayer
                w.replica.inventory.IsHeavyLifting = w._orig_hl
                w._orig_riding = w.replica.rider and w.replica.rider.IsRiding
                if w.replica.rider then
                    w.replica.rider.IsRiding = function() return true end
                end
                "#,
            )
            .exec()
            .unwrap();
        let riding_view = extract_native_zero_cheat_view(
            sim,
            pg,
            None,
            0,
            TaskConditioning::default(),
        )
        .unwrap();
        crate::zero_cheat::validate_native_masks(&riding_view).unwrap();
        assert!(riding_view.player.is_riding && !riding_view.player.is_heavy_lifting);
        let wt_idx_r = riding_view
            .entities
            .iter()
            .position(|e| e.prefab == "rocks" && (e.x - 2.0).abs() < 0.5)
            .expect("repairable world rock at (2,0)");
        assert_eq!(
            riding_view.masks.inv_apply_inv_mask[ice_slot * NATIVE_V1_MAX_INV_SLOTS + hat_slot],
            1,
            "F-060: mounted actor must still permit held owned ice->icehat REPAIR"
        );
        assert_eq!(
            riding_view.masks.inv_apply_world_mask[log_slot * NATIVE_V1_MAX_ENT_SLOTS + wt_idx_r],
            0,
            "F-060: mounted actor must suppress world log->rock REPAIR"
        );

        // 3) Unmounted normal: world log->wt REPAIR IS advertised!
        sim.host()
            .lua()
            .load(
                r#"
                local w = ThePlayer
                if w.replica.rider then w.replica.rider.IsRiding = w._orig_riding end
                "#,
            )
            .exec()
            .unwrap();
        let normal_view = extract_native_zero_cheat_view(
            sim,
            pg,
            None,
            0,
            TaskConditioning::default(),
        )
        .unwrap();
        crate::zero_cheat::validate_native_masks(&normal_view).unwrap();
        let wt_idx_n = normal_view
            .entities
            .iter()
            .position(|e| e.prefab == "rocks" && (e.x - 2.0).abs() < 0.5)
            .expect("repairable world rock at (2,0)");
        assert_eq!(
            normal_view.masks.inv_apply_world_mask[log_slot * NATIVE_V1_MAX_ENT_SLOTS + wt_idx_n],
            1,
            "F-060: unmounted normal actor must advertise world log->rock REPAIR"
        );
        let rpcs = translate_native_action(
            &NativeAction {
                move_dir: 0,
                verb: crate::latency::NativeVerb::InvApplyInv as u8,
                arg1: ice_slot as u8,
                arg2: hat_slot as u8,
            },
            &view,
        )
        .unwrap();
        for rpc in &rpcs {
            dispatch_client_rpc(sim, rpc).unwrap();
        }
        for _ in 0..45 {
            sim.step_tick().unwrap();
        }
        let after = extract_native_zero_cheat_view(
            sim,
            pg,
            None,
            0,
            TaskConditioning::default(),
        )
        .unwrap();
        let hat_after = after
            .inv
            .iter()
            .flatten()
            .find(|s| s.prefab == "icehat")
            .expect("icehat still present after repair");
        assert!(
            hat_after.pct > hat_pct_before,
            "F-016: executing ICE->icehat REPAIR must increase icehat condition ({} -> {})",
            hat_pct_before,
            hat_after.pct
        );

        // F-059 (R6): Multi-recipe (>24 known menu candidates) ordering & truncation stability
        // under pending classified op overlay: unlock >=30 menu recipes and verify ALL 24 recipe
        // slot IDs & ordering remain 100% IDENTICAL when `builder_busy` toggles true!
        sim.host()
            .lua()
            .load(
                r#"
                local w = ThePlayer
                local tw = SpawnPrefab("twigs"); tw.components.stackable:SetStackSize(4); w.components.inventory:GiveItem(tw)
                local cg = SpawnPrefab("cutgrass"); cg.components.stackable:SetStackSize(4); w.components.inventory:GiveItem(cg)
                local added = 0
                for name, rec in pairs(AllRecipes) do
                    if type(rec) == "table" and rec.name and rec.placer == nil and rec.builder_tag == nil then
                        w.components.builder:AddRecipe(rec.name)
                        added = added + 1
                        if added >= 35 then break end
                    end
                end
                assert(added >= 30, "F-059: expected >=30 unlocked menu recipes, got " .. tostring(added))
                "#,
            )
            .exec()
            .unwrap();
        let before_busy = extract_native_zero_cheat_view(
            sim,
            pg,
            None,
            0,
            TaskConditioning::default(),
        )
        .unwrap();
        assert_eq!(before_busy.recipes.len(), NATIVE_V1_MAX_REC_SLOTS);
        assert!(before_busy.recipes.iter().any(|r| r.can_build));
        let names_before: Vec<String> = before_busy.recipes.iter().map(|r| r.name.clone()).collect();
        let hashes_before: Vec<u32> = before_busy.recipes.iter().map(|r| r.name_hash).collect();

        sim.host()
            .lua()
            .load(
                r#"
                local rinv = ThePlayer.replica and ThePlayer.replica.inventory
                assert(rinv and rinv.classified)
                rinv.classified._busy = true
                rinv.classified.IsBusy = function(inst) return inst._busy == true end
                "#,
            )
            .exec()
            .unwrap();
        let during_busy = extract_native_zero_cheat_view(
            sim,
            pg,
            None,
            0,
            TaskConditioning::default(),
        )
        .unwrap();
        crate::zero_cheat::validate_native_masks(&during_busy).unwrap();
        let names_during: Vec<String> = during_busy.recipes.iter().map(|r| r.name.clone()).collect();
        let hashes_during: Vec<u32> = during_busy.recipes.iter().map(|r| r.name_hash).collect();
        assert_eq!(
            names_during, names_before,
            "F-059: pending overlay must NOT permute or drop any of the 24 recipe slots!"
        );
        assert_eq!(hashes_during, hashes_before);
        assert!(during_busy.recipes.iter().all(|r| !r.can_build));
        assert_eq!(during_busy.masks.craft_mask, [0u8; NATIVE_V1_MAX_REC_SLOTS]);
        assert_eq!(during_busy.masks.verb_mask[crate::latency::NativeVerb::Craft as usize], 0);
    }

    #[test]
    fn f019_native_trial_aligns_telemetry_ticks_and_preserves_slots_across_subticks() {
        let Some(scripts_zip) = find_scripts_zip() else {
            return;
        };
        let root = std::env::temp_dir().join(format!("dst_f019_trial_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let replay = root.join("trial.dstreplay");
        let mut world = spawn_native_sim_world(
            NativeScenario::SpiderCombat,
            &scripts_zip,
            None,
            false,
            42,
            Some(replay.clone()),
        )
        .unwrap();
        world.enable_telemetry(NativeScenario::SpiderCombat).unwrap();
        let summary = run_native_sim_trial(
            world,
            crate::latency::LatencyConfig::default(),
            42,
            3,
            2,
            TaskConditioning::default(),
            |_obs| crate::latency::NativeAction::move_only(0),
        )
        .unwrap();
        assert_eq!(summary.steps_run, 3);

        // Verify replay frames 1..=6 all carry matching entity slots on both sub-ticks of every decision.
        let mut reader = dst_replay::ReplayReader::open(&replay).unwrap();
        assert_eq!(reader.tick_range(), Some((1, 6)));
        for step_idx in 0..3u32 {
            let f_a = reader.frame_at(1 + step_idx * 2).unwrap();
            let f_b = reader.frame_at(2 + step_idx * 2).unwrap();
            let slots_a: Vec<_> = f_a
                .entities
                .iter()
                .filter_map(|e| Some((e.guid, e.slot?)))
                .collect();
            let slots_b: Vec<_> = f_b
                .entities
                .iter()
                .filter_map(|e| Some((e.guid, e.slot?)))
                .collect();
            assert!(!slots_a.is_empty(), "step {step_idx} frame 1 must have slotted entities");
            assert_eq!(
                slots_a, slots_b,
                "step {step_idx} sub-tick 2 must preserve exact decision entity slots"
            );
        }

        // Verify telemetry rows start at tick 1, 3, 5 (aligned with recorded frames) and match
        // recording_id and every frame's recorded (guid, slot) assignments across sub-ticks.
        let side = std::fs::read_to_string(replay.with_extension("rl.jsonl")).unwrap();
        let mut lines = side.lines();
        let header: serde_json::Value = serde_json::from_str(lines.next().unwrap()).unwrap();
        assert_eq!(
            header["recording_id"].as_str(),
            reader.meta().recording_id.as_deref()
        );
        let rows: Vec<serde_json::Value> = lines
            .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap())
            .collect();
        let ticks: Vec<u64> = rows
            .iter()
            .map(|r| r["tick"].as_u64().unwrap())
            .collect();
        assert_eq!(ticks, vec![1, 3, 5]);
        for frame_tick in 1..=6u32 {
            let covering = rows
                .iter()
                .rev()
                .find(|r| r["tick"].as_u64().unwrap() <= u64::from(frame_tick))
                .expect("every frame must have a covering telemetry row");
            assert_eq!(covering["step"].as_u64().unwrap(), u64::from((frame_tick - 1) / 2));
            let f = reader.frame_at(frame_tick).unwrap();
            let frame_slots: std::collections::BTreeMap<u32, u8> = f
                .entities
                .iter()
                .filter_map(|e| Some((e.guid.0, e.slot?)))
                .collect();
            let telem_slots: std::collections::BTreeMap<u32, u8> = covering["entities_obs"]
                .as_array()
                .unwrap()
                .iter()
                .map(|o| {
                    (
                        o["guid"].as_u64().unwrap() as u32,
                        o["slot"].as_u64().unwrap() as u8,
                    )
                })
                .collect();
            assert_eq!(
                frame_slots, telem_slots,
                "frame {frame_tick} entity slots must match its covering decision telemetry row"
            );
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Real-DST regression: non-pickupable living creatures with `_inventoryitem` (`bee` in
    /// autumn, `butterfly`) must advertise and execute `WORLD_PRIMARY -> ATTACK` (not `PICKUP`),
    /// Build `768999` pickup/attack tag exclusions (`catchable`, `smolder`, `fire`/`lighter`/`torch`,
    /// `heavy`/`heavylift_lmb`, `notarget`, `debugnoattack`, `flight`, `noplayertarget`) hold,
    /// `CanBePickedUp` replica errors fail fast with GUID context, and hidden entities never
    /// invoke `CanBePickedUp`.
    #[test]
    fn non_pickupable_insects_advertise_and_execute_attack_not_pickup() {
        let Some(zip_path) = find_scripts_zip() else {
            if require_live_tests() {
                panic!("DST_REQUIRE_LIVE_TESTS=1 forbids skipping non-pickupable insect test");
            }
            return;
        };

        let mut world = spawn_native_sim_world(
            NativeScenario::OverworldSurvival,
            &zip_path,
            None,
            require_live_tests(),
            2026,
            None,
        )
        .unwrap();
        let pg = world.player_guid();
        let sim = world.sim_mut().expect("non-recording world allows setup");
        let guids: Vec<u32> = sim
            .host()
            .lua()
            .load(
                r#"
                for _, pair in ipairs({
                    {"bee", "prefabs/bee"},
                    {"butterfly", "prefabs/butterfly"},
                    {"twigs", "prefabs/twigs"},
                    {"torch", "prefabs/torch"},
                    {"axe", "prefabs/axe"},
                    {"spider", "prefabs/spider"},
                }) do
                    if not Prefabs[pair[1]] and LoadPrefabFile then
                        RegisterPrefabs(LoadPrefabFile(pair[2]))
                    end
                end
                local w = ThePlayer
                local px, py, pz = w.Transform:GetWorldPosition()
                local axe = SpawnPrefab("axe")
                assert(axe and w.components.inventory:Equip(axe))

                _G._test_bfly_hit = false
                _G._test_bfly_dead = false
                _G._test_bee_hit = false
                _G._test_bee_dead = false

                local bee = SpawnPrefab("bee")
                bee.Transform:SetPosition(px + 1.5, 0, pz)
                bee:ListenForEvent("attacked", function(_, data)
                    if data and data.attacker == w then _G._test_bee_hit = true end
                end)
                bee:ListenForEvent("death", function() _G._test_bee_dead = true end)

                local bfly = SpawnPrefab("butterfly")
                bfly.Transform:SetPosition(px - 1.5, 0, pz)
                bfly:ListenForEvent("attacked", function(_, data)
                    if data and data.attacker == w then _G._test_bfly_hit = true end
                end)
                bfly:ListenForEvent("death", function() _G._test_bfly_dead = true end)

                local function place_item(prefab, dx, dz, tags)
                    local e = SpawnPrefab(prefab)
                    e.Transform:SetPosition(px + dx, 0, pz + dz)
                    for _, t in ipairs(tags) do e:AddTag(t) end
                    return e
                end

                local twigs = place_item("twigs", 0, 2.5, {})
                local burn = place_item("twigs", 0, -2.5, {"fire"})
                local lit_torch = place_item("torch", 2.5, 2.5, {"fire"})
                local lit_lighter = place_item("twigs", 2.5, -2.5, {"fire", "lighter"})
                local catchable = place_item("twigs", -2.5, 2.5, {"catchable"})
                local smolder = place_item("twigs", -2.5, -2.5, {"smolder"})
                local heavy = place_item("twigs", 3.5, 0, {"heavy"})
                local heavy_lmb = place_item("twigs", -3.5, 0, {"heavy", "heavylift_lmb"})

                local nt = place_item("spider", -3.0, -3.0, {"notarget"})
                local dbg_noatk = place_item("spider", 3.0, -3.0, {"debugnoattack"})
                local flying_bee = place_item("bee", 3.0, 3.0, {"flight"})
                local no_player = place_item("bee", -3.0, 3.0, {"noplayertarget"})

                return {
                    bee.GUID, bfly.GUID, twigs.GUID, burn.GUID, lit_torch.GUID,
                    lit_lighter.GUID, catchable.GUID, smolder.GUID, heavy.GUID, heavy_lmb.GUID,
                    nt.GUID, dbg_noatk.GUID, flying_bee.GUID, no_player.GUID,
                }
                "#,
            )
            .eval()
            .unwrap();

        let (
            bee_guid,
            bfly_guid,
            twigs_guid,
            burn_guid,
            torch_guid,
            lighter_guid,
            catchable_guid,
            smolder_guid,
            heavy_guid,
            heavy_lmb_guid,
            nt_guid,
            dbg_noatk_guid,
            flying_bee_guid,
            no_player_guid,
        ) = (
            guids[0], guids[1], guids[2], guids[3], guids[4], guids[5], guids[6], guids[7],
            guids[8], guids[9], guids[10], guids[11], guids[12], guids[13],
        );

        let view_undesignated = extract_native_zero_cheat_view(
            sim,
            pg,
            None,
            0,
            TaskConditioning::default(),
        )
        .unwrap();
        crate::zero_cheat::validate_native_masks(&view_undesignated).unwrap();

        fn by_guid(v: &ZeroCheatView, g: u32) -> (usize, &ClientEntitySnap) {
            v.entities
                .iter()
                .enumerate()
                .find(|(_, e)| e.guid.0 == g)
                .unwrap_or_else(|| panic!("expected entity guid {g} in view"))
        }

        // Undesignated passive living insects: never inventoryitem and never expose ATTACK.
        for (label, g) in [("passive bee", bee_guid), ("passive butterfly", bfly_guid)] {
            let (_, ent) = by_guid(&view_undesignated, g);
            assert!(!ent.is_inventoryitem, "{label} must not set is_inventoryitem");
            assert_eq!(ent.primary_action, None, "{label} must not expose ATTACK without designation");
        }

        // When designated, non-pickupable living insects advertise ATTACK (not PICKUP).
        let designated = [Guid(bee_guid), Guid(bfly_guid), Guid(flying_bee_guid)];
        let view = extract_native_actor_view_with_targets(
            sim,
            pg,
            0,
            TaskConditioning {
                mode: TaskMode::TargetMobs,
                waypoint: None,
            },
            &designated,
        )
        .unwrap();
        crate::zero_cheat::validate_native_masks(&view).unwrap();

        let (_, bee) = by_guid(&view, bee_guid);
        assert!(!bee.is_inventoryitem, "living bee must not set is_inventoryitem");
        assert_eq!(bee.primary_action.as_deref(), Some("ATTACK"));
        assert_eq!(bee.primary_kind, PrimaryActionKind::Attack);

        let (bfly_slot, bfly) = by_guid(&view, bfly_guid);
        assert!(!bfly.is_inventoryitem, "living butterfly must not set is_inventoryitem");
        assert_eq!(bfly.primary_action.as_deref(), Some("ATTACK"));
        assert_eq!(bfly.primary_kind, PrimaryActionKind::Attack);

        // Table-driven pickup eligibility & item identity checks (Build 768999 componentactions.lua).
        for (label, g, expect_item, expect_action) in [
            ("twigs", twigs_guid, true, Some("PICKUP")),
            ("burning twigs", burn_guid, true, None),
            ("lit torch", torch_guid, true, Some("PICKUP")),
            ("lit lighter", lighter_guid, true, Some("PICKUP")),
            ("catchable twigs", catchable_guid, true, None),
            ("smoldering twigs", smolder_guid, true, None),
            ("heavy twigs", heavy_guid, true, None),
            ("heavy+heavylift_lmb twigs", heavy_lmb_guid, true, Some("PICKUP")),
            ("notarget spider", nt_guid, false, None),
            ("debugnoattack spider", dbg_noatk_guid, false, None),
            ("flight bee", flying_bee_guid, false, None),
            ("noplayertarget bee", no_player_guid, false, None),
        ] {
            let (_, ent) = by_guid(&view, g);
            assert_eq!(ent.is_inventoryitem, expect_item, "{label}: is_inventoryitem");
            assert_eq!(ent.primary_action.as_deref(), expect_action, "{label}: primary_action");
        }

        // Removing `flight` from a visible designated non-pickupable combat entity unlocks ATTACK (F-001).
        sim.host()
            .lua()
            .load(format!("Ents[{flying_bee_guid}]:RemoveTag('flight')"))
            .exec()
            .unwrap();
        let view_landed = extract_native_actor_view_with_targets(
            sim,
            pg,
            0,
            TaskConditioning {
                mode: TaskMode::TargetMobs,
                waypoint: None,
            },
            &designated,
        )
        .unwrap();
        let (_, landed_bee) = by_guid(&view_landed, flying_bee_guid);
        assert!(!landed_bee.is_inventoryitem);
        assert_eq!(landed_bee.primary_action.as_deref(), Some("ATTACK"));
        assert_eq!(landed_bee.primary_kind, PrimaryActionKind::Attack);

        // Execute WORLD_PRIMARY against the butterfly and verify Wilson-attributed hit & death.
        let rpcs = translate_native_action(
            &NativeAction {
                move_dir: 0,
                verb: crate::latency::NativeVerb::WorldPrimary as u8,
                arg1: bfly_slot as u8,
                arg2: 0,
            },
            &view,
        )
        .unwrap();
        assert!(
            rpcs.iter().any(|r| matches!(r, ClientRpc::LeftClick { action, target, .. } if action == "ATTACK" && *target == Some(Guid(bfly_guid)))),
            "WORLD_PRIMARY on butterfly must emit LeftClick ATTACK: {rpcs:?}"
        );
        for rpc in &rpcs {
            dispatch_client_rpc(sim, rpc).unwrap();
        }
        for _ in 0..30 {
            sim.step_tick().unwrap();
        }
        let (bfly_hit, bfly_dead): (bool, bool) = sim
            .host()
            .lua()
            .load("return _G._test_bfly_hit == true, _G._test_bfly_dead == true")
            .eval()
            .unwrap();
        assert!(bfly_hit && bfly_dead, "Wilson ATTACK must hit and kill butterfly (hit={bfly_hit}, dead={bfly_dead})");

        // Execute WORLD_PRIMARY against the designated autumn bee and verify Wilson-attributed damage vs pre-RPC HP.
        let view2 = extract_native_actor_view_with_targets(
            sim,
            pg,
            0,
            TaskConditioning {
                mode: TaskMode::TargetMobs,
                waypoint: None,
            },
            &designated,
        )
        .unwrap();
        let (bee_slot2, bee2) = by_guid(&view2, bee_guid);
        assert_eq!(bee2.primary_action.as_deref(), Some("ATTACK"));
        let bee_hp_before: f32 = sim
            .host()
            .lua()
            .load(format!(
                "local e = Ents[{bee_guid}]; assert(e and e:IsValid() and e.components.health); return e.components.health.currenthealth"
            ))
            .eval()
            .unwrap();
        let rpcs_bee = translate_native_action(
            &NativeAction {
                move_dir: 0,
                verb: crate::latency::NativeVerb::WorldPrimary as u8,
                arg1: bee_slot2 as u8,
                arg2: 0,
            },
            &view2,
        )
        .unwrap();
        for rpc in &rpcs_bee {
            dispatch_client_rpc(sim, rpc).unwrap();
        }
        for _ in 0..45 {
            sim.step_tick().unwrap();
        }
        let (bee_hit, bee_dead, bee_hp_after): (bool, bool, Option<f32>) = sim
            .host()
            .lua()
            .load(format!(
                "local e = Ents[{bee_guid}]; local hp = (e and e:IsValid() and e.components.health) and e.components.health.currenthealth or nil; return _G._test_bee_hit == true, _G._test_bee_dead == true, hp"
            ))
            .eval()
            .unwrap();
        assert!(
            bee_hit && (bee_dead || bee_hp_after.is_some_and(|hp| hp < bee_hp_before)),
            "Wilson ATTACK must damage or kill autumn bee (hit={bee_hit}, dead={bee_dead}, before={bee_hp_before}, after={bee_hp_after:?})"
        );

        // Zero-cheat visibility check: CanBePickedUp MUST NOT be queried for dark, inked, or
        // storm-occluded candidates, and MUST be queried when nightvision reveals a dark item.
        sim.host()
            .lua()
            .load(format!(
                r#"
                _G._test_pickup_calls = 0
                local t = Ents[{twigs_guid}]
                local orig = t.replica.inventoryitem.CanBePickedUp
                t.replica.inventoryitem._orig_can_pickup = orig
                t.replica.inventoryitem.CanBePickedUp = function(self, doer)
                    _G._test_pickup_calls = _G._test_pickup_calls + 1
                    return orig(self, doer)
                end
                "#
            ))
            .exec()
            .unwrap();
        // 1) Inked: 0 queries
        sim.host().lua().load("ThePlayer:AddTag('inked')").exec().unwrap();
        let _ = extract_native_zero_cheat_view(sim, pg, None, 0, TaskConditioning::default()).unwrap();
        let calls_inked: i32 = sim.host().lua().load("return _G._test_pickup_calls").eval().unwrap();
        assert_eq!(calls_inked, 0, "inked player must not query CanBePickedUp");
        sim.host().lua().load("ThePlayer:RemoveTag('inked')").exec().unwrap();

        // 2) Storm without goggles (> 5u away): 0 queries
        sim.host()
            .lua()
            .load(format!(
                r#"
                local w = ThePlayer
                local px, _, pz = w.Transform:GetWorldPosition()
                Ents[{twigs_guid}].Transform:SetPosition(px + 8.0, 0, pz)
                w._orig_storm = w.IsInAnyStormOrCloud
                w.IsInAnyStormOrCloud = function() return true end
                "#
            ))
            .exec()
            .unwrap();
        let _ = extract_native_zero_cheat_view(sim, pg, None, 0, TaskConditioning::default()).unwrap();
        let calls_storm: i32 = sim.host().lua().load("return _G._test_pickup_calls").eval().unwrap();
        assert_eq!(calls_storm, 0, "storm-occluded item (>5u) must not query CanBePickedUp");
        sim.host()
            .lua()
            .load("ThePlayer.IsInAnyStormOrCloud = ThePlayer._orig_storm")
            .exec()
            .unwrap();

        // 3) Pitch dark without nightvision: 0 queries; with forced nightvision: queried once!
        sim.host()
            .lua()
            .load(format!(
                "TheSim:SetAmbientColour(0, 0, 0); local px, _, pz = ThePlayer.Transform:GetWorldPosition(); Ents[{twigs_guid}].Transform:SetPosition(px + 12.0, 0, pz)"
            ))
            .exec()
            .unwrap();
        let _ = extract_native_zero_cheat_view(sim, pg, None, 0, TaskConditioning::default()).unwrap();
        let calls_dark: i32 = sim.host().lua().load("return _G._test_pickup_calls").eval().unwrap();
        assert_eq!(calls_dark, 0, "dark unlit item without nightvision must not query CanBePickedUp");
        sim.host()
            .lua()
            .load("ThePlayer.components.playervision:ForceNightVision(true)")
            .exec()
            .unwrap();
        let _ = extract_native_zero_cheat_view(sim, pg, None, 0, TaskConditioning::default()).unwrap();
        let calls_nv: i32 = sim.host().lua().load("return _G._test_pickup_calls").eval().unwrap();
        assert_eq!(calls_nv, 1, "forced nightvision must query visible dark item once");

        // F-002: Throwing or missing CanBePickedUp on a live replica MUST propagate RlError::Lua
        // with the entity GUID rather than silently suppressing PICKUP.
        sim.host()
            .lua()
            .load(format!(
                "Ents[{twigs_guid}].replica.inventoryitem.CanBePickedUp = function() error('boom_pickup') end"
            ))
            .exec()
            .unwrap();
        let err_throw = extract_native_zero_cheat_view(sim, pg, None, 0, TaskConditioning::default())
            .expect_err("throwing CanBePickedUp must propagate error");
        let msg_throw = err_throw.to_string();
        assert!(
            msg_throw.contains(&twigs_guid.to_string()) && msg_throw.contains("boom_pickup"),
            "expected GUID + cause in error, got: {msg_throw}"
        );

        sim.host()
            .lua()
            .load(format!(
                "Ents[{twigs_guid}].replica.inventoryitem = {{}}"
            ))
            .exec()
            .unwrap();
        let err_missing =
            extract_native_zero_cheat_view(sim, pg, None, 0, TaskConditioning::default())
                .expect_err("missing CanBePickedUp on live replica must propagate error");
        let msg_missing = err_missing.to_string();
        assert!(
            msg_missing.contains(&twigs_guid.to_string()) && msg_missing.contains("missing CanBePickedUp"),
            "expected GUID + missing getter message, got: {msg_missing}"
        );

        // Synthetic entity with `_inventoryitem` tag and no `replica` table remains allowed.
        sim.host()
            .lua()
            .load(format!("Ents[{twigs_guid}].replica = nil"))
            .exec()
            .unwrap();
        let synth_view =
            extract_native_zero_cheat_view(sim, pg, None, 0, TaskConditioning::default()).unwrap();
        let (_, synth_twigs) = by_guid(&synth_view, twigs_guid);
        assert!(synth_twigs.is_inventoryitem);
        assert_eq!(synth_twigs.primary_action.as_deref(), Some("PICKUP"));
    }
}
