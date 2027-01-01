//! Multi-threaded vectorized `SimPool` (backed by `rayon` + flat contiguous `dst_native_v1`
//! **v1.0 Final** `obs[2313]`, `ids[120]`, `masks[2250]` buffers) with Lag-Comp-OFF FIFO
//! `RpcDelayQueue`, sim-tick `ObsDelayRing`, 2-tier Ruins entity priority sorting, 20u directional
//! `clr8`/`light8`/`web8` sensors, real combat/survival dynamics, and strict `ZeroCheatView`
//! projection.
//!
//! # Structural Separation (`F-004`–`F-013`, `F-018`, `F-021`–`F-024`, `F-030`, `F-042`, `F-072`)
//! - **Authoritative state (`auth_player`, `auth_inv`, `auth_entities`, `auth_recipes`,
//!   `overflow_storage`)** is completely separate from the client-visible delayed observation
//!   (`delivered_view`). Walking beyond [`DEFAULT_ENTITY_OBS_RANGE`] (`34.0u`) hides a mob from
//!   `delivered_view` without deleting it from `auth_entities` or prematurely ending the episode.
//! - **Zero unreplicated ground state:** Ground entities NEVER expose `fuel_pct` or mob HP to the
//!   actor (`ClientEntitySnap`); authoritative `AuthEntity::{hp, fuel_pct}` stays strictly inside
//!   evaluator/server simulation state.
//! - **Build 768999 client quantization (`F-005`), zero dark proximity/ghost exception (`F-004`),
//!   and `LightWatcher` hysteresis (`F-049`):** Player vitals and carried item condition
//!   percentages are quantized in `project_live_view` before encoding and before `ADDFUEL`
//!   eligibility checks; `CanEntitySeePoint`/`light8` use `NATIVE_V1_LIGHT_CUTOFF = 0.0` with
//!   strict `has_nightvision` (never unconditional `is_ghost`), while `in_light`/darkness/Charlie
//!   use Build `768999` `LightWatcher` hysteresis (`<= 0.05` dark / `>= 0.075` light).
//! - **Tick-boundary alignment:** Commands queued at `tick` drain at `deliver_tick <= tick`
//!   BEFORE motion/combat/survival integration and BEFORE `tick += 1`, matching
//!   `dst_sim::Simulation::step_tick`.
//! - **Sim-tick observation delay:** `ObsDelayRing` records snapshots on EVERY simulation tick so
//!   `obs_delay_ticks = D` is always measured in exact 30 Hz simulation ticks regardless of
//!   `ticks_per_step`.
//! - **Bounded allocation:** `MAX_POOL_ENVS` + checked buffer sizes + `try_reserve_exact` reject
//!   excessive `num_envs` cleanly without aborting.

use std::collections::HashMap;
use std::mem::MaybeUninit;

use dst_core::{klei_hash, DeterministicRng, Guid, Vec3, PLAYER_REVEAL_RADIUS, TICK_DT_F32};
use dst_world::{
    world_tiles, GroundCreep, LightEmitter, LightWorld, MapExplorer, RoadManager, ShardKind,
    WorldMap,
};
use rayon::prelude::*;

use crate::error::RlError;
use crate::latency::{
    translate_native_action, ClientRpc, LatencyConfig, NativeAction, ObsDelayRing, QueuedRpc,
    RpcDelayQueue,
};
use crate::priv_obs::{fraction, PrivEntity, PrivGlobal, PRIV_DIM};
use crate::zero_cheat::{
    encode_native_v1_into, ClientEntitySnap, ClientInvSlot, ClientPlayerSnap, ClientRecipeSnap,
    ClientWorldEnv, EntitySelectMeta, EquipSlotKind, FoodTypeKind, FuelTypeKind, InvSlotKind,
    LocalObstacle, NativeActionMasks, PrimaryActionKind, TaskConditioning, TaskMode, ZeroCheatView,
    DEFAULT_ENTITY_OBS_RANGE, NATIVE_V1_FLAT_ID_DIM, NATIVE_V1_FLAT_MASK_DIM,
    NATIVE_V1_FLAT_OBS_DIM, NATIVE_V1_MAX_ENT_SLOTS, NATIVE_V1_MAX_INV_SLOTS,
    NATIVE_V1_MAX_REC_SLOTS,
};

/// Hard ceiling on parallel environments per `SimPool` (`F-042`).
pub const MAX_POOL_ENVS: usize = 4096;
/// Hard ceiling on total contiguous flat buffer memory per `SimPool` (`256 MiB`, `F-042`).
pub const MAX_POOL_BUFFER_BYTES: usize = 256 * 1024 * 1024;

/// Number of continuous dark ticks (4.0 s at 30 Hz) before Charlie deals 100 damage (`F-009`, `F-049`).
const CHARLIE_DARK_STRIKE_TICKS: u32 = 120;
/// Build `768999` `player_common.lua:2447-2449` / `LightWatcher` hysteresis dark threshold (`<= 0.05`, `F-049`).
/// Kept strictly separate from [`NATIVE_V1_LIGHT_CUTOFF`] (`0.0`), which governs `CanEntitySeePoint` & `light8`.
const LIGHT_WATCHER_DARK_THRESH: f32 = 0.05;
/// Build `768999` `player_common.lua:2447-2449` / `LightWatcher` hysteresis light threshold (`>= 0.075`, `F-049`).
const LIGHT_WATCHER_LIGHT_THRESH: f32 = 0.075;
/// Build `768999` `TUNING.WILSON_ATTACK_PERIOD = 0.4s` -> `12` ticks at 30 Hz (`F-009`).
const WILSON_ATTACK_PERIOD_TICKS: u32 = 12;
/// Build `768999` `SGwilson.lua:11021-11027` normal weapon attack impact (`TimeEvent(8 * FRAMES)`, `F-009`).
const WILSON_ATTACK_IMPACT_TICKS: u32 = 8;
/// Build `768999` `SGwilson.lua:10941, 11106-11109` minimum `attack` state timeout (`13 * FRAMES`, `F-009`).
const WILSON_ATTACK_STATE_TICKS: u32 = 13;
/// DST Wilson hunger drain rate (`75.0 / 480.0` hunger/sec).
const WILSON_HUNGER_DRAIN_PER_SEC: f32 = 75.0 / 480.0;
/// DST starvation health drain rate (`1.25` HP/sec at 0 hunger).
const STARVATION_HP_DRAIN_PER_SEC: f32 = 1.25;

/// Evaluates Build `768999` `LightWatcher` hysteresis (`crates/dst-world/src/light.rs:323-336`, `F-049`).
#[inline]
fn step_light_watcher_hysteresis(was_in_light: bool, light_val: f32) -> bool {
    if was_in_light {
        light_val > LIGHT_WATCHER_DARK_THRESH
    } else {
        light_val >= LIGHT_WATCHER_LIGHT_THRESH
    }
}

/// Built-in training & evaluation scenarios for [`SimPool`] (`docs/RL_NATIVE_V1_SPEC.md` §4.1).
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PoolScenario {
    #[default]
    OverworldSurvival = 0,
    SpiderCombat = 1,
    CavesSurvival = 2,
    AncientGuardian = 3,
}

impl PoolScenario {
    pub fn from_u32(v: u32) -> Result<Self, RlError> {
        match v {
            0 => Ok(Self::OverworldSurvival),
            1 => Ok(Self::SpiderCombat),
            2 => Ok(Self::CavesSurvival),
            3 => Ok(Self::AncientGuardian),
            other => Err(RlError::Pool(format!("unknown PoolScenario {other}"))),
        }
    }

    #[inline]
    pub const fn shard(self) -> ShardKind {
        match self {
            Self::OverworldSurvival | Self::SpiderCombat => ShardKind::Surface,
            Self::CavesSurvival | Self::AncientGuardian => ShardKind::Caves,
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

    /// Canonical default [`TaskMode`] matching [`crate::NativeScenario::default_task_mode`] (`F-030`).
    #[inline]
    pub const fn default_task_mode(self) -> TaskMode {
        match self {
            Self::OverworldSurvival | Self::CavesSurvival => TaskMode::ForageSurvive,
            Self::SpiderCombat | Self::AncientGuardian => TaskMode::FightClear,
        }
    }
}

/// Configuration for creating a parallel [`SimPool`].
#[derive(Clone, Debug)]
pub struct SimPoolConfig {
    pub num_envs: usize,
    pub scenario: PoolScenario,
    pub base_seed: u64,
    pub ticks_per_step: u32,
    pub max_episode_steps: u32,
    pub latency: LatencyConfig,
}

impl Default for SimPoolConfig {
    fn default() -> Self {
        Self {
            num_envs: 4,
            scenario: PoolScenario::OverworldSurvival,
            base_seed: 42,
            ticks_per_step: 2, // 15 Hz decisions at 30 Hz DST sim ticks
            max_episode_steps: 900,
            latency: LatencyConfig::headless_zero(),
        }
    }
}

/// Authoritative evaluator-side world entity (hidden HP & ground fuel NEVER enter [`ZeroCheatView`]).
#[derive(Clone, Debug)]
struct AuthEntity {
    snap: ClientEntitySnap,
    /// Evaluator-only authoritative HP (`None` for non-combat props/items/fires).
    hp: Option<f32>,
    max_hp: f32,
    /// Evaluator-only authoritative ground fuel percentage (NEVER replicated into `ClientEntitySnap`).
    fuel_pct: Option<f32>,
    /// Marks encounter combat targets tracked for combat victory & `eval_alive_mob_count`.
    is_mob: bool,
    /// Authoritative combat/AI stats (`0.0`/`0` for non-mobs).
    move_speed: f32,
    aggro_range: f32,
    attack_dmg: f32,
    attack_range: f32,
    attack_period_ticks: u32,
    attack_cd_ticks: u32,
    attack_telegraph_ticks: u32,
    /// Remaining work hits for workable nodes (`CHOP`/`MINE`, `0` for non-workables; `F-010`).
    work_left: u8,
    /// Required `tool_mask` bit (`0x01`=CHOP, `0x02`=MINE) for workable nodes (`F-010`).
    required_tool_bit: u8,
    /// Item prefab yielded when a workable or pickable node completes (`F-010`).
    harvest_yield: Option<&'static str>,
    /// True iff dropped by Wilson (`F-010`: re-picking grants `0.0` reward!).
    player_dropped: bool,
    /// Optional authoritative light emitter synchronized into `LightWorld`.
    light_emitter: Option<LightEmitter>,
    /// Optional inventory item template recovered when picked up (`PICKUP`).
    pickup_item: Option<ClientInvSlot>,
    /// Candidate selection metadata ONLY: client-replicated `"charge_barrier"` tag (never an actor feature).
    is_charge_barrier: bool,
    /// Candidate selection metadata ONLY: client-replicated `"_inventoryitem"` tag (never an actor feature).
    has_inventoryitem_tag: bool,
}

impl AuthEntity {
    fn new(snap: ClientEntitySnap) -> Self {
        let has_inventoryitem_tag = snap.is_inventoryitem;
        Self {
            snap,
            hp: None,
            max_hp: 0.0,
            fuel_pct: None,
            is_mob: false,
            move_speed: 0.0,
            aggro_range: 0.0,
            attack_dmg: 0.0,
            attack_range: 0.0,
            attack_period_ticks: 0,
            attack_cd_ticks: 0,
            attack_telegraph_ticks: 0,
            work_left: 0,
            required_tool_bit: 0,
            harvest_yield: None,
            player_dropped: false,
            light_emitter: None,
            pickup_item: None,
            is_charge_barrier: false,
            has_inventoryitem_tag,
        }
    }
}

/// Actual Build `768999` container slot capacity for worn body containers (`F-047`, `F-053`).
#[inline]
fn container_capacity(prefab: &str) -> usize {
    match prefab {
        "backpack" => 8,
        "piggyback" => 12,
        "krampus_sack" => 14,
        _ => 0,
    }
}

#[inline]
fn is_backpack_prefab(prefab: &str) -> bool {
    container_capacity(prefab) > 0
}

/// Build `768999` `tuning.lua:1827-1865` max armor durability (`150 * N * 0.7`, `F-039`).
#[inline]
fn armor_max_durability(prefab: &str) -> f32 {
    match prefab {
        "armorwood" | "footballhat" => 315.0,
        "armorgrass" => 157.5,
        "armormarble" => 735.0,
        "armorruins" => 1260.0,
        "ruinshat" => 840.0,
        _ => 315.0,
    }
}

#[inline]
fn default_item_light_radius(prefab: &str) -> f32 {
    match prefab {
        "lantern" | "minerhat" => 5.0,
        "torch" => 2.5,
        _ => 0.0,
    }
}

#[inline]
fn quantize_ushort_vital(v: f32) -> f32 {
    if !v.is_finite() || v <= 0.0 {
        0.0
    } else if v >= 65_535.0 {
        65_535.0
    } else {
        v.ceil()
    }
}

#[inline]
fn quantize_percentused(frac: f32) -> f32 {
    if !frac.is_finite() || frac <= 0.0 {
        0.0
    } else {
        ((frac * 100.0 + 0.5).floor().clamp(1.0, 100.0)) / 100.0
    }
}

#[inline]
fn quantize_perish(frac: f32) -> f32 {
    if !frac.is_finite() || frac <= 0.0 {
        0.0
    } else {
        ((frac * 62.0 + 0.5).floor().clamp(0.0, 62.0)) / 62.0
    }
}

fn mk_inv_slot(guid: Guid, slot_kind: InvSlotKind, prefab: &str) -> ClientInvSlot {
    ClientInvSlot {
        guid,
        slot_kind,
        prefab: prefab.to_owned(),
        prefab_hash: klei_hash(prefab),
        count: 1,
        max_stack: 1,
        pct: 1.0,
        speed_mult: 1.0,
        light_radius: default_item_light_radius(prefab),
        ..ClientInvSlot::default()
    }
}

fn mk_entity_snap(guid: Guid, prefab: &str, x: f32, z: f32, phys_radius: f32) -> ClientEntitySnap {
    ClientEntitySnap {
        guid,
        prefab: prefab.to_owned(),
        prefab_hash: klei_hash(prefab),
        anim: "idle_loop".to_owned(),
        anim_hash: klei_hash("idle_loop"),
        x,
        z,
        phys_radius,
        effect_radius: phys_radius,
        ..ClientEntitySnap::default()
    }
}

fn mk_harvest_item(guid: Guid, slot_kind: InvSlotKind, prefab: &str) -> ClientInvSlot {
    let mut item = mk_inv_slot(guid, slot_kind, prefab);
    match prefab {
        "log" => {
            item.max_stack = 20;
            item.fuel_type = FuelTypeKind::Burnable;
            item.fuel_tag = Some("BURNABLE".to_owned());
            item.fuel_value = 45.0;
        }
        "lightbulb" => {
            item.max_stack = 40;
            item.is_edible = true;
            item.food_type = FoodTypeKind::Veggie;
            item.eat_hp = 1.0;
            item.fuel_type = FuelTypeKind::Cave;
            item.fuel_tag = Some("CAVE".to_owned());
            item.fuel_value = 90.0;
        }
        "flint" | "twigs" | "cutgrass" => {
            item.max_stack = 40;
            if prefab == "twigs" || prefab == "cutgrass" {
                item.fuel_type = FuelTypeKind::Burnable;
                item.fuel_tag = Some("BURNABLE".to_owned());
                item.fuel_value = 15.0;
            }
        }
        _ => {
            item.max_stack = 40;
        }
    }
    item
}

fn inv_slot_kind_for_index(idx: usize) -> InvSlotKind {
    match idx {
        0 => InvSlotKind::Hands,
        1 => InvSlotKind::Head,
        2 => InvSlotKind::Body,
        3..18 => InvSlotKind::Main,
        _ => InvSlotKind::Overflow,
    }
}

fn refresh_inv_actions(slot: &mut ClientInvSlot, idx: usize) {
    slot.slot_kind = inv_slot_kind_for_index(idx);
    slot.equip_action = if slot.is_equippable {
        if idx < 3 {
            if slot.prevent_unequipping {
                None
            } else {
                Some("UNEQUIP".to_owned())
            }
        } else {
            Some("EQUIP".to_owned())
        }
    } else {
        None
    };
    slot.use_action = if slot.is_edible {
        Some("EAT".to_owned())
    } else if slot.healer_hp > 0.0 {
        Some("HEAL".to_owned())
    } else if idx < 3 && slot.prefab == "lantern" && slot.pct > 0.0 {
        Some(if slot.light_active { "TURNOFF" } else { "TURNON" }.to_owned())
    } else {
        None
    };
}

/// Recipe ingredient specification shared between `can_build` mask checks and `MakeRecipeFromMenu` (`F-021`).
fn recipe_ingredients(recipe_name: &str) -> Option<&'static [(&'static str, u32)]> {
    match recipe_name {
        "torch" => Some(&[("twigs", 2), ("cutgrass", 2)]),
        _ => None,
    }
}

/// One isolated RL worker environment enforcing strict `ZeroCheatView` and Lag-Comp-OFF RPCs.
struct WorkerEnv {
    env_index: usize,
    base_seed: u64,
    episode_seq: u64,
    scenario: PoolScenario,
    shard: ShardKind,
    map: WorldMap,
    roads: RoadManager,
    creep: GroundCreep,
    lights: LightWorld,
    explorer: MapExplorer,
    rng: DeterministicRng,
    rpc_queue: RpcDelayQueue,
    obs_ring: ObsDelayRing<ZeroCheatView>,
    tick: u64,
    step_count: u32,
    max_episode_steps: u32,
    ticks_per_step: u32,
    player_vel: Vec3,
    /// Continuous unlit observation counter exported in `self_obs[28]` (`F-040`).
    observed_darkness_ticks: u32,
    /// Charlie strike scheduler (`F-040`; resets on light, nightvision, or strike).
    charlie_timer_ticks: u32,
    /// Remaining Wilson attack cooldown ticks (`TUNING.WILSON_ATTACK_PERIOD = 12`, `F-009`).
    player_attack_cd_ticks: u32,
    /// Remaining ticks until normal weapon attack damage impact resolves (`8` ticks, `F-009`).
    player_attack_impact_ticks: u32,
    /// Remaining ticks in `SGwilson` `attack` state (`13` ticks, `attacking = true`, `busy = false`, `F-009`).
    player_attack_state_ticks: u32,
    /// Target GUID locked for the current attack swing (`F-009`).
    player_attack_target: Option<Guid>,
    /// Optional ambient RGB luminance override used by hysteresis/dim-light dynamics (`F-049`).
    ambient_rgb_override: Option<[f32; 3]>,
    next_guid: u32,

    // Authoritative simulation state (NEVER overwritten by ObsDelayRing, NEVER pruned by obs range!).
    auth_player: ClientPlayerSnap,
    auth_inv: Vec<Option<ClientInvSlot>>,
    /// GUID-keyed overflow container storage (`14` slots per backpack) so unequipping or dropping
    /// a backpack hides its contents without destroying them (`F-011`).
    overflow_storage: HashMap<Guid, [Option<ClientInvSlot>; 14]>,
    auth_entities: Vec<AuthEntity>,
    auth_recipes: Vec<ClientRecipeSnap>,

    // Delivered client-observable delayed view handed to the actor/encoder.
    delivered_view: ZeroCheatView,
    due_buf: Vec<QueuedRpc>,
    step_damage_acc: f32,
    last_step_damage: f32,
    step_charlie_hits_acc: u32,
    last_step_charlie_hits: u32,
}

impl WorkerEnv {
    fn new(
        env_index: usize,
        scenario: PoolScenario,
        base_seed: u64,
        ticks_per_step: u32,
        max_episode_steps: u32,
        latency: LatencyConfig,
    ) -> Self {
        let shard = scenario.shard();
        let default_tile = match scenario {
            PoolScenario::AncientGuardian => world_tiles::BRICK,
            PoolScenario::CavesSurvival => world_tiles::TILES,
            PoolScenario::OverworldSurvival | PoolScenario::SpiderCombat => world_tiles::GRASS,
        };
        let map = WorldMap::new(48, 48, default_tile);
        let roads = RoadManager::new();
        let creep = GroundCreep::new(48, 48);
        let lights = if shard == ShardKind::Caves {
            LightWorld::new_dark()
        } else {
            LightWorld::new()
        };
        let explorer = MapExplorer::new(48, 48);

        let initial_seed = base_seed.wrapping_add(env_index as u64);
        let mut env = Self {
            env_index,
            base_seed,
            episode_seq: 0,
            scenario,
            shard,
            map,
            roads,
            creep,
            lights,
            explorer,
            rng: DeterministicRng::seed_from_u64(initial_seed),
            rpc_queue: RpcDelayQueue::new(latency, initial_seed ^ 0x9E37_79B9_7F4A_7C15),
            obs_ring: ObsDelayRing::new(latency.obs_delay_ticks),
            tick: 0,
            step_count: 0,
            max_episode_steps,
            ticks_per_step: ticks_per_step.max(1),
            player_vel: Vec3::ZERO,
            observed_darkness_ticks: 0,
            charlie_timer_ticks: 0,
            player_attack_cd_ticks: 0,
            player_attack_impact_ticks: 0,
            player_attack_state_ticks: 0,
            player_attack_target: None,
            ambient_rgb_override: None,
            next_guid: 500,
            auth_player: ClientPlayerSnap::default(),
            auth_inv: vec![None; NATIVE_V1_MAX_INV_SLOTS],
            overflow_storage: HashMap::new(),
            auth_entities: Vec::new(),
            auth_recipes: Vec::new(),
            delivered_view: ZeroCheatView::default(),
            due_buf: Vec::new(),
            step_damage_acc: 0.0,
            last_step_damage: 0.0,
            step_charlie_hits_acc: 0,
            last_step_charlie_hits: 0,
        };
        env.reset(initial_seed);
        env
    }

    fn alloc_guid(&mut self) -> Guid {
        let g = Guid(self.next_guid);
        self.next_guid = self.next_guid.saturating_add(1);
        g
    }

    fn stash_overflow(&mut self, backpack_guid: Guid) {
        let mut slots: [Option<ClientInvSlot>; 14] = std::array::from_fn(|_| None);
        for (k, dst) in slots.iter_mut().enumerate() {
            *dst = self.auth_inv[18 + k].take();
        }
        self.overflow_storage.insert(backpack_guid, slots);
    }

    fn restore_overflow(&mut self, backpack_guid: Guid, capacity: usize) {
        let cap = capacity.min(14);
        for ov in &mut self.auth_inv[18..32] {
            *ov = None;
        }
        if let Some(slots) = self.overflow_storage.remove(&backpack_guid) {
            for (k, opt_item) in slots.into_iter().take(cap).enumerate() {
                if let Some(mut item) = opt_item {
                    refresh_inv_actions(&mut item, 18 + k);
                    self.auth_inv[18 + k] = Some(item);
                }
            }
        }
    }

    fn reset(&mut self, seed: u64) {
        self.rng = DeterministicRng::seed_from_u64(seed);
        self.rpc_queue = RpcDelayQueue::new(self.rpc_queue.config(), seed ^ 0x9E37_79B9_7F4A_7C15);
        self.obs_ring.clear();
        self.explorer.reset();
        self.tick = 0;
        self.step_count = 0;
        self.step_damage_acc = 0.0;
        self.last_step_damage = 0.0;
        self.step_charlie_hits_acc = 0;
        self.last_step_charlie_hits = 0;
        self.player_vel = Vec3::ZERO;
        self.observed_darkness_ticks = 0;
        self.charlie_timer_ticks = 0;
        self.player_attack_cd_ticks = 0;
        self.player_attack_impact_ticks = 0;
        self.player_attack_state_ticks = 0;
        self.player_attack_target = None;
        self.ambient_rgb_override = None;
        self.next_guid = 500;
        self.auth_inv = vec![None; NATIVE_V1_MAX_INV_SLOTS];
        self.overflow_storage.clear();
        self.auth_entities.clear();
        self.auth_recipes.clear();

        self.auth_player = ClientPlayerSnap {
            guid: Guid(1),
            alive: true,
            in_light: false,
            light_val: 0.0,
            vis_radius: 0.0,
            has_nightvision: false,
            task: TaskConditioning {
                mode: self.scenario.default_task_mode(),
                waypoint: None,
            },
            ..ClientPlayerSnap::default()
        };

        let spawn_ang = (self.rng.next_f64() as f32) * std::f32::consts::TAU;
        let spawn_dist = 8.0f32;
        let mob_x = spawn_ang.cos() * spawn_dist;
        let mob_z = spawn_ang.sin() * spawn_dist;

        match self.scenario {
            PoolScenario::OverworldSurvival => {
                // Hands: axe (chop tool + weapon).
                let mut axe = mk_inv_slot(Guid(10), InvSlotKind::Hands, "axe");
                axe.is_equippable = true;
                axe.equip_slot = EquipSlotKind::Hands;
                axe.weapon_dmg = 27.2;
                axe.weapon_range = 2.0;
                axe.tool_mask = 0x01; // CHOP
                refresh_inv_actions(&mut axe, 0);
                self.auth_inv[0] = Some(axe);

                // Body: backpack enabling overflow slots `18..32`.
                let mut bp = mk_inv_slot(Guid(11), InvSlotKind::Body, "backpack");
                bp.is_equippable = true;
                bp.equip_slot = EquipSlotKind::Body;
                refresh_inv_actions(&mut bp, 2);
                self.auth_inv[2] = Some(bp);
                self.auth_player.has_overflow_container = true;

                // Main slots: twigs (x2), cutgrass (x2), carrot, blue_cap_cooked (-3 HP), log (burnable).
                let mut twigs = mk_inv_slot(Guid(12), InvSlotKind::Main, "twigs");
                twigs.count = 2;
                twigs.max_stack = 40;
                twigs.fuel_type = FuelTypeKind::Burnable;
                twigs.fuel_tag = Some("BURNABLE".to_owned());
                twigs.fuel_value = 15.0;
                self.auth_inv[3] = Some(twigs);

                let mut grass = mk_inv_slot(Guid(13), InvSlotKind::Main, "cutgrass");
                grass.count = 2;
                grass.max_stack = 40;
                grass.fuel_type = FuelTypeKind::Burnable;
                grass.fuel_tag = Some("BURNABLE".to_owned());
                grass.fuel_value = 15.0;
                self.auth_inv[4] = Some(grass);

                let mut carrot = mk_inv_slot(Guid(14), InvSlotKind::Main, "carrot");
                carrot.count = 2;
                carrot.max_stack = 40;
                carrot.is_edible = true;
                carrot.food_type = FoodTypeKind::Veggie;
                carrot.eat_hp = 1.0;
                carrot.eat_hunger = 12.5;
                refresh_inv_actions(&mut carrot, 5);
                self.auth_inv[5] = Some(carrot);

                let mut blue_cap_cooked =
                    mk_inv_slot(Guid(15), InvSlotKind::Main, "blue_cap_cooked");
                blue_cap_cooked.count = 1;
                blue_cap_cooked.max_stack = 40;
                blue_cap_cooked.is_edible = true;
                blue_cap_cooked.food_type = FoodTypeKind::Veggie;
                blue_cap_cooked.eat_hp = -3.0;
                blue_cap_cooked.eat_hunger = 0.0;
                blue_cap_cooked.eat_sanity = 10.0;
                refresh_inv_actions(&mut blue_cap_cooked, 6);
                self.auth_inv[6] = Some(blue_cap_cooked);

                let mut log = mk_inv_slot(Guid(16), InvSlotKind::Main, "log");
                log.count = 2;
                log.max_stack = 20;
                log.fuel_type = FuelTypeKind::Burnable;
                log.fuel_tag = Some("BURNABLE".to_owned());
                log.fuel_value = 45.0;
                self.auth_inv[7] = Some(log);

                // Overflow slot 18 (backpack slot 1): dragonpie (veggie +40 HP, +75 hunger).
                let mut dragonpie = mk_inv_slot(Guid(17), InvSlotKind::Overflow, "dragonpie");
                dragonpie.count = 1;
                dragonpie.max_stack = 40;
                dragonpie.is_edible = true;
                dragonpie.food_type = FoodTypeKind::Veggie;
                dragonpie.eat_hp = 40.0;
                dragonpie.eat_hunger = 75.0;
                dragonpie.eat_sanity = 5.0;
                refresh_inv_actions(&mut dragonpie, 18);
                self.auth_inv[18] = Some(dragonpie);

                // World: spider (dormant hostile), evergreen (workable), campfire (burnable cooker/fire), flint.
                let mut spider = mk_entity_snap(Guid(100), "spider", mob_x, mob_z, 0.5);
                spider.is_hostile = true;
                spider.is_aggroed = false;
                spider.has_combat = true;
                spider.is_monster = true;
                spider.primary_action = Some("ATTACK".to_owned());
                spider.primary_kind = PrimaryActionKind::Attack;
                let mut sp_ae = AuthEntity::new(spider);
                sp_ae.hp = Some(100.0);
                sp_ae.is_mob = true;
                sp_ae.move_speed = 3.0;
                sp_ae.aggro_range = 5.5;
                sp_ae.attack_dmg = 20.0;
                sp_ae.attack_range = 2.5;
                sp_ae.attack_period_ticks = 90;
                self.auth_entities.push(sp_ae);

                let mut tree = mk_entity_snap(Guid(101), "evergreen", 5.0, 2.0, 0.5);
                tree.is_workable = true;
                tree.is_obstacle = true;
                tree.primary_action = Some("CHOP".to_owned());
                tree.primary_kind = PrimaryActionKind::Work;
                let mut tree_ae = AuthEntity::new(tree);
                tree_ae.work_left = 5;
                tree_ae.required_tool_bit = 0x01; // CHOP
                tree_ae.harvest_yield = Some("log");
                self.auth_entities.push(tree_ae);

                let mut fire = mk_entity_snap(Guid(102), "campfire", -2.5, 1.0, 0.4);
                fire.is_structure = true;
                fire.is_cooker_or_fire = true;
                fire.accepts_fuel_type = FuelTypeKind::Burnable;
                fire.accepts_fuel_tags = vec!["BURNABLE".to_owned()];
                fire.light_radius = 4.5;
                let mut fire_ae = AuthEntity::new(fire);
                fire_ae.fuel_pct = Some(0.5);
                fire_ae.light_emitter = Some(LightEmitter {
                    guid: Guid(102),
                    enabled: true,
                    pos: Vec3::new(-2.5, 0.0, 1.0),
                    radius: 2.0,
                    intensity: 0.75,
                    falloff: 0.5,
                    colour: [1.0, 0.85, 0.6],
                    disable_on_scene_removal: true,
                });
                self.auth_entities.push(fire_ae);

                let mut flint_item = mk_inv_slot(Guid(103), InvSlotKind::Main, "flint");
                flint_item.max_stack = 40;
                let mut flint = mk_entity_snap(Guid(103), "flint", 2.0, -2.0, 0.25);
                flint.is_inventoryitem = true;
                flint.primary_action = Some("PICKUP".to_owned());
                flint.primary_kind = PrimaryActionKind::Pickup;
                let mut fl_ae = AuthEntity::new(flint);
                fl_ae.pickup_item = Some(flint_item);
                self.auth_entities.push(fl_ae);

                self.auth_recipes.push(ClientRecipeSnap {
                    name: "torch".to_owned(),
                    name_hash: klei_hash("torch"),
                    can_build: true,
                    knows_recipe: true,
                    num_ingredients: 2,
                    is_light_or_fire: true,
                    ..ClientRecipeSnap::default()
                });
            }
            PoolScenario::SpiderCombat => {
                let mut axe = mk_inv_slot(Guid(10), InvSlotKind::Hands, "axe");
                axe.is_equippable = true;
                axe.equip_slot = EquipSlotKind::Hands;
                axe.weapon_dmg = 27.2;
                axe.weapon_range = 2.0;
                axe.tool_mask = 0x01;
                refresh_inv_actions(&mut axe, 0);
                self.auth_inv[0] = Some(axe);

                let mut hat = mk_inv_slot(Guid(11), InvSlotKind::Head, "footballhat");
                hat.is_equippable = true;
                hat.equip_slot = EquipSlotKind::Head;
                hat.armor_absorb = 0.8;
                refresh_inv_actions(&mut hat, 1);
                self.auth_inv[1] = Some(hat);

                let mut wood = mk_inv_slot(Guid(12), InvSlotKind::Body, "armorwood");
                wood.is_equippable = true;
                wood.equip_slot = EquipSlotKind::Body;
                wood.armor_absorb = 0.8;
                refresh_inv_actions(&mut wood, 2);
                self.auth_inv[2] = Some(wood);

                let mut perogies = mk_inv_slot(Guid(13), InvSlotKind::Main, "perogies");
                perogies.count = 2;
                perogies.max_stack = 40;
                perogies.is_edible = true;
                perogies.food_type = FoodTypeKind::Meat;
                perogies.is_meat_aggro = true;
                perogies.eat_hp = 40.0;
                perogies.eat_hunger = 37.5;
                perogies.eat_sanity = 5.0;
                refresh_inv_actions(&mut perogies, 3);
                self.auth_inv[3] = Some(perogies);

                let mut berries = mk_inv_slot(Guid(14), InvSlotKind::Main, "berries");
                berries.count = 4;
                berries.max_stack = 40;
                berries.is_edible = true;
                berries.food_type = FoodTypeKind::Veggie;
                berries.is_fast_eat = true;
                berries.eat_hp = 0.0;
                berries.eat_hunger = 9.375;
                refresh_inv_actions(&mut berries, 4);
                self.auth_inv[4] = Some(berries);

                let mut spider = mk_entity_snap(Guid(100), "spider", mob_x, mob_z, 0.5);
                spider.is_hostile = true;
                spider.is_aggroed = true;
                spider.has_combat = true;
                spider.is_monster = true;
                spider.primary_action = Some("ATTACK".to_owned());
                spider.primary_kind = PrimaryActionKind::Attack;
                let mut sp_ae = AuthEntity::new(spider);
                sp_ae.hp = Some(100.0);
                sp_ae.is_mob = true;
                sp_ae.move_speed = 3.0;
                sp_ae.aggro_range = 12.0;
                sp_ae.attack_dmg = 20.0;
                sp_ae.attack_range = 2.5;
                sp_ae.attack_period_ticks = 90;
                self.auth_entities.push(sp_ae);
            }
            PoolScenario::CavesSurvival => {
                // Lit lantern in hands + minerhat + molehat (nightvision!) + lightbulb fuel (`CAVE`).
                let mut lantern = mk_inv_slot(Guid(10), InvSlotKind::Hands, "lantern");
                lantern.is_equippable = true;
                lantern.equip_slot = EquipSlotKind::Hands;
                lantern.light_active = true;
                lantern.light_radius = 5.0;
                lantern.accepts_fuel_type = FuelTypeKind::Cave;
                lantern.accepts_fuel_tags = vec!["CAVE".to_owned()];
                lantern.pct = 0.5;
                refresh_inv_actions(&mut lantern, 0);
                self.auth_inv[0] = Some(lantern);

                let mut minerhat = mk_inv_slot(Guid(11), InvSlotKind::Main, "minerhat");
                minerhat.is_equippable = true;
                minerhat.equip_slot = EquipSlotKind::Head;
                minerhat.light_radius = 5.0;
                minerhat.accepts_fuel_type = FuelTypeKind::Cave;
                minerhat.accepts_fuel_tags = vec!["CAVE".to_owned()];
                minerhat.pct = 0.4;
                refresh_inv_actions(&mut minerhat, 3);
                self.auth_inv[3] = Some(minerhat);

                let mut bulb = mk_inv_slot(Guid(12), InvSlotKind::Main, "lightbulb");
                bulb.count = 3;
                bulb.max_stack = 40;
                bulb.is_edible = true;
                bulb.food_type = FoodTypeKind::Veggie;
                bulb.eat_hp = 1.0;
                bulb.fuel_type = FuelTypeKind::Cave;
                bulb.fuel_tag = Some("CAVE".to_owned());
                bulb.fuel_value = 90.0;
                refresh_inv_actions(&mut bulb, 4);
                self.auth_inv[4] = Some(bulb);

                let mut molehat = mk_inv_slot(Guid(13), InvSlotKind::Main, "molehat");
                molehat.is_equippable = true;
                molehat.equip_slot = EquipSlotKind::Head;
                molehat.has_nightvision = true;
                molehat.accepts_fuel_type = FuelTypeKind::Other;
                molehat.accepts_fuel_tags = vec!["WORMLIGHT".to_owned()];
                molehat.pct = 0.8;
                refresh_inv_actions(&mut molehat, 5);
                self.auth_inv[5] = Some(molehat);

                let mut spider = mk_entity_snap(Guid(100), "spider_hider", mob_x, mob_z, 0.5);
                spider.is_hostile = true;
                spider.is_aggroed = false;
                spider.has_combat = true;
                spider.is_monster = true;
                spider.primary_action = Some("ATTACK".to_owned());
                spider.primary_kind = PrimaryActionKind::Attack;
                let mut sp_ae = AuthEntity::new(spider);
                sp_ae.hp = Some(225.0);
                sp_ae.is_mob = true;
                sp_ae.move_speed = 3.2;
                sp_ae.aggro_range = 5.5;
                sp_ae.attack_dmg = 20.0;
                sp_ae.attack_range = 2.5;
                sp_ae.attack_period_ticks = 90;
                self.auth_entities.push(sp_ae);

                let mut flower = mk_entity_snap(Guid(101), "flower_cave", 3.5, 1.5, 0.3);
                flower.is_pickable = true;
                flower.light_radius = 2.5;
                flower.primary_action = Some("PICK".to_owned());
                flower.primary_kind = PrimaryActionKind::PickOrHarvest;
                let mut flw_ae = AuthEntity::new(flower);
                flw_ae.harvest_yield = Some("lightbulb");
                flw_ae.light_emitter = Some(LightEmitter {
                    guid: Guid(101),
                    enabled: true,
                    pos: Vec3::new(3.5, 0.0, 1.5),
                    radius: 1.2,
                    intensity: 0.6,
                    falloff: 0.7,
                    colour: [0.85, 0.95, 1.0],
                    disable_on_scene_removal: true,
                });
                self.auth_entities.push(flw_ae);
            }
            PoolScenario::AncientGuardian => {
                // Hambat + footballhat + stowed lantern (light_radius=5.0, `F-013`) + lightbulb fuel.
                let mut hambat = mk_inv_slot(Guid(10), InvSlotKind::Hands, "hambat");
                hambat.is_equippable = true;
                hambat.equip_slot = EquipSlotKind::Hands;
                hambat.weapon_dmg = 59.5;
                hambat.weapon_range = 2.0;
                refresh_inv_actions(&mut hambat, 0);
                self.auth_inv[0] = Some(hambat);

                let mut hat = mk_inv_slot(Guid(11), InvSlotKind::Head, "footballhat");
                hat.is_equippable = true;
                hat.equip_slot = EquipSlotKind::Head;
                hat.armor_absorb = 0.8;
                refresh_inv_actions(&mut hat, 1);
                self.auth_inv[1] = Some(hat);

                let mut stowed_lantern = mk_inv_slot(Guid(12), InvSlotKind::Main, "lantern");
                stowed_lantern.is_equippable = true;
                stowed_lantern.equip_slot = EquipSlotKind::Hands;
                stowed_lantern.light_radius = 5.0;
                stowed_lantern.accepts_fuel_type = FuelTypeKind::Cave;
                stowed_lantern.accepts_fuel_tags = vec!["CAVE".to_owned()];
                stowed_lantern.pct = 0.6;
                refresh_inv_actions(&mut stowed_lantern, 3);
                self.auth_inv[3] = Some(stowed_lantern);

                let mut bulb = mk_inv_slot(Guid(13), InvSlotKind::Main, "lightbulb");
                bulb.count = 3;
                bulb.max_stack = 40;
                bulb.is_edible = true;
                bulb.food_type = FoodTypeKind::Veggie;
                bulb.eat_hp = 1.0;
                bulb.fuel_type = FuelTypeKind::Cave;
                bulb.fuel_tag = Some("CAVE".to_owned());
                bulb.fuel_value = 90.0;
                refresh_inv_actions(&mut bulb, 4);
                self.auth_inv[4] = Some(bulb);

                // Ground lantern illuminating Wilson's starting camp (`calculated_radius ≈ 6.01u`):
                // Wilson at (0,0) is 1.0u away (lit!), while an unlit AG at dist=8.0u is >= 7.0u
                // away in EVERY direction (strictly hidden in darkness at t=0 — `F-006`).
                let mut ground_lantern = mk_entity_snap(Guid(200), "lantern", -1.0, 0.0, 0.3);
                ground_lantern.is_inventoryitem = true;
                ground_lantern.accepts_fuel_type = FuelTypeKind::Cave;
                ground_lantern.accepts_fuel_tags = vec!["CAVE".to_owned()];
                ground_lantern.light_radius = 5.0;
                ground_lantern.primary_action = Some("PICKUP".to_owned());
                ground_lantern.primary_kind = PrimaryActionKind::Pickup;
                ground_lantern.secondary_action = Some("TURNOFF".to_owned());
                let mut gl_ae = AuthEntity::new(ground_lantern);
                gl_ae.fuel_pct = Some(0.5);
                gl_ae.light_emitter = Some(LightEmitter {
                    guid: Guid(200),
                    enabled: true,
                    pos: Vec3::new(-1.0, 0.0, 0.0),
                    radius: 1.4,
                    intensity: 0.65,
                    falloff: 0.7,
                    colour: [1.0, 0.9, 0.75],
                    disable_on_scene_removal: true,
                });
                gl_ae.pickup_item = Some({
                    let mut l = mk_inv_slot(Guid(200), InvSlotKind::Main, "lantern");
                    l.is_equippable = true;
                    l.equip_slot = EquipSlotKind::Hands;
                    l.light_radius = 5.0;
                    l.accepts_fuel_type = FuelTypeKind::Cave;
                    l.accepts_fuel_tags = vec!["CAVE".to_owned()];
                    l.pct = 0.5;
                    refresh_inv_actions(&mut l, 3);
                    l
                });
                self.auth_entities.push(gl_ae);

                let mut minotaur = mk_entity_snap(Guid(100), "minotaur", mob_x, mob_z, 1.75);
                minotaur.is_hostile = true;
                minotaur.is_aggroed = true;
                minotaur.has_combat = true;
                minotaur.is_monster = true;
                minotaur.is_epic = true;
                minotaur.primary_action = Some("ATTACK".to_owned());
                minotaur.primary_kind = PrimaryActionKind::Attack;
                let mut ag_ae = AuthEntity::new(minotaur);
                ag_ae.hp = Some(10_000.0);
                ag_ae.is_mob = true;
                ag_ae.move_speed = 4.2;
                ag_ae.aggro_range = 14.0;
                ag_ae.attack_dmg = 100.0;
                ag_ae.attack_range = 3.5;
                ag_ae.attack_period_ticks = 60;
                self.auth_entities.push(ag_ae);
            }
        }

        for entity in &mut self.auth_entities {
            entity.max_hp = entity.hp.unwrap_or_default();
        }
        let snap = self.project_live_view();
        self.obs_ring.push(0, snap.clone());
        self.delivered_view = snap;
    }

    fn rebuild_lights(&mut self) {
        self.lights = if let Some([r, g, b]) = self.ambient_rgb_override {
            let mut lw = LightWorld::new_dark();
            lw.set_ambient_colour(r, g, b);
            lw
        } else if self.shard == ShardKind::Caves {
            LightWorld::new_dark()
        } else {
            LightWorld::new()
        };
        let ppos = Vec3::new(self.auth_player.x, 0.0, self.auth_player.z);
        for slot in self.auth_inv.iter().take(3).flatten() {
            if slot.light_active && slot.light_radius > 0.0 && slot.pct > 0.0 {
                let emitter_radius = if slot.light_radius >= 4.0 { 1.4 } else { 1.0 };
                self.lights.upsert_emitter(LightEmitter {
                    guid: slot.guid,
                    enabled: true,
                    pos: ppos,
                    radius: emitter_radius,
                    intensity: 0.65,
                    falloff: 0.7,
                    colour: [1.0, 0.9, 0.75],
                    disable_on_scene_removal: true,
                });
            }
        }
        for ae in &self.auth_entities {
            if let Some(mut em) = ae.light_emitter {
                if em.enabled {
                    em.pos = Vec3::new(ae.snap.x, 0.0, ae.snap.z);
                    self.lights.upsert_emitter(em);
                }
            }
        }
    }

    /// Unified ingredient + output-slot planner shared by `can_build` mask AND `MakeRecipeFromMenu` (`F-021`).
    fn can_craft_recipe(&self, recipe_name: &str) -> bool {
        let Some(reqs) = recipe_ingredients(recipe_name) else {
            return false;
        };
        let mut will_free_main_slot = false;
        for &(pref, needed) in reqs {
            let mut total = 0u32;
            let mut rem = needed;
            for (idx, opt) in self.auth_inv.iter().enumerate() {
                if let Some(slot) = opt.as_ref() {
                    if slot.prefab == pref {
                        total = total.saturating_add(slot.count);
                        if rem > 0 {
                            let take = slot.count.min(rem);
                            rem -= take;
                            if take == slot.count && idx >= 3 {
                                will_free_main_slot = true;
                            }
                        }
                    }
                }
            }
            if total < needed {
                return false;
            }
        }
        self.find_free_main_slot().is_some()
            || self.find_free_overflow_slot().is_some()
            || will_free_main_slot
    }

    fn current_overflow_capacity(&self) -> usize {
        self.auth_inv[2]
            .as_ref()
            .map(|b| container_capacity(&b.prefab))
            .unwrap_or(0)
    }

    fn recompute_slot_counts_and_recipes(&mut self) {
        let free_main = self.auth_inv[3..18].iter().filter(|s| s.is_none()).count() as u8;
        let ov_cap = self.current_overflow_capacity();
        let has_ov = ov_cap > 0;
        let free_ov = if has_ov {
            self.auth_inv[18..18 + ov_cap]
                .iter()
                .filter(|s| s.is_none())
                .count() as u8
        } else {
            0
        };
        self.auth_player.free_main_slots = free_main;
        self.auth_player.has_overflow_container = has_ov;
        self.auth_player.free_overflow_slots = free_ov;
        self.auth_player.has_nightvision = self
            .auth_inv
            .iter()
            .take(3)
            .flatten()
            .any(|s| s.has_nightvision && s.pct > 0.0);

        let can_act = self.auth_player.alive
            && !self.auth_player.is_ghost
            && !self.auth_player.busy
            && !self.auth_player.frozen
            && !self.auth_player.electrocuted;
        let buildable: Vec<bool> = self
            .auth_recipes
            .iter()
            .map(|rec| can_act && self.can_craft_recipe(&rec.name))
            .collect();
        for (rec, ok) in self.auth_recipes.iter_mut().zip(buildable) {
            rec.can_build = ok;
        }
    }

    /// Cancels any active `SGwilson` `attack` swing without resetting `player_attack_cd_ticks` (`F-009`).
    fn cancel_active_attack(&mut self) {
        self.player_attack_impact_ticks = 0;
        self.player_attack_state_ticks = 0;
        self.player_attack_target = None;
        self.auth_player.attacking = false;
    }

    /// Applies Build `768999` `components/inventory.lua:433-453` armor stacking (`F-039`):
    /// - Absorbed fraction = `max(absorb_i)` across active equipped armor pieces (NOT multiplicative!).
    /// - HP damage = `raw_dmg * (1.0 - max_absorb)`.
    /// - Total absorbed wear (`raw_dmg * max_absorb`) is split proportionally across active pieces:
    ///   `wear_i = total_absorbed * (absorb_i / sum_absorb)`.
    fn apply_damage_to_player(&mut self, raw_dmg: f32, reward: &mut f32) {
        if !self.auth_player.alive || raw_dmg <= 0.0 {
            return;
        }
        let mut active: Vec<(usize, f32)> = Vec::with_capacity(2);
        let mut max_absorb = 0.0f32;
        let mut sum_absorb = 0.0f32;
        for slot_idx in [1usize, 2usize] {
            if let Some(armor) = self.auth_inv[slot_idx].as_ref() {
                if armor.armor_absorb > 0.0 && armor.pct > 0.0 {
                    let absorb = armor.armor_absorb.clamp(0.0, 0.99);
                    active.push((slot_idx, absorb));
                    max_absorb = max_absorb.max(absorb);
                    sum_absorb += absorb;
                }
            }
        }
        let total_absorbed = raw_dmg * max_absorb;
        let hp_dmg = raw_dmg - total_absorbed;
        let mut armor_broke = false;
        if sum_absorb > 0.0 {
            for (slot_idx, absorb) in active {
                let wear = total_absorbed * (absorb / sum_absorb);
                if let Some(armor) = self.auth_inv[slot_idx].as_mut() {
                    let max_cond = armor_max_durability(&armor.prefab);
                    armor.pct = (armor.pct - (wear / max_cond)).max(0.0);
                    if armor.pct <= 0.0 {
                        self.auth_inv[slot_idx] = None;
                        armor_broke = true;
                    }
                }
            }
        }
        if armor_broke {
            // `F-009`: Build 768999 `armor.lua:111 -> inventory.lua:1241,1424 -> SGwilson.lua:11113-11129`:
            // breaking equipped armor emits `unequip`, immediately exiting `attack` & canceling any
            // pending tick-8 impact while preserving the remaining 12-tick combat cooldown!
            self.cancel_active_attack();
        }
        let prev_hp = self.auth_player.hp;
        self.auth_player.hp = (self.auth_player.hp - hp_dmg).max(0.0);
        self.step_damage_acc += (prev_hp - self.auth_player.hp).max(0.0);
        *reward -= hp_dmg * 0.01;
        if self.auth_player.hp <= 0.0 {
            self.auth_player.hp = 0.0;
            self.auth_player.alive = false;
            self.player_vel = Vec3::ZERO;
            self.auth_player.moving = false;
            self.cancel_active_attack();
            self.auth_player.busy = false;
            *reward -= 5.0;
        }
    }

    /// Advances 1 authoritative 30 Hz tick of player attack swing/cooldown, enemy AI/combat,
    /// hunger, fuel drain, and `LightWatcher` hysteresis darkness/Charlie (`F-009`, `F-039`, `F-040`, `F-049`).
    fn advance_combat_and_survival_tick(&mut self, reward: &mut f32) {
        if !self.auth_player.alive {
            return;
        }

        // 0. Build 768999 `SGwilson` normal weapon attack timeline (`F-009`):
        //    - `min_attack_period = 12` ticks cooldown (`player_attack_cd_ticks`).
        //    - Impact fires at frame 8 (`player_attack_impact_ticks`).
        //    - `attack` state timeout at frame 13 (`player_attack_state_ticks`, `attacking = true`, `busy = false`).
        self.player_attack_cd_ticks = self.player_attack_cd_ticks.saturating_sub(1);
        if self.player_attack_impact_ticks > 0 {
            self.player_attack_impact_ticks -= 1;
            if self.player_attack_impact_ticks == 0 {
                if let Some(tgt) = self.player_attack_target.take() {
                    let weapon_dmg = self.auth_inv[0]
                        .as_ref()
                        .map(|w| w.weapon_dmg.max(10.0))
                        .unwrap_or(10.0);
                    if let Some(ae) = self
                        .auth_entities
                        .iter_mut()
                        .find(|e| e.snap.guid == tgt && e.hp.is_some_and(|hp| hp > 0.0))
                    {
                        let d = (ae.snap.x - self.auth_player.x)
                            .hypot(ae.snap.z - self.auth_player.z);
                        if d <= 2.5 + ae.snap.phys_radius + 0.5 {
                            ae.snap.is_aggroed = true;
                            let new_hp = (ae.hp.unwrap() - weapon_dmg).max(0.0);
                            ae.hp = Some(new_hp);
                            *reward += weapon_dmg * 0.01;
                            if new_hp <= 0.0 {
                                ae.snap.is_dead_or_corpse = true;
                                ae.snap.is_aggroed = false;
                                ae.snap.attacking = false;
                                ae.snap.moving = false;
                                ae.snap.vx = 0.0;
                                ae.snap.vz = 0.0;
                                ae.attack_telegraph_ticks = 0;
                                ae.snap.primary_action = None;
                                ae.snap.primary_kind = PrimaryActionKind::None;
                                *reward += 5.0;
                            }
                        }
                    }
                }
            }
        }
        if self.player_attack_state_ticks > 0 {
            self.player_attack_state_ticks -= 1;
            if self.player_attack_state_ticks == 0 {
                self.auth_player.attacking = false;
            }
        }

        // 1. Hunger & starvation.
        self.auth_player.hunger =
            (self.auth_player.hunger - WILSON_HUNGER_DRAIN_PER_SEC * TICK_DT_F32).max(0.0);
        if self.auth_player.hunger <= 0.0 {
            let starve_dmg = STARVATION_HP_DRAIN_PER_SEC * TICK_DT_F32;
            let prev_hp = self.auth_player.hp;
            self.auth_player.hp = (self.auth_player.hp - starve_dmg).max(0.0);
            self.step_damage_acc += (prev_hp - self.auth_player.hp).max(0.0);
            if self.auth_player.hp <= 0.0 {
                self.auth_player.alive = false;
                self.player_vel = Vec3::ZERO;
                self.auth_player.moving = false;
                self.cancel_active_attack();
                self.auth_player.busy = false;
                *reward -= 5.0;
                return;
            }
        }

        // 2. Fuel drain on active equipped lights/nightvision and lit ground emitters (`F-062`).
        let mut burned_out_torch = false;
        for (idx, slot_opt) in self.auth_inv.iter_mut().take(3).enumerate() {
            let mut remove_torch = false;
            if let Some(slot) = slot_opt.as_mut() {
                if (slot.light_active && slot.light_radius > 0.0) || slot.has_nightvision {
                    slot.pct = (slot.pct - 0.002 * TICK_DT_F32).max(0.0);
                    if slot.pct <= 0.0 {
                        slot.light_active = false;
                        if slot.prefab == "torch" {
                            remove_torch = true;
                        } else if slot.prefab == "lantern" {
                            refresh_inv_actions(slot, idx);
                        }
                    }
                }
            }
            if remove_torch {
                *slot_opt = None;
                burned_out_torch = true;
            }
        }
        if burned_out_torch {
            // `F-062`: Build 768999 `prefabs/torch.lua:232-252,510`: depleted equipped torch is
            // removed (`unequip`), canceling any active attack swing while preserving cooldown!
            self.cancel_active_attack();
            self.recompute_slot_counts_and_recipes();
        }
        for ae in &mut self.auth_entities {
            if let Some(fp) = ae.fuel_pct.as_mut() {
                if ae.light_emitter.as_ref().is_some_and(|e| e.enabled) {
                    *fp = (*fp - 0.0015 * TICK_DT_F32).max(0.0);
                    if *fp <= 0.0 {
                        if let Some(em) = ae.light_emitter.as_mut() {
                            em.enabled = false;
                        }
                        ae.snap.light_radius = 0.0;
                    }
                }
            }
        }

        // 3. Build 768999 `LightWatcher` hysteresis (`0.05`/`0.075`, `F-049`), darkness counter
        //    (`F-040`), & Charlie scheduler (`120` ticks).
        self.rebuild_lights();
        let has_nv = self
            .auth_inv
            .iter()
            .take(3)
            .flatten()
            .any(|s| s.has_nightvision && s.pct > 0.0);
        let ppos = Vec3::new(self.auth_player.x, 0.0, self.auth_player.z);
        let light_val = self.lights.get_light_at_point(ppos);
        let in_light = step_light_watcher_hysteresis(self.auth_player.in_light, light_val);
        self.auth_player.light_val = light_val;
        self.auth_player.in_light = in_light;
        if in_light {
            self.observed_darkness_ticks = 0;
        } else {
            self.observed_darkness_ticks = self.observed_darkness_ticks.saturating_add(1);
        }
        if in_light || has_nv {
            self.charlie_timer_ticks = 0;
        } else {
            self.charlie_timer_ticks = self.charlie_timer_ticks.saturating_add(1);
            if self.charlie_timer_ticks >= CHARLIE_DARK_STRIKE_TICKS {
                self.charlie_timer_ticks = 0;
                self.step_charlie_hits_acc = self.step_charlie_hits_acc.saturating_add(1);
                self.auth_player.sanity = (self.auth_player.sanity - 20.0).max(0.0);
                self.apply_damage_to_player(100.0, reward);
                if !self.auth_player.alive {
                    return;
                }
            }
        }

        // 4. Mob AI: proximity aggro, pursuit, telegraphed attack windup, and cooldown attacks!
        let mut pending_damage = 0.0f32;
        for ae in &mut self.auth_entities {
            if !ae.is_mob || ae.hp.unwrap_or(0.0) <= 0.0 {
                continue;
            }
            ae.attack_cd_ticks = ae.attack_cd_ticks.saturating_sub(1);
            let dx = ppos.x - ae.snap.x;
            let dz = ppos.z - ae.snap.z;
            let dist = dx.hypot(dz);

            if !ae.snap.is_aggroed && dist <= ae.aggro_range {
                ae.snap.is_aggroed = true;
            } else if ae.snap.is_aggroed && dist > 26.0 {
                ae.snap.is_aggroed = false;
                ae.attack_telegraph_ticks = 0;
            }

            if ae.attack_telegraph_ticks > 0 {
                ae.attack_telegraph_ticks -= 1;
                ae.snap.moving = false;
                ae.snap.vx = 0.0;
                ae.snap.vz = 0.0;
                ae.snap.attacking = true;
                ae.snap.anim = "atk".to_owned();
                ae.snap.anim_hash = klei_hash("atk");
                ae.snap.anim_frame = 6 - ae.attack_telegraph_ticks;
                if ae.attack_telegraph_ticks == 0 {
                    ae.snap.attacking = false;
                    ae.snap.anim = "idle_loop".to_owned();
                    ae.snap.anim_hash = klei_hash("idle_loop");
                    ae.attack_cd_ticks = ae.attack_period_ticks;
                    if dist <= ae.attack_range + 0.75 {
                        pending_damage += ae.attack_dmg;
                    }
                }
                continue;
            }

            if ae.snap.is_aggroed {
                if dist > 1e-4 {
                    ae.snap.rot_deg = (-dz).atan2(dx).to_degrees();
                }
                if dist <= ae.attack_range && ae.attack_cd_ticks == 0 {
                    ae.attack_telegraph_ticks = 6; // 0.2s visible attack telegraph
                    ae.snap.attacking = true;
                    ae.snap.moving = false;
                    ae.snap.vx = 0.0;
                    ae.snap.vz = 0.0;
                    ae.snap.anim = "atk".to_owned();
                    ae.snap.anim_hash = klei_hash("atk");
                    ae.snap.anim_frame = 0;
                } else if dist > ae.attack_range * 0.85 {
                    let inv_d = 1.0 / dist.max(1e-4);
                    let vx = dx * inv_d * ae.move_speed;
                    let vz = dz * inv_d * ae.move_speed;
                    let nx = ae.snap.x + vx * TICK_DT_F32;
                    let nz = ae.snap.z + vz * TICK_DT_F32;
                    if self.map.is_passable_at_point(nx, 0.0, nz, false) {
                        ae.snap.x = nx;
                        ae.snap.z = nz;
                        ae.snap.vx = vx;
                        ae.snap.vz = vz;
                        ae.snap.moving = true;
                        ae.snap.anim = "run_loop".to_owned();
                        ae.snap.anim_hash = klei_hash("run_loop");
                    } else {
                        ae.snap.vx = 0.0;
                        ae.snap.vz = 0.0;
                        ae.snap.moving = false;
                    }
                } else {
                    ae.snap.vx = 0.0;
                    ae.snap.vz = 0.0;
                    ae.snap.moving = false;
                    ae.snap.anim = "idle_loop".to_owned();
                    ae.snap.anim_hash = klei_hash("idle_loop");
                }
            } else {
                ae.snap.vx = 0.0;
                ae.snap.vz = 0.0;
                ae.snap.moving = false;
                ae.snap.attacking = false;
                ae.snap.anim = "idle_loop".to_owned();
                ae.snap.anim_hash = klei_hash("idle_loop");
            }
        }
        if pending_damage > 0.0 {
            self.apply_damage_to_player(pending_damage, reward);
        }
    }

    /// Derives a fresh strict zero-cheat client projection from authoritative state (`F-004`–`F-008`, `F-018`, `F-023`, `F-024`).
    fn project_live_view(&mut self) -> ZeroCheatView {
        self.rebuild_lights();
        self.recompute_slot_counts_and_recipes();

        let ppos = Vec3::new(self.auth_player.x, 0.0, self.auth_player.z);
        self.explorer
            .reveal_area(&self.map, ppos, PLAYER_REVEAL_RADIUS);

        self.auth_player.on_web = self.creep.on_creep(&self.map, ppos.x, ppos.z);
        self.auth_player.on_road = self.roads.is_on_road(&self.map, ppos.x, ppos.z);
        self.auth_player.light_val = self.lights.get_light_at_point(ppos);
        self.auth_player.in_light = step_light_watcher_hysteresis(
            self.auth_player.in_light,
            self.auth_player.light_val,
        );
        self.auth_player.darkness_ticks = self.observed_darkness_ticks;
        // `F-050` & `F-004`: Shared `ZeroCheatView::compute_vis_radius_for_player` (inked == 0.0,
        // storm cap <= 5.0, strict `has_nightvision` without unconditional `is_ghost` dark sight).
        self.auth_player.vis_radius = ZeroCheatView::compute_vis_radius_for_player(&self.auth_player);

        // Quantize projected player vitals matching Build 768999 `player_classified.lua` (`F-005`).
        let mut proj_player = self.auth_player.clone();
        proj_player.hp = if proj_player.alive {
            quantize_ushort_vital(proj_player.hp)
        } else {
            0.0
        };
        proj_player.hp_max = quantize_ushort_vital(proj_player.hp_max).max(1.0);
        proj_player.hunger = quantize_ushort_vital(proj_player.hunger);
        proj_player.hunger_max = quantize_ushort_vital(proj_player.hunger_max).max(1.0);
        proj_player.sanity = quantize_ushort_vital(proj_player.sanity);
        proj_player.sanity_max = quantize_ushort_vital(proj_player.sanity_max).max(1.0);

        // Quantize projected inventory condition fractions matching `inventoryitem_classified.lua` (`F-005`),
        // enforcing actual container slot capacity `18..18+ov_cap` (`F-047`).
        let ov_cap = self.current_overflow_capacity();
        let proj_inv: Vec<Option<ClientInvSlot>> = self
            .auth_inv
            .iter()
            .enumerate()
            .map(|(slot_idx, opt)| {
                if slot_idx >= 18 + ov_cap {
                    return None;
                }
                opt.as_ref().map(|slot| {
                    let mut s = slot.clone();
                    s.pct = if s.is_edible && !s.is_equippable && s.accepts_fuel_tags.is_empty() {
                        quantize_perish(s.pct)
                    } else {
                        quantize_percentused(s.pct)
                    };
                    s
                })
            })
            .collect();

        let equipped_tool_mask = proj_inv[0].as_ref().map(|w| w.tool_mask).unwrap_or(0);

        // Filter authoritative entities by locked `34.0u` `f64` 3D Euclidean sphere + Build 768999
        // `CanEntitySeePoint` (`F-004`, `F-024`, `F-054`), then sort by engine-native 2-tier priority
        // BEFORE truncating to 32 slots!
        let max_range_sq_f64 =
            f64::from(DEFAULT_ENTITY_OBS_RANGE) * f64::from(DEFAULT_ENTITY_OBS_RANGE);
        let mut visible: Vec<(u8, f64, u32, ClientEntitySnap, EntitySelectMeta)> = Vec::new();
        let mut local_obstacles: Vec<LocalObstacle> = Vec::new();
        let mut hazard_circles: Vec<(f32, f32, f32)> = Vec::new();
        for ae in &self.auth_entities {
            let epos = Vec3::new(ae.snap.x, 0.0, ae.snap.z);
            let dist_sq = ZeroCheatView::dist_sq_3d_f64(
                ppos.x, ppos.y, ppos.z, epos.x, epos.y, epos.z,
            );
            if !dist_sq.is_finite() || dist_sq > max_range_sq_f64 {
                continue;
            }
            if !ZeroCheatView::can_see_point_for_player(&self.lights, &self.auth_player, epos) {
                continue;
            }
            if ae.snap.is_obstacle {
                // Locked `F-023` parity: `max(phys_radius, 0.5)` matching `sim_bridge.rs` & Spec §3.3.
                local_obstacles.push(LocalObstacle {
                    x: ae.snap.x,
                    z: ae.snap.z,
                    radius: ae.snap.phys_radius.max(0.5),
                });
            }
            if ae.snap.is_hazard_or_web && ae.snap.effect_radius > 0.0 {
                hazard_circles.push((ae.snap.x, ae.snap.z, ae.snap.effect_radius));
            }
            let mut snap = ae.snap.clone();
            // Gate workable `CHOP`/`MINE` primary action on equipped compatible tool (`F-010`).
            if ae.required_tool_bit != 0 && (equipped_tool_mask & ae.required_tool_bit) == 0 {
                snap.primary_action = None;
                snap.primary_kind = PrimaryActionKind::None;
            }
            let tier = ZeroCheatView::entity_priority_tier(&snap);
            let select_meta = EntitySelectMeta {
                is_charge_barrier: ae.is_charge_barrier,
                has_inventoryitem_tag: ae.has_inventoryitem_tag || snap.is_inventoryitem,
            };
            visible.push((tier, dist_sq, snap.guid.0, snap, select_meta));
        }
        visible.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| a.1.total_cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        let chosen = ZeroCheatView::select_entity_slots(&visible, |(_, _, _, snap, meta)| {
            (snap, *meta)
        });
        let mut entities: Vec<ClientEntitySnap> = Vec::with_capacity(chosen.len());
        let mut next_pick = chosen.into_iter().peekable();
        for (idx, (_, _, _, snap, _)) in visible.into_iter().enumerate() {
            if next_pick.peek() == Some(&idx) {
                next_pick.next();
                entities.push(snap);
            }
        }

        let clr8 = ZeroCheatView::compute_clr8(&self.map, ppos.x, ppos.z, &local_obstacles);
        let light8 = ZeroCheatView::compute_light8_for_player(&self.lights, &self.auth_player);
        let web8 = ZeroCheatView::compute_web8(
            &self.map,
            &self.creep,
            ppos.x,
            ppos.z,
            &hazard_circles,
        );
        let env = ClientWorldEnv {
            is_day: self.shard != ShardKind::Caves,
            is_dusk: false,
            is_night: self.shard == ShardKind::Caves,
            time_in_phase: ((self.tick as f32) * TICK_DT_F32 / 240.0).fract(),
            cycles: 0,
            is_caves: self.shard == ShardKind::Caves,
            season_index: 0,
            is_raining: false,
            clr8,
            light8,
            web8,
        };

        let mut masks = NativeActionMasks::default();
        for (j, ent) in entities.iter().enumerate() {
            if ent.primary_action.is_some() {
                masks.world_primary_mask[j] = 1;
            }
            if ent.secondary_action.is_some() && ent.secondary_action != ent.primary_action {
                masks.world_secondary_mask[j] = 1;
            }
        }
        for (i, opt_slot) in proj_inv.iter().enumerate() {
            let Some(slot) = opt_slot.as_ref() else {
                continue;
            };
            if let Some(ref eq_act) = slot.equip_action {
                let allowed = if i < 3 {
                    !slot.prevent_unequipping
                } else if slot.equip_restricted {
                    false
                } else {
                    slot.equip_slot
                        .equipped_slot_index()
                        .is_none_or(|dst| {
                            !proj_inv[dst]
                                .as_ref()
                                .is_some_and(|cur| cur.prevent_unequipping)
                        })
                };
                if allowed {
                    masks.inv_equip_mask[i] = 1;
                    masks.inv_equip_actions[i] = Some(eq_act.clone());
                }
            }
            if let Some(ref use_act) = slot.use_action {
                masks.inv_use_mask[i] = 1;
                masks.inv_use_actions[i] = Some(use_act.clone());
            }
            if !slot.cannot_drop && !(i < 3 && slot.prevent_unequipping) {
                masks.inv_drop_mask[i] = 1;
            }
            if slot.fuel_tag.is_some() {
                for (dst_idx, dst_opt) in proj_inv.iter().enumerate() {
                    if i == dst_idx {
                        continue;
                    }
                    if let Some(dst) = dst_opt.as_ref() {
                        if (0.0..1.0).contains(&dst.pct) {
                            if let Some(fuel_act) = slot.fuel_action_for_tags(&dst.accepts_fuel_tags)
                            {
                                masks.inv_apply_inv_mask[i * NATIVE_V1_MAX_INV_SLOTS + dst_idx] = 1;
                                masks
                                    .inv_apply_inv_actions
                                    .insert((i as u8, dst_idx as u8), fuel_act.to_owned());
                            }
                        }
                    }
                }
                // Ground `ADDFUEL` gated strictly on exact replicated `<FUELTYPE>_fueled` tags
                // (ZERO hidden ground `fuel_pct` leak, `F-018`).
                for (ent_idx, ent) in entities.iter().enumerate() {
                    if let Some(fuel_act) = slot.fuel_action_for_tags(&ent.accepts_fuel_tags) {
                        masks.inv_apply_world_mask[i * NATIVE_V1_MAX_ENT_SLOTS + ent_idx] = 1;
                        masks
                            .inv_apply_world_actions
                            .insert((i as u8, ent_idx as u8), fuel_act.to_owned());
                    }
                }
            }
        }
        for (r, rec) in self
            .auth_recipes
            .iter()
            .take(NATIVE_V1_MAX_REC_SLOTS)
            .enumerate()
        {
            if rec.can_build {
                masks.craft_mask[r] = 1;
            }
        }
        masks.apply_player_state_gates(&proj_player);
        masks.recompute_verb_mask();

        ZeroCheatView {
            tick: self.tick,
            player: proj_player,
            env,
            inv: proj_inv,
            entities,
            recipes: self.auth_recipes.clone(),
            masks,
            revealed_tiles: Vec::new(),
            witnessed_pois: Vec::new(),
            local_obstacles,
        }
    }

    fn find_free_main_slot(&self) -> Option<usize> {
        (3..18).find(|&i| self.auth_inv[i].is_none())
    }

    fn find_free_overflow_slot(&self) -> Option<usize> {
        let ov_cap = self.current_overflow_capacity();
        if ov_cap > 0 {
            (18..18 + ov_cap).find(|&i| self.auth_inv[i].is_none())
        } else {
            None
        }
    }

    fn spawn_dropped_item_entity(&mut self, mut dropped_item: ClientInvSlot, dropped_guid: Guid) {
        dropped_item.guid = dropped_guid;
        dropped_item.light_active = false;
        if dropped_item.light_radius <= 0.0 {
            dropped_item.light_radius = default_item_light_radius(&dropped_item.prefab);
        }
        let mut ent = mk_entity_snap(
            dropped_guid,
            &dropped_item.prefab,
            self.auth_player.x,
            self.auth_player.z,
            0.3,
        );
        ent.is_inventoryitem = true;
        ent.accepts_fuel_type = dropped_item.accepts_fuel_type;
        ent.accepts_fuel_tags = dropped_item.accepts_fuel_tags.clone();
        ent.primary_action = Some("PICKUP".to_owned());
        ent.primary_kind = PrimaryActionKind::Pickup;
        let emitter = if dropped_item.prefab == "lantern" && dropped_item.pct > 0.0 {
            ent.light_radius = 5.0;
            ent.secondary_action = Some("TURNOFF".to_owned());
            Some(LightEmitter {
                guid: dropped_guid,
                enabled: true,
                pos: Vec3::new(self.auth_player.x, 0.0, self.auth_player.z),
                radius: 1.4,
                intensity: 0.65,
                falloff: 0.7,
                colour: [1.0, 0.9, 0.75],
                disable_on_scene_removal: true,
            })
        } else {
            None
        };
        let mut drop_ae = AuthEntity::new(ent);
        drop_ae.fuel_pct = (!dropped_item.accepts_fuel_tags.is_empty()).then_some(dropped_item.pct);
        drop_ae.player_dropped = true; // `F-010`: no drop/pickup farming!
        drop_ae.light_emitter = emitter;
        drop_ae.pickup_item = Some(dropped_item);
        self.auth_entities.push(drop_ae);
    }

    fn find_free_storage_slot(&self) -> Option<usize> {
        self.find_free_main_slot()
            .or_else(|| self.find_free_overflow_slot())
    }

    fn find_inv_slot_by_guid(&self, guid: Guid) -> Option<usize> {
        self.auth_inv
            .iter()
            .position(|o| o.as_ref().is_some_and(|s| s.guid == guid))
    }

    fn decrement_inv_slot(&mut self, idx: usize) {
        if let Some(slot) = self.auth_inv[idx].as_mut() {
            if slot.count > 1 {
                slot.count -= 1;
            } else {
                self.auth_inv[idx] = None;
            }
        }
    }

    fn stop_direct_walking(&mut self) {
        self.player_vel = Vec3::ZERO;
        self.auth_player.moving = false;
    }

    /// Synchronizes `has_nightvision` and `LightWorld` immediately after any lighting- or
    /// vision-changing RPC so subsequent same-tick or delayed target-bound RPCs evaluate exact
    /// arrival-time `CanEntitySeePoint` visibility (`F-061`).
    fn sync_vision_state(&mut self) {
        self.auth_player.has_nightvision = self
            .auth_inv
            .iter()
            .take(3)
            .flatten()
            .any(|s| s.has_nightvision && s.pct > 0.0);
        self.rebuild_lights();
    }

    /// Rechecks Build `768999` `CanEntitySeePoint` visibility for a target entity at RPC arrival
    /// time (`F-061`, matching `simulation.rs:909-911`).
    fn can_see_entity_at_arrival(&self, ae: &AuthEntity) -> bool {
        ZeroCheatView::can_see_point_for_player(
            &self.lights,
            &self.auth_player,
            Vec3::new(ae.snap.x, 0.0, ae.snap.z),
        )
    }

    fn apply_rpc(&mut self, rpc: ClientRpc, reward: &mut f32) {
        if !self.auth_player.alive {
            return;
        }
        match rpc {
            ClientRpc::DirectWalking { dx, dz } => {
                // Walk-canceling an active melee swing aborts pending impact & clears `attacking`
                // WITHOUT resetting the 12-tick combat cooldown (`F-009`, `SGwilson.lua:10801`).
                if self.player_attack_state_ticks > 0 || self.player_attack_impact_ticks > 0 {
                    self.cancel_active_attack();
                }
                let spd = if self.auth_player.on_web {
                    3.6
                } else if self.auth_player.on_road {
                    7.8
                } else {
                    6.0
                };
                self.player_vel = Vec3::new(dx * spd, 0.0, dz * spd);
                self.auth_player.moving = true;
                if dx != 0.0 || dz != 0.0 {
                    // Exact native DST yaw convention (`simulation.rs:527`: `atan2(-dz, dx)`, `F-022`).
                    self.auth_player.rot_deg = (-dz).atan2(dx).to_degrees();
                }
            }
            ClientRpc::StopWalking => {
                self.stop_direct_walking();
            }
            ClientRpc::LeftClick {
                action,
                target: Some(tgt),
                ..
            } => {
                // Buffered world action stops any active direct walking (`F-012`).
                self.stop_direct_walking();
                if action == "ATTACK" {
                    // `F-009`: Build 768999 `SGwilson.lua:10800-10819, 10941, 11021-11027, 11106-11109`:
                    // 12-tick combat cooldown, 8-tick impact, 13-tick `attack` state timeout, NO `busy` tag!
                    if self.player_attack_cd_ticks > 0
                        || self.player_attack_state_ticks > 0
                        || self.auth_player.busy
                    {
                        return;
                    }
                    if let Some(ae) = self
                        .auth_entities
                        .iter()
                        .find(|e| e.snap.guid == tgt && e.hp.is_some_and(|hp| hp > 0.0))
                    {
                        if !self.can_see_entity_at_arrival(ae) {
                            return;
                        }
                        let dx = ae.snap.x - self.auth_player.x;
                        let dz = ae.snap.z - self.auth_player.z;
                        let d = dx.hypot(dz);
                        if d <= 2.5 + ae.snap.phys_radius {
                            if d > 1e-4 {
                                self.auth_player.rot_deg = (-dz).atan2(dx).to_degrees();
                            }
                            self.player_attack_cd_ticks = WILSON_ATTACK_PERIOD_TICKS;
                            self.player_attack_impact_ticks = WILSON_ATTACK_IMPACT_TICKS;
                            self.player_attack_state_ticks = WILSON_ATTACK_STATE_TICKS;
                            self.player_attack_target = Some(tgt);
                            self.auth_player.attacking = true;
                        }
                    }
                } else if action == "PICKUP" {
                    if let Some(pos) = self
                        .auth_entities
                        .iter()
                        .position(|e| e.snap.guid == tgt && e.pickup_item.is_some())
                    {
                        if !self.can_see_entity_at_arrival(&self.auth_entities[pos]) {
                            return;
                        }
                        let d = (self.auth_entities[pos].snap.x - self.auth_player.x)
                            .hypot(self.auth_entities[pos].snap.z - self.auth_player.z);
                        if d <= 3.5 {
                            if let Some(free_idx) = self.find_free_storage_slot() {
                                let removed = self.auth_entities.remove(pos);
                                if let Some(mut item) = removed.pickup_item {
                                    if let Some(fp) = removed.fuel_pct {
                                        item.pct = fp;
                                    }
                                    if item.light_radius <= 0.0 {
                                        item.light_radius = default_item_light_radius(&item.prefab);
                                    }
                                    item.light_active = false;
                                    refresh_inv_actions(&mut item, free_idx);
                                    self.auth_inv[free_idx] = Some(item);
                                    // `F-010`: re-picking player-dropped items grants 0.0 reward!
                                    if !removed.player_dropped {
                                        *reward += 0.1;
                                    }
                                }
                                self.sync_vision_state();
                            }
                        }
                    }
                } else if action == "CHOP" || action == "MINE" {
                    let tool_mask = self.auth_inv[0].as_ref().map(|w| w.tool_mask).unwrap_or(0);
                    let required_bit = if action == "CHOP" { 0x01 } else { 0x02 };
                    if (tool_mask & required_bit) != 0 {
                        if let Some(pos) = self.auth_entities.iter().position(|e| {
                            e.snap.guid == tgt
                                && e.work_left > 0
                                && (e.required_tool_bit & required_bit) != 0
                        }) {
                            if !self.can_see_entity_at_arrival(&self.auth_entities[pos]) {
                                return;
                            }
                            let d = (self.auth_entities[pos].snap.x - self.auth_player.x)
                                .hypot(self.auth_entities[pos].snap.z - self.auth_player.z);
                            if d <= 3.5 {
                                self.auth_entities[pos].work_left -= 1;
                                if self.auth_entities[pos].work_left == 0 {
                                    let done_node = self.auth_entities.remove(pos);
                                    if let Some(yield_pref) = done_node.harvest_yield {
                                        let drop_guid = self.alloc_guid();
                                        let mut item =
                                            mk_harvest_item(drop_guid, InvSlotKind::Main, yield_pref);
                                        refresh_inv_actions(&mut item, 3);
                                        let mut drop_snap = mk_entity_snap(
                                            drop_guid,
                                            yield_pref,
                                            done_node.snap.x,
                                            done_node.snap.z,
                                            0.25,
                                        );
                                        drop_snap.is_inventoryitem = true;
                                        drop_snap.primary_action = Some("PICKUP".to_owned());
                                        drop_snap.primary_kind = PrimaryActionKind::Pickup;
                                        let mut drop_ae = AuthEntity::new(drop_snap);
                                        drop_ae.pickup_item = Some(item);
                                        self.auth_entities.push(drop_ae);
                                    }
                                    *reward += 0.2;
                                }
                            }
                        }
                    }
                } else if action == "PICK" {
                    if let Some(pos) = self
                        .auth_entities
                        .iter()
                        .position(|e| e.snap.guid == tgt && e.snap.is_pickable)
                    {
                        if !self.can_see_entity_at_arrival(&self.auth_entities[pos]) {
                            return;
                        }
                        let d = (self.auth_entities[pos].snap.x - self.auth_player.x)
                            .hypot(self.auth_entities[pos].snap.z - self.auth_player.z);
                        if d <= 3.5 {
                            self.auth_entities[pos].snap.is_pickable = false;
                            self.auth_entities[pos].snap.primary_action = None;
                            self.auth_entities[pos].snap.primary_kind = PrimaryActionKind::None;
                            if let Some(em) = self.auth_entities[pos].light_emitter.as_mut() {
                                em.enabled = false;
                            }
                            self.auth_entities[pos].snap.light_radius = 0.0;
                            if let Some(yield_pref) = self.auth_entities[pos].harvest_yield {
                                let g = self.alloc_guid();
                                if let Some(free) = self.find_free_storage_slot() {
                                    let mut item = mk_harvest_item(
                                        g,
                                        inv_slot_kind_for_index(free),
                                        yield_pref,
                                    );
                                    refresh_inv_actions(&mut item, free);
                                    self.auth_inv[free] = Some(item);
                                } else {
                                    let mut item = mk_harvest_item(g, InvSlotKind::Main, yield_pref);
                                    refresh_inv_actions(&mut item, 3);
                                    let mut drop_snap = mk_entity_snap(
                                        g,
                                        yield_pref,
                                        self.auth_player.x,
                                        self.auth_player.z,
                                        0.25,
                                    );
                                    drop_snap.is_inventoryitem = true;
                                    drop_snap.primary_action = Some("PICKUP".to_owned());
                                    drop_snap.primary_kind = PrimaryActionKind::Pickup;
                                    let mut drop_ae = AuthEntity::new(drop_snap);
                                    drop_ae.player_dropped = true;
                                    drop_ae.pickup_item = Some(item);
                                    self.auth_entities.push(drop_ae);
                                }
                            }
                            *reward += 0.15;
                            self.sync_vision_state();
                        }
                    }
                }
            }
            ClientRpc::RightClick {
                action,
                target: Some(tgt),
                ..
            } => {
                // Buffered world secondary action stops any active direct walking (`F-012`).
                self.stop_direct_walking();
                // `F-041` & `F-061`: Require visibility + interaction range (`<= 3.5u`) at arrival time!
                if action == "TURNOFF" {
                    if let Some(pos) = self.auth_entities.iter().position(|e| e.snap.guid == tgt) {
                        if !self.can_see_entity_at_arrival(&self.auth_entities[pos]) {
                            return;
                        }
                        let d = (self.auth_entities[pos].snap.x - self.auth_player.x)
                            .hypot(self.auth_entities[pos].snap.z - self.auth_player.z);
                        if d <= 3.5 {
                            if let Some(em) = self.auth_entities[pos].light_emitter.as_mut() {
                                em.enabled = false;
                            }
                            self.auth_entities[pos].snap.light_radius = 0.0;
                            self.auth_entities[pos].snap.secondary_action =
                                Some("TURNON".to_owned());
                            self.sync_vision_state();
                        }
                    }
                } else if action == "TURNON" {
                    if let Some(pos) = self.auth_entities.iter().position(|e| e.snap.guid == tgt) {
                        if !self.can_see_entity_at_arrival(&self.auth_entities[pos]) {
                            return;
                        }
                        let d = (self.auth_entities[pos].snap.x - self.auth_player.x)
                            .hypot(self.auth_entities[pos].snap.z - self.auth_player.z);
                        if d <= 3.5 && self.auth_entities[pos].fuel_pct.unwrap_or(1.0) > 0.0 {
                            if let Some(em) = self.auth_entities[pos].light_emitter.as_mut() {
                                em.enabled = true;
                            }
                            self.auth_entities[pos].snap.light_radius = 5.0;
                            self.auth_entities[pos].snap.secondary_action =
                                Some("TURNOFF".to_owned());
                            self.sync_vision_state();
                        }
                    }
                }
            }
            ClientRpc::UseItemFromInvTile { action, item_guid } => {
                let is_instant = matches!(action.as_str(), "EQUIP" | "UNEQUIP");
                if !is_instant {
                    // Buffered `INV_USE` stops any active direct walking (`F-012`).
                    self.stop_direct_walking();
                }
                let Some(idx) = self.find_inv_slot_by_guid(item_guid) else {
                    return;
                };
                match action.as_str() {
                    "EQUIP" => {
                        let (eq_slot, restricted) = self.auth_inv[idx]
                            .as_ref()
                            .map(|s| (s.equip_slot, s.equip_restricted))
                            .unwrap_or((EquipSlotKind::None, false));
                        if restricted {
                            return;
                        }
                        let Some(dst) = eq_slot.equipped_slot_index() else {
                            return;
                        };
                        if dst == idx {
                            return;
                        }
                        // Prevent swapping out a locked equipped item (`F-008`).
                        if self.auth_inv[dst]
                            .as_ref()
                            .is_some_and(|cur| cur.prevent_unequipping)
                        {
                            return;
                        }
                        // `F-011`: Extract incoming item FIRST BEFORE stashing old backpack overflow,
                        // so body items stored inside overflow (`idx >= 18`) are never swallowed!
                        let Some(mut incoming) = self.auth_inv[idx].take() else {
                            return;
                        };
                        let prev_opt = self.auth_inv[dst].take();
                        if dst == 2 {
                            if let Some(old_bp_guid) = prev_opt
                                .as_ref()
                                .filter(|b| is_backpack_prefab(&b.prefab))
                                .map(|b| b.guid)
                            {
                                self.stash_overflow(old_bp_guid);
                            }
                        }
                        // `F-013`: Any light-emitting item (`lantern`, `minerhat`, `torch`)
                        // activates on equip when `pct > 0`!
                        if incoming.light_radius > 0.0 {
                            incoming.light_active = incoming.pct > 0.0;
                        }
                        refresh_inv_actions(&mut incoming, dst);
                        let new_bp_restore = if dst == 2 && is_backpack_prefab(&incoming.prefab) {
                            Some((incoming.guid, container_capacity(&incoming.prefab)))
                        } else {
                            None
                        };
                        self.auth_inv[dst] = Some(incoming);
                        // `F-009`: Build 768999 `SGwilson.lua:11113-11129` `equip`/`unequip` events
                        // immediately exit `attack` -> `idle` and cancel pending impact, preserving cooldown!
                        self.cancel_active_attack();
                        if let Some((new_bp_guid, cap)) = new_bp_restore {
                            self.restore_overflow(new_bp_guid, cap);
                        }
                        if let Some(mut prev) = prev_opt {
                            prev.light_active = false;
                            let dest_slot = if idx < 18 && self.auth_inv[idx].is_none() {
                                Some(idx)
                            } else if let Some(main_free) = self.find_free_main_slot() {
                                Some(main_free)
                            } else if !is_backpack_prefab(&prev.prefab) {
                                self.find_free_overflow_slot()
                            } else {
                                None
                            };
                            if let Some(s_idx) = dest_slot {
                                refresh_inv_actions(&mut prev, s_idx);
                                self.auth_inv[s_idx] = Some(prev);
                            } else {
                                let p_guid = prev.guid;
                                self.spawn_dropped_item_entity(prev, p_guid);
                            }
                        }
                        self.sync_vision_state();
                    }
                    "UNEQUIP" => {
                        if idx < 3 {
                            if self.auth_inv[idx]
                                .as_ref()
                                .is_some_and(|s| s.prevent_unequipping)
                            {
                                return;
                            }
                            if let Some(free) = self.find_free_main_slot() {
                                let mut item = self.auth_inv[idx].take().unwrap();
                                // `F-011`: unequipping a backpack stashes its overflow slots so they
                                // become immediately inaccessible until re-equipped!
                                if idx == 2 && is_backpack_prefab(&item.prefab) {
                                    self.stash_overflow(item.guid);
                                }
                                item.light_active = false;
                                refresh_inv_actions(&mut item, free);
                                self.auth_inv[free] = Some(item);
                                // `F-009`: `SGwilson.lua:11114-11129` `unequip` exits `attack` & cancels impact.
                                self.cancel_active_attack();
                                self.sync_vision_state();
                            }
                        }
                    }
                    "TURNON" | "TURNOFF" => {
                        // Recheck the current action on delivery. The item may have moved,
                        // depleted, or already switched while this command was in flight.
                        if let Some(slot) = self.auth_inv[idx].as_mut() {
                            if slot.use_action.as_deref() == Some(action.as_str()) {
                                slot.light_active = action == "TURNON";
                                refresh_inv_actions(slot, idx);
                                self.sync_vision_state();
                            }
                        }
                    }
                    "EAT" => {
                        if let Some(slot) = self.auth_inv[idx].as_ref() {
                            let prev_hp = self.auth_player.hp;
                            self.auth_player.hp = (self.auth_player.hp + slot.eat_hp)
                                .clamp(0.0, self.auth_player.hp_max);
                            self.step_damage_acc += (prev_hp - self.auth_player.hp).max(0.0);
                            self.auth_player.hunger = (self.auth_player.hunger + slot.eat_hunger)
                                .clamp(0.0, self.auth_player.hunger_max);
                            self.auth_player.sanity = (self.auth_player.sanity + slot.eat_sanity)
                                .clamp(0.0, self.auth_player.sanity_max);
                            if self.auth_player.hp <= 0.0 {
                                self.auth_player.alive = false;
                            }
                        }
                        self.decrement_inv_slot(idx);
                    }
                    "HEAL" => {
                        if let Some(slot) = self.auth_inv[idx].as_ref() {
                            let prev_hp = self.auth_player.hp;
                            self.auth_player.hp = (self.auth_player.hp + slot.healer_hp)
                                .clamp(0.0, self.auth_player.hp_max);
                            self.step_damage_acc += (prev_hp - self.auth_player.hp).max(0.0);
                        }
                        self.decrement_inv_slot(idx);
                    }
                    _ => {}
                }
            }
            ClientRpc::DropItemFromInvTile { item_guid, single } => {
                // `INV_DROP` is instant (`move_active = true`), preserving `player_vel`.
                let Some(idx) = self.find_inv_slot_by_guid(item_guid) else {
                    return;
                };
                let Some(slot) = self.auth_inv[idx].clone() else {
                    return;
                };
                if slot.cannot_drop || (idx < 3 && slot.prevent_unequipping) {
                    return;
                }
                let drop_one = single && slot.count > 1;
                let dropped_guid = if drop_one {
                    self.alloc_guid()
                } else {
                    slot.guid
                };
                if drop_one {
                    self.decrement_inv_slot(idx);
                } else {
                    self.auth_inv[idx] = None;
                    // `F-011`: dropping an equipped backpack stashes (preserves!) its contents
                    // under `slot.guid` instead of deleting them!
                    if idx == 2 && is_backpack_prefab(&slot.prefab) {
                        self.stash_overflow(slot.guid);
                    }
                }
                let mut dropped_item = slot.clone();
                dropped_item.count = if drop_one { 1 } else { slot.count };
                self.spawn_dropped_item_entity(dropped_item, dropped_guid);
                // `F-009`: Dropping an equipped item (`slot < 3`) fires `unequip`, canceling any
                // pending attack impact & clearing `attacking` while preserving the 12-tick cooldown!
                if idx < 3 {
                    self.cancel_active_attack();
                }
                self.sync_vision_state();
            }
            ClientRpc::ControllerUseItemOnItemFromInvTile {
                action,
                dst_guid,
                src_guid,
            } => {
                // Buffered inventory-on-inventory action stops any active direct walking (`F-012`).
                self.stop_direct_walking();
                if (action == "ADDFUEL" || action == "ADDWETFUEL") && dst_guid != src_guid {
                    let Some(src_idx) = self.find_inv_slot_by_guid(src_guid) else {
                        return;
                    };
                    let Some(dst_idx) = self.find_inv_slot_by_guid(dst_guid) else {
                        return;
                    };
                    // `F-063`: Treat already-full destination (`pct >= 1.0`) as a no-op: do NOT
                    // consume source fuel and award `+0.1` ONLY when fuel strictly increases!
                    let compat = match (&self.auth_inv[src_idx], &self.auth_inv[dst_idx]) {
                        (Some(s), Some(d)) => {
                            (0.0..1.0).contains(&d.pct)
                                && s.fuel_action_for_tags(&d.accepts_fuel_tags)
                                    == Some(action.as_str())
                        }
                        _ => false,
                    };
                    if compat {
                        let mut increased = false;
                        if let Some(dst) = self.auth_inv[dst_idx].as_mut() {
                            let before_pct = dst.pct;
                            dst.pct = (dst.pct + 0.35).min(1.0);
                            increased = dst.pct > before_pct;
                            if dst_idx < 3 && dst.light_radius > 0.0 && dst.pct > 0.0 {
                                dst.light_active = true;
                                refresh_inv_actions(dst, dst_idx);
                            }
                        }
                        if increased {
                            self.decrement_inv_slot(src_idx);
                            *reward += 0.1;
                            self.sync_vision_state();
                        }
                    }
                }
            }
            ClientRpc::ControllerUseItemOnSceneFromInvTile {
                action,
                src_guid,
                target_guid,
            } => {
                // Buffered inventory-on-world action stops any active direct walking (`F-012`).
                self.stop_direct_walking();
                if action == "ADDFUEL" || action == "ADDWETFUEL" {
                    let Some(src_idx) = self.find_inv_slot_by_guid(src_guid) else {
                        return;
                    };
                    let Some(src_clone) = self.auth_inv[src_idx].clone() else {
                        return;
                    };
                    if let Some(pos) = self
                        .auth_entities
                        .iter()
                        .position(|e| e.snap.guid == target_guid)
                    {
                        // `F-061`: Recheck arrival-time `CanEntitySeePoint` visibility (matching
                        // `simulation.rs:909-911`) so stale delayed refueling of an extinguished
                        // dark ground emitter is rejected with unchanged fuel, bulb, & `0.0` reward!
                        if !self.can_see_entity_at_arrival(&self.auth_entities[pos]) {
                            return;
                        }
                        let d = (self.auth_entities[pos].snap.x - self.auth_player.x)
                            .hypot(self.auth_entities[pos].snap.z - self.auth_player.z);
                        if d <= 4.0
                            && src_clone
                                .fuel_action_for_tags(&self.auth_entities[pos].snap.accepts_fuel_tags)
                                == Some(action.as_str())
                        {
                            let mut increased = false;
                            if let Some(fp) = self.auth_entities[pos].fuel_pct.as_mut() {
                                let before_fp = *fp;
                                *fp = (*fp + 0.35).min(1.0);
                                increased = *fp > before_fp;
                            }
                            self.decrement_inv_slot(src_idx);
                            if increased {
                                *reward += 0.1;
                            }
                            self.sync_vision_state();
                        }
                    }
                }
            }
            ClientRpc::MakeRecipeFromMenu { recipe } => {
                // Buffered `CRAFT` stops any active direct walking (`F-012`).
                self.stop_direct_walking();
                if !self.can_craft_recipe(&recipe) {
                    return;
                }
                let Some(reqs) = recipe_ingredients(&recipe) else {
                    return;
                };
                // `F-021`: atomically consume ingredients across multiple partial stacks!
                for &(pref, needed) in reqs {
                    let mut rem = needed;
                    for slot_opt in &mut self.auth_inv {
                        if rem == 0 {
                            break;
                        }
                        if let Some(slot) = slot_opt.as_mut() {
                            if slot.prefab == pref {
                                let take = slot.count.min(rem);
                                slot.count -= take;
                                rem -= take;
                                if slot.count == 0 {
                                    *slot_opt = None;
                                }
                            }
                        }
                    }
                }
                if recipe == "torch" {
                    if let Some(free) = self.find_free_storage_slot() {
                        let mut torch =
                            mk_inv_slot(self.alloc_guid(), inv_slot_kind_for_index(free), "torch");
                        torch.is_equippable = true;
                        torch.equip_slot = EquipSlotKind::Hands;
                        torch.weapon_dmg = 17.0;
                        torch.weapon_range = 2.0;
                        torch.light_radius = default_item_light_radius("torch"); // 2.5u (`F-013`)
                        refresh_inv_actions(&mut torch, free);
                        self.auth_inv[free] = Some(torch);
                        *reward += 0.2;
                    }
                }
            }
            ClientRpc::LeftClick { target: None, .. }
            | ClientRpc::RightClick { target: None, .. } => {
                self.stop_direct_walking();
            }
        }
    }

    fn step_with_rpcs(&mut self, rpcs: Vec<ClientRpc>) -> (f32, bool) {
        self.step_with_rpcs_and_next_seed(rpcs, None)
    }

    fn step_with_rpcs_and_next_seed(
        &mut self,
        rpcs: Vec<ClientRpc>,
        next_seed_override: Option<u64>,
    ) -> (f32, bool) {
        for rpc in rpcs {
            self.rpc_queue.enqueue(self.tick, rpc);
        }

        let mut reward = 0.0f32;
        self.step_damage_acc = 0.0;
        self.step_charlie_hits_acc = 0;
        for _ in 0..self.ticks_per_step {
            self.due_buf.clear();
            self.rpc_queue.drain_due(self.tick, &mut self.due_buf);
            let mut due_list = std::mem::take(&mut self.due_buf);
            for q in due_list.drain(..) {
                self.apply_rpc(q.rpc, &mut reward);
            }
            self.due_buf = due_list;

            if self.auth_player.alive {
                let nx = self.auth_player.x + self.player_vel.x * TICK_DT_F32;
                let nz = self.auth_player.z + self.player_vel.z * TICK_DT_F32;
                if self.map.is_passable_at_point(nx, 0.0, nz, false) {
                    self.auth_player.x = nx;
                    self.auth_player.z = nz;
                    self.auth_player.vx = self.player_vel.x;
                    self.auth_player.vz = self.player_vel.z;
                } else {
                    self.auth_player.vx = 0.0;
                    self.auth_player.vz = 0.0;
                }
            } else {
                self.auth_player.vx = 0.0;
                self.auth_player.vz = 0.0;
            }

            self.advance_combat_and_survival_tick(&mut reward);

            self.tick += 1;
            let live_snap = self.project_live_view();
            self.obs_ring.push(self.tick, live_snap);
        }

        self.step_count += 1;
        if let Some(delayed) = self.obs_ring.read_at(self.tick) {
            let mut view = delayed.clone();
            // `F-007`: Apply current client-local pending inventory/craft RPC gate AFTER popping
            // out of `ObsDelayRing` so `rec.can_build`, `craft_mask`, and `verb_mask[Craft]` stay
            // synchronized under BOTH 0-tick and nonzero observation delay!
            view.apply_client_pending_inventory_gate(self.rpc_queue.has_pending_inventory_rpc());
            self.delivered_view = view;
        }

        // `F-009`: Only combat scenarios terminate early when all encounter mobs die; survival
        // scenarios continue until Wilson dies or `max_episode_steps` is reached!
        let combat_victory = matches!(
            self.scenario,
            PoolScenario::SpiderCombat | PoolScenario::AncientGuardian
        ) && self.auth_entities.iter().any(|e| e.is_mob)
            && self
                .auth_entities
                .iter()
                .filter(|e| e.is_mob)
                .all(|e| e.hp.unwrap_or(0.0) <= 0.0);
        let step_dmg = self.step_damage_acc;
        let step_charlie = self.step_charlie_hits_acc;
        let done =
            combat_victory || !self.auth_player.alive || self.step_count >= self.max_episode_steps;
        if done {
            let next_seed = if let Some(s) = next_seed_override {
                s
            } else {
                self.episode_seq = self.episode_seq.wrapping_add(1);
                self.base_seed
                    .wrapping_add(self.env_index as u64)
                    .wrapping_add(self.episode_seq.wrapping_mul(0x9E37_79B9_7F4A_7C15))
            };
            self.reset(next_seed);
        }
        self.last_step_damage = step_dmg;
        self.last_step_charlie_hits = step_charlie;
        (reward, done)
    }

    fn write_priv(&self, dst: &mut [f32]) {
        let player = &self.auth_player;
        let mut global = PrivGlobal {
            charlie_elapsed: self.charlie_timer_ticks as f32 / 30.0,
            charlie_target: CHARLIE_DARK_STRIKE_TICKS as f32 / 30.0,
            hp_frac: fraction(player.hp, player.hp_max),
            hunger_frac: fraction(player.hunger, player.hunger_max),
            sanity_frac: fraction(player.sanity, player.sanity_max),
            rtt_ms: self.rpc_queue.config().rtt_mean_ms,
            pending: self.rpc_queue.pending_len(),
            remaining_frac: fraction(
                self.max_episode_steps.saturating_sub(self.step_count) as f32,
                self.max_episode_steps as f32,
            ),
            attack_cd: self.player_attack_cd_ticks as f32 / 30.0,
            impact: self.player_attack_impact_ticks as f32 / 30.0,
            ..PrivGlobal::default()
        };
        let visible = &self.delivered_view.entities;
        let mut hp = 0.0;
        let mut max_hp = 0.0;
        let urgent = |e: &AuthEntity| {
            !e.player_dropped
                && e.snap.is_inventoryitem
                && matches!(
                    e.snap.prefab.as_str(),
                    "twigs" | "cutgrass" | "meat" | "pigskin" | "lightbulb"
                )
        };
        for entity in &self.auth_entities {
            global.urgent_loot += usize::from(urgent(entity));
            if !entity.is_mob {
                continue;
            }
            let current = entity.hp.unwrap_or_default();
            hp += current;
            max_hp += entity.max_hp;
            if current > 0.0 && !visible.iter().any(|e| e.guid == entity.snap.guid) {
                let distance = (player.x - entity.snap.x).hypot(player.z - entity.snap.z);
                if global.offscreen_count == 0 || distance < global.offscreen_nearest {
                    global.offscreen_nearest = distance;
                }
                global.offscreen_count += 1;
            }
        }
        global.hostile_hp_frac = fraction(hp, max_hp);
        global.write(dst);
        for (slot, snap) in visible.iter().enumerate() {
            let Some(e) = self.auth_entities.iter().find(|e| e.snap.guid == snap.guid) else {
                continue;
            };
            PrivEntity {
                hp: e.hp.unwrap_or_default(),
                max_hp: e.max_hp,
                attack_cd: e.attack_cd_ticks as f32 / 30.0,
                windup: e.attack_telegraph_ticks as f32 / 30.0,
                fuel: e.fuel_pct.unwrap_or_default(),
                armor_dr: e.pickup_item.as_ref().map_or(0.0, |item| item.armor_absorb),
                targets_player: e.snap.is_aggroed,
                brain_state: if e.snap.attacking {
                    1.0
                } else if e.snap.is_aggroed {
                    0.5
                } else {
                    0.0
                },
                goal: (e.is_mob && player.task.mode == TaskMode::FightClear) || urgent(e),
                ..PrivEntity::default()
            }
            .write(dst, slot);
        }
    }

    fn write_encoded(&self, obs_slice: &mut [f32], id_slice: &mut [u32], mask_slice: &mut [u8]) {
        encode_native_v1_into(&self.delivered_view, obs_slice, id_slice, mask_slice)
            .expect("pool flat buffer slices always match exact dst_native_v1 dimensions");
    }
}

fn try_alloc_zeroed<T: Clone>(count: usize, zero: T, label: &str) -> Result<Vec<T>, RlError> {
    let mut v = Vec::new();
    v.try_reserve_exact(count)
        .map_err(|e| RlError::Pool(format!("failed allocating {label} ({count} elems): {e}")))?;
    v.resize(count, zero);
    Ok(v)
}

/// Multi-threaded vectorized pool of isolated zero-cheat `dst_native_v1` RL environments.
pub struct SimPool {
    cfg: SimPoolConfig,
    envs: Vec<WorkerEnv>,
    obs_buf: Vec<f32>,
    id_buf: Vec<u32>,
    mask_buf: Vec<u8>,
    priv_buf: Vec<f32>,
    step_damage_buf: Vec<f32>,
    step_charlie_hits_buf: Vec<u32>,
}

impl SimPool {
    pub fn new(cfg: SimPoolConfig) -> Result<Self, RlError> {
        Self::with_priv_obs(cfg, false)
    }

    pub fn with_priv_obs(cfg: SimPoolConfig, enable: bool) -> Result<Self, RlError> {
        if cfg.num_envs == 0 || cfg.num_envs > MAX_POOL_ENVS {
            return Err(RlError::Pool(format!(
                "num_envs {} out of supported range 1..={MAX_POOL_ENVS}",
                cfg.num_envs
            )));
        }

        let obs_elems = cfg
            .num_envs
            .checked_mul(NATIVE_V1_FLAT_OBS_DIM)
            .ok_or_else(|| RlError::Pool("obs buffer length overflow".to_string()))?;
        let id_elems = cfg
            .num_envs
            .checked_mul(NATIVE_V1_FLAT_ID_DIM)
            .ok_or_else(|| RlError::Pool("id buffer length overflow".to_string()))?;
        let mask_elems = cfg
            .num_envs
            .checked_mul(NATIVE_V1_FLAT_MASK_DIM)
            .ok_or_else(|| RlError::Pool("mask buffer length overflow".to_string()))?;

        let obs_bytes = obs_elems
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| RlError::Pool("obs byte size overflow".to_string()))?;
        let id_bytes = id_elems
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(|| RlError::Pool("id byte size overflow".to_string()))?;
        let priv_elems = if enable { cfg.num_envs * PRIV_DIM } else { 0 };
        let total_bytes = obs_bytes
            .checked_add(id_bytes)
            .and_then(|b| b.checked_add(mask_elems))
            .and_then(|b| b.checked_add(priv_elems * std::mem::size_of::<f32>()))
            .ok_or_else(|| RlError::Pool("total pool byte size overflow".to_string()))?;
        if total_bytes > MAX_POOL_BUFFER_BYTES {
            return Err(RlError::Pool(format!(
                "pool buffer requirement {total_bytes} bytes exceeds limit {MAX_POOL_BUFFER_BYTES}"
            )));
        }

        let obs_buf = try_alloc_zeroed(obs_elems, 0.0f32, "obs_buf")?;
        let id_buf = try_alloc_zeroed(id_elems, 0u32, "id_buf")?;
        let mask_buf = try_alloc_zeroed(mask_elems, 0u8, "mask_buf")?;

        let mut envs = Vec::new();
        envs.try_reserve_exact(cfg.num_envs)
            .map_err(|e| RlError::Pool(format!("failed reserving worker envs: {e}")))?;
        for i in 0..cfg.num_envs {
            envs.push(WorkerEnv::new(
                i,
                cfg.scenario,
                cfg.base_seed,
                cfg.ticks_per_step,
                cfg.max_episode_steps,
                cfg.latency,
            ));
        }

        let mut pool = Self {
            obs_buf,
            id_buf,
            mask_buf,
            priv_buf: try_alloc_zeroed(priv_elems, 0.0f32, "priv_buf")?,
            step_damage_buf: try_alloc_zeroed(cfg.num_envs, 0.0f32, "step_damage_buf")?,
            step_charlie_hits_buf: try_alloc_zeroed(
                cfg.num_envs,
                0u32,
                "step_charlie_hits_buf",
            )?,
            cfg,
            envs,
        };
        pool.refresh_buffers();
        Ok(pool)
    }

    pub fn num_envs(&self) -> usize {
        self.cfg.num_envs
    }

    pub fn scenario(&self) -> PoolScenario {
        self.cfg.scenario
    }

    pub const fn obs_dim(&self) -> usize {
        NATIVE_V1_FLAT_OBS_DIM
    }

    pub const fn id_dim(&self) -> usize {
        NATIVE_V1_FLAT_ID_DIM
    }

    pub const fn mask_dim(&self) -> usize {
        NATIVE_V1_FLAT_MASK_DIM
    }

    pub fn obs_flat(&self) -> &[f32] {
        &self.obs_buf
    }

    pub fn id_flat(&self) -> &[u32] {
        &self.id_buf
    }

    pub fn mask_flat(&self) -> &[u8] {
        &self.mask_buf
    }

    pub fn priv_flat(&self) -> Option<&[f32]> {
        (!self.priv_buf.is_empty()).then_some(&self.priv_buf)
    }

    pub fn step_damage(&self) -> &[f32] {
        &self.step_damage_buf
    }

    pub fn step_charlie_hits(&self) -> &[u32] {
        &self.step_charlie_hits_buf
    }

    pub fn obs_ptr(&self) -> *const f32 {
        self.obs_buf.as_ptr()
    }

    pub fn id_ptr(&self) -> *const u32 {
        self.id_buf.as_ptr()
    }

    pub fn mask_ptr(&self) -> *const u8 {
        self.mask_buf.as_ptr()
    }

    pub fn env_view(&self, idx: usize) -> Option<&ZeroCheatView> {
        self.envs.get(idx).map(|e| &e.delivered_view)
    }

    pub fn eval_player_pos(&self, idx: usize) -> Option<(f32, f32)> {
        self.envs
            .get(idx)
            .map(|e| (e.auth_player.x, e.auth_player.z))
    }

    pub fn eval_player_hp(&self, idx: usize) -> Option<f32> {
        self.envs.get(idx).map(|e| e.auth_player.hp)
    }

    pub fn eval_player_hunger(&self, idx: usize) -> Option<f32> {
        self.envs.get(idx).map(|e| e.auth_player.hunger)
    }

    pub fn eval_alive_mob_count(&self, idx: usize) -> Option<usize> {
        self.envs.get(idx).map(|e| {
            e.auth_entities
                .iter()
                .filter(|m| m.is_mob && m.hp.unwrap_or(0.0) > 0.0)
                .count()
        })
    }

    pub fn reset(&mut self, mask: Option<&[u8]>, seeds: Option<&[u64]>) -> Result<(), RlError> {
        let n = self.cfg.num_envs;
        if let Some(m) = mask {
            if m.len() != n {
                return Err(RlError::Pool(format!(
                    "reset mask len {} != num_envs {n}",
                    m.len()
                )));
            }
        }
        if let Some(s) = seeds {
            if s.len() != n {
                return Err(RlError::Pool(format!(
                    "reset seeds len {} != num_envs {n}",
                    s.len()
                )));
            }
        }
        let base_seed = self.cfg.base_seed;
        self.envs
            .par_iter_mut()
            .zip(self.obs_buf.par_chunks_exact_mut(NATIVE_V1_FLAT_OBS_DIM))
            .zip(self.id_buf.par_chunks_exact_mut(NATIVE_V1_FLAT_ID_DIM))
            .zip(self.mask_buf.par_chunks_exact_mut(NATIVE_V1_FLAT_MASK_DIM))
            .zip(self.step_damage_buf.par_iter_mut())
            .zip(self.step_charlie_hits_buf.par_iter_mut())
            .enumerate()
            .for_each(|(i, (((((env, obs), ids), mask_row), dmg), ch))| {
                let do_reset = mask.map(|m| m[i] != 0).unwrap_or(true);
                if do_reset {
                    let s = seeds.map(|arr| arr[i]).unwrap_or_else(|| {
                        env.episode_seq = env.episode_seq.wrapping_add(1);
                        base_seed
                            .wrapping_add(i as u64)
                            .wrapping_add(env.episode_seq.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    });
                    env.reset(s);
                    *dmg = 0.0;
                    *ch = 0;
                    env.write_encoded(obs, ids, mask_row);
                }
            });
        self.refresh_priv();
        Ok(())
    }

    fn validate_and_plan_rpcs(
        &self,
        actions: &[NativeAction],
    ) -> Result<Vec<Vec<ClientRpc>>, RlError> {
        let n = self.cfg.num_envs;
        let mut planned = Vec::with_capacity(n);
        for i in 0..n {
            let rpcs = translate_native_action(&actions[i], &self.envs[i].delivered_view)?;
            planned.push(rpcs);
        }
        Ok(planned)
    }

    pub fn step(
        &mut self,
        actions: &[NativeAction],
        rewards_out: &mut [f32],
        dones_out: &mut [u8],
    ) -> Result<(), RlError> {
        let n = self.cfg.num_envs;
        if actions.len() != n || rewards_out.len() != n || dones_out.len() != n {
            return Err(RlError::Pool(format!(
                "action/output slices must all have length num_envs ({n})"
            )));
        }

        let planned_rpcs = self.validate_and_plan_rpcs(actions)?;

        self.envs
            .par_iter_mut()
            .zip(planned_rpcs.into_par_iter())
            .zip(self.obs_buf.par_chunks_exact_mut(NATIVE_V1_FLAT_OBS_DIM))
            .zip(self.id_buf.par_chunks_exact_mut(NATIVE_V1_FLAT_ID_DIM))
            .zip(self.mask_buf.par_chunks_exact_mut(NATIVE_V1_FLAT_MASK_DIM))
            .zip(rewards_out.par_iter_mut())
            .zip(dones_out.par_iter_mut())
            .zip(self.step_damage_buf.par_iter_mut())
            .zip(self.step_charlie_hits_buf.par_iter_mut())
            .for_each(
                |((((((((env, rpcs), obs), ids), mask_row), rew), done), dmg), ch)| {
                    let (r, d) = env.step_with_rpcs(rpcs);
                    *rew = r;
                    *done = u8::from(d);
                    *dmg = env.last_step_damage;
                    *ch = env.last_step_charlie_hits;
                    env.write_encoded(obs, ids, mask_row);
                },
            );
        self.refresh_priv();

        Ok(())
    }

    pub fn step_into_uninit(
        &mut self,
        actions: &[NativeAction],
        rewards_out: &mut [MaybeUninit<f32>],
        dones_out: &mut [MaybeUninit<u8>],
    ) -> Result<(), RlError> {
        self.step_with_next_seeds_into_uninit(actions, None, rewards_out, dones_out)
    }

    pub fn step_with_next_seeds_into_uninit(
        &mut self,
        actions: &[NativeAction],
        next_seeds: Option<&[u64]>,
        rewards_out: &mut [MaybeUninit<f32>],
        dones_out: &mut [MaybeUninit<u8>],
    ) -> Result<(), RlError> {
        let n = self.cfg.num_envs;
        if actions.len() != n
            || rewards_out.len() != n
            || dones_out.len() != n
            || next_seeds.is_some_and(|s| s.len() != n)
        {
            return Err(RlError::Pool(format!(
                "action/output slices must all have length num_envs ({n})"
            )));
        }

        let planned_rpcs = self.validate_and_plan_rpcs(actions)?;

        self.envs
            .par_iter_mut()
            .enumerate()
            .zip(planned_rpcs.into_par_iter())
            .zip(self.obs_buf.par_chunks_exact_mut(NATIVE_V1_FLAT_OBS_DIM))
            .zip(self.id_buf.par_chunks_exact_mut(NATIVE_V1_FLAT_ID_DIM))
            .zip(self.mask_buf.par_chunks_exact_mut(NATIVE_V1_FLAT_MASK_DIM))
            .zip(rewards_out.par_iter_mut())
            .zip(dones_out.par_iter_mut())
            .zip(self.step_damage_buf.par_iter_mut())
            .zip(self.step_charlie_hits_buf.par_iter_mut())
            .for_each(
                |(((((((((idx, env), rpcs), obs), ids), mask_row), rew), done), dmg), ch)| {
                    let seed = next_seeds.map(|s| s[idx]);
                    let (r, d) = env.step_with_rpcs_and_next_seed(rpcs, seed);
                    rew.write(r);
                    done.write(u8::from(d));
                    *dmg = env.last_step_damage;
                    *ch = env.last_step_charlie_hits;
                    env.write_encoded(obs, ids, mask_row);
                },
            );
        self.refresh_priv();

        Ok(())
    }

    pub fn step_masked_into_uninit(
        &mut self,
        actions: &[NativeAction],
        active_mask: &[u8],
        rewards_out: &mut [MaybeUninit<f32>],
        dones_out: &mut [MaybeUninit<u8>],
    ) -> Result<(), RlError> {
        let n = self.cfg.num_envs;
        if actions.len() != n
            || active_mask.len() != n
            || rewards_out.len() != n
            || dones_out.len() != n
        {
            return Err(RlError::Pool(format!(
                "action/mask/output slices must all have length num_envs ({n})"
            )));
        }
        if active_mask.iter().any(|&m| m > 1) {
            return Err(RlError::InvalidArg("active_mask must be binary".into()));
        }

        let mut planned_rpcs: Vec<Option<Vec<ClientRpc>>> = Vec::with_capacity(n);
        for (idx, ((env, &act), &active)) in self
            .envs
            .iter()
            .zip(actions.iter())
            .zip(active_mask.iter())
            .enumerate()
        {
            if active == 0 {
                planned_rpcs.push(None);
            } else {
                let rpcs = translate_native_action(&act, &env.delivered_view).map_err(|e| {
                    RlError::InvalidArg(format!("env {idx}: illegal native action {act:?}: {e}"))
                })?;
                planned_rpcs.push(Some(rpcs));
            }
        }

        self.envs
            .par_iter_mut()
            .zip(planned_rpcs.into_par_iter())
            .zip(self.obs_buf.par_chunks_exact_mut(NATIVE_V1_FLAT_OBS_DIM))
            .zip(self.id_buf.par_chunks_exact_mut(NATIVE_V1_FLAT_ID_DIM))
            .zip(self.mask_buf.par_chunks_exact_mut(NATIVE_V1_FLAT_MASK_DIM))
            .zip(rewards_out.par_iter_mut())
            .zip(dones_out.par_iter_mut())
            .zip(self.step_damage_buf.par_iter_mut())
            .zip(self.step_charlie_hits_buf.par_iter_mut())
            .for_each(
                |((((((((env, rpcs), obs), ids), mask_row), rew), done), dmg), ch)| {
                    if let Some(rpcs) = rpcs {
                        let (r, d) = env.step_with_rpcs(rpcs);
                        rew.write(r);
                        done.write(u8::from(d));
                        *dmg = env.last_step_damage;
                        *ch = env.last_step_charlie_hits;
                        env.write_encoded(obs, ids, mask_row);
                    } else {
                        rew.write(0.0);
                        done.write(0);
                        *dmg = 0.0;
                        *ch = 0;
                    }
                },
            );
        self.refresh_priv();

        Ok(())
    }

    fn refresh_priv(&mut self) {
        if !self.priv_buf.is_empty() {
            self.envs
                .par_iter()
                .zip(self.priv_buf.par_chunks_exact_mut(PRIV_DIM))
                .for_each(|(env, dst)| env.write_priv(dst));
        }
    }

    fn refresh_buffers(&mut self) {
        self.envs
            .par_iter()
            .zip(self.obs_buf.par_chunks_exact_mut(NATIVE_V1_FLAT_OBS_DIM))
            .zip(self.id_buf.par_chunks_exact_mut(NATIVE_V1_FLAT_ID_DIM))
            .zip(self.mask_buf.par_chunks_exact_mut(NATIVE_V1_FLAT_MASK_DIM))
            .for_each(|(((env, obs), ids), mask_row)| {
                env.write_encoded(obs, ids, mask_row);
            });
        self.refresh_priv();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zero_cheat::NATIVE_V1_LIGHT_CUTOFF;

    #[test]
    fn f009_player_attack_timeline_8_frame_impact_13_frame_state_no_busy_and_walk_cancel() {
        let mut env = WorkerEnv::new(
            0,
            PoolScenario::SpiderCombat,
            42,
            1,
            200,
            LatencyConfig::headless_zero(),
        );
        // Move spider adjacent to Wilson at (1.5, 0) for immediate melee range.
        env.auth_entities[0].snap.x = 1.5;
        env.auth_entities[0].snap.z = 0.0;
        let sp_guid = env.auth_entities[0].snap.guid;
        let mut rew = 0.0f32;

        // Dispatch 4 ATTACK RPCs on tick 0 -> ONLY the 1st starts the Build 768999 normal weapon
        // attack timeline (cd=12, impact=8, state=13, attacking=true, busy=false)!
        for _ in 0..4 {
            env.apply_rpc(
                ClientRpc::LeftClick {
                    action: "ATTACK".to_owned(),
                    x: 1.5,
                    z: 0.0,
                    target: Some(sp_guid),
                },
                &mut rew,
            );
        }
        assert!(env.auth_player.attacking && !env.auth_player.busy);
        assert_eq!(env.player_attack_cd_ticks, WILSON_ATTACK_PERIOD_TICKS);
        assert_eq!(env.player_attack_impact_ticks, WILSON_ATTACK_IMPACT_TICKS);
        assert_eq!(env.player_attack_state_ticks, WILSON_ATTACK_STATE_TICKS);
        assert_eq!(env.auth_entities[0].hp, Some(100.0));

        // Ticks 1..=7: NO damage yet; Wilson stays `attacking == true && busy == false`!
        for t in 1..=7 {
            env.advance_combat_and_survival_tick(&mut rew);
            assert_eq!(
                env.auth_entities[0].hp,
                Some(100.0),
                "F-009: no weapon damage before frame 8 (tick {t})"
            );
            assert!(
                env.auth_player.attacking && !env.auth_player.busy,
                "F-009: tick {t} must have attacking=true and busy=false"
            );
        }

        // Tick 8: exact ONE 27.2-dmg impact resolves; `attack` state continues (`attacking=true, busy=false`)!
        env.advance_combat_and_survival_tick(&mut rew);
        let hp_after_1 = env.auth_entities[0].hp.unwrap();
        assert!((hp_after_1 - (100.0 - 27.2)).abs() < 1e-4);
        assert!(env.auth_player.attacking && !env.auth_player.busy);
        assert_eq!(env.player_attack_cd_ticks, 4);
        assert_eq!(env.player_attack_state_ticks, 5);

        // Ticks 9..=12: `attack` state still active (`ontimeout` at 13 frames); follow-up ATTACK ignored!
        for t in 9..=12 {
            env.apply_rpc(
                ClientRpc::LeftClick {
                    action: "ATTACK".to_owned(),
                    x: 1.5,
                    z: 0.0,
                    target: Some(sp_guid),
                },
                &mut rew,
            );
            assert_eq!(env.player_attack_impact_ticks, 0);
            env.advance_combat_and_survival_tick(&mut rew);
            assert!(
                env.auth_player.attacking && !env.auth_player.busy,
                "F-009: tick {t} must remain in 13-frame attack state"
            );
        }

        // Tick 13: `attack` state timeout expires (`attacking=false`), cooldown is 0 -> next ATTACK accepted!
        env.advance_combat_and_survival_tick(&mut rew);
        assert!(!env.auth_player.attacking && !env.auth_player.busy);
        assert_eq!(env.player_attack_cd_ticks, 0);
        assert_eq!(env.player_attack_state_ticks, 0);
        env.apply_rpc(
            ClientRpc::LeftClick {
                action: "ATTACK".to_owned(),
                x: 1.5,
                z: 0.0,
                target: Some(sp_guid),
            },
            &mut rew,
        );
        assert!(env.auth_player.attacking && !env.auth_player.busy);
        assert_eq!(env.player_attack_impact_ticks, WILSON_ATTACK_IMPACT_TICKS);

        // Walk-cancel regression: start fresh swing, walk-cancel at tick 4 -> aborts impact WITHOUT
        // resetting the 12-tick combat cooldown!
        let mut cancel_env = WorkerEnv::new(
            0,
            PoolScenario::SpiderCombat,
            42,
            1,
            200,
            LatencyConfig::headless_zero(),
        );
        cancel_env.auth_entities[0].snap.x = 1.5;
        cancel_env.auth_entities[0].snap.z = 0.0;
        let cancel_sp = cancel_env.auth_entities[0].snap.guid;
        let mut crew = 0.0f32;
        cancel_env.apply_rpc(
            ClientRpc::LeftClick {
                action: "ATTACK".to_owned(),
                x: 1.5,
                z: 0.0,
                target: Some(cancel_sp),
            },
            &mut crew,
        );
        for _ in 0..4 {
            cancel_env.advance_combat_and_survival_tick(&mut crew);
        }
        assert_eq!(cancel_env.player_attack_cd_ticks, 8);
        assert_eq!(cancel_env.auth_entities[0].hp, Some(100.0));

        // Walk-cancel at tick 4: clears `attacking` & pending impact, preserves `cd == 8`!
        cancel_env.apply_rpc(ClientRpc::DirectWalking { dx: 1.0, dz: 0.0 }, &mut crew);
        assert!(!cancel_env.auth_player.attacking && !cancel_env.auth_player.busy);
        assert_eq!(cancel_env.player_attack_impact_ticks, 0);
        assert_eq!(cancel_env.player_attack_state_ticks, 0);
        assert_eq!(
            cancel_env.player_attack_cd_ticks, 8,
            "F-009: walk-cancel must NOT reset the 12-tick combat cooldown"
        );

        // Immediate follow-up ATTACK during remaining 8-tick cooldown MUST be rejected!
        cancel_env.apply_rpc(
            ClientRpc::LeftClick {
                action: "ATTACK".to_owned(),
                x: 1.5,
                z: 0.0,
                target: Some(cancel_sp),
            },
            &mut crew,
        );
        assert!(!cancel_env.auth_player.attacking && cancel_env.player_attack_impact_ticks == 0);

        // Advance 4 more ticks (through former impact tick 8): HP stays 100.0!
        for _ in 0..4 {
            cancel_env.advance_combat_and_survival_tick(&mut crew);
        }
        assert_eq!(
            cancel_env.auth_entities[0].hp,
            Some(100.0),
            "F-009: walk-canceled swing at tick 4 must deal 0 damage at tick 8"
        );
        assert_eq!(cancel_env.player_attack_cd_ticks, 4);

        // Advance remaining 4 cooldown ticks -> cooldown reaches 0 -> next ATTACK now accepted!
        for _ in 0..4 {
            cancel_env.advance_combat_and_survival_tick(&mut crew);
        }
        assert_eq!(cancel_env.player_attack_cd_ticks, 0);
        cancel_env.apply_rpc(
            ClientRpc::LeftClick {
                action: "ATTACK".to_owned(),
                x: 1.5,
                z: 0.0,
                target: Some(cancel_sp),
            },
            &mut crew,
        );
        assert!(cancel_env.auth_player.attacking && !cancel_env.auth_player.busy);
        assert_eq!(cancel_env.player_attack_impact_ticks, WILSON_ATTACK_IMPACT_TICKS);
    }

    #[test]
    fn f009_stationary_equip_unequip_and_drop_cancel_attack_swing_preserving_cooldown() {
        enum Interruption {
            UnequipHands,
            ReplaceWeaponEquip,
            DropEquippedHands,
        }

        for (label, kind) in [
            ("stationary UNEQUIP slot 0", Interruption::UnequipHands),
            ("stationary EQUIP weapon replacement", Interruption::ReplaceWeaponEquip),
            ("stationary INV_DROP equipped slot 0", Interruption::DropEquippedHands),
        ] {
            let mut env = WorkerEnv::new(
                0,
                PoolScenario::SpiderCombat,
                42,
                1,
                200,
                LatencyConfig::headless_zero(),
            );
            env.auth_entities[0].snap.x = 1.5;
            env.auth_entities[0].snap.z = 0.0;
            env.auth_entities[0].attack_cd_ticks = 999; // isolate Wilson's swing & reward cleanly
            let sp_guid = env.auth_entities[0].snap.guid;
            let axe_guid = env.auth_inv[0].as_ref().unwrap().guid;

            let spare_spear_guid = env.alloc_guid();
            let mut spear = mk_inv_slot(spare_spear_guid, InvSlotKind::Main, "spear");
            spear.is_equippable = true;
            spear.equip_slot = EquipSlotKind::Hands;
            spear.weapon_dmg = 34.0;
            spear.weapon_range = 2.0;
            refresh_inv_actions(&mut spear, 6);
            env.auth_inv[6] = Some(spear);

            let mut rew = 0.0f32;
            env.apply_rpc(
                ClientRpc::LeftClick {
                    action: "ATTACK".to_owned(),
                    x: 1.5,
                    z: 0.0,
                    target: Some(sp_guid),
                },
                &mut rew,
            );
            assert!(env.auth_player.attacking && !env.auth_player.busy);
            for _ in 0..2 {
                env.advance_combat_and_survival_tick(&mut rew);
            }
            assert_eq!(env.player_attack_cd_ticks, 10, "{label}: expected cd=10 at tick 2");
            assert_eq!(env.auth_entities[0].hp, Some(100.0));

            // Interrupt stationary swing at tick 2 (strictly before tick-8 impact)!
            match kind {
                Interruption::UnequipHands => {
                    env.apply_rpc(
                        ClientRpc::UseItemFromInvTile {
                            action: "UNEQUIP".to_owned(),
                            item_guid: axe_guid,
                        },
                        &mut rew,
                    );
                    assert!(env.auth_inv[0].is_none());
                }
                Interruption::ReplaceWeaponEquip => {
                    env.apply_rpc(
                        ClientRpc::UseItemFromInvTile {
                            action: "EQUIP".to_owned(),
                            item_guid: spare_spear_guid,
                        },
                        &mut rew,
                    );
                    assert_eq!(
                        env.auth_inv[0].as_ref().map(|s| s.guid),
                        Some(spare_spear_guid)
                    );
                }
                Interruption::DropEquippedHands => {
                    env.apply_rpc(
                        ClientRpc::DropItemFromInvTile {
                            item_guid: axe_guid,
                            single: false,
                        },
                        &mut rew,
                    );
                    assert!(env.auth_inv[0].is_none());
                }
            }
            assert!(
                !env.auth_player.attacking && !env.auth_player.busy,
                "F-009 ({label}): equip/unequip/drop must exit attack state immediately"
            );
            assert_eq!(env.player_attack_impact_ticks, 0);
            assert_eq!(env.player_attack_state_ticks, 0);
            assert_eq!(
                env.player_attack_cd_ticks, 10,
                "F-009 ({label}): interruption must preserve remaining 12-tick combat cooldown"
            );

            // Follow-up ATTACK during remaining cooldown MUST be rejected!
            env.apply_rpc(
                ClientRpc::LeftClick {
                    action: "ATTACK".to_owned(),
                    x: 1.5,
                    z: 0.0,
                    target: Some(sp_guid),
                },
                &mut rew,
            );
            assert!(!env.auth_player.attacking && env.player_attack_impact_ticks == 0);

            // Advance remaining 10 ticks (strictly past former tick-8 impact!): 0 dmg, 0 reward!
            for _ in 0..10 {
                env.advance_combat_and_survival_tick(&mut rew);
            }
            assert_eq!(
                env.auth_entities[0].hp,
                Some(100.0),
                "F-009 ({label}): canceled swing must deal 0 damage at tick 8+"
            );
            assert_eq!(rew, 0.0, "F-009 ({label}): canceled swing must yield 0.0 combat reward");
            assert_eq!(env.player_attack_cd_ticks, 0);

            // After 12-tick cooldown finishes, a fresh ATTACK is accepted cleanly!
            env.apply_rpc(
                ClientRpc::LeftClick {
                    action: "ATTACK".to_owned(),
                    x: 1.5,
                    z: 0.0,
                    target: Some(sp_guid),
                },
                &mut rew,
            );
            assert!(env.auth_player.attacking && !env.auth_player.busy);
            assert_eq!(env.player_attack_impact_ticks, WILSON_ATTACK_IMPACT_TICKS);
        }
    }

    #[test]
    fn f009_nonlethal_armor_break_cancels_active_attack_preserving_cooldown() {
        // Test BOTH head (`footballhat` in AncientGuardian) and body (`armorwood` in SpiderCombat)
        // nonlethal armor destruction at tick 2 before tick-8 impact!
        for (label, scenario, armor_slot, raw_hit, expected_hp_after) in [
            (
                "AncientGuardian footballhat break",
                PoolScenario::AncientGuardian,
                1usize,
                100.0f32,
                130.0f32,
            ),
            (
                "SpiderCombat armorwood break",
                PoolScenario::SpiderCombat,
                2usize,
                20.0f32,
                146.0f32,
            ),
        ] {
            let mut env = WorkerEnv::new(
                0,
                scenario,
                42,
                1,
                200,
                LatencyConfig::headless_zero(),
            );
            // For body-only test, remove head armor so full 80% wear breaks slot 2 cleanly.
            if armor_slot == 2 {
                env.auth_inv[1] = None;
            }
            // Set equipped armor nearly depleted so the single nonlethal hit breaks it cleanly.
            env.auth_inv[armor_slot].as_mut().unwrap().pct = 0.04;
            let mob_idx = env
                .auth_entities
                .iter()
                .position(|e| e.is_mob)
                .expect("scenario has combat mob");
            env.auth_entities[mob_idx].snap.x = 2.0;
            env.auth_entities[mob_idx].snap.z = 0.0;
            env.auth_entities[mob_idx].attack_cd_ticks = 999; // isolate scheduled hit
            let mob_guid = env.auth_entities[mob_idx].snap.guid;
            let mob_hp_start = env.auth_entities[mob_idx].hp.unwrap();

            let mut combat_rew = 0.0f32;
            env.apply_rpc(
                ClientRpc::LeftClick {
                    action: "ATTACK".to_owned(),
                    x: 2.0,
                    z: 0.0,
                    target: Some(mob_guid),
                },
                &mut combat_rew,
            );
            assert!(env.auth_player.attacking && !env.auth_player.busy);
            for _ in 0..2 {
                env.advance_combat_and_survival_tick(&mut combat_rew);
            }
            assert_eq!(env.player_attack_cd_ticks, 10, "{label}: cd=10 at tick 2");
            assert_eq!(env.auth_entities[mob_idx].hp, Some(mob_hp_start));

            // Nonlethal enemy hit breaks equipped armor at tick 2 -> cancels active swing!
            let mut hit_rew = 0.0f32;
            env.apply_damage_to_player(raw_hit, &mut hit_rew);
            assert!(
                env.auth_inv[armor_slot].is_none(),
                "F-009 ({label}): equipped armor slot {armor_slot} must break and clear to None"
            );
            assert!(
                env.auth_player.alive && (env.auth_player.hp - expected_hp_after).abs() < 1e-3,
                "F-009 ({label}): hit must be nonlethal (expected hp {expected_hp_after}, got {})",
                env.auth_player.hp
            );
            assert!(
                !env.auth_player.attacking && !env.auth_player.busy,
                "F-009 ({label}): nonlethal armor break must exit attack state immediately"
            );
            assert_eq!(env.player_attack_impact_ticks, 0);
            assert_eq!(env.player_attack_state_ticks, 0);
            assert_eq!(
                env.player_attack_cd_ticks, 10,
                "F-009 ({label}): nonlethal armor break must preserve 12-tick combat cooldown"
            );

            // Follow-up ATTACK during remaining cooldown MUST be rejected!
            env.apply_rpc(
                ClientRpc::LeftClick {
                    action: "ATTACK".to_owned(),
                    x: 2.0,
                    z: 0.0,
                    target: Some(mob_guid),
                },
                &mut combat_rew,
            );
            assert!(!env.auth_player.attacking && env.player_attack_impact_ticks == 0);

            // Advance remaining 10 ticks (strictly past tick 8!): 0 mob damage, 0 combat reward!
            for _ in 0..10 {
                env.advance_combat_and_survival_tick(&mut combat_rew);
            }
            assert_eq!(
                env.auth_entities[mob_idx].hp,
                Some(mob_hp_start),
                "F-009 ({label}): broken-armor canceled swing must deal 0 damage at tick 8+"
            );
            assert_eq!(
                combat_rew, 0.0,
                "F-009 ({label}): broken-armor canceled swing must yield 0.0 combat reward"
            );
            assert_eq!(env.player_attack_cd_ticks, 0);

            // Once 12-tick cooldown finishes, a fresh ATTACK succeeds cleanly!
            env.apply_rpc(
                ClientRpc::LeftClick {
                    action: "ATTACK".to_owned(),
                    x: 2.0,
                    z: 0.0,
                    target: Some(mob_guid),
                },
                &mut combat_rew,
            );
            assert!(env.auth_player.attacking && !env.auth_player.busy);
            assert_eq!(env.player_attack_impact_ticks, WILSON_ATTACK_IMPACT_TICKS);
        }
    }

    #[test]
    fn f007_queued_craft_suppressed_while_in_flight_zero_and_nonzero_obs_delay() {
        use crate::latency::NativeVerb;
        use crate::zero_cheat::validate_native_masks;

        for obs_delay_ticks in [0u32, 2u32] {
            let mut env = WorkerEnv::new(
                0,
                PoolScenario::OverworldSurvival,
                42,
                2,
                200,
                LatencyConfig {
                    rtt_mean_ms: 180.0, // 5 ticks in-flight RPC latency at 30 Hz
                    rtt_jitter_ms: 0.0,
                    obs_delay_ticks,
                },
            );
            // Provide ingredients for 2 torches (4 twigs + 4 cutgrass) so craft can recover after
            // torch #1 finishes crafting!
            env.auth_inv[3].as_mut().unwrap().count = 4;
            env.auth_inv[4].as_mut().unwrap().count = 4;
            let init_view = env.project_live_view();
            env.obs_ring.clear();
            env.obs_ring.push(0, init_view.clone());
            env.delivered_view = init_view;

            assert!(env.delivered_view.recipes[0].can_build);
            assert_eq!(env.delivered_view.masks.craft_mask[0], 1);
            assert_eq!(
                env.delivered_view.masks.verb_mask[NativeVerb::Craft as usize],
                1
            );
            assert!(!env.delivered_view.player.busy);

            // Step 1 (ticks 0 -> 2): submit CRAFT torch (`MakeRecipeFromMenu` due at tick 5).
            let craft_act = NativeAction {
                move_dir: 0,
                verb: NativeVerb::Craft as u8,
                arg1: 0,
                arg2: 0,
            };
            let rpcs = translate_native_action(&craft_act, &env.delivered_view).unwrap();
            let (_r1, d1) = env.step_with_rpcs(rpcs);
            assert!(!d1);

            // At tick 2 (even when `obs_delay_ticks == 2` returns pre-send tick 0 from `ObsDelayRing`!),
            // client-local pending gate MUST suppress `rec.can_build`, `craft_mask`, and `verb_mask[Craft]`,
            // while keeping `player.busy == false`!
            assert!(
                env.rpc_queue.has_pending_inventory_rpc(),
                "F-007 (obs_delay={obs_delay_ticks}): craft RPC must still be in-flight at tick 2"
            );
            assert!(
                !env.delivered_view.recipes[0].can_build,
                "F-007 (obs_delay={obs_delay_ticks}): rec.can_build must be false while craft is in-flight"
            );
            assert_eq!(env.delivered_view.masks.craft_mask[0], 0);
            assert_eq!(
                env.delivered_view.masks.verb_mask[NativeVerb::Craft as usize],
                0
            );
            assert!(
                !env.delivered_view.player.busy,
                "F-007 (obs_delay={obs_delay_ticks}): player.busy must remain stategraph/entity busy only"
            );
            validate_native_masks(&env.delivered_view).unwrap();
            assert!(
                translate_native_action(&craft_act, &env.delivered_view).is_err(),
                "F-007 (obs_delay={obs_delay_ticks}): duplicate queued craft must be rejected while in-flight"
            );

            // Step 2 (ticks 2 -> 4): still in-flight (due at tick 5) -> still suppressed!
            let (_r2, d2) = env.step_with_rpcs(vec![]);
            assert!(!d2);
            assert!(!env.delivered_view.recipes[0].can_build);
            assert_eq!(env.delivered_view.masks.craft_mask[0], 0);
            assert_eq!(
                env.delivered_view.masks.verb_mask[NativeVerb::Craft as usize],
                0
            );

            // Step 3 (ticks 4 -> 6): craft executes at tick 5; Step 4 (ticks 6 -> 8): post-craft obs arrives!
            let (_r3, d3) = env.step_with_rpcs(vec![]);
            let (_r4, d4) = env.step_with_rpcs(vec![]);
            assert!(!d3 && !d4);
            assert!(!env.rpc_queue.has_pending_inventory_rpc());
            assert!(
                env.delivered_view
                    .inv
                    .iter()
                    .flatten()
                    .any(|s| s.prefab == "torch"),
                "F-007 (obs_delay={obs_delay_ticks}): delivered torch must appear after craft completes"
            );
            assert!(
                env.delivered_view.recipes[0].can_build
                    && env.delivered_view.masks.craft_mask[0] == 1
                    && env.delivered_view.masks.verb_mask[NativeVerb::Craft as usize] == 1,
                "F-007 (obs_delay={obs_delay_ticks}): craft availability must recover cleanly after delivery"
            );
            validate_native_masks(&env.delivered_view).unwrap();
        }
    }

    #[test]
    fn f061_delayed_world_refuel_rejected_when_target_turns_dark_and_visible_succeeds() {
        use crate::latency::NativeVerb;

        // 1. Negative case: AncientGuardian with `obs_delay_ticks = 2`: turn off ground lantern
        //    on step 1 (world becomes pitch dark immediately), then submit a stale world refuel
        //    from the 2-tick-delayed snapshot on step 2 -> MUST be rejected (unchanged fuel,
        //    unchanged bulb count, 0.0 reward)!
        let mut env_dark = WorkerEnv::new(
            0,
            PoolScenario::AncientGuardian,
            9,
            1,
            200,
            LatencyConfig {
                rtt_mean_ms: 0.0,
                rtt_jitter_ms: 0.0,
                obs_delay_ticks: 2,
            },
        );
        let gl_idx = env_dark
            .delivered_view
            .entities
            .iter()
            .position(|e| e.prefab == "lantern")
            .expect("ground lantern visible at tick 0") as u8;
        let bulb_slot = env_dark
            .delivered_view
            .inv
            .iter()
            .position(|o| o.as_ref().is_some_and(|s| s.prefab == "lightbulb"))
            .expect("lightbulb present in AncientGuardian") as u8;
        assert_eq!(env_dark.auth_inv[usize::from(bulb_slot)].as_ref().unwrap().count, 3);
        let gl_guid = env_dark.delivered_view.entities[usize::from(gl_idx)].guid;
        let fuel_before = env_dark
            .auth_entities
            .iter()
            .find(|e| e.snap.guid == gl_guid)
            .unwrap()
            .fuel_pct
            .unwrap();

        // Step 1: Turn off ground lantern -> world goes pitch dark immediately!
        let rpcs_off = translate_native_action(
            &NativeAction {
                move_dir: 0,
                verb: NativeVerb::WorldSecondary as u8,
                arg1: gl_idx,
                arg2: 0,
            },
            &env_dark.delivered_view,
        )
        .unwrap();
        let (_r1, d1) = env_dark.step_with_rpcs(rpcs_off);
        assert!(!d1);
        assert!(!env_dark.auth_player.in_light);

        // Stale delayed obs still advertises ground lantern & ADDFUEL at tick 1 (`obs_delay = 2`)!
        assert_eq!(
            env_dark.delivered_view.masks.inv_apply_world_mask
                [usize::from(bulb_slot) * NATIVE_V1_MAX_ENT_SLOTS + usize::from(gl_idx)],
            1
        );
        let rpcs_stale_refuel = translate_native_action(
            &NativeAction {
                move_dir: 0,
                verb: NativeVerb::InvApplyWorld as u8,
                arg1: bulb_slot,
                arg2: gl_idx,
            },
            &env_dark.delivered_view,
        )
        .unwrap();
        let (r_stale, d2) = env_dark.step_with_rpcs(rpcs_stale_refuel);
        assert!(!d2);
        assert_eq!(
            r_stale, 0.0,
            "F-061: stale world refuel on darkened ground lantern must yield 0.0 reward"
        );
        assert_eq!(
            env_dark.auth_inv[usize::from(bulb_slot)]
                .as_ref()
                .unwrap()
                .count,
            3,
            "F-061: rejected dark world refuel must NOT consume lightbulb"
        );
        let fuel_after_dark = env_dark
            .auth_entities
            .iter()
            .find(|e| e.snap.guid == gl_guid)
            .unwrap()
            .fuel_pct
            .unwrap();
        assert!(
            fuel_after_dark <= fuel_before + 1e-6,
            "F-061: rejected dark world refuel must NOT increase ground lantern fuel ({fuel_before} -> {fuel_after_dark})"
        );

        // 2. Positive control: identical scenario with visible lit ground lantern succeeds!
        let mut env_lit = WorkerEnv::new(
            0,
            PoolScenario::AncientGuardian,
            9,
            1,
            200,
            LatencyConfig {
                rtt_mean_ms: 0.0,
                rtt_jitter_ms: 0.0,
                obs_delay_ticks: 2,
            },
        );
        let gl_idx_lit = env_lit
            .delivered_view
            .entities
            .iter()
            .position(|e| e.prefab == "lantern")
            .unwrap() as u8;
        let gl_guid_lit = env_lit.delivered_view.entities[usize::from(gl_idx_lit)].guid;
        let rpcs_lit_refuel = translate_native_action(
            &NativeAction {
                move_dir: 0,
                verb: NativeVerb::InvApplyWorld as u8,
                arg1: bulb_slot,
                arg2: gl_idx_lit,
            },
            &env_lit.delivered_view,
        )
        .unwrap();
        let (r_lit, d_lit) = env_lit.step_with_rpcs(rpcs_lit_refuel);
        assert!(!d_lit);
        assert!(
            (r_lit - 0.1).abs() < 1e-5,
            "F-061 positive control: visible ground lantern refuel must yield +0.1 reward, got {r_lit}"
        );
        assert_eq!(
            env_lit.auth_inv[usize::from(bulb_slot)]
                .as_ref()
                .unwrap()
                .count,
            2
        );
        let fuel_after_lit = env_lit
            .auth_entities
            .iter()
            .find(|e| e.snap.guid == gl_guid_lit)
            .unwrap()
            .fuel_pct
            .unwrap();
        assert!(
            fuel_after_lit > 0.80,
            "F-061 positive control: visible ground lantern fuel must increase (~0.85, got {fuel_after_lit})"
        );
    }

    #[test]
    fn f066_equipped_lantern_actions_follow_light_fuel_and_slot() {
        use crate::{validate_native_masks, NativeVerb};

        let mut env = WorkerEnv::new(
            0,
            PoolScenario::CavesSurvival,
            42,
            1,
            200,
            LatencyConfig::headless_zero(),
        );
        // Isolate the carried light from any nearby cave flower.
        env.auth_entities.clear();
        let lantern = env.auth_inv[0].as_ref().unwrap().guid;
        let check = |env: &WorkerEnv, action: Option<&str>, lit: bool| {
            let view = &env.delivered_view;
            validate_native_masks(view).unwrap();
            assert_eq!(view.masks.inv_use_mask[0], u8::from(action.is_some()));
            assert_eq!(view.masks.inv_use_actions[0].as_deref(), action);
            assert_eq!(view.inv[0].as_ref().unwrap().light_active, lit);
            assert_eq!(view.player.in_light, lit);
            assert_eq!(view.player.light_val > 0.0, lit);
        };
        check(&env, Some("TURNOFF"), true);
        let toggle = NativeAction {
            move_dir: 0,
            verb: NativeVerb::InvUse as u8,
            arg1: 0,
            arg2: 0,
        };
        for (next, lit) in [("TURNON", false), ("TURNOFF", true)] {
            let rpcs = translate_native_action(&toggle, &env.delivered_view).unwrap();
            env.step_with_rpcs(rpcs);
            check(&env, Some(next), lit);
        }

        env.auth_inv[0].as_mut().unwrap().pct = 0.00001;
        env.step_with_rpcs(vec![]);
        check(&env, None, false);
        assert!(translate_native_action(&toggle, &env.delivered_view).is_err());
        let turn_on = ClientRpc::UseItemFromInvTile {
            action: "TURNON".into(),
            item_guid: lantern,
        };
        env.step_with_rpcs(vec![turn_on.clone()]);
        check(&env, None, false);
        let refuel = NativeAction {
            move_dir: 0,
            verb: NativeVerb::InvApplyInv as u8,
            arg1: 4,
            arg2: 0,
        };
        env.step_with_rpcs(translate_native_action(&refuel, &env.delivered_view).unwrap());
        check(&env, Some("TURNOFF"), true);

        env.step_with_rpcs(vec![
            ClientRpc::UseItemFromInvTile {
                action: "UNEQUIP".into(),
                item_guid: lantern,
            },
            turn_on,
        ]);
        let idx = env.find_inv_slot_by_guid(lantern).unwrap();
        let view = &env.delivered_view;
        validate_native_masks(view).unwrap();
        assert!(idx >= 3 && !view.inv[idx].as_ref().unwrap().light_active);
        assert_eq!(view.masks.inv_use_mask[idx], 0);
        assert_eq!(view.masks.inv_use_actions[idx], None);
        assert!(!view.player.in_light);
    }

    #[test]
    fn f067_crafted_torch_encodes_and_deals_seventeen_damage() {
        use crate::{validate_native_masks, NATIVE_V1_INV_FEAT_DIM, NATIVE_V1_OBS_INV_OFFSET};

        let mut env = WorkerEnv::new(
            0,
            PoolScenario::OverworldSurvival,
            42,
            1,
            200,
            LatencyConfig::headless_zero(),
        );
        env.step_with_rpcs(vec![ClientRpc::MakeRecipeFromMenu {
            recipe: "torch".into(),
        }]);
        let view = &env.delivered_view;
        validate_native_masks(view).unwrap();
        let (slot, torch) = view
            .inv
            .iter()
            .enumerate()
            .find_map(|(i, s)| s.as_ref().filter(|s| s.prefab == "torch").map(|s| (i, s)))
            .unwrap();
        let features = view.encode_native_v1();
        let row = NATIVE_V1_OBS_INV_OFFSET + slot * NATIVE_V1_INV_FEAT_DIM;
        assert_eq!(features.obs[row + 21], 0.17);
        assert_eq!(features.obs[row + 22], 0.2);
        let equip = ClientRpc::UseItemFromInvTile {
            action: "EQUIP".into(),
            item_guid: torch.guid,
        };
        let spider = &mut env.auth_entities[0];
        spider.snap.x = 1.5;
        spider.snap.z = 0.0;
        spider.attack_cd_ticks = 999;
        let attack = ClientRpc::LeftClick {
            action: "ATTACK".into(),
            x: 1.5,
            z: 0.0,
            target: Some(spider.snap.guid),
        };
        let before = spider.hp.unwrap();
        env.step_with_rpcs(vec![equip, attack]);
        for _ in 1..WILSON_ATTACK_IMPACT_TICKS {
            env.step_with_rpcs(vec![]);
        }
        assert_eq!(before - env.auth_entities[0].hp.unwrap(), 17.0);
    }

    #[test]
    fn f062_burned_out_torch_removed_and_cancels_attack_while_depleted_lantern_remains() {
        // 1. Equipped near-empty `torch`: burning out at tick 2 removes slot 0 AND cancels
        //    pending tick-8 attack impact while preserving the 12-tick combat cooldown!
        let mut env_torch = WorkerEnv::new(
            0,
            PoolScenario::SpiderCombat,
            42,
            1,
            200,
            LatencyConfig::headless_zero(),
        );
        let torch_guid = env_torch.alloc_guid();
        let mut torch = mk_inv_slot(torch_guid, InvSlotKind::Hands, "torch");
        torch.is_equippable = true;
        torch.equip_slot = EquipSlotKind::Hands;
        torch.weapon_dmg = 17.0;
        torch.weapon_range = 2.0;
        torch.light_active = true;
        torch.light_radius = 2.5;
        // Drains `0.002 / 30 ≈ 0.0000667` per tick -> hits `0.0` strictly on tick 2!
        torch.pct = 0.0001;
        refresh_inv_actions(&mut torch, 0);
        env_torch.auth_inv[0] = Some(torch);
        env_torch.auth_entities[0].snap.x = 1.5;
        env_torch.auth_entities[0].snap.z = 0.0;
        env_torch.auth_entities[0].attack_cd_ticks = 999;
        let sp_guid = env_torch.auth_entities[0].snap.guid;

        let mut rew = 0.0f32;
        env_torch.apply_rpc(
            ClientRpc::LeftClick {
                action: "ATTACK".to_owned(),
                x: 1.5,
                z: 0.0,
                target: Some(sp_guid),
            },
            &mut rew,
        );
        assert!(env_torch.auth_player.attacking && !env_torch.auth_player.busy);

        // Tick 1: torch still burning (> 0), swing still active.
        env_torch.advance_combat_and_survival_tick(&mut rew);
        assert!(env_torch.auth_inv[0].is_some());
        assert!(env_torch.auth_player.attacking);

        // Tick 2: torch burns out -> removed from slot 0 & cancels active swing preserving cd == 10!
        env_torch.advance_combat_and_survival_tick(&mut rew);
        assert!(
            env_torch.auth_inv[0].is_none(),
            "F-062: burned-out torch must be removed from hands slot 0"
        );
        assert!(
            !env_torch.auth_player.attacking && !env_torch.auth_player.busy,
            "F-062: burned-out torch removal must cancel active attack swing"
        );
        assert_eq!(env_torch.player_attack_impact_ticks, 0);
        assert_eq!(env_torch.player_attack_state_ticks, 0);
        assert_eq!(env_torch.player_attack_cd_ticks, 10);

        // Advance past former tick 8 -> 0 damage, 0 combat reward!
        for _ in 0..10 {
            env_torch.advance_combat_and_survival_tick(&mut rew);
        }
        assert_eq!(env_torch.auth_entities[0].hp, Some(100.0));
        assert_eq!(rew, 0.0);

        // 2. Equipped near-empty rechargeable `lantern`: stays equipped in slot 0 with `light_active = false`!
        let mut env_lan = WorkerEnv::new(
            0,
            PoolScenario::CavesSurvival,
            19,
            1,
            200,
            LatencyConfig::headless_zero(),
        );
        env_lan.auth_inv[0].as_mut().unwrap().pct = 0.0001;
        let mut lrew = 0.0f32;
        for _ in 0..2 {
            env_lan.advance_combat_and_survival_tick(&mut lrew);
        }
        let lan = env_lan.auth_inv[0]
            .as_ref()
            .expect("F-062: depleted rechargeable lantern must remain equipped in slot 0");
        assert_eq!(lan.prefab, "lantern");
        assert_eq!(lan.pct, 0.0);
        assert!(!lan.light_active);
    }

    #[test]
    fn f063_stale_delayed_refuel_on_full_destination_gives_zero_reward() {
        use crate::latency::NativeVerb;

        // CavesSurvival starts with stowed `minerhat` (slot 3, `pct = 0.40`) and `lightbulb` x3 (slot 4).
        // With `obs_delay_ticks = 4`, 3 consecutive refuels from the stale tick-0 obs:
        // - Refuel 1: `0.40 -> 0.75`, bulb 3 -> 2, `+0.1`
        // - Refuel 2: `0.75 -> 1.00`, bulb 2 -> 1, `+0.1`
        // - Refuel 3 (stale on full `1.00`): no-op, bulb stays 1, `0.0` reward!
        let mut env = WorkerEnv::new(
            0,
            PoolScenario::CavesSurvival,
            19,
            1,
            200,
            LatencyConfig {
                rtt_mean_ms: 0.0,
                rtt_jitter_ms: 0.0,
                obs_delay_ticks: 4,
            },
        );
        assert!((env.auth_inv[3].as_ref().unwrap().pct - 0.40).abs() < 1e-5);
        assert_eq!(env.auth_inv[4].as_ref().unwrap().count, 3);

        let refuel_act = NativeAction {
            move_dir: 0,
            verb: NativeVerb::InvApplyInv as u8,
            arg1: 4, // lightbulb
            arg2: 3, // minerhat
        };

        let rpcs1 = translate_native_action(&refuel_act, &env.delivered_view).unwrap();
        let (r1, d1) = env.step_with_rpcs(rpcs1);
        assert!(!d1 && (r1 - 0.1).abs() < 1e-5);
        assert!((env.auth_inv[3].as_ref().unwrap().pct - 0.75).abs() < 1e-5);
        assert_eq!(env.auth_inv[4].as_ref().unwrap().count, 2);

        let rpcs2 = translate_native_action(&refuel_act, &env.delivered_view).unwrap();
        let (r2, d2) = env.step_with_rpcs(rpcs2);
        assert!(!d2 && (r2 - 0.1).abs() < 1e-5);
        assert!((env.auth_inv[3].as_ref().unwrap().pct - 1.0).abs() < 1e-5);
        assert_eq!(env.auth_inv[4].as_ref().unwrap().count, 1);

        // 3rd stale refuel while delayed obs still shows `minerhat` at `0.40`: MUST be a 0.0-reward no-op!
        let rpcs3 = translate_native_action(&refuel_act, &env.delivered_view).unwrap();
        let (r3, d3) = env.step_with_rpcs(rpcs3);
        assert!(!d3);
        assert_eq!(
            r3, 0.0,
            "F-063: stale held refuel on already-full destination must yield 0.0 reward"
        );
        assert_eq!(
            env.auth_inv[4].as_ref().unwrap().count,
            1,
            "F-063: stale held refuel on full destination must NOT consume source lightbulb"
        );
        assert!((env.auth_inv[3].as_ref().unwrap().pct - 1.0).abs() < 1e-5);
    }

    #[test]
    fn f049_light_watcher_hysteresis_transitions_and_dim_002_charlie() {
        let mut env = WorkerEnv::new(
            0,
            PoolScenario::CavesSurvival,
            19,
            1,
            400,
            LatencyConfig::headless_zero(),
        );
        // Strip carried lantern and cave flower emitters so ambient override controls exact luminance.
        env.auth_inv[0] = None;
        for ae in &mut env.auth_entities {
            ae.light_emitter = None;
        }
        // Keep spider dormant far enough not to attack Wilson while staying within 34u observation range.
        env.auth_entities[0].snap.x = 12.0;
        env.auth_entities[0].snap.z = 0.0;
        env.auth_entities[0].snap.is_aggroed = false;
        env.auth_entities[0].aggro_range = 1.0;

        let mut rew = 0.0f32;
        // 1. Ascending hysteresis: `0.02 -> 0.06 -> 0.08`
        //    (dark at 0.02, stays dark at 0.06, enters light at 0.08!)
        env.ambient_rgb_override = Some([0.02, 0.0, 0.0]);
        env.advance_combat_and_survival_tick(&mut rew);
        let v_002 = env.project_live_view();
        assert!(
            v_002.player.light_val > NATIVE_V1_LIGHT_CUTOFF
                && v_002.player.light_val <= LIGHT_WATCHER_DARK_THRESH,
            "expected dim 0.02 luminance in (0.0, 0.05], got {}",
            v_002.player.light_val
        );
        assert!(!v_002.player.in_light, "F-049: 0.02 ambient must be dark in LightWatcher");
        assert_eq!(v_002.player.vis_radius, 0.0);
        // Meanwhile, `CanEntitySeePoint` & `light8` strictly use `NATIVE_V1_LIGHT_CUTOFF = 0.0`!
        assert!(
            v_002.entities.iter().any(|e| e.prefab == "spider_hider"),
            "F-049/F-004: 0.02 > 0.0 DARK_CUTOFF must still allow CanEntitySeePoint visibility"
        );
        assert!(v_002.env.light8.iter().all(|&x| (x - 1.0).abs() < 1e-5));

        env.ambient_rgb_override = Some([0.06, 0.0, 0.0]);
        env.advance_combat_and_survival_tick(&mut rew);
        let v_006_up = env.project_live_view();
        assert!(
            v_006_up.player.light_val > LIGHT_WATCHER_DARK_THRESH
                && v_006_up.player.light_val < LIGHT_WATCHER_LIGHT_THRESH
        );
        assert!(
            !v_006_up.player.in_light,
            "F-049: rising 0.02 -> 0.06 must stay dark inside LightWatcher hysteresis band"
        );

        env.ambient_rgb_override = Some([0.08, 0.0, 0.0]);
        env.advance_combat_and_survival_tick(&mut rew);
        let v_008_up = env.project_live_view();
        assert!(v_008_up.player.light_val >= LIGHT_WATCHER_LIGHT_THRESH);
        assert!(
            v_008_up.player.in_light,
            "F-049: rising 0.06 -> 0.08 must enter light (>= 0.075)"
        );
        assert_eq!(env.observed_darkness_ticks, 0);

        // 2. Descending hysteresis: `0.08 -> 0.06 -> 0.02`
        //    (lit at 0.08, stays lit at 0.06, enters dark at 0.02!)
        env.ambient_rgb_override = Some([0.06, 0.0, 0.0]);
        env.advance_combat_and_survival_tick(&mut rew);
        let v_006_down = env.project_live_view();
        assert!(
            v_006_down.player.in_light,
            "F-049: falling 0.08 -> 0.06 must stay lit inside LightWatcher hysteresis band"
        );
        assert_eq!(env.observed_darkness_ticks, 0);

        env.ambient_rgb_override = Some([0.02, 0.0, 0.0]);
        let hp_before = env.auth_player.hp;
        for _ in 0..CHARLIE_DARK_STRIKE_TICKS {
            env.advance_combat_and_survival_tick(&mut rew);
        }
        assert!(
            !env.auth_player.in_light,
            "F-049: falling 0.06 -> 0.02 must enter dark (<= 0.05)"
        );
        assert!(
            env.observed_darkness_ticks >= CHARLIE_DARK_STRIKE_TICKS,
            "F-049: dim 0.02 light must advance observed_darkness_ticks (got {})",
            env.observed_darkness_ticks
        );
        assert!(
            env.auth_player.hp <= hp_before - 99.0,
            "F-049: 120 ticks of dim 0.02 light must trigger Charlie 100-dmg strike (hp {} -> {})",
            hp_before,
            env.auth_player.hp
        );
    }

    #[test]
    fn f050_f004_pool_vis_radius_inked_storm_and_ghost_without_nightvision() {
        let mut ow = WorkerEnv::new(
            0,
            PoolScenario::OverworldSurvival,
            7,
            1,
            200,
            LatencyConfig::headless_zero(),
        );
        let mut obs = vec![0.0f32; NATIVE_V1_FLAT_OBS_DIM];
        let mut ids = vec![0u32; NATIVE_V1_FLAT_ID_DIM];
        let mut masks = vec![0u8; NATIVE_V1_FLAT_MASK_DIM];

        // Daylight inked: `vis_radius == 0.0`, `self_obs[27] == 0.0`, 0 entities, `light8 == 0.0`!
        let v_day = ow.project_live_view();
        assert!(v_day.player.vis_radius > 0.0 && !v_day.entities.is_empty());
        ow.auth_player.inked = true;
        let v_inked = ow.project_live_view();
        encode_native_v1_into(&v_inked, &mut obs, &mut ids, &mut masks).unwrap();
        assert_eq!(v_inked.player.vis_radius, 0.0, "F-050: inked pool vis_radius must be 0.0");
        assert_eq!(obs[27], 0.0, "F-050: inked pool self_obs[27] must be 0.0");
        assert!(v_inked.entities.is_empty(), "F-004: inked pool must see 0 entities");
        assert_eq!(v_inked.env.light8, [0.0; 8], "F-004: inked pool must zero light8");

        // Daylight storm without goggles: `vis_radius` capped to `<= 5.0` (`self_obs[27] <= 0.25`)!
        ow.auth_player.inked = false;
        ow.auth_player.in_storm_without_vision = true;
        let v_storm = ow.project_live_view();
        encode_native_v1_into(&v_storm, &mut obs, &mut ids, &mut masks).unwrap();
        assert!((v_storm.player.vis_radius - 5.0).abs() < 1e-5);
        assert!((obs[27] - 0.25).abs() < 1e-5);

        // Pitch-dark ghost WITHOUT nightvision: zero dark sight (`entities` empty, `light8 == 0`, `vis_radius == 0`)!
        let mut cave = WorkerEnv::new(
            0,
            PoolScenario::CavesSurvival,
            19,
            1,
            200,
            LatencyConfig::headless_zero(),
        );
        cave.auth_inv[0] = None;
        for ae in &mut cave.auth_entities {
            ae.light_emitter = None;
        }
        cave.auth_player.is_ghost = true;
        let v_ghost_dark = cave.project_live_view();
        encode_native_v1_into(&v_ghost_dark, &mut obs, &mut ids, &mut masks).unwrap();
        assert!(!v_ghost_dark.player.has_nightvision);
        assert!(
            v_ghost_dark.entities.is_empty(),
            "F-004: ghost without nightvision must NOT see unlit entities in pitch darkness"
        );
        assert_eq!(v_ghost_dark.env.light8, [0.0; 8]);
        assert_eq!(v_ghost_dark.player.vis_radius, 0.0);
        assert_eq!(obs[27], 0.0);

        // Equipping molehat (`has_nightvision == true`) restores 34.0u vision radius!
        let mh = cave.auth_inv[5].take().unwrap();
        cave.auth_inv[1] = Some(mh);
        let v_nv = cave.project_live_view();
        encode_native_v1_into(&v_nv, &mut obs, &mut ids, &mut masks).unwrap();
        assert!(v_nv.player.has_nightvision);
        assert!((v_nv.player.vis_radius - DEFAULT_ENTITY_OBS_RANGE).abs() < 1e-5);
        assert!((obs[27] - (DEFAULT_ENTITY_OBS_RANGE / 20.0)).abs() < 1e-5);
        assert!(v_nv.env.light8.iter().all(|&x| (x - 1.0).abs() < 1e-5));
    }

    #[test]
    fn f053_container_capacity_table_verified_backpacks_only() {
        for (prefab, expected) in [
            ("backpack", 8usize),
            ("piggyback", 12),
            ("krampus_sack", 14),
            ("spicepack", 0),
            ("seedpouch", 0),
            ("icepack", 0),
            ("armorwood", 0),
        ] {
            assert_eq!(
                container_capacity(prefab),
                expected,
                "F-053: container_capacity({prefab:?}) mismatch"
            );
        }
    }

    #[test]
    fn f011_overflow_origin_body_swap_preserves_both_items_and_backpack_contents() {
        let mut env = WorkerEnv::new(
            0,
            PoolScenario::OverworldSurvival,
            7,
            1,
            200,
            LatencyConfig::headless_zero(),
        );
        let bp_guid = env.auth_inv[2].as_ref().unwrap().guid;
        assert_eq!(env.auth_inv[18].as_ref().unwrap().prefab, "dragonpie");

        // Place an `armorwood` inside backpack overflow slot 19!
        let armor_guid = env.alloc_guid();
        let mut armor = mk_inv_slot(armor_guid, InvSlotKind::Overflow, "armorwood");
        armor.is_equippable = true;
        armor.equip_slot = EquipSlotKind::Body;
        armor.armor_absorb = 0.8;
        refresh_inv_actions(&mut armor, 19);
        env.auth_inv[19] = Some(armor);

        // Case 1: Equip `armorwood` from overflow slot 19 while main has free slots.
        let mut rew = 0.0f32;
        env.apply_rpc(
            ClientRpc::UseItemFromInvTile {
                action: "EQUIP".to_owned(),
                item_guid: armor_guid,
            },
            &mut rew,
        );
        assert_eq!(
            env.auth_inv[2].as_ref().map(|s| s.guid),
            Some(armor_guid),
            "F-011: armorwood from overflow must occupy body slot 2"
        );
        let bp_main_idx = env
            .auth_inv[3..18]
            .iter()
            .position(|o| o.as_ref().is_some_and(|s| s.guid == bp_guid))
            .map(|k| k + 3)
            .expect("F-011: old backpack must move to a free main slot");
        assert!(env.auth_inv[18].is_none() && env.auth_inv[19].is_none());

        // Re-equip backpack from main -> armorwood moves to main, dragonpie restored, NO duplicate armorwood!
        env.apply_rpc(
            ClientRpc::UseItemFromInvTile {
                action: "EQUIP".to_owned(),
                item_guid: bp_guid,
            },
            &mut rew,
        );
        assert_eq!(env.auth_inv[2].as_ref().map(|s| s.guid), Some(bp_guid));
        assert_eq!(env.auth_inv[bp_main_idx].as_ref().map(|s| s.guid), Some(armor_guid));
        assert_eq!(
            env.auth_inv[18].as_ref().map(|s| s.prefab.as_str()),
            Some("dragonpie")
        );
        assert!(env.auth_inv[19].is_none());

        // Case 2: Fill ALL main slots 3..18, move armorwood back to overflow slot 19, and equip it ->
        // armorwood equips cleanly into slot 2, old backpack drops cleanly at player feet preserving dragonpie!
        let armor_back = env.auth_inv[bp_main_idx].take().unwrap();
        env.auth_inv[19] = Some(armor_back);
        for slot_i in 3..18 {
            if env.auth_inv[slot_i].is_none() {
                let g = env.alloc_guid();
                env.auth_inv[slot_i] = Some(mk_inv_slot(g, InvSlotKind::Main, "flint"));
            }
        }
        env.apply_rpc(
            ClientRpc::UseItemFromInvTile {
                action: "EQUIP".to_owned(),
                item_guid: armor_guid,
            },
            &mut rew,
        );
        assert_eq!(env.auth_inv[2].as_ref().map(|s| s.guid), Some(armor_guid));
        assert!(
            env.auth_entities.iter().any(|e| e.snap.guid == bp_guid),
            "F-011: displaced backpack with full main inv must drop cleanly on ground"
        );
        assert!(
            env.overflow_storage
                .get(&bp_guid)
                .is_some_and(|slots| slots[0].as_ref().is_some_and(|i| i.prefab == "dragonpie")),
            "F-011: dropped backpack must preserve dragonpie in GUID-keyed overflow_storage"
        );
    }

    #[test]
    fn f039_armor_stacking_matches_build_768999_max_absorb_and_proportional_wear() {
        // 2-piece stacking (footballhat 80% + armorwood 80%) on 20 dmg -> 4.0 HP dmg & 8.0 wear each!
        let mut env2 = WorkerEnv::new(
            0,
            PoolScenario::SpiderCombat,
            42,
            1,
            200,
            LatencyConfig::headless_zero(),
        );
        let mut rew = 0.0f32;
        env2.apply_damage_to_player(20.0, &mut rew);
        assert!((env2.auth_player.hp - 146.0).abs() < 1e-4, "expected 4.0 HP dmg, got {}", 150.0 - env2.auth_player.hp);
        let expected_pct_2 = 1.0 - (8.0 / 315.0);
        assert!((env2.auth_inv[1].as_ref().unwrap().pct - expected_pct_2).abs() < 1e-5);
        assert!((env2.auth_inv[2].as_ref().unwrap().pct - expected_pct_2).abs() < 1e-5);

        // 1-piece (footballhat 80% only) on 20 dmg -> 4.0 HP dmg & full 16.0 wear on head!
        let mut env1 = WorkerEnv::new(
            0,
            PoolScenario::SpiderCombat,
            42,
            1,
            200,
            LatencyConfig::headless_zero(),
        );
        env1.auth_inv[2] = None;
        env1.apply_damage_to_player(20.0, &mut rew);
        assert!((env1.auth_player.hp - 146.0).abs() < 1e-4);
        let expected_pct_1 = 1.0 - (16.0 / 315.0);
        assert!((env1.auth_inv[1].as_ref().unwrap().pct - expected_pct_1).abs() < 1e-5);
    }

    #[test]
    fn f047_backpack_enforces_exact_8_slot_capacity_and_rejects_9th_item() {
        let mut env = WorkerEnv::new(
            0,
            PoolScenario::OverworldSurvival,
            7,
            1,
            200,
            LatencyConfig::headless_zero(),
        );
        // 8-slot backpack with 1 dragonpie in slot 18 -> exact 7 free overflow slots!
        assert_eq!(env.delivered_view.player.free_overflow_slots, 7);

        // Fill all remaining main slots 3..18 and remaining 7 backpack slots 19..26.
        for i in 3..18 {
            if env.auth_inv[i].is_none() {
                let g = env.alloc_guid();
                env.auth_inv[i] = Some(mk_inv_slot(g, InvSlotKind::Main, "flint"));
            }
        }
        for i in 19..26 {
            let g = env.alloc_guid();
            env.auth_inv[i] = Some(mk_inv_slot(g, InvSlotKind::Overflow, "flint"));
        }
        let view = env.project_live_view();
        assert_eq!(view.player.free_main_slots, 0);
        assert_eq!(view.player.free_overflow_slots, 0);
        assert!(env.find_free_storage_slot().is_none());

        // Attempt to PICKUP nearby flint (9th overflow item!) -> MUST NOT occupy slot 26..32!
        let fl_guid = env
            .auth_entities
            .iter()
            .find(|e| e.snap.prefab == "flint")
            .unwrap()
            .snap
            .guid;
        let fl_ae = env
            .auth_entities
            .iter_mut()
            .find(|e| e.snap.guid == fl_guid)
            .unwrap();
        fl_ae.snap.x = 0.5;
        fl_ae.snap.z = 0.0;
        let mut rew = 0.0f32;
        env.apply_rpc(
            ClientRpc::LeftClick {
                action: "PICKUP".to_owned(),
                x: 0.5,
                z: 0.0,
                target: Some(fl_guid),
            },
            &mut rew,
        );
        assert!(
            env.auth_entities.iter().any(|e| e.snap.guid == fl_guid),
            "F-047: 9th item must remain on ground when 8-slot backpack + main are full"
        );
        assert!(env.auth_inv[26..32].iter().all(|s| s.is_none()));
    }

    #[test]
    fn f017_synthetic_step_damage_counts_combat_hit_despite_same_tick_heal() {
        // Same-tick heal (+40 HP) + smaller combat hit (-4.0 HP through 80% armor)
        // must still report 4.0 damage rather than collapsing net HP change to 0.
        let mut env = WorkerEnv::new(
            0,
            PoolScenario::SpiderCombat,
            42,
            1,
            200,
            LatencyConfig::headless_zero(),
        );
        env.auth_player.hp = 100.0;
        let mut pie = mk_inv_slot(env.alloc_guid(), InvSlotKind::Main, "dragonpie");
        pie.is_edible = true;
        pie.eat_hp = 40.0;
        pie.eat_hunger = 75.0;
        refresh_inv_actions(&mut pie, 5);
        let pie_guid = pie.guid;
        env.auth_inv[5] = Some(pie);
        let spider = env.auth_entities.iter_mut().find(|e| e.is_mob).unwrap();
        spider.snap.x = env.auth_player.x + 1.0;
        spider.snap.z = env.auth_player.z;
        spider.snap.is_aggroed = true;
        spider.attack_telegraph_ticks = 1;

        let (_, done) = env.step_with_rpcs(vec![ClientRpc::UseItemFromInvTile {
            action: "EAT".to_owned(),
            item_guid: pie_guid,
        }]);
        assert!(!done);
        // Net HP rose from 100 -> 136 (+40 heal, -4 armor-mitigated spider hit),
        // yet step_damage MUST report the full 4.0 HP hit.
        assert!((env.auth_player.hp - 136.0).abs() < 1e-3);
        assert!(
            (env.last_step_damage - 4.0).abs() < 1e-3,
            "expected 4.0 combat damage despite same-tick heal, got {}",
            env.last_step_damage
        );

        // Harmful consumption (negative eat_hp) and starvation also accumulate step_damage.
        let mut poison = mk_inv_slot(env.alloc_guid(), InvSlotKind::Main, "monstermeat");
        poison.is_edible = true;
        poison.eat_hp = -20.0;
        refresh_inv_actions(&mut poison, 6);
        let poison_guid = poison.guid;
        env.auth_inv[6] = Some(poison);
        env.auth_player.hunger = 0.0;
        let spider = env.auth_entities.iter_mut().find(|e| e.is_mob).unwrap();
        spider.snap.x = env.auth_player.x + 20.0;
        spider.attack_telegraph_ticks = 0;

        let (_, done2) = env.step_with_rpcs(vec![ClientRpc::UseItemFromInvTile {
            action: "EAT".to_owned(),
            item_guid: poison_guid,
        }]);
        assert!(!done2);
        let expected = 20.0 + STARVATION_HP_DRAIN_PER_SEC * TICK_DT_F32;
        assert!(
            (env.last_step_damage - expected).abs() < 1e-3,
            "expected {expected} (harmful eat + starvation), got {}",
            env.last_step_damage
        );
    }

    #[test]
    fn synthetic_charlie_hits_telemetry_and_reset_semantics() {
        let mut pool = SimPool::new(SimPoolConfig {
            num_envs: 2,
            scenario: PoolScenario::AncientGuardian,
            base_seed: 42,
            ticks_per_step: 2,
            max_episode_steps: 200,
            latency: LatencyConfig::headless_zero(),
        })
        .unwrap();
        assert_eq!(pool.step_charlie_hits(), &[0, 0]);

        // Extinguish ground lantern on lane 0 so lane 0 is pitch dark while lane 1 stays lit.
        for ae in &mut pool.envs[0].auth_entities {
            if let Some(em) = ae.light_emitter.as_mut() {
                em.enabled = false;
            }
            ae.snap.light_radius = 0.0;
        }
        // Push Charlie timer just below strike threshold on lane 0 (nonfatal first hit at 150 HP).
        pool.envs[0].auth_player.in_light = false;
        pool.envs[0].charlie_timer_ticks = CHARLIE_DARK_STRIKE_TICKS - 1;
        let actions = [NativeAction::default(); 2];
        let mut rewards = [0.0f32; 2];
        let mut dones = [0u8; 2];
        pool.step(&actions, &mut rewards, &mut dones).unwrap();
        assert_eq!(dones, [0, 0]);
        assert_eq!(pool.step_charlie_hits(), &[1, 0]);

        // Inactive masked lane 0 MUST report 0; active lane 1 reports 0.
        let mut r_uninit = [MaybeUninit::uninit(); 2];
        let mut d_uninit = [MaybeUninit::uninit(); 2];
        pool.step_masked_into_uninit(&actions, &[0, 1], &mut r_uninit, &mut d_uninit)
            .unwrap();
        assert_eq!(pool.step_charlie_hits(), &[0, 0]);

        // Terminal Charlie strike on lane 0 (unarmored HP = 50 -> 100 damage kills Wilson) MUST
        // preserve step_charlie_hits[0] == 1 through automatic reset!
        pool.envs[0].auth_inv[1] = None;
        pool.envs[0].auth_player.hp = 50.0;
        pool.envs[0].auth_player.in_light = false;
        pool.envs[0].charlie_timer_ticks = CHARLIE_DARK_STRIKE_TICKS - 1;
        pool.step(&actions, &mut rewards, &mut dones).unwrap();
        assert_eq!(dones[0], 1);
        assert_eq!(pool.step_charlie_hits(), &[1, 0]);

        // Partial reset of lane 1 leaves lane 0 untouched; partial reset of lane 0 clears lane 0.
        pool.reset(Some(&[0, 1]), None).unwrap();
        assert_eq!(pool.step_charlie_hits(), &[1, 0]);
        pool.reset(Some(&[1, 0]), None).unwrap();
        assert_eq!(pool.step_charlie_hits(), &[0, 0]);
    }

    #[test]
    fn synthetic_pool_overflow_selector_retains_boss_and_charge_barriers() {
        let mut env = WorkerEnv::new(
            0,
            PoolScenario::AncientGuardian,
            7,
            2,
            200,
            LatencyConfig::headless_zero(),
        );
        // Make ambient lit so all entities within 34u are visible.
        env.ambient_rgb_override = Some([0.85, 0.85, 0.85]);
        // Move minotaur farther (20u) than 35 closer landed rocks (1..8u).
        let boss_guid = env
            .auth_entities
            .iter_mut()
            .find(|e| e.snap.prefab == "minotaur")
            .map(|e| {
                e.snap.x = 20.0;
                e.snap.z = 0.0;
                e.snap.guid
            })
            .unwrap();
        for i in 0..35u32 {
            let mut rock = mk_entity_snap(
                env.alloc_guid(),
                "rocks",
                1.0 + (i as f32) * 0.2,
                0.5,
                0.25,
            );
            rock.is_inventoryitem = true;
            env.auth_entities.push(AuthEntity::new(rock));
        }
        for i in 0..4u32 {
            let mut pillar = mk_entity_snap(
                env.alloc_guid(),
                "pillar_ruins",
                12.0 + i as f32,
                0.0,
                2.35,
            );
            pillar.is_obstacle = true;
            let mut ae = AuthEntity::new(pillar);
            ae.is_charge_barrier = true;
            env.auth_entities.push(ae);
        }
        for i in 0..6u32 {
            let mut obs = mk_entity_snap(
                env.alloc_guid(),
                "ruins_cavein_obstacle",
                9.0 + i as f32 * 0.5,
                -1.0,
                1.0,
            );
            obs.is_obstacle = true;
            let mut ae = AuthEntity::new(obs);
            ae.is_charge_barrier = true;
            env.auth_entities.push(ae);
        }
        let view = env.project_live_view();
        assert_eq!(view.entities.len(), NATIVE_V1_MAX_ENT_SLOTS);
        assert!(view.entities.iter().any(|e| e.guid == boss_guid));
        assert_eq!(
            view.entities
                .iter()
                .filter(|e| e.prefab == "pillar_ruins")
                .count(),
            4
        );
        assert_eq!(
            view.entities
                .iter()
                .filter(|e| e.prefab == "ruins_cavein_obstacle")
                .count(),
            4
        );
    }
}
