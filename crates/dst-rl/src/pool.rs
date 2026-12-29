//! Multi-threaded vectorized `SimPool` (backed by `rayon` + flat contiguous `dst_native_v1`
//! **v1.0 Final** `obs[2313]`, `ids[120]`, `masks[2250]` buffers) with Lag-Comp-OFF FIFO
//! `RpcDelayQueue`, sim-tick `ObsDelayRing`, 2-tier Ruins entity priority sorting, 20u directional
//! `clr8`/`light8`/`web8` sensors, and strict `ZeroCheatView` projection.
//!
//! # Structural Separation (`F-006`, `F-007`, `F-008`, `F-009`, `F-010`, `F-013`, `F-042`, `F-072`)
//! - **Authoritative state (`auth_player`, `auth_inv`, `auth_entities`, `auth_recipes`)** is
//!   completely separate from the client-visible delayed observation (`delivered_view`). Walking
//!   beyond [`DEFAULT_ENTITY_OBS_RANGE`] (`48.0u`) hides a mob from `delivered_view` without
//!   deleting it from `auth_entities` or prematurely ending the episode.
//! - **Zero unreplicated ground state:** Ground entities NEVER expose `fuel_pct` or mob HP to the
//!   actor (`ClientEntitySnap`); authoritative `AuthEntity::{hp, fuel_pct}` stays strictly inside
//!   evaluator/server simulation state.
//! - **Tick-boundary alignment:** Commands queued at `tick` drain at `deliver_tick <= tick`
//!   BEFORE motion integration and BEFORE `tick += 1`, matching `dst_sim::Simulation::step_tick`.
//! - **Sim-tick observation delay:** `ObsDelayRing` records snapshots on EVERY simulation tick so
//!   `obs_delay_ticks = D` is always measured in exact 30 Hz simulation ticks regardless of
//!   `ticks_per_step`.
//! - **Bounded allocation:** `MAX_POOL_ENVS` + checked buffer sizes + `try_reserve_exact` reject
//!   excessive `num_envs` cleanly without aborting.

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
use crate::zero_cheat::{
    encode_native_v1_into, ClientEntitySnap, ClientInvSlot, ClientPlayerSnap, ClientRecipeSnap,
    ClientWorldEnv, EquipSlotKind, FoodTypeKind, FuelTypeKind, InvSlotKind, LocalObstacle,
    NativeActionMasks, PrimaryActionKind, TaskConditioning, TaskMode, ZeroCheatView,
    DEFAULT_ENTITY_OBS_RANGE, NATIVE_V1_FLAT_ID_DIM, NATIVE_V1_FLAT_MASK_DIM,
    NATIVE_V1_FLAT_OBS_DIM, NATIVE_V1_MAX_ENT_SLOTS, NATIVE_V1_MAX_INV_SLOTS,
    NATIVE_V1_MAX_REC_SLOTS, NATIVE_V1_MOVE_ACTIONS,
};

/// Hard ceiling on parallel environments per `SimPool` (`F-042`).
pub const MAX_POOL_ENVS: usize = 4096;
/// Hard ceiling on total contiguous flat buffer memory per `SimPool` (`256 MiB`, `F-042`).
pub const MAX_POOL_BUFFER_BYTES: usize = 256 * 1024 * 1024;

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
    /// Evaluator-only authoritative ground fuel percentage (NEVER replicated into `ClientEntitySnap`).
    fuel_pct: Option<f32>,
    /// Marks encounter combat targets tracked for episode victory & `eval_alive_mob_count`.
    is_mob: bool,
    /// Optional authoritative light emitter synchronized into `LightWorld`.
    light_emitter: Option<LightEmitter>,
    /// Optional inventory item template recovered when picked up (`PICKUP`).
    pickup_item: Option<ClientInvSlot>,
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
            Some("UNEQUIP".to_owned())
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
    } else {
        None
    };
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
    darkness_ticks: u32,
    next_guid: u32,

    // Authoritative simulation state (NEVER overwritten by ObsDelayRing, NEVER pruned by obs range!).
    auth_player: ClientPlayerSnap,
    auth_inv: Vec<Option<ClientInvSlot>>,
    auth_entities: Vec<AuthEntity>,
    auth_recipes: Vec<ClientRecipeSnap>,

    // Delivered client-observable delayed view handed to the actor/encoder.
    delivered_view: ZeroCheatView,
    due_buf: Vec<QueuedRpc>,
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
            darkness_ticks: 0,
            next_guid: 500,
            auth_player: ClientPlayerSnap::default(),
            auth_inv: vec![None; NATIVE_V1_MAX_INV_SLOTS],
            auth_entities: Vec::new(),
            auth_recipes: Vec::new(),
            delivered_view: ZeroCheatView::default(),
            due_buf: Vec::new(),
        };
        env.reset(initial_seed);
        env
    }

    fn alloc_guid(&mut self) -> Guid {
        let g = Guid(self.next_guid);
        self.next_guid = self.next_guid.saturating_add(1);
        g
    }

    fn reset(&mut self, seed: u64) {
        self.rng = DeterministicRng::seed_from_u64(seed);
        self.rpc_queue = RpcDelayQueue::new(self.rpc_queue.config(), seed ^ 0x9E37_79B9_7F4A_7C15);
        self.obs_ring.clear();
        self.explorer.reset();
        self.tick = 0;
        self.step_count = 0;
        self.player_vel = Vec3::ZERO;
        self.darkness_ticks = 0;
        self.next_guid = 500;
        self.auth_inv = vec![None; NATIVE_V1_MAX_INV_SLOTS];
        self.auth_entities.clear();
        self.auth_recipes.clear();

        let default_mode = match self.scenario {
            PoolScenario::SpiderCombat | PoolScenario::AncientGuardian => TaskMode::FightClear,
            PoolScenario::OverworldSurvival | PoolScenario::CavesSurvival => {
                TaskMode::ForageSurvive
            }
        };
        self.auth_player = ClientPlayerSnap {
            guid: Guid(1),
            alive: true,
            in_light: true,
            light_val: 1.0,
            vis_radius: 20.0,
            has_nightvision: false,
            task: TaskConditioning {
                mode: default_mode,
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
                twigs.fuel_value = 15.0;
                self.auth_inv[3] = Some(twigs);

                let mut grass = mk_inv_slot(Guid(13), InvSlotKind::Main, "cutgrass");
                grass.count = 2;
                grass.max_stack = 40;
                grass.fuel_type = FuelTypeKind::Burnable;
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
                self.auth_entities.push(AuthEntity {
                    snap: spider,
                    hp: Some(100.0),
                    fuel_pct: None,
                    is_mob: true,
                    light_emitter: None,
                    pickup_item: None,
                });

                let mut tree = mk_entity_snap(Guid(101), "evergreen", 5.0, 2.0, 0.5);
                tree.is_workable = true;
                tree.is_obstacle = true;
                tree.primary_action = Some("CHOP".to_owned());
                tree.primary_kind = PrimaryActionKind::Work;
                self.auth_entities.push(AuthEntity {
                    snap: tree,
                    hp: None,
                    fuel_pct: None,
                    is_mob: false,
                    light_emitter: None,
                    pickup_item: None,
                });

                let mut fire = mk_entity_snap(Guid(102), "campfire", -2.5, 1.0, 0.4);
                fire.is_structure = true;
                fire.is_cooker_or_fire = true;
                fire.accepts_fuel_type = FuelTypeKind::Burnable;
                fire.light_radius = 4.5;
                self.auth_entities.push(AuthEntity {
                    snap: fire,
                    hp: None,
                    fuel_pct: Some(0.5),
                    is_mob: false,
                    light_emitter: Some(LightEmitter {
                        guid: Guid(102),
                        enabled: true,
                        pos: Vec3::new(-2.5, 0.0, 1.0),
                        radius: 2.0,
                        intensity: 0.75,
                        falloff: 0.5,
                        colour: [1.0, 0.85, 0.6],
                        disable_on_scene_removal: true,
                    }),
                    pickup_item: None,
                });

                let mut flint_item = mk_inv_slot(Guid(103), InvSlotKind::Main, "flint");
                flint_item.max_stack = 40;
                let mut flint = mk_entity_snap(Guid(103), "flint", 2.0, -2.0, 0.25);
                flint.is_inventoryitem = true;
                flint.primary_action = Some("PICKUP".to_owned());
                flint.primary_kind = PrimaryActionKind::Pickup;
                self.auth_entities.push(AuthEntity {
                    snap: flint,
                    hp: None,
                    fuel_pct: None,
                    is_mob: false,
                    light_emitter: None,
                    pickup_item: Some(flint_item),
                });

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
                self.auth_entities.push(AuthEntity {
                    snap: spider,
                    hp: Some(100.0),
                    fuel_pct: None,
                    is_mob: true,
                    light_emitter: None,
                    pickup_item: None,
                });
            }
            PoolScenario::CavesSurvival => {
                // Lit lantern in hands + minerhat + molehat (nightvision!) + lightbulb fuel (`Cave`).
                let mut lantern = mk_inv_slot(Guid(10), InvSlotKind::Hands, "lantern");
                lantern.is_equippable = true;
                lantern.equip_slot = EquipSlotKind::Hands;
                lantern.light_active = true;
                lantern.light_radius = 5.5;
                lantern.accepts_fuel_type = FuelTypeKind::Cave;
                lantern.pct = 0.5;
                refresh_inv_actions(&mut lantern, 0);
                self.auth_inv[0] = Some(lantern);

                let mut minerhat = mk_inv_slot(Guid(11), InvSlotKind::Main, "minerhat");
                minerhat.is_equippable = true;
                minerhat.equip_slot = EquipSlotKind::Head;
                minerhat.light_radius = 5.0;
                minerhat.accepts_fuel_type = FuelTypeKind::Cave;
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
                bulb.fuel_value = 90.0;
                refresh_inv_actions(&mut bulb, 4);
                self.auth_inv[4] = Some(bulb);

                let mut molehat = mk_inv_slot(Guid(13), InvSlotKind::Main, "molehat");
                molehat.is_equippable = true;
                molehat.equip_slot = EquipSlotKind::Head;
                molehat.has_nightvision = true;
                molehat.accepts_fuel_type = FuelTypeKind::Other;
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
                self.auth_entities.push(AuthEntity {
                    snap: spider,
                    hp: Some(225.0),
                    fuel_pct: None,
                    is_mob: true,
                    light_emitter: None,
                    pickup_item: None,
                });

                let mut flower = mk_entity_snap(Guid(101), "flower_cave", 3.5, 1.5, 0.3);
                flower.is_pickable = true;
                flower.light_radius = 2.5;
                flower.primary_action = Some("PICK".to_owned());
                flower.primary_kind = PrimaryActionKind::PickOrHarvest;
                self.auth_entities.push(AuthEntity {
                    snap: flower,
                    hp: None,
                    fuel_pct: None,
                    is_mob: false,
                    light_emitter: Some(LightEmitter {
                        guid: Guid(101),
                        enabled: true,
                        pos: Vec3::new(3.5, 0.0, 1.5),
                        radius: 1.2,
                        intensity: 0.6,
                        falloff: 0.7,
                        colour: [0.85, 0.95, 1.0],
                        disable_on_scene_removal: true,
                    }),
                    pickup_item: None,
                });
            }
            PoolScenario::AncientGuardian => {
                // Hambat + footballhat + stowed lantern + lightbulb fuel.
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
                stowed_lantern.accepts_fuel_type = FuelTypeKind::Cave;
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
                bulb.fuel_value = 90.0;
                refresh_inv_actions(&mut bulb, 4);
                self.auth_inv[4] = Some(bulb);

                // Ground lantern illuminating Wilson's starting camp (`calculated_radius ≈ 6.01u`):
                // Wilson at (0,0) is 1.0u away (lit!), while an unlit AG at dist=8.0u is >= 7.0u
                // away in EVERY direction (strictly hidden in darkness at t=0 — `F-006`).
                let mut ground_lantern = mk_entity_snap(Guid(200), "lantern", -1.0, 0.0, 0.3);
                ground_lantern.is_inventoryitem = true;
                ground_lantern.accepts_fuel_type = FuelTypeKind::Cave;
                ground_lantern.light_radius = 6.0;
                ground_lantern.primary_action = Some("PICKUP".to_owned());
                ground_lantern.primary_kind = PrimaryActionKind::Pickup;
                ground_lantern.secondary_action = Some("TURNOFF".to_owned());
                self.auth_entities.push(AuthEntity {
                    snap: ground_lantern,
                    hp: None,
                    fuel_pct: Some(0.5),
                    is_mob: false,
                    light_emitter: Some(LightEmitter {
                        guid: Guid(200),
                        enabled: true,
                        pos: Vec3::new(-1.0, 0.0, 0.0),
                        radius: 1.4,
                        intensity: 0.65,
                        falloff: 0.7,
                        colour: [1.0, 0.9, 0.75],
                        disable_on_scene_removal: true,
                    }),
                    pickup_item: Some({
                        let mut l = mk_inv_slot(Guid(200), InvSlotKind::Main, "lantern");
                        l.is_equippable = true;
                        l.equip_slot = EquipSlotKind::Hands;
                        l.accepts_fuel_type = FuelTypeKind::Cave;
                        l.pct = 0.5;
                        refresh_inv_actions(&mut l, 3);
                        l
                    }),
                });

                let mut minotaur = mk_entity_snap(Guid(100), "minotaur", mob_x, mob_z, 1.75);
                minotaur.is_hostile = true;
                minotaur.is_aggroed = true;
                minotaur.has_combat = true;
                minotaur.is_monster = true;
                minotaur.is_epic = true;
                minotaur.primary_action = Some("ATTACK".to_owned());
                minotaur.primary_kind = PrimaryActionKind::Attack;
                self.auth_entities.push(AuthEntity {
                    snap: minotaur,
                    hp: Some(10_000.0),
                    fuel_pct: None,
                    is_mob: true,
                    light_emitter: None,
                    pickup_item: None,
                });
            }
        }

        let snap = self.project_live_view();
        self.obs_ring.push(0, snap.clone());
        self.delivered_view = snap;
    }

    fn rebuild_lights(&mut self) {
        self.lights = if self.shard == ShardKind::Caves {
            LightWorld::new_dark()
        } else {
            LightWorld::new()
        };
        let ppos = Vec3::new(self.auth_player.x, 0.0, self.auth_player.z);
        for slot in self.auth_inv.iter().take(3).flatten() {
            if slot.light_active && slot.light_radius > 0.0 && slot.pct > 0.0 {
                self.lights.upsert_emitter(LightEmitter {
                    guid: slot.guid,
                    enabled: true,
                    pos: ppos,
                    radius: 1.4,
                    intensity: 0.65,
                    falloff: 0.7,
                    colour: [1.0, 0.9, 0.75],
                    disable_on_scene_removal: true,
                });
            }
        }
        for ae in &self.auth_entities {
            if let Some(mut em) = ae.light_emitter {
                em.pos = Vec3::new(ae.snap.x, 0.0, ae.snap.z);
                self.lights.upsert_emitter(em);
            }
        }
    }

    fn recompute_slot_counts_and_recipes(&mut self) {
        let free_main = self.auth_inv[3..18].iter().filter(|s| s.is_none()).count() as u8;
        let has_ov = self.auth_inv[2]
            .as_ref()
            .is_some_and(|b| b.prefab == "backpack" || b.prefab == "krampus_sack");
        let free_ov = if has_ov {
            self.auth_inv[18..32].iter().filter(|s| s.is_none()).count() as u8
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

        let mut twigs_cnt = 0u32;
        let mut grass_cnt = 0u32;
        for slot in self.auth_inv.iter().flatten() {
            if slot.prefab == "twigs" {
                twigs_cnt = twigs_cnt.saturating_add(slot.count);
            } else if slot.prefab == "cutgrass" {
                grass_cnt = grass_cnt.saturating_add(slot.count);
            }
        }
        for rec in &mut self.auth_recipes {
            if rec.name == "torch" {
                rec.can_build = twigs_cnt >= 2 && grass_cnt >= 2;
            }
        }
    }

    /// Derives a fresh strict zero-cheat client projection from authoritative state (`F-006`/`F-007`/`F-008`).
    fn project_live_view(&mut self) -> ZeroCheatView {
        self.rebuild_lights();
        self.recompute_slot_counts_and_recipes();

        let ppos = Vec3::new(self.auth_player.x, 0.0, self.auth_player.z);
        let has_nv = self.auth_player.has_nightvision;
        self.explorer
            .reveal_area(&self.map, ppos, PLAYER_REVEAL_RADIUS);

        self.auth_player.on_web = self.creep.on_creep(&self.map, ppos.x, ppos.z);
        self.auth_player.on_road = self.roads.is_on_road(&self.map, ppos.x, ppos.z);
        self.auth_player.light_val = self.lights.get_light_at_point(ppos);
        self.auth_player.in_light = self.auth_player.light_val > 0.05;
        if self.auth_player.in_light || has_nv {
            self.darkness_ticks = 0;
        } else {
            self.darkness_ticks = self.darkness_ticks.saturating_add(1);
        }
        self.auth_player.darkness_ticks = self.darkness_ticks;
        self.auth_player.vis_radius = if has_nv {
            20.0
        } else if self.auth_player.in_light {
            (self.auth_player.light_val.clamp(0.0, 2.0) * 10.0).max(4.0)
        } else {
            2.0
        };

        // Filter authoritative entities by range + darkness/nightvision, then sort by 2-tier priority!
        let max_range_f64 = f64::from(DEFAULT_ENTITY_OBS_RANGE);
        let mut visible: Vec<(u8, f64, u32, ClientEntitySnap)> = Vec::new();
        let mut local_obstacles: Vec<LocalObstacle> = Vec::new();
        let mut hazard_circles: Vec<(f32, f32, f32)> = Vec::new();
        for ae in &self.auth_entities {
            let epos = Vec3::new(ae.snap.x, 0.0, ae.snap.z);
            let dx = f64::from(epos.x) - f64::from(ppos.x);
            let dz = f64::from(epos.z) - f64::from(ppos.z);
            let dist = (dx * dx + dz * dz).sqrt();
            if dist > max_range_f64 {
                continue;
            }
            if !ZeroCheatView::can_see_point_with_nv(&self.lights, ppos, epos, has_nv) {
                continue;
            }
            if ae.snap.is_obstacle {
                local_obstacles.push(LocalObstacle {
                    x: ae.snap.x,
                    z: ae.snap.z,
                    radius: ae.snap.phys_radius + 0.5,
                });
            }
            if ae.snap.is_hazard_or_web && ae.snap.effect_radius > 0.0 {
                hazard_circles.push((ae.snap.x, ae.snap.z, ae.snap.effect_radius));
            }
            let tier = ZeroCheatView::entity_priority_tier(&ae.snap);
            visible.push((tier, dist, ae.snap.guid.0, ae.snap.clone()));
        }
        visible.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| a.1.total_cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        visible.truncate(NATIVE_V1_MAX_ENT_SLOTS);
        let entities: Vec<ClientEntitySnap> = visible.into_iter().map(|(_, _, _, e)| e).collect();

        let clr8 = ZeroCheatView::compute_clr8(&self.map, ppos.x, ppos.z, &local_obstacles);
        let light8 = ZeroCheatView::compute_light8(&self.lights, ppos.x, ppos.z, has_nv);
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
        if !self.auth_player.alive {
            masks.move_mask = [0u8; NATIVE_V1_MOVE_ACTIONS];
            masks.move_mask[0] = 1;
        } else {
            for (j, ent) in entities.iter().enumerate() {
                if ent.primary_action.is_some() {
                    masks.world_primary_mask[j] = 1;
                }
                if ent.secondary_action.is_some() && ent.secondary_action != ent.primary_action {
                    masks.world_secondary_mask[j] = 1;
                }
            }
            for (i, opt_slot) in self.auth_inv.iter().enumerate() {
                let Some(slot) = opt_slot.as_ref() else {
                    continue;
                };
                if let Some(ref eq_act) = slot.equip_action {
                    masks.inv_equip_mask[i] = 1;
                    masks.inv_equip_actions[i] = Some(eq_act.clone());
                }
                if let Some(ref use_act) = slot.use_action {
                    masks.inv_use_mask[i] = 1;
                    masks.inv_use_actions[i] = Some(use_act.clone());
                }
                masks.inv_drop_mask[i] = 1;
                if slot.fuel_type != FuelTypeKind::None {
                    for (dst_idx, dst_opt) in self.auth_inv.iter().enumerate() {
                        if i == dst_idx {
                            continue;
                        }
                        if let Some(dst) = dst_opt.as_ref() {
                            if dst.accepts_fuel_type == slot.fuel_type && dst.pct < 0.999 {
                                masks.inv_apply_inv_mask[i * NATIVE_V1_MAX_INV_SLOTS + dst_idx] = 1;
                                masks
                                    .inv_apply_inv_actions
                                    .insert((i as u8, dst_idx as u8), "ADDFUEL".to_owned());
                            }
                        }
                    }
                    // Ground `ADDFUEL` gated strictly on replicated `<FUELTYPE>_fueled` tag (NO hidden ground `fuel_pct`!).
                    for (ent_idx, ent) in entities.iter().enumerate() {
                        if ent.accepts_fuel_type == slot.fuel_type {
                            masks.inv_apply_world_mask[i * NATIVE_V1_MAX_ENT_SLOTS + ent_idx] = 1;
                            masks
                                .inv_apply_world_actions
                                .insert((i as u8, ent_idx as u8), "ADDFUEL".to_owned());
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
        }
        masks.recompute_verb_mask();

        ZeroCheatView {
            tick: self.tick,
            player: self.auth_player.clone(),
            env,
            inv: self.auth_inv.clone(),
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

    fn apply_rpc(&mut self, rpc: ClientRpc, reward: &mut f32) {
        match rpc {
            ClientRpc::DirectWalking { dx, dz } => {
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
                    self.auth_player.rot_deg = dz.atan2(dx).to_degrees();
                }
            }
            ClientRpc::StopWalking => {
                self.player_vel = Vec3::ZERO;
                self.auth_player.moving = false;
            }
            ClientRpc::LeftClick {
                action,
                target: Some(tgt),
                ..
            } => {
                if action == "ATTACK" {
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
                        if d <= 2.5 + ae.snap.phys_radius {
                            let new_hp = (ae.hp.unwrap() - weapon_dmg).max(0.0);
                            ae.hp = Some(new_hp);
                            *reward += weapon_dmg * 0.01;
                            if new_hp <= 0.0 {
                                ae.snap.is_dead_or_corpse = true;
                                ae.snap.is_aggroed = false;
                                ae.snap.primary_action = None;
                                ae.snap.primary_kind = PrimaryActionKind::None;
                                *reward += 5.0;
                            }
                        }
                    }
                } else if action == "PICKUP" {
                    if let Some(pos) = self
                        .auth_entities
                        .iter()
                        .position(|e| e.snap.guid == tgt && e.pickup_item.is_some())
                    {
                        let d = (self.auth_entities[pos].snap.x - self.auth_player.x)
                            .hypot(self.auth_entities[pos].snap.z - self.auth_player.z);
                        if d <= 3.5 {
                            if let Some(free_idx) = self.find_free_main_slot() {
                                let removed = self.auth_entities.remove(pos);
                                if let Some(mut item) = removed.pickup_item {
                                    if let Some(fp) = removed.fuel_pct {
                                        item.pct = fp;
                                    }
                                    refresh_inv_actions(&mut item, free_idx);
                                    self.auth_inv[free_idx] = Some(item);
                                    *reward += 0.1;
                                }
                            }
                        }
                    }
                } else if action == "CHOP" || action == "PICK" || action == "MINE" {
                    if let Some(ae) = self.auth_entities.iter().find(|e| e.snap.guid == tgt) {
                        let d = (ae.snap.x - self.auth_player.x)
                            .hypot(ae.snap.z - self.auth_player.z);
                        if d <= 3.5 {
                            *reward += 0.05;
                        }
                    }
                }
            }
            ClientRpc::RightClick {
                action,
                target: Some(tgt),
                ..
            } => {
                if action == "TURNOFF" {
                    if let Some(ae) = self.auth_entities.iter_mut().find(|e| e.snap.guid == tgt) {
                        if let Some(em) = ae.light_emitter.as_mut() {
                            em.enabled = false;
                        }
                        ae.snap.light_radius = 0.0;
                        ae.snap.secondary_action = Some("TURNON".to_owned());
                    }
                } else if action == "TURNON" {
                    if let Some(ae) = self.auth_entities.iter_mut().find(|e| e.snap.guid == tgt) {
                        if let Some(em) = ae.light_emitter.as_mut() {
                            em.enabled = true;
                        }
                        ae.snap.light_radius = 6.0;
                        ae.snap.secondary_action = Some("TURNOFF".to_owned());
                    }
                }
            }
            ClientRpc::UseItemFromInvTile { action, item_guid } => {
                let Some(idx) = self.find_inv_slot_by_guid(item_guid) else {
                    return;
                };
                match action.as_str() {
                    "EQUIP" => {
                        let eq_slot = self.auth_inv[idx]
                            .as_ref()
                            .map(|s| s.equip_slot)
                            .unwrap_or(EquipSlotKind::None);
                        let target_idx = match eq_slot {
                            EquipSlotKind::Hands => Some(0),
                            EquipSlotKind::Head => Some(1),
                            EquipSlotKind::Body => Some(2),
                            _ => None,
                        };
                        if let Some(dst) = target_idx {
                            if dst != idx {
                                self.auth_inv.swap(dst, idx);
                                if let Some(s) = self.auth_inv[dst].as_mut() {
                                    if s.prefab == "lantern" || s.prefab == "minerhat" {
                                        s.light_active = s.pct > 0.0;
                                    }
                                    refresh_inv_actions(s, dst);
                                }
                                if let Some(s) = self.auth_inv[idx].as_mut() {
                                    s.light_active = false;
                                    refresh_inv_actions(s, idx);
                                }
                            }
                        }
                    }
                    "UNEQUIP" => {
                        if idx < 3 {
                            if let Some(free) = self.find_free_main_slot() {
                                let mut item = self.auth_inv[idx].take().unwrap();
                                item.light_active = false;
                                refresh_inv_actions(&mut item, free);
                                self.auth_inv[free] = Some(item);
                            }
                        }
                    }
                    "EAT" => {
                        if let Some(slot) = self.auth_inv[idx].as_ref() {
                            self.auth_player.hp =
                                (self.auth_player.hp + slot.eat_hp).clamp(0.0, self.auth_player.hp_max);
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
                            self.auth_player.hp = (self.auth_player.hp + slot.healer_hp)
                                .clamp(0.0, self.auth_player.hp_max);
                        }
                        self.decrement_inv_slot(idx);
                    }
                    _ => {}
                }
            }
            ClientRpc::DropItemFromInvTile { item_guid, single } => {
                let Some(idx) = self.find_inv_slot_by_guid(item_guid) else {
                    return;
                };
                let Some(slot) = self.auth_inv[idx].clone() else {
                    return;
                };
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
                    if idx == 2 && (slot.prefab == "backpack" || slot.prefab == "krampus_sack") {
                        for ov in &mut self.auth_inv[18..32] {
                            *ov = None;
                        }
                    }
                }
                let mut dropped_item = slot.clone();
                dropped_item.guid = dropped_guid;
                dropped_item.count = if drop_one { 1 } else { slot.count };
                dropped_item.light_active = false;
                let mut ent = mk_entity_snap(
                    dropped_guid,
                    &slot.prefab,
                    self.auth_player.x,
                    self.auth_player.z,
                    0.3,
                );
                ent.is_inventoryitem = true;
                ent.accepts_fuel_type = slot.accepts_fuel_type;
                ent.primary_action = Some("PICKUP".to_owned());
                ent.primary_kind = PrimaryActionKind::Pickup;
                // Note: In DST, dropping a torch extinguishes it (`DropItemFromInvTile`);
                // a lit lantern continues shining on the ground!
                let emitter = if slot.prefab == "lantern" && slot.pct > 0.0 {
                    ent.light_radius = 6.0;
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
                self.auth_entities.push(AuthEntity {
                    snap: ent,
                    hp: None,
                    fuel_pct: (slot.accepts_fuel_type != FuelTypeKind::None).then_some(slot.pct),
                    is_mob: false,
                    light_emitter: emitter,
                    pickup_item: Some(dropped_item),
                });
            }
            ClientRpc::ControllerUseItemOnItemFromInvTile {
                action,
                dst_guid,
                src_guid,
            } if action == "ADDFUEL" && dst_guid != src_guid => {
                let Some(src_idx) = self.find_inv_slot_by_guid(src_guid) else {
                    return;
                };
                let Some(dst_idx) = self.find_inv_slot_by_guid(dst_guid) else {
                    return;
                };
                let compat = match (&self.auth_inv[src_idx], &self.auth_inv[dst_idx]) {
                    (Some(s), Some(d)) => {
                        s.fuel_type != FuelTypeKind::None && s.fuel_type == d.accepts_fuel_type
                    }
                    _ => false,
                };
                if compat {
                    if let Some(dst) = self.auth_inv[dst_idx].as_mut() {
                        dst.pct = (dst.pct + 0.35).min(1.0);
                    }
                    self.decrement_inv_slot(src_idx);
                    *reward += 0.1;
                }
            }
            ClientRpc::ControllerUseItemOnSceneFromInvTile {
                action,
                src_guid,
                target_guid,
            } if action == "ADDFUEL" => {
                let Some(src_idx) = self.find_inv_slot_by_guid(src_guid) else {
                    return;
                };
                let fuel_type = self.auth_inv[src_idx]
                    .as_ref()
                    .map(|s| s.fuel_type)
                    .unwrap_or(FuelTypeKind::None);
                if fuel_type != FuelTypeKind::None {
                    if let Some(ae) = self
                        .auth_entities
                        .iter_mut()
                        .find(|e| e.snap.guid == target_guid)
                    {
                        let d = (ae.snap.x - self.auth_player.x)
                            .hypot(ae.snap.z - self.auth_player.z);
                        if d <= 4.0 && ae.snap.accepts_fuel_type == fuel_type {
                            if let Some(fp) = ae.fuel_pct.as_mut() {
                                *fp = (*fp + 0.35).min(1.0);
                            }
                            self.decrement_inv_slot(src_idx);
                            *reward += 0.1;
                        }
                    }
                }
            }
            ClientRpc::MakeRecipeFromMenu { recipe } if recipe == "torch" => {
                let mut twigs_idx = None;
                let mut grass_idx = None;
                for (i, o) in self.auth_inv.iter().enumerate() {
                    if let Some(s) = o.as_ref() {
                        if s.prefab == "twigs" && s.count >= 2 && twigs_idx.is_none() {
                            twigs_idx = Some(i);
                        } else if s.prefab == "cutgrass" && s.count >= 2 && grass_idx.is_none() {
                            grass_idx = Some(i);
                        }
                    }
                }
                if let (Some(ti), Some(gi)) = (twigs_idx, grass_idx) {
                    self.decrement_inv_slot(ti);
                    self.decrement_inv_slot(ti);
                    self.decrement_inv_slot(gi);
                    self.decrement_inv_slot(gi);
                    if let Some(free) = self.find_free_main_slot() {
                        let mut torch =
                            mk_inv_slot(self.alloc_guid(), inv_slot_kind_for_index(free), "torch");
                        torch.is_equippable = true;
                        torch.equip_slot = EquipSlotKind::Hands;
                        torch.light_radius = 4.0;
                        refresh_inv_actions(&mut torch, free);
                        self.auth_inv[free] = Some(torch);
                        *reward += 0.2;
                    }
                }
            }
            _ => {}
        }
    }

    fn step_with_rpcs(&mut self, rpcs: Vec<ClientRpc>) -> (f32, bool) {
        for rpc in rpcs {
            self.rpc_queue.enqueue(self.tick, rpc);
        }

        let mut reward = 0.0f32;
        for _ in 0..self.ticks_per_step {
            self.due_buf.clear();
            self.rpc_queue.drain_due(self.tick, &mut self.due_buf);
            let mut due_list = std::mem::take(&mut self.due_buf);
            for q in due_list.drain(..) {
                self.apply_rpc(q.rpc, &mut reward);
            }
            self.due_buf = due_list;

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

            self.tick += 1;
            let live_snap = self.project_live_view();
            self.obs_ring.push(self.tick, live_snap);
        }

        self.step_count += 1;
        if let Some(delayed) = self.obs_ring.read_at(self.tick) {
            self.delivered_view = delayed.clone();
        }

        let has_mobs = self.auth_entities.iter().any(|e| e.is_mob);
        let all_mobs_dead = has_mobs
            && self
                .auth_entities
                .iter()
                .filter(|e| e.is_mob)
                .all(|e| e.hp.unwrap_or(0.0) <= 0.0);
        let done =
            all_mobs_dead || !self.auth_player.alive || self.step_count >= self.max_episode_steps;
        if done {
            self.episode_seq = self.episode_seq.wrapping_add(1);
            let next_seed = self
                .base_seed
                .wrapping_add(self.env_index as u64)
                .wrapping_add(self.episode_seq.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            self.reset(next_seed);
        }
        (reward, done)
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
}

impl SimPool {
    pub fn new(cfg: SimPoolConfig) -> Result<Self, RlError> {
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
        let total_bytes = obs_bytes
            .checked_add(id_bytes)
            .and_then(|b| b.checked_add(mask_elems))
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
            .enumerate()
            .for_each(|(i, (((env, obs), ids), mask_row))| {
                let do_reset = mask.map(|m| m[i] != 0).unwrap_or(true);
                if do_reset {
                    let s = seeds.map(|arr| arr[i]).unwrap_or_else(|| {
                        env.episode_seq = env.episode_seq.wrapping_add(1);
                        base_seed
                            .wrapping_add(i as u64)
                            .wrapping_add(env.episode_seq.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    });
                    env.reset(s);
                    env.write_encoded(obs, ids, mask_row);
                }
            });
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
            .for_each(|((((((env, rpcs), obs), ids), mask_row), rew), done)| {
                let (r, d) = env.step_with_rpcs(rpcs);
                *rew = r;
                *done = u8::from(d);
                env.write_encoded(obs, ids, mask_row);
            });

        Ok(())
    }

    pub fn step_into_uninit(
        &mut self,
        actions: &[NativeAction],
        rewards_out: &mut [MaybeUninit<f32>],
        dones_out: &mut [MaybeUninit<u8>],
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
            .for_each(|((((((env, rpcs), obs), ids), mask_row), rew), done)| {
                let (r, d) = env.step_with_rpcs(rpcs);
                rew.write(r);
                done.write(u8::from(d));
                env.write_encoded(obs, ids, mask_row);
            });

        Ok(())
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
    }
}
