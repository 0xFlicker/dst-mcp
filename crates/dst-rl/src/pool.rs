//! Multi-threaded vectorized `SimPool` (backed by `rayon` + flat contiguous observation & mask
//! buffers) with Lag-Comp-OFF FIFO `RpcDelayQueue` and strict `ZeroCheatView` projection.
//!
//! # Structural Separation (`F-007`, `F-008`, `F-009`, `F-010`, `F-042`)
//! - **Authoritative state (`auth_player`, `auth_mobs`, ...)** is completely separate from the
//!   client-visible delayed observation (`delivered_view`). Walking `> 34u` away hides a mob from
//!   `delivered_view` without deleting it from `auth_mobs` or prematurely ending the episode.
//! - **Tick-boundary alignment:** Commands queued at `tick` drain at `deliver_tick <= tick`
//!   BEFORE motion integration and BEFORE `tick += 1`, matching `dst_sim::Simulation::step_tick`.
//! - **Sim-tick observation delay:** `ObsDelayRing` records snapshots on EVERY simulation tick
//!   so `obs_delay_ticks = D` is always measured in exact 30 Hz simulation ticks regardless of
//!   `ticks_per_step`.
//! - **Bounded allocation:** `MAX_POOL_ENVS` + checked buffer sizes + `try_reserve_exact` reject
//!   excessive `num_envs` cleanly without aborting.

use std::mem::MaybeUninit;

use dst_core::{DeterministicRng, Guid, Vec3, PLAYER_REVEAL_RADIUS, TICK_DT_F32};
use dst_world::{
    world_tiles, GroundCreep, LightEmitter, LightWorld, MapExplorer, RoadManager, ShardKind,
    WorldMap,
};
use rayon::prelude::*;

use crate::error::RlError;
use crate::latency::{
    try_translate_ag_action, try_translate_combat_action, ClientRpc, LatencyConfig, ObsDelayRing,
    QueuedRpc, RpcDelayQueue,
};
use crate::zero_cheat::{
    AgV2ObsTracker, ClientEntitySnap, ClientHazardSnap, ClientLootSnap, ClientPlayerSnap,
    ClientWorldEnv, CombatV2ObsTracker, LocalObstacle, ZeroCheatView, AG_V2_MOVE_ACTIONS,
    AG_V2_OBS_DIM, AG_V2_VERB_ACTIONS, COMBAT_V2_MOVE_ACTIONS, COMBAT_V2_OBS_DIM,
    COMBAT_V2_VERB_ACTIONS,
};

/// Hard ceiling on parallel environments per `SimPool` (`F-042`).
pub const MAX_POOL_ENVS: usize = 4096;
/// Hard ceiling on total contiguous flat buffer memory per `SimPool` (`256 MiB`, `F-042`).
pub const MAX_POOL_BUFFER_BYTES: usize = 256 * 1024 * 1024;

/// Observation & action space profile for a [`SimPool`].
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolMode {
    CombatV2 = 0,
    AgV2 = 1,
}

impl PoolMode {
    pub fn from_u32(v: u32) -> Result<Self, RlError> {
        match v {
            0 => Ok(Self::CombatV2),
            1 => Ok(Self::AgV2),
            other => Err(RlError::Pool(format!("unknown PoolMode {other}"))),
        }
    }

    pub const fn obs_dim(self) -> usize {
        match self {
            Self::CombatV2 => COMBAT_V2_OBS_DIM,
            Self::AgV2 => AG_V2_OBS_DIM,
        }
    }

    pub const fn move_dim(self) -> usize {
        match self {
            Self::CombatV2 => COMBAT_V2_MOVE_ACTIONS,
            Self::AgV2 => AG_V2_MOVE_ACTIONS,
        }
    }

    pub const fn verb_dim(self) -> usize {
        match self {
            Self::CombatV2 => COMBAT_V2_VERB_ACTIONS,
            Self::AgV2 => AG_V2_VERB_ACTIONS,
        }
    }
}

/// Configuration for creating a parallel [`SimPool`].
#[derive(Clone, Debug)]
pub struct SimPoolConfig {
    pub num_envs: usize,
    pub mode: PoolMode,
    pub base_seed: u64,
    pub ticks_per_step: u32,
    pub max_episode_steps: u32,
    pub latency: LatencyConfig,
}

impl Default for SimPoolConfig {
    fn default() -> Self {
        Self {
            num_envs: 4,
            mode: PoolMode::CombatV2,
            base_seed: 42,
            ticks_per_step: 2, // 15 Hz decisions at 30 Hz DST sim ticks
            max_episode_steps: 900,
            latency: LatencyConfig::headless_zero(),
        }
    }
}

/// Authoritative evaluator-side opponent record (HP NEVER enters [`ZeroCheatView`]).
#[derive(Clone, Debug)]
struct AuthMob {
    snap: ClientEntitySnap,
    hp: f32,
}

/// One isolated RL worker environment enforcing strict `ZeroCheatView` and Lag-Comp-OFF RPCs.
struct WorkerEnv {
    mode: PoolMode,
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

    // Authoritative simulation state (NEVER overwritten by ObsDelayRing, NEVER pruned by obs range!).
    auth_player: ClientPlayerSnap,
    auth_mobs: Vec<AuthMob>,
    auth_pillars: Vec<ClientEntitySnap>,
    auth_hazards: Vec<ClientHazardSnap>,
    auth_loot: Vec<ClientLootSnap>,

    // Delivered client-observable delayed view handed to the actor/encoder.
    delivered_view: ZeroCheatView,
    combat_tracker: CombatV2ObsTracker,
    ag_tracker: AgV2ObsTracker,
    due_buf: Vec<QueuedRpc>,
}

impl WorkerEnv {
    fn new(
        mode: PoolMode,
        seed: u64,
        ticks_per_step: u32,
        max_episode_steps: u32,
        latency: LatencyConfig,
    ) -> Self {
        let shard = match mode {
            PoolMode::CombatV2 => ShardKind::Surface,
            PoolMode::AgV2 => ShardKind::Caves,
        };
        let default_tile = if shard == ShardKind::Caves {
            world_tiles::BRICK
        } else {
            world_tiles::GRASS
        };
        let map = WorldMap::new(32, 32, default_tile);
        let roads = RoadManager::new();
        let creep = GroundCreep::new(32, 32);
        let lights = if shard == ShardKind::Caves {
            LightWorld::new_dark()
        } else {
            LightWorld::new()
        };
        let explorer = MapExplorer::new(32, 32);

        let mut env = Self {
            mode,
            shard,
            map,
            roads,
            creep,
            lights,
            explorer,
            rng: DeterministicRng::seed_from_u64(seed),
            rpc_queue: RpcDelayQueue::new(latency, seed ^ 0x9E37_79B9_7F4A_7C15),
            obs_ring: ObsDelayRing::new(latency.obs_delay_ticks),
            tick: 0,
            step_count: 0,
            max_episode_steps,
            ticks_per_step: ticks_per_step.max(1),
            player_vel: Vec3::ZERO,
            auth_player: ClientPlayerSnap::default(),
            auth_mobs: Vec::new(),
            auth_pillars: Vec::new(),
            auth_hazards: Vec::new(),
            auth_loot: Vec::new(),
            delivered_view: ZeroCheatView::default(),
            combat_tracker: CombatV2ObsTracker::new(),
            ag_tracker: AgV2ObsTracker::new(),
            due_buf: Vec::new(),
        };
        env.reset(seed);
        env
    }

    fn reset(&mut self, seed: u64) {
        self.rng = DeterministicRng::seed_from_u64(seed);
        self.rpc_queue = RpcDelayQueue::new(self.rpc_queue.config(), seed ^ 0x9E37_79B9_7F4A_7C15);
        self.obs_ring.clear();
        self.combat_tracker.reset();
        self.ag_tracker.reset();
        self.explorer.reset();
        self.lights = if self.shard == ShardKind::Caves {
            let mut lw = LightWorld::new_dark();
            // Ground lantern illuminating Wilson's starting camp in Caves AG arena:
            // radius=1.4, intensity=0.65, falloff=0.7 -> calculated_radius = 6.01u (`LIGHT_CUTOFF=0.01`).
            // Wilson at (0,0) is 1.0u away (lit!), while an unlit AG at dist=8.0u is >= 7.0u
            // away in EVERY direction (strictly hidden in darkness at t=0 — `F-006`).
            lw.upsert_emitter(LightEmitter {
                guid: Guid(200),
                enabled: true,
                pos: Vec3::new(-1.0, 0.0, 0.0),
                radius: 1.4,
                intensity: 0.65,
                falloff: 0.7,
                colour: [1.0, 0.9, 0.75],
                disable_on_scene_removal: true,
            });
            lw
        } else {
            LightWorld::new()
        };
        self.tick = 0;
        self.step_count = 0;
        self.player_vel = Vec3::ZERO;

        let mut player = ClientPlayerSnap {
            hands: Some(
                if self.mode == PoolMode::AgV2 {
                    "hambat"
                } else {
                    "axe"
                }
                .to_string(),
            ),
            head: Some("footballhat".to_string()),
            head_pct: 1.0,
            ..Default::default()
        };
        player.inv.hambat_cnt = u32::from(self.mode == PoolMode::AgV2);
        player.inv.hambat_pct = 1.0;
        player.inv.axe_cnt = u32::from(self.mode == PoolMode::CombatV2);
        player.inv.has_lantern_carried = self.mode == PoolMode::AgV2;
        player.inv.lantern_pct = if self.mode == PoolMode::AgV2 { 1.0 } else { 0.0 };

        let spawn_ang = (self.rng.next_f64() as f32) * std::f32::consts::TAU;
        let spawn_dist = 8.0f32;
        let (mob_prefab, mob_r, mob_hp) = match self.mode {
            PoolMode::CombatV2 => ("spider", 0.5, 100.0),
            PoolMode::AgV2 => ("minotaur", 1.75, 10_000.0),
        };
        let mob = ClientEntitySnap {
            guid: Guid(100),
            prefab: mob_prefab.to_string(),
            x: spawn_ang.cos() * spawn_dist,
            y: 0.0,
            z: spawn_ang.sin() * spawn_dist,
            vx: 0.0,
            vz: 0.0,
            rot_rad: 0.0,
            phys_radius: mob_r,
            anim: "idle_loop".to_string(),
            anim_frame: 0,
            tags: vec!["hostile".to_string(), "monster".to_string()],
            light_radius: 0.0,
            is_hostile: true,
            is_targeting_player: true,
            is_attacking: false,
            is_burning: false,
            is_sleeping: false,
            is_dead: false,
            can_see: true,
            can_attack: true,
        };

        self.auth_player = player;
        self.auth_mobs = vec![AuthMob {
            snap: mob,
            hp: mob_hp,
        }];
        self.auth_pillars.clear();
        self.auth_hazards.clear();
        if self.mode == PoolMode::AgV2 {
            self.auth_hazards.push(ClientHazardSnap {
                guid: Guid(200),
                prefab: "lantern".to_string(),
                x: -1.0,
                y: 0.0,
                z: 0.0,
                vx: 0.0,
                vz: 0.0,
                radius: 4.5,
                is_damaging: false,
                is_light_source: true,
                is_active_or_landed: true,
                is_interactable: true,
                is_destructible: false,
                can_see: true,
            });
        }
        self.auth_loot.clear();

        // Ensure Lag-Comp-OFF declaration is queued on episode join.
        self.rpc_queue
            .enqueue(0, ClientRpc::SetMovementPredictionEnabled { enabled: false });

        let snap = self.project_live_view();
        self.obs_ring.push(0, snap.clone());
        self.delivered_view = snap;
    }

    /// Derives a fresh strict zero-cheat client projection from authoritative state (`F-006`/`F-007`/`F-008`).
    fn project_live_view(&mut self) -> ZeroCheatView {
        let ppos = Vec3::new(self.auth_player.x, 0.0, self.auth_player.z);
        self.explorer
            .reveal_area(&self.map, ppos, PLAYER_REVEAL_RADIUS);

        let mut view = ZeroCheatView {
            world: ClientWorldEnv {
                shard: if self.shard == ShardKind::Caves {
                    "caves".to_string()
                } else {
                    "surface".to_string()
                },
                is_caves: self.shard == ShardKind::Caves,
                phase: "day".to_string(),
                nightmare_phase: "calm".to_string(),
                is_fullmoon: false,
                day: 1.0,
                sim_t: (self.tick as f32) * TICK_DT_F32,
                tick: self.tick,
            },
            player: self.auth_player.clone(),
            mobs: self.auth_mobs.iter().map(|am| am.snap.clone()).collect(),
            hazards: self.auth_hazards.clone(),
            loot: self.auth_loot.clone(),
            pillars: self.auth_pillars.clone(),
            ..Default::default()
        };

        let obs_caps: Vec<LocalObstacle> = self
            .auth_pillars
            .iter()
            .map(|pl| LocalObstacle {
                x: pl.x,
                z: pl.z,
                radius: pl.phys_radius + 0.5,
            })
            .collect();
        view.refresh_world_sensors(
            self.shard,
            &self.map,
            &self.roads,
            &self.creep,
            &self.lights,
            &obs_caps,
        );
        // Sync player's own terrain/light flags onto authoritative player record for speed calcs.
        self.auth_player.on_web = view.player.on_web;
        self.auth_player.on_road = view.player.on_road;
        self.auth_player.light_val = view.player.light_val;
        self.auth_player.in_light = view.player.in_light;
        view
    }

    /// Executes one pre-validated policy step (`ticks_per_step` 30 Hz ticks), returning `(reward, done)`.
    ///
    /// - Receives already-validated `rpcs` translated against `delivered_view` before ANY worker
    ///   in the pool is mutated (`F-013`).
    /// - Enqueues RPCs at `self.tick`, then for each sim tick drains due RPCs at `self.tick`
    ///   BEFORE integrating motion and BEFORE incrementing `self.tick += 1` (`F-010`).
    /// - Records a fresh zero-cheat snapshot into `ObsDelayRing` on EVERY sim tick (`F-009`).
    /// - Computes termination strictly from authoritative encounter state (`F-007`/`F-008`).
    fn step_with_rpcs(&mut self, rpcs: Vec<ClientRpc>) -> (f32, bool) {
        for rpc in rpcs {
            self.rpc_queue.enqueue(self.tick, rpc);
        }

        let mut reward = 0.0f32;
        for _ in 0..self.ticks_per_step {
            // Step 1 (matches Simulation::step_tick): Drain due RPCs at current tick BEFORE motion & tick++.
            self.due_buf.clear();
            self.rpc_queue.drain_due(self.tick, &mut self.due_buf);

            for q in self.due_buf.drain(..) {
                match q.rpc {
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
                        self.auth_player.anim = "run_loop".to_string();
                    }
                    ClientRpc::StopWalking => {
                        self.player_vel = Vec3::ZERO;
                        self.auth_player.moving = false;
                        self.auth_player.anim = "idle_loop".to_string();
                    }
                    ClientRpc::LeftClick {
                        action,
                        target: Some(tgt),
                        ..
                    } if action == "ATTACK" => {
                        if let Some(am) = self
                            .auth_mobs
                            .iter_mut()
                            .find(|am| am.snap.guid == tgt && am.hp > 0.0)
                        {
                            let d = (am.snap.x - self.auth_player.x)
                                .hypot(am.snap.z - self.auth_player.z);
                            if d <= 2.5 + am.snap.phys_radius {
                                let dmg = if self.mode == PoolMode::AgV2 {
                                    59.5
                                } else {
                                    27.2
                                };
                                am.hp = (am.hp - dmg).max(0.0);
                                reward += dmg * 0.01;
                                if am.hp <= 0.0 {
                                    am.snap.is_dead = true;
                                    am.snap.can_attack = false;
                                    reward += 5.0;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }

            // Step 2: Integrate authoritative player motion clamped to passable ground.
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

            // Step 4: Advance authoritative tick and push exact per-tick snapshot to ObsDelayRing.
            self.tick += 1;
            let live_snap = self.project_live_view();
            self.obs_ring.push(self.tick, live_snap);
        }

        self.step_count += 1;
        if let Some(delayed) = self.obs_ring.read_at(self.tick) {
            self.delivered_view = delayed.clone();
        }

        // Termination depends strictly on authoritative encounter state (NEVER on obs-filtered mobs!).
        let all_dead = !self.auth_mobs.is_empty() && self.auth_mobs.iter().all(|am| am.hp <= 0.0);
        let done =
            all_dead || !self.auth_player.alive || self.step_count >= self.max_episode_steps;
        (reward, done)
    }

    fn write_encoded(
        &mut self,
        obs_slice: &mut [f32],
        move_mask: &mut [u8],
        verb_mask: &mut [u8],
    ) {
        match self.mode {
            PoolMode::CombatV2 => {
                let o: &mut [f32; COMBAT_V2_OBS_DIM] = obs_slice.try_into().unwrap();
                let mm: &mut [u8; COMBAT_V2_MOVE_ACTIONS] = move_mask.try_into().unwrap();
                let vm: &mut [u8; COMBAT_V2_VERB_ACTIONS] = verb_mask.try_into().unwrap();
                self.combat_tracker
                    .encode_frame(&self.delivered_view, o, mm, vm);
            }
            PoolMode::AgV2 => {
                let o: &mut [f32; AG_V2_OBS_DIM] = obs_slice.try_into().unwrap();
                let mm: &mut [u8; AG_V2_MOVE_ACTIONS] = move_mask.try_into().unwrap();
                let vm: &mut [u8; AG_V2_VERB_ACTIONS] = verb_mask.try_into().unwrap();
                self.ag_tracker
                    .encode_frame(&self.delivered_view, o, mm, vm);
            }
        }
    }
}

fn try_alloc_zeroed<T: Clone>(count: usize, zero: T, label: &str) -> Result<Vec<T>, RlError> {
    let mut v = Vec::new();
    v.try_reserve_exact(count)
        .map_err(|e| RlError::Pool(format!("failed allocating {label} ({count} elems): {e}")))?;
    v.resize(count, zero);
    Ok(v)
}

/// Multi-threaded vectorized pool of isolated zero-cheat RL environments.
pub struct SimPool {
    cfg: SimPoolConfig,
    envs: Vec<WorkerEnv>,
    obs_buf: Vec<f32>,
    move_mask_buf: Vec<u8>,
    verb_mask_buf: Vec<u8>,
}

impl SimPool {
    pub fn new(cfg: SimPoolConfig) -> Result<Self, RlError> {
        if cfg.num_envs == 0 || cfg.num_envs > MAX_POOL_ENVS {
            return Err(RlError::Pool(format!(
                "num_envs {} out of supported range 1..={MAX_POOL_ENVS}",
                cfg.num_envs
            )));
        }

        let obs_dim = cfg.mode.obs_dim();
        let move_dim = cfg.mode.move_dim();
        let verb_dim = cfg.mode.verb_dim();

        let obs_elems = cfg
            .num_envs
            .checked_mul(obs_dim)
            .ok_or_else(|| RlError::Pool("obs buffer length overflow".to_string()))?;
        let move_elems = cfg
            .num_envs
            .checked_mul(move_dim)
            .ok_or_else(|| RlError::Pool("move_mask buffer length overflow".to_string()))?;
        let verb_elems = cfg
            .num_envs
            .checked_mul(verb_dim)
            .ok_or_else(|| RlError::Pool("verb_mask buffer length overflow".to_string()))?;

        let obs_bytes = obs_elems
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| RlError::Pool("obs byte size overflow".to_string()))?;
        let total_bytes = obs_bytes
            .checked_add(move_elems)
            .and_then(|b| b.checked_add(verb_elems))
            .ok_or_else(|| RlError::Pool("total pool byte size overflow".to_string()))?;
        if total_bytes > MAX_POOL_BUFFER_BYTES {
            return Err(RlError::Pool(format!(
                "pool buffer requirement {total_bytes} bytes exceeds limit {MAX_POOL_BUFFER_BYTES}"
            )));
        }

        let obs_buf = try_alloc_zeroed(obs_elems, 0.0f32, "obs_buf")?;
        let move_mask_buf = try_alloc_zeroed(move_elems, 0u8, "move_mask_buf")?;
        let verb_mask_buf = try_alloc_zeroed(verb_elems, 0u8, "verb_mask_buf")?;

        let mut envs = Vec::new();
        envs.try_reserve_exact(cfg.num_envs)
            .map_err(|e| RlError::Pool(format!("failed reserving worker envs: {e}")))?;
        for i in 0..cfg.num_envs {
            envs.push(WorkerEnv::new(
                cfg.mode,
                cfg.base_seed.wrapping_add(i as u64),
                cfg.ticks_per_step,
                cfg.max_episode_steps,
                cfg.latency,
            ));
        }

        let mut pool = Self {
            obs_buf,
            move_mask_buf,
            verb_mask_buf,
            cfg,
            envs,
        };
        pool.refresh_buffers();
        Ok(pool)
    }

    pub fn num_envs(&self) -> usize {
        self.cfg.num_envs
    }

    pub fn mode(&self) -> PoolMode {
        self.cfg.mode
    }

    pub fn obs_dim(&self) -> usize {
        self.cfg.mode.obs_dim()
    }

    pub fn move_dim(&self) -> usize {
        self.cfg.mode.move_dim()
    }

    pub fn verb_dim(&self) -> usize {
        self.cfg.mode.verb_dim()
    }

    pub fn obs_buffer(&self) -> &[f32] {
        &self.obs_buf
    }

    pub fn move_mask_buffer(&self) -> &[u8] {
        &self.move_mask_buf
    }

    pub fn verb_mask_buffer(&self) -> &[u8] {
        &self.verb_mask_buf
    }

    /// Returns the actor-visible delayed [`ZeroCheatView`] for environment `idx`.
    pub fn env_view(&self, idx: usize) -> Option<&ZeroCheatView> {
        self.envs.get(idx).map(|e| &e.delivered_view)
    }

    /// Evaluator-only helper exposing authoritative player XZ position (for latency invariance tests).
    pub fn eval_player_pos(&self, idx: usize) -> Option<(f32, f32)> {
        self.envs
            .get(idx)
            .map(|e| (e.auth_player.x, e.auth_player.z))
    }

    /// Evaluator-only helper exposing authoritative alive mob count.
    pub fn eval_alive_mob_count(&self, idx: usize) -> Option<usize> {
        self.envs
            .get(idx)
            .map(|e| e.auth_mobs.iter().filter(|m| m.hp > 0.0).count())
    }

    /// Resets environments indicated by `mask` (or all if `mask` is `None`), using `seeds` when provided.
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
        let obs_dim = self.obs_dim();
        let move_dim = self.move_dim();
        let verb_dim = self.verb_dim();
        let base_seed = self.cfg.base_seed;
        // F-072: Only reset and re-encode environments selected by `mask` so untouched workers
        // keep their exact observation/mask rows and stateful tracker histories bit-for-bit.
        self.envs
            .par_iter_mut()
            .zip(self.obs_buf.par_chunks_exact_mut(obs_dim))
            .zip(self.move_mask_buf.par_chunks_exact_mut(move_dim))
            .zip(self.verb_mask_buf.par_chunks_exact_mut(verb_dim))
            .enumerate()
            .for_each(|(i, (((env, obs), mm), vm))| {
                let do_reset = mask.map(|m| m[i] != 0).unwrap_or(true);
                if do_reset {
                    let s = seeds
                        .map(|arr| arr[i])
                        .unwrap_or_else(|| base_seed.wrapping_add(i as u64).wrapping_add(env.tick));
                    env.reset(s);
                    env.write_encoded(obs, mm, vm);
                }
            });
        Ok(())
    }

    fn validate_and_plan_rpcs(
        &self,
        move_actions: &[u8],
        verb_actions: &[u8],
    ) -> Result<Vec<Vec<ClientRpc>>, RlError> {
        let n = self.cfg.num_envs;
        let mut planned = Vec::with_capacity(n);
        for i in 0..n {
            let rpcs = match self.cfg.mode {
                PoolMode::CombatV2 => try_translate_combat_action(
                    move_actions[i],
                    verb_actions[i],
                    None,
                    None,
                    &self.envs[i].delivered_view,
                )?,
                PoolMode::AgV2 => try_translate_ag_action(
                    move_actions[i],
                    verb_actions[i],
                    &self.envs[i].delivered_view,
                )?,
            };
            planned.push(rpcs);
        }
        Ok(planned)
    }

    /// Steps all environments in parallel via `rayon`, validating every action BEFORE mutating any
    /// worker (`F-013`) and writing observations, masks, rewards & dones.
    pub fn step(
        &mut self,
        move_actions: &[u8],
        verb_actions: &[u8],
        rewards_out: &mut [f32],
        dones_out: &mut [u8],
    ) -> Result<(), RlError> {
        let n = self.cfg.num_envs;
        if move_actions.len() != n
            || verb_actions.len() != n
            || rewards_out.len() != n
            || dones_out.len() != n
        {
            return Err(RlError::Pool(format!(
                "action/output slices must all have length num_envs ({n})"
            )));
        }

        // F-013: Pre-validate and translate ALL actions before mutating any worker environment.
        let planned_rpcs = self.validate_and_plan_rpcs(move_actions, verb_actions)?;

        let obs_dim = self.obs_dim();
        let move_dim = self.move_dim();
        let verb_dim = self.verb_dim();

        self.envs
            .par_iter_mut()
            .zip(planned_rpcs.into_par_iter())
            .zip(self.obs_buf.par_chunks_exact_mut(obs_dim))
            .zip(self.move_mask_buf.par_chunks_exact_mut(move_dim))
            .zip(self.verb_mask_buf.par_chunks_exact_mut(verb_dim))
            .zip(rewards_out.par_iter_mut())
            .zip(dones_out.par_iter_mut())
            .for_each(|((((((env, rpcs), obs), mm), vm), rew), done)| {
                let (r, d) = env.step_with_rpcs(rpcs);
                *rew = r;
                *done = u8::from(d);
                env.write_encoded(obs, mm, vm);
            });

        Ok(())
    }

    /// Steps all environments in parallel into potentially uninitialized output buffers (`F-041`),
    /// validating every action BEFORE mutating any worker or output slot (`F-013`).
    ///
    /// On `Ok(())`, every element of `rewards_out` and `dones_out` is guaranteed initialized.
    /// On `Err(_)`, no worker environment is mutated.
    pub fn step_into_uninit(
        &mut self,
        move_actions: &[u8],
        verb_actions: &[u8],
        rewards_out: &mut [MaybeUninit<f32>],
        dones_out: &mut [MaybeUninit<u8>],
    ) -> Result<(), RlError> {
        let n = self.cfg.num_envs;
        if move_actions.len() != n
            || verb_actions.len() != n
            || rewards_out.len() != n
            || dones_out.len() != n
        {
            return Err(RlError::Pool(format!(
                "action/output slices must all have length num_envs ({n})"
            )));
        }

        // F-013: Pre-validate and translate ALL actions before mutating any worker or output slot.
        let planned_rpcs = self.validate_and_plan_rpcs(move_actions, verb_actions)?;

        let obs_dim = self.obs_dim();
        let move_dim = self.move_dim();
        let verb_dim = self.verb_dim();

        self.envs
            .par_iter_mut()
            .zip(planned_rpcs.into_par_iter())
            .zip(self.obs_buf.par_chunks_exact_mut(obs_dim))
            .zip(self.move_mask_buf.par_chunks_exact_mut(move_dim))
            .zip(self.verb_mask_buf.par_chunks_exact_mut(verb_dim))
            .zip(rewards_out.par_iter_mut())
            .zip(dones_out.par_iter_mut())
            .for_each(|((((((env, rpcs), obs), mm), vm), rew), done)| {
                let (r, d) = env.step_with_rpcs(rpcs);
                rew.write(r);
                done.write(u8::from(d));
                env.write_encoded(obs, mm, vm);
            });

        Ok(())
    }

    fn refresh_buffers(&mut self) {
        let obs_dim = self.obs_dim();
        let move_dim = self.move_dim();
        let verb_dim = self.verb_dim();
        self.envs
            .par_iter_mut()
            .zip(self.obs_buf.par_chunks_exact_mut(obs_dim))
            .zip(self.move_mask_buf.par_chunks_exact_mut(move_dim))
            .zip(self.verb_mask_buf.par_chunks_exact_mut(verb_dim))
            .for_each(|(((env, obs), mm), vm)| {
                env.write_encoded(obs, mm, vm);
            });
    }
}
