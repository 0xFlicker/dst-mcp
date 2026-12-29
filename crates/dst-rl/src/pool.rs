//! Multi-threaded vectorized `SimPool` (backed by `rayon` + flat contiguous observation & mask
//! buffers) with Lag-Comp-OFF FIFO `RpcDelayQueue` and strict `ZeroCheatView` projection.
//!
//! Ready to swap its per-worker simulation backend directly onto `dst_sim::Simulation` once
//! Stage 3 completes, while providing a fast deterministic zero-cheat world/arena stepper today.

use dst_core::{DeterministicRng, Guid, Vec3, PLAYER_REVEAL_RADIUS, TICK_DT_F32};
use dst_world::{world_tiles, GroundCreep, LightWorld, MapExplorer, RoadManager, ShardKind, WorldMap};
use rayon::prelude::*;

use crate::error::RlError;
use crate::latency::{
    translate_ag_action, translate_combat_action, ClientRpc, LatencyConfig, ObsDelayRing,
    QueuedRpc, RpcDelayQueue,
};
use crate::zero_cheat::{
    ClientEntitySnap, ClientPlayerSnap, ClientWorldEnv, LocalObstacle, ZeroCheatView,
    AG_V2_MOVE_ACTIONS, AG_V2_OBS_DIM, AG_V2_VERB_ACTIONS, COMBAT_V2_MOVE_ACTIONS,
    COMBAT_V2_OBS_DIM, COMBAT_V2_VERB_ACTIONS,
};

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
    view: ZeroCheatView,
    /// Evaluator-only hidden mob HP (NEVER placed into `ZeroCheatView`!).
    eval_mob_hp: Vec<f32>,
    due_buf: Vec<QueuedRpc>,
}

impl WorkerEnv {
    fn new(mode: PoolMode, seed: u64, ticks_per_step: u32, max_episode_steps: u32, latency: LatencyConfig) -> Self {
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
            view: ZeroCheatView::default(),
            eval_mob_hp: Vec::new(),
            due_buf: Vec::new(),
        };
        env.reset(seed);
        env
    }

    fn reset(&mut self, seed: u64) {
        self.rng = DeterministicRng::seed_from_u64(seed);
        self.rpc_queue = RpcDelayQueue::new(self.rpc_queue.config(), seed ^ 0x9E37_79B9_7F4A_7C15);
        self.obs_ring.clear();
        self.explorer.reset();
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
        self.eval_mob_hp = vec![mob_hp];

        self.view = ZeroCheatView {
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
                sim_t: 0.0,
                tick: 0,
            },
            player,
            mobs: vec![mob],
            ..Default::default()
        };

        // Ensure Lag-Comp-OFF declaration is queued on episode join.
        self.rpc_queue
            .enqueue(0, ClientRpc::SetMovementPredictionEnabled { enabled: false });
        self.refresh_observation();
    }

    fn refresh_observation(&mut self) {
        let ppos = Vec3::new(self.view.player.x, 0.0, self.view.player.z);
        self.explorer.reveal_area(&self.map, ppos, PLAYER_REVEAL_RADIUS);
        let obs_caps: Vec<LocalObstacle> = self
            .view
            .pillars
            .iter()
            .map(|pl| LocalObstacle {
                x: pl.x,
                z: pl.z,
                radius: pl.phys_radius + 0.5,
            })
            .collect();
        self.view.refresh_world_sensors(
            self.shard,
            &self.map,
            &self.roads,
            &self.creep,
            &self.lights,
            &obs_caps,
        );
    }

    /// Executes one policy step (`ticks_per_step` 30 Hz ticks), returning `(reward, done)`.
    fn step(&mut self, move_dir: u8, verb: u8) -> (f32, bool) {
        let rpcs = match self.mode {
            PoolMode::CombatV2 => translate_combat_action(move_dir, verb, &self.view),
            PoolMode::AgV2 => translate_ag_action(move_dir, verb, &self.view),
        };
        for rpc in rpcs {
            self.rpc_queue.enqueue(self.tick, rpc);
        }

        let mut reward = 0.0f32;
        for _ in 0..self.ticks_per_step {
            self.tick += 1;
            self.due_buf.clear();
            self.rpc_queue.drain_due(self.tick, &mut self.due_buf);

            for q in self.due_buf.drain(..) {
                match q.rpc {
                    ClientRpc::DirectWalking { dx, dz } => {
                        let spd = if self.view.player.on_web {
                            3.6
                        } else if self.view.player.on_road {
                            7.8
                        } else {
                            6.0
                        };
                        self.player_vel = Vec3::new(dx * spd, 0.0, dz * spd);
                        self.view.player.moving = true;
                        self.view.player.anim = "run_loop".to_string();
                    }
                    ClientRpc::StopWalking => {
                        self.player_vel = Vec3::ZERO;
                        self.view.player.moving = false;
                        self.view.player.anim = "idle_loop".to_string();
                    }
                    ClientRpc::LeftClick {
                        action,
                        target: Some(tgt),
                        ..
                    } if action == "ATTACK" => {
                        if let Some((idx, m)) = self
                            .view
                            .mobs
                            .iter_mut()
                            .enumerate()
                            .find(|(_, m)| m.guid == tgt && !m.is_dead)
                        {
                            let d = (m.x - self.view.player.x).hypot(m.z - self.view.player.z);
                            if d <= 2.5 + m.phys_radius {
                                let dmg = if self.mode == PoolMode::AgV2 {
                                    59.5
                                } else {
                                    27.2
                                };
                                self.eval_mob_hp[idx] = (self.eval_mob_hp[idx] - dmg).max(0.0);
                                reward += dmg * 0.01;
                                if self.eval_mob_hp[idx] <= 0.0 {
                                    m.is_dead = true;
                                    reward += 5.0;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }

            // Integrate player motion clamped to passable ground.
            let nx = self.view.player.x + self.player_vel.x * TICK_DT_F32;
            let nz = self.view.player.z + self.player_vel.z * TICK_DT_F32;
            if self.map.is_passable_at_point(nx, 0.0, nz, false) {
                self.view.player.x = nx;
                self.view.player.z = nz;
                self.view.player.vx = self.player_vel.x;
                self.view.player.vz = self.player_vel.z;
            } else {
                self.view.player.vx = 0.0;
                self.view.player.vz = 0.0;
            }

            self.view.world.tick = self.tick;
            self.view.world.sim_t = (self.tick as f32) * TICK_DT_F32;
        }

        self.step_count += 1;
        self.refresh_observation();
        let delayed_view = self.obs_ring.push_and_read(self.view.clone());
        self.view = delayed_view;

        let all_dead = self.view.mobs.iter().all(|m| m.is_dead);
        let done = all_dead || !self.view.player.alive || self.step_count >= self.max_episode_steps;
        (reward, done)
    }

    fn write_encoded(&self, obs_slice: &mut [f32], move_mask: &mut [u8], verb_mask: &mut [u8]) {
        match self.mode {
            PoolMode::CombatV2 => {
                let o: &mut [f32; COMBAT_V2_OBS_DIM] = obs_slice.try_into().unwrap();
                let mm: &mut [u8; COMBAT_V2_MOVE_ACTIONS] = move_mask.try_into().unwrap();
                let vm: &mut [u8; COMBAT_V2_VERB_ACTIONS] = verb_mask.try_into().unwrap();
                self.view.encode_combat_v2(o, mm, vm);
            }
            PoolMode::AgV2 => {
                let o: &mut [f32; AG_V2_OBS_DIM] = obs_slice.try_into().unwrap();
                let mm: &mut [u8; AG_V2_MOVE_ACTIONS] = move_mask.try_into().unwrap();
                let vm: &mut [u8; AG_V2_VERB_ACTIONS] = verb_mask.try_into().unwrap();
                self.view.encode_ag_v2(o, mm, vm);
            }
        }
    }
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
        if cfg.num_envs == 0 {
            return Err(RlError::Pool("num_envs must be >= 1".to_string()));
        }
        let envs: Vec<WorkerEnv> = (0..cfg.num_envs)
            .map(|i| {
                WorkerEnv::new(
                    cfg.mode,
                    cfg.base_seed.wrapping_add(i as u64),
                    cfg.ticks_per_step,
                    cfg.max_episode_steps,
                    cfg.latency,
                )
            })
            .collect();

        let obs_dim = cfg.mode.obs_dim();
        let move_dim = cfg.mode.move_dim();
        let verb_dim = cfg.mode.verb_dim();
        let mut pool = Self {
            obs_buf: vec![0.0; cfg.num_envs * obs_dim],
            move_mask_buf: vec![0; cfg.num_envs * move_dim],
            verb_mask_buf: vec![0; cfg.num_envs * verb_dim],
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

    pub fn env_view(&self, idx: usize) -> Option<&ZeroCheatView> {
        self.envs.get(idx).map(|e| &e.view)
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
        let base_seed = self.cfg.base_seed;
        self.envs
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, env)| {
                let do_reset = mask.map(|m| m[i] != 0).unwrap_or(true);
                if do_reset {
                    let s = seeds
                        .map(|arr| arr[i])
                        .unwrap_or_else(|| base_seed.wrapping_add(i as u64).wrapping_add(env.tick));
                    env.reset(s);
                }
            });
        self.refresh_buffers();
        Ok(())
    }

    /// Steps all environments in parallel via `rayon`, writing observations, masks, rewards & dones.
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

        let obs_dim = self.obs_dim();
        let move_dim = self.move_dim();
        let verb_dim = self.verb_dim();

        self.envs
            .par_iter_mut()
            .zip(self.obs_buf.par_chunks_exact_mut(obs_dim))
            .zip(self.move_mask_buf.par_chunks_exact_mut(move_dim))
            .zip(self.verb_mask_buf.par_chunks_exact_mut(verb_dim))
            .zip(rewards_out.par_iter_mut())
            .zip(dones_out.par_iter_mut())
            .enumerate()
            .for_each(|(i, (((((env, obs), mm), vm), rew), done))| {
                let (r, d) = env.step(move_actions[i], verb_actions[i]);
                *rew = r;
                *done = u8::from(d);
                env.write_encoded(obs, mm, vm);
            });

        Ok(())
    }

    fn refresh_buffers(&mut self) {
        let obs_dim = self.obs_dim();
        let move_dim = self.move_dim();
        let verb_dim = self.verb_dim();
        self.envs
            .par_iter()
            .zip(self.obs_buf.par_chunks_exact_mut(obs_dim))
            .zip(self.move_mask_buf.par_chunks_exact_mut(move_dim))
            .zip(self.verb_mask_buf.par_chunks_exact_mut(verb_dim))
            .for_each(|(((env, obs), mm), vm)| {
                env.write_encoded(obs, mm, vm);
            });
    }
}
