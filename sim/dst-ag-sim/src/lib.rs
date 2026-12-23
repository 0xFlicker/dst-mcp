//! Clean-room 30 Hz Rust Ancient Guardian Arena simulator (`dst-ag-sim`).
//!
//! Public API:
//! - `ArenaEnv::new(config)` / `reset(seed)`
//! - `step(action)` (10 Hz = 3 ticks of 30 Hz simulation with Lag-Comp-OFF RTT queue)
//! - `step_single_tick()` (30 Hz exact discrete tick for parity/determinism checks)
//! - `observe()` -> `[f32; 156]` (camera-invariant client-visible features)
//! - `action_mask()` -> `ActionMask` (`alive == false` when done)

pub mod arena;
pub mod baseline;
pub mod config;
pub mod guardian;
pub mod json;
pub mod latency;
pub mod obs;
pub mod player;
pub mod replay;
pub mod rng;
pub mod shadows;

use arena::{dist, Arena, GroundLantern};
use config::*;
use guardian::{AgState, AncientGuardian};
use latency::{LatencyQueue, PolicyAction, VerbAction};
use obs::{build_action_mask, build_obs, ActionMask};
use player::{CraftKind, EatKind, HandItem, Player, SwingTarget};
use rng::Rng;
use shadows::{Shadow, ShadowKind, Tentacle};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Ongoing,
    AgKilled,
    WilsonDied,
    Timeout,
}

#[derive(Clone, Debug)]
pub struct StepResult {
    pub obs: [f32; OBS_DIM],
    pub reward: f32,
    /// Fires strictly ONCE on the transition into a terminal state.
    pub done: bool,
    pub outcome: Outcome,
    pub mask: ActionMask,
}

#[derive(Clone, Debug)]
pub struct ArenaEnv {
    pub config: SimConfig,
    pub seed: u64,
    pub rng: Rng,
    pub arena: Arena,
    pub player: Player,
    pub ag: AncientGuardian,
    pub shadows: Vec<Shadow>,
    pub tentacles: Vec<Tentacle>,
    pub latency: LatencyQueue,

    pub tick: u64,
    pub done: bool,
    pub terminal_paid: bool,
    pub outcome: Outcome,

    // Shadow spawning cooldowns (matches sanity <= 30 / 200 rule).
    pub shadow_spawn_cd: f32,
    pub tentacle_ambient_cd: f32,

    // Telemetry / truth-gate counters
    pub ag_hits_landed: u32,
    pub shadow_kills: u32,
    pub shadow_hits_taken: u32,
    pub ag_hits_taken: u32,
    pub cavein_hits_taken: u32,
    pub tentacle_hits_taken: u32,
    pub total_verbs_issued: u32,
    pub total_verbs_ok: u32,
    pub pending_shadow_target: Option<u32>,
    pub takeovers: u32, // Strictly 0 (no bot takeover or AFK kick ever exists)
    pub reward_damage_paid: f32,

    // Cached current active movement delivered from latency queue
    active_move_dir: u8,
}

impl ArenaEnv {
    pub fn new(config: SimConfig, seed: u64) -> Self {
        let mut rng = Rng::seed(seed);
        let kit = Self::sample_kit(&config, &mut rng);
        let arena = Arena::world7(&mut rng, if config.randomize { config.pillar_jitter } else { 0.0 });
        let mut player = Player::from_kit(&kit);
        player.update_lighting(&arena);
        let ag = AncientGuardian::spawn(kit.ag_x, kit.ag_z);
        let latency = LatencyQueue::new(config.latency.clone(), &mut rng);

        Self {
            config,
            seed,
            rng,
            arena,
            player,
            ag,
            shadows: Vec::with_capacity(MAX_SHADOWS),
            tentacles: Vec::with_capacity(MAX_TENTACLES),
            latency,
            tick: 0,
            done: false,
            terminal_paid: false,
            outcome: Outcome::Ongoing,
            shadow_spawn_cd: 3.0,
            tentacle_ambient_cd: 8.0,
            ag_hits_landed: 0,
            shadow_kills: 0,
            shadow_hits_taken: 0,
            ag_hits_taken: 0,
            cavein_hits_taken: 0,
            tentacle_hits_taken: 0,
            total_verbs_issued: 0,
            total_verbs_ok: 0,
            pending_shadow_target: None,
            takeovers: 0,
            reward_damage_paid: 0.0,
            active_move_dir: 0,
        }
    }

    fn sample_kit(config: &SimConfig, rng: &mut Rng) -> StartingKit {
        let mut kit = config.kit.clone();
        if config.randomize {
            kit.hp = rng.range_f32(90.0, 150.0);
            kit.sanity = rng.range_f32(0.0, 80.0);
            kit.hambat_freshness = rng.range_f32(0.25, 0.90);
            kit.head_pct = rng.range_f32(0.40, 1.00);
            kit.lantern_pct = rng.range_f32(0.40, 1.00);
            let ang = rng.range_f32(0.0, std::f32::consts::TAU);
            let r = rng.range_f32(13.0, 18.0);
            kit.start_x = (ARENA_CENTER_X + ang.cos() * r).clamp(ARENA_CENTER_X - 15.0, ARENA_CENTER_X + 15.0);
            kit.start_z = (ARENA_CENTER_Z + ang.sin() * r).clamp(ARENA_CENTER_Z - 15.0, ARENA_CENTER_Z + 15.0);
        }
        kit
    }

    pub fn reset(&mut self, seed: u64) -> [f32; OBS_DIM] {
        *self = Self::new(self.config.clone(), seed);
        self.observe()
    }

    #[inline]
    pub fn sim_time(&self) -> f32 {
        (self.tick as f32) * DT
    }

    pub fn observe(&self) -> [f32; OBS_DIM] {
        let mut out = [0.0f32; OBS_DIM];
        build_obs(&self.player, &self.ag, &self.arena, &self.shadows, &self.tentacles, &mut out);
        out
    }

    pub fn observe_into(&self, out: &mut [f32; OBS_DIM]) {
        build_obs(&self.player, &self.ag, &self.arena, &self.shadows, &self.tentacles, out);
    }

    pub fn action_mask(&self) -> ActionMask {
        build_action_mask(&self.player, &self.ag, &self.shadows, &self.arena, self.done)
    }

    /// Deterministic state fingerprint for scheduler/parallel/cross-arch checks.
    pub fn state_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix_u64 = |v: u64| {
            h ^= v;
            h = h.wrapping_mul(0x0100_0000_01b3);
        };
        mix_u64(self.tick);
        mix_u64(self.player.x.to_bits() as u64);
        mix_u64(self.player.z.to_bits() as u64);
        mix_u64(self.player.hp.to_bits() as u64);
        mix_u64(self.player.sanity.to_bits() as u64);
        mix_u64(self.player.lantern_fuel.to_bits() as u64);
        mix_u64(self.ag.x.to_bits() as u64);
        mix_u64(self.ag.z.to_bits() as u64);
        mix_u64(self.ag.hp.to_bits() as u64);
        mix_u64(self.ag.state as u64);
        mix_u64(self.shadows.len() as u64);
        for s in &self.shadows {
            mix_u64(s.x.to_bits() as u64);
            mix_u64(s.z.to_bits() as u64);
            mix_u64(s.hp.to_bits() as u64);
        }
        mix_u64(self.tentacles.len() as u64);
        mix_u64(self.arena.pillars.len() as u64);
        h
    }

    /// Advance 1 policy step (10 Hz = `TICKS_PER_ACTION` = 3 simulation ticks at 30 Hz).
    pub fn step(&mut self, action: PolicyAction) -> StepResult {
        if self.done {
            return StepResult {
                obs: self.observe(),
                reward: 0.0,
                done: false, // Terminal fires strictly once!
                outcome: self.outcome,
                mask: ActionMask::dead(),
            };
        }

        let prev_ag_dmg = self.ag.total_damage_taken;
        let prev_shadow_kills = self.shadow_kills;
        self.latency.push(self.tick, action, &mut self.rng);

        for _ in 0..TICKS_PER_ACTION {
            if self.done {
                break;
            }
            self.step_single_tick();
        }

        let mut reward = -0.0005;
        let dmg_delta = (self.ag.total_damage_taken - prev_ag_dmg).max(0.0);
        let dmg_r = (5.0 * (dmg_delta / AG_MAX_HP)).min((5.0 - self.reward_damage_paid).max(0.0));
        reward += dmg_r;
        self.reward_damage_paid += dmg_r;

        if self.shadow_kills > prev_shadow_kills {
            reward += 0.05 * ((self.shadow_kills - prev_shadow_kills) as f32);
        }

        let mut emit_done = false;
        if self.done && !self.terminal_paid {
            self.terminal_paid = true;
            emit_done = true;
            match self.outcome {
                Outcome::AgKilled => reward += 10.0,
                Outcome::WilsonDied | Outcome::Timeout => reward -= 10.0,
                Outcome::Ongoing => {}
            }
        }

        StepResult {
            obs: self.observe(),
            reward,
            done: emit_done,
            outcome: self.outcome,
            mask: self.action_mask(),
        }
    }

    /// Deliver any ready RPCs and advance exactly one 30 Hz simulation tick.
    pub fn step_single_tick(&mut self) {
        if self.done {
            return;
        }

        let cmds = self.latency.drain_ready(self.tick);
        for cmd in cmds {
            self.apply_action(cmd);
        }

        self.advance_physics_tick();
    }

    /// Helper for parity replays: inject a continuous world-space movement vector directly
    /// through the latency queue (without compass quantization).
    pub fn set_free_walk_dir(&mut self, dir: Option<(f32, f32)>) {
        self.player.free_dir = dir;
        if let Some((dx, dz)) = dir {
            if dx * dx + dz * dz >= 1e-4 {
                self.player.moving = true;
            } else {
                self.player.moving = false;
            }
        }
    }

    fn apply_action(&mut self, cmd: PolicyAction) {
        if self.player.dead {
            return;
        }
        self.active_move_dir = cmd.move_dir;
        self.player.free_dir = None;
        self.player.last_verb = cmd.verb;

        // Movement cancels active craft/eat immediately, and cancels swing recovery AFTER Frame 8
        // (or cancels the whole swing if issued before Frame 8).
        if cmd.move_dir != 0 && self.player.flinch_rem <= 0.0 {
            if self.player.craft_kind.is_some() {
                self.player.craft_kind = None;
                self.player.craft_rem = 0.0;
            }
            if self.player.eat_kind.is_some() {
                self.player.eat_kind = None;
                self.player.eat_rem = 0.0;
            }
            if self.player.swing_active && cmd.verb == VerbAction::None {
                self.player.swing_active = false;
                self.player.chain_armed = false;
                self.player.swing_target = None;
                self.player.next_swing_target = None;
            }
            self.player.move_dir = cmd.move_dir;
            self.player.moving = true;
            self.pending_shadow_target = None;
        } else if cmd.move_dir == 0 && cmd.verb == VerbAction::None {
            self.player.move_dir = 0;
            self.player.moving = false;
        }

        if cmd.verb == VerbAction::None {
            return;
        }
        self.total_verbs_issued += 1;

        let ok = match cmd.verb {
            VerbAction::None => true,
            VerbAction::AttackAg => self.issue_attack_target(SwingTarget::Ag),
            VerbAction::AttackNearestBeak => {
                let tid = self.find_nearest_shadow(true);
                match tid {
                    Some(id) => self.issue_attack_target(SwingTarget::Shadow(id)),
                    None => false,
                }
            }
            VerbAction::AttackNearestCrawler => {
                let tid = self.find_nearest_shadow(false);
                match tid {
                    Some(id) => self.issue_attack_target(SwingTarget::Shadow(id)),
                    None => false,
                }
            }
            VerbAction::EquipHambat => {
                if self.player.has_hambat {
                    self.player.hands = HandItem::Hambat;
                    true
                } else {
                    false
                }
            }
            VerbAction::EquipLantern => {
                if self.player.has_lantern_carried && self.player.lantern_fuel > 0.0 {
                    self.player.hands = HandItem::Lantern;
                    true
                } else {
                    false
                }
            }
            VerbAction::EquipTorch => {
                if self.player.torch_cnt > 0 {
                    if self.player.torch_fuel <= 0.0 {
                        self.player.torch_fuel = TORCH_FULL_SECS;
                    }
                    self.player.hands = HandItem::Torch;
                    true
                } else {
                    false
                }
            }
            VerbAction::DropLantern => {
                if self.player.has_lantern_carried && self.player.ground_lantern.is_none() {
                    self.player.has_lantern_carried = false;
                    self.player.ground_lantern = Some(GroundLantern {
                        x: self.player.x,
                        z: self.player.z,
                    });
                    if self.player.hands == HandItem::Lantern {
                        self.player.hands = HandItem::None;
                    }
                    true
                } else {
                    false
                }
            }
            VerbAction::PickupLantern => {
                if let Some(gl) = &self.player.ground_lantern {
                    if dist(self.player.x, self.player.z, gl.x, gl.z) <= 3.2 {
                        self.player.ground_lantern = None;
                        self.player.has_lantern_carried = true;
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            }
            VerbAction::EatGlowberry => {
                if self.player.glow_cnt > 0 && !self.player.is_busy() {
                    self.player.moving = false;
                    self.player.move_dir = 0;
                    self.player.eat_kind = Some(EatKind::Glowberry);
                    self.player.eat_rem = GLOWBERRY_EAT_SECS;
                    true
                } else {
                    false
                }
            }
            VerbAction::EatBluecap => {
                if self.player.blue_cnt > 0 && !self.player.is_busy() {
                    self.player.moving = false;
                    self.player.move_dir = 0;
                    self.player.eat_kind = Some(EatKind::Bluecap);
                    self.player.eat_rem = BLUECAP_EAT_SECS;
                    true
                } else {
                    false
                }
            }
            VerbAction::CraftFootballhat => {
                if self.player.can_craft_hat() && !self.player.is_busy() {
                    self.player.moving = false;
                    self.player.move_dir = 0;
                    self.player.craft_kind = Some(CraftKind::Footballhat);
                    self.player.craft_rem = FOOTBALLHAT_CRAFT_SECS;
                    true
                } else {
                    false
                }
            }
            VerbAction::CraftTorch => {
                if self.player.can_craft_torch() && !self.player.is_busy() {
                    self.player.moving = false;
                    self.player.move_dir = 0;
                    self.player.craft_kind = Some(CraftKind::Torch);
                    self.player.craft_rem = TORCH_CRAFT_SECS;
                    true
                } else {
                    false
                }
            }
            VerbAction::RefuelLantern => {
                let near_gl = self
                    .player
                    .ground_lantern
                    .as_ref()
                    .map_or(false, |gl| dist(self.player.x, self.player.z, gl.x, gl.z) <= 3.2);
                if self.player.bulb_cnt > 0
                    && self.player.lantern_fuel < LANTERN_FULL_SECS - 1.0
                    && (self.player.has_lantern_carried || near_gl)
                {
                    self.player.bulb_cnt -= 1;
                    self.player.lantern_fuel =
                        (self.player.lantern_fuel + LANTERN_BULB_REFUEL_SECS).min(LANTERN_FULL_SECS);
                    true
                } else {
                    false
                }
            }
        };
        if ok {
            self.total_verbs_ok += 1;
        }
    }

    fn find_nearest_shadow(&self, want_beak: bool) -> Option<u32> {
        let mut best: Option<(f32, u32)> = None;
        for s in &self.shadows {
            let is_beak = matches!(s.kind, ShadowKind::Terrorbeak | ShadowKind::RuinsNightmare);
            if is_beak != want_beak {
                continue;
            }
            if !self.player.can_see_point(&self.arena, s.x, s.z) {
                continue;
            }
            let d = dist(self.player.x, self.player.z, s.x, s.z);
            if best.map_or(true, |(bd, _)| d < bd) {
                best = Some((d, s.id));
            }
        }
        best.map(|(_, id)| id)
    }

    fn issue_attack_target(&mut self, target: SwingTarget) -> bool {
        if self.player.is_busy() {
            return false;
        }
        let (tx, tz, range) = match target {
            SwingTarget::Ag => {
                if self.ag.state == AgState::Dead {
                    return false;
                }
                (self.ag.x, self.ag.z, WILSON_BASE_ATTACK_RANGE + AG_PHYSICS_RADIUS + 0.65)
            }
            SwingTarget::Shadow(id) => match self.shadows.iter().find(|s| s.id == id) {
                Some(s) => (s.x, s.z, SHADOW_ATK_HIT_REACH + 0.9),
                None => return false,
            },
        };
        if !self.player.can_see_point(&self.arena, tx, tz) {
            return false;
        }
        // Native server-side `chainattack_cb`: issuing AttackButton while already swinging
        // queues `next_swing_target` for exact Frame 13 (0.433 s) without clobbering the
        // current in-flight swing's Frame-8 target!
        if self.player.swing_active {
            self.player.chain_armed = true;
            self.player.next_swing_target = Some(target);
            return true;
        }
        if self.player.swing_cd > 0.0 {
            return false;
        }
        let d = dist(self.player.x, self.player.z, tx, tz);
        if d > range {
            // Mirror DST RPC.LeftClick(ATTACK): approach if shadow is just outside swing reach.
            if let SwingTarget::Shadow(id) = target {
                self.pending_shadow_target = Some(id);
            }
            return true;
        }
        self.pending_shadow_target = None;
        self.player.moving = false;
        self.player.move_dir = 0;
        self.player.swing_active = true;
        self.player.swing_timer = 0.0;
        self.player.swing_hit_done = false;
        self.player.swing_target = Some(target);
        self.player.rot_rad = (tz - self.player.z).atan2(tx - self.player.x);
        true
    }

    fn advance_physics_tick(&mut self) {
        self.tick += 1;

        // 1. Player movement (6.0 u/s) if not busy/flinching/swinging.
        let prev_px = self.player.x;
        let prev_pz = self.player.z;
        if !self.player.dead && !self.player.is_busy() && !self.player.swing_active {
            let move_vec = if let Some(fv) = self.player.free_dir {
                let len = (fv.0 * fv.0 + fv.1 * fv.1).sqrt();
                if len >= 1e-4 {
                    Some((fv.0 / len, fv.1 / len))
                } else {
                    None
                }
            } else if let Some(id) = self.pending_shadow_target {
                if let Some(s) = self.shadows.iter().find(|s| s.id == id) {
                    let sd = dist(self.player.x, self.player.z, s.x, s.z);
                    if sd <= 3.55 {
                        self.pending_shadow_target = None;
                        let _ = self.issue_attack_target(SwingTarget::Shadow(id));
                        None
                    } else {
                        Some(((s.x - self.player.x) / sd, (s.z - self.player.z) / sd))
                    }
                } else {
                    self.pending_shadow_target = None;
                    None
                }
            } else if self.player.moving {
                PolicyAction::move_vec(self.active_move_dir)
            } else {
                None
            };

            if let Some((ux, uz)) = move_vec {
                let raw_x = self.player.x + ux * WILSON_MOVE_SPEED * DT;
                let raw_z = self.player.z + uz * WILSON_MOVE_SPEED * DT;
                let (mut nx, mut nz) = self.arena.resolve_player_pos(raw_x, raw_z);
                // Prevent walking straight inside AG's solid center capsule (2.3u).
                if self.ag.state != AgState::Dead {
                    let d_new = dist(nx, nz, self.ag.x, self.ag.z);
                    let d_old = dist(self.player.x, self.player.z, self.ag.x, self.ag.z);
                    if d_new < 2.3 && d_new < d_old {
                        let gx_dx = (nx - self.ag.x) / d_new.max(0.01);
                        let gx_dz = (nz - self.ag.z) / d_new.max(0.01);
                        let slid = self.arena.resolve_player_pos(
                            self.ag.x + gx_dx * 2.31,
                            self.ag.z + gx_dz * 2.31,
                        );
                        nx = slid.0;
                        nz = slid.1;
                    }
                }
                self.player.x = nx;
                self.player.z = nz;
                self.player.rot_rad = uz.atan2(ux);
                self.player.moving = true;
            }
        }
        self.player.vx = (self.player.x - prev_px) / DT;
        self.player.vz = (self.player.z - prev_pz) / DT;

        // 2. Player melee swing resolution (Frame 8 hit / Frame 13 chainattack_cb).
        if !self.player.dead && self.player.swing_active {
            self.player.swing_timer += DT;
            if !self.player.swing_hit_done && self.player.swing_timer >= WILSON_HIT_FRAME_SECS {
                self.player.swing_hit_done = true;
                self.resolve_player_hit();
            }
            if self.player.swing_timer >= WILSON_CHAIN_FRAME_SECS {
                if self.player.chain_armed {
                    let next_tgt = self.player.next_swing_target.take().or(self.player.swing_target);
                    self.player.chain_armed = false;
                    self.player.swing_active = false;
                    self.player.swing_cd = 0.0;
                    if let Some(t) = next_tgt {
                        let _ = self.issue_attack_target(t);
                    }
                } else {
                    self.player.swing_active = false;
                    self.player.swing_timer = 0.0;
                    self.player.swing_target = None;
                    self.player.next_swing_target = None;
                }
            }
        }

        // 3. Survival / lighting / Charlie tick.
        let ag_d_san = if self.ag.state != AgState::Dead {
            dist(self.player.x, self.player.z, self.ag.x, self.ag.z)
        } else {
            f32::INFINITY
        };
        self.player.tick_survival(DT, &self.arena, ag_d_san);

        // 4. Arena falling cave-ins & obstacle timers.
        let impacts = self.arena.tick(DT);
        for (ix, iz) in impacts {
            if !self.player.dead && dist(self.player.x, self.player.z, ix, iz) <= PILLAR_FALLING_HIT_RADIUS {
                self.player.apply_damage(PILLAR_FALLING_RAW_DAMAGE);
                self.cavein_hits_taken += 1;
            }
        }

        // 5. Ancient Guardian tick.
        let ag_ev = self.ag.tick(DT, self.player.x, self.player.z, &mut self.arena, &mut self.rng);
        if ag_ev.player_raw_dmg > 0.0 && !self.player.dead {
            self.player.apply_damage(ag_ev.player_raw_dmg);
            self.ag_hits_taken += 1;
        }
        if let Some((kx, kz)) = ag_ev.player_knockback {
            let (nx, nz) = self.arena.resolve_player_pos(self.player.x + kx, self.player.z + kz);
            self.player.x = nx;
            self.player.z = nz;
        }
        if let Some((tx, tz)) = ag_ev.spawn_tentacle_at {
            if self.tentacles.len() < MAX_TENTACLES {
                let tid = self.arena.alloc_id();
                self.tentacles.push(Tentacle::spawn_blood_puddle(tid, tx, tz));
            }
        }

        // 6. Phase 2 periodic `bigshadowtentacle` spawns (blood puddles drop near AG, not teleported underfoot on Wilson!).
        if self.ag.phase2 && self.ag.state != AgState::Dead && self.ag.state != AgState::StunLoop {
            self.tentacle_ambient_cd -= DT;
            if self.tentacle_ambient_cd <= 0.0 {
                self.tentacle_ambient_cd = self.rng.range_f32(12.0, 18.0);
                if self.tentacles.len() < MAX_TENTACLES {
                    let ang = self.rng.range_f32(0.0, std::f32::consts::TAU);
                    let r = self.rng.range_f32(2.5, 7.0);
                    let (tx, tz) = self.arena.clamp(
                        self.ag.x + ang.cos() * r,
                        self.ag.z + ang.sin() * r,
                    );
                    let tid = self.arena.alloc_id();
                    self.tentacles.push(Tentacle::spawn_blood_puddle(tid, tx, tz));
                }
            }
        }

        // 7. Tentacles tick.
        for t in &mut self.tentacles {
            if let Some(raw_dmg) = t.tick(DT, self.player.x, self.player.z) {
                if !self.player.dead {
                    self.player.apply_damage(raw_dmg);
                    self.tentacle_hits_taken += 1;
                }
            }
        }
        self.tentacles.retain(|t| !t.expired());

        // 8. Sanity nightmare spawns (<= 15% = 30 / 200 sanity).
        self.shadow_spawn_cd -= DT;
        if !self.player.dead && self.player.sanity <= SHADOW_SPAWN_SANITY_VAL && self.shadow_spawn_cd <= 0.0 {
            let max_desired = if self.player.sanity <= 12.0 { 3 } else if self.player.sanity <= 22.0 { 2 } else { 1 };
            if self.shadows.len() < max_desired && self.shadows.len() < MAX_SHADOWS {
                let kind = if self.config.spawn_ruins_nightmare && self.ag.phase2 && self.rng.chance(0.25) {
                    ShadowKind::RuinsNightmare
                } else if self.player.sanity <= 15.0 && self.rng.chance(0.55) {
                    ShadowKind::Terrorbeak
                } else {
                    ShadowKind::CrawlingHorror
                };
                let ang = self.rng.range_f32(0.0, std::f32::consts::TAU);
                let r = self.rng.range_f32(9.0, 14.0);
                let (sx, sz) = self.arena.clamp(
                    self.player.x + ang.cos() * r,
                    self.player.z + ang.sin() * r,
                );
                let sid = self.arena.alloc_id();
                self.shadows.push(Shadow::spawn(sid, kind, sx, sz));
                self.shadow_spawn_cd = if self.player.sanity <= 10.0 { 8.0 } else { 13.0 };
            } else {
                self.shadow_spawn_cd = 4.0;
            }
        }

        // 9. Shadows tick.
        for s in &mut self.shadows {
            if let Some(raw_dmg) = s.tick(DT, self.player.x, self.player.z, &self.arena) {
                if !self.player.dead {
                    self.player.apply_damage(raw_dmg);
                    self.shadow_hits_taken += 1;
                }
            }
        }

        // 10. Terminal checks.
        if self.ag.state == AgState::Dead {
            self.done = true;
            self.outcome = Outcome::AgKilled;
        } else if self.player.dead {
            self.done = true;
            self.outcome = Outcome::WilsonDied;
        } else if self.tick >= self.config.max_ticks as u64 {
            self.done = true;
            self.outcome = Outcome::Timeout;
        }
    }

    fn resolve_player_hit(&mut self) {
        let Some(target) = self.player.swing_target else {
            return;
        };
        let dmg = self.player.weapon_damage();
        match target {
            SwingTarget::Ag => {
                if self.ag.state == AgState::Dead {
                    return;
                }
                let d = dist(self.player.x, self.player.z, self.ag.x, self.ag.z);
                if d <= WILSON_BASE_ATTACK_RANGE + AG_PHYSICS_RADIUS + 0.65
                    && self.player.can_see_point(&self.arena, self.ag.x, self.ag.z)
                {
                    let (killed, _p2) = self.ag.take_damage(dmg);
                    self.ag_hits_landed += 1;
                    if killed {
                        self.done = true;
                        self.outcome = Outcome::AgKilled;
                    }
                }
            }
            SwingTarget::Shadow(id) => {
                let mut killed_idx = None;
                let mut san_gain = 0.0;
                if let Some((idx, s)) = self
                    .shadows
                    .iter_mut()
                    .enumerate()
                    .find(|(_, s)| s.id == id)
                {
                    let d = dist(self.player.x, self.player.z, s.x, s.z);
                    if d <= SHADOW_ATK_HIT_REACH + 0.9
                        && self.player.can_see_point(&self.arena, s.x, s.z)
                    {
                        let (killed, _tele, sg) =
                            s.take_hit(dmg, self.player.x, self.player.z, &self.arena, &mut self.rng);
                        if killed {
                            killed_idx = Some(idx);
                            san_gain = sg;
                        }
                    }
                }
                if let Some(idx) = killed_idx {
                    self.shadows.remove(idx);
                    self.shadow_kills += 1;
                    self.player.sanity = (self.player.sanity + san_gain).min(WILSON_MAX_SANITY);
                }
            }
        }
    }
}
