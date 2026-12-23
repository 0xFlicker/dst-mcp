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

    // Shadow population & spawn task (shadowcreaturespawner.lua) & AG tentacle check ticks (minotaur.lua: 0.2s).
    pub shadow_target_pop: usize,
    pub shadow_pop_cd: f32,
    pub shadow_spawn_cd: Option<f32>,
    pub tentacle_check_ticks: u32,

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
        if config.randomize {
            // Ensure randomized spawn positions never overlap jittered pillars or walls.
            let (px, pz) = arena.resolve_player_pos(player.x, player.z);
            player.x = px;
            player.z = pz;
        }
        let ag = AncientGuardian::spawn(kit.ag_x, kit.ag_z);
        player.update_lighting(&arena, ag.fire_pos());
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
            shadow_target_pop: 0,
            // Native shadowcreaturespawner evaluates population immediately; spawntask starts on target change.
            shadow_pop_cd: 0.0,
            shadow_spawn_cd: None,
            tentacle_check_ticks: 0,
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
            let r = rng.range_f32(13.0, 19.0);
            kit.start_x = (CAVEIN_CENTER_X + ang.cos() * r).clamp(ARENA_CENTER_X - (ARENA_HALF_X - 2.0), ARENA_CENTER_X + (ARENA_HALF_X - 2.0));
            kit.start_z = (CAVEIN_CENTER_Z + ang.sin() * r).clamp(ARENA_CENTER_Z - (ARENA_HALF_Z - 2.0), ARENA_CENTER_Z + (ARENA_HALF_Z - 2.0));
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

    /// Deterministic state fingerprint covering all transition-relevant state
    /// (RNG words, ordered latency queue, player/AG/pillar/shadow/tentacle timers and targets).
    pub fn state_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix_u64 = |v: u64| {
            h ^= v;
            h = h.wrapping_mul(0x0100_0000_01b3);
        };
        let mix_f32 = |mix: &mut dyn FnMut(u64), v: f32| {
            mix(v.to_bits() as u64);
        };
        mix_u64(self.tick);
        mix_u64(self.done as u64);
        mix_u64(self.terminal_paid as u64);
        mix_u64(self.outcome as u64);
        mix_u64(self.active_move_dir as u64);
        mix_u64(match self.pending_shadow_target { Some(id) => 1u64 << 32 | id as u64, None => 0 });
        for w in self.rng.state_words() {
            mix_u64(w);
        }
        mix_u64(self.latency.last_deliver_tick());
        mix_f32(&mut mix_u64, self.latency.episode_mean_ms());
        let lcfg = self.latency.config();
        mix_f32(&mut mix_u64, lcfg.mean_ms);
        mix_f32(&mut mix_u64, lcfg.jitter_ms);
        mix_f32(&mut mix_u64, lcfg.min_ms);
        mix_f32(&mut mix_u64, lcfg.max_ms);
        mix_u64(self.latency.pending_len() as u64);
        for (dtk, mv, v) in self.latency.iter_pending() {
            mix_u64(dtk);
            mix_u64(((mv as u64) << 8) | v as u64);
        }
        mix_u64(self.config.max_ticks as u64);
        mix_u64(((self.config.randomize as u64) << 1) | self.config.spawn_ruins_nightmare as u64);
        mix_f32(&mut mix_u64, self.config.pillar_jitter);
        mix_u64(self.shadow_target_pop as u64);
        mix_f32(&mut mix_u64, self.shadow_pop_cd);
        match self.shadow_spawn_cd {
            Some(cd) => {
                mix_u64(1);
                mix_f32(&mut mix_u64, cd);
            }
            None => mix_u64(0),
        }
        mix_u64(self.tentacle_check_ticks as u64);
        mix_f32(&mut mix_u64, self.reward_damage_paid);

        // Player state
        let p = &self.player;
        mix_f32(&mut mix_u64, p.x);
        mix_f32(&mut mix_u64, p.z);
        mix_f32(&mut mix_u64, p.vx);
        mix_f32(&mut mix_u64, p.vz);
        mix_f32(&mut mix_u64, p.hp);
        mix_f32(&mut mix_u64, p.hunger);
        mix_f32(&mut mix_u64, p.sanity);
        mix_u64(p.insane as u64);
        mix_u64(p.move_dir as u64);
        mix_u64(p.moving as u64);
        mix_u64(p.dead as u64);
        mix_u64(p.hands as u64);
        mix_u64(p.has_hambat as u64);
        mix_f32(&mut mix_u64, p.hambat_freshness);
        mix_u64(p.swing_active as u64);
        mix_f32(&mut mix_u64, p.swing_timer);
        mix_u64(p.swing_hit_done as u64);
        mix_u64(p.chain_armed as u64);
        mix_f32(&mut mix_u64, p.swing_cd);
        mix_u64(match p.swing_target {
            None => 0,
            Some(SwingTarget::Ag) => 1,
            Some(SwingTarget::Shadow(id)) => 2 | ((id as u64) << 8),
        });
        mix_u64(match p.next_swing_target {
            None => 0,
            Some(SwingTarget::Ag) => 1,
            Some(SwingTarget::Shadow(id)) => 2 | ((id as u64) << 8),
        });
        mix_u64(match p.combat_target {
            None => 0,
            Some(SwingTarget::Ag) => 1,
            Some(SwingTarget::Shadow(id)) => 2 | ((id as u64) << 8),
        });
        mix_u64(match p.last_combat_target {
            None => 0,
            Some(SwingTarget::Ag) => 1,
            Some(SwingTarget::Shadow(id)) => 2 | ((id as u64) << 8),
        });
        mix_f32(&mut mix_u64, p.last_start_attack_rem);
        mix_f32(&mut mix_u64, p.flinch_rem);
        mix_u64(match p.craft_kind { None => 0, Some(CraftKind::Footballhat) => 1, Some(CraftKind::Torch) => 2 });
        mix_f32(&mut mix_u64, p.craft_rem);
        mix_u64(match p.eat_kind { None => 0, Some(EatKind::Glowberry) => 1, Some(EatKind::Bluecap) => 2 });
        mix_f32(&mut mix_u64, p.eat_rem);
        mix_f32(&mut mix_u64, p.head_durability);
        mix_u64(p.spare_hats as u64);
        mix_u64(p.has_lantern_carried as u64);
        mix_f32(&mut mix_u64, p.lantern_fuel);
        mix_u64(p.ground_lantern.is_some() as u64);
        if let Some(gl) = &p.ground_lantern {
            mix_f32(&mut mix_u64, gl.x);
            mix_f32(&mut mix_u64, gl.z);
        }
        mix_u64(p.torch_cnt as u64);
        mix_f32(&mut mix_u64, p.torch_fuel);
        mix_f32(&mut mix_u64, p.glow_rem);
        mix_u64(p.glow_cnt as u64);
        mix_u64(p.blue_cnt as u64);
        mix_u64(p.bulb_cnt as u64);
        mix_u64(p.skin_cnt as u64);
        mix_u64(p.grass_cnt as u64);
        mix_u64(p.twigs_cnt as u64);
        mix_u64(p.dark_ticks as u64);
        mix_f32(&mut mix_u64, p.dark_timer);
        mix_f32(&mut mix_u64, p.charlie_target);
        mix_u64(((p.charlie_warned as u64) << 1) | p.charlie_has_struck as u64);

        // AG state
        let a = &self.ag;
        mix_f32(&mut mix_u64, a.x);
        mix_f32(&mut mix_u64, a.z);
        mix_f32(&mut mix_u64, a.rot_rad);
        mix_f32(&mut mix_u64, a.hp);
        mix_u64(a.phase2 as u64);
        mix_u64(a.state as u64);
        mix_u64(a.state_ticks as u64);
        mix_f32(&mut mix_u64, a.atk_cd);
        mix_f32(&mut mix_u64, a.leap_cd);
        mix_u64(a.melee_hit_done as u64);
        mix_f32(&mut mix_u64, a.charge_dx);
        mix_f32(&mut mix_u64, a.charge_dz);
        mix_u64(a.charge_ticks as u64);
        mix_u64(a.stun_target_ticks as u64);
        mix_u64(a.stun_total_ticks as u64);
        mix_f32(&mut mix_u64, a.burn_rem);
        mix_f32(&mut mix_u64, a.burn_delay);
        mix_u64(a.leap_locked as u64);
        mix_f32(&mut mix_u64, a.leap_tx);
        mix_f32(&mut mix_u64, a.leap_tz);
        mix_u64(((a.ring2_active as u64) << 1) | a.ring2_hit_done as u64);
        mix_u64(a.ring2_elapsed_ticks as u64);
        mix_f32(&mut mix_u64, a.total_damage_taken);

        // Arena bounds, flowers & pillars
        mix_f32(&mut mix_u64, self.arena.center_x);
        mix_f32(&mut mix_u64, self.arena.center_z);
        mix_f32(&mut mix_u64, self.arena.half_x);
        mix_f32(&mut mix_u64, self.arena.half_z);
        mix_u64(self.arena.flowers.len() as u64);
        for fl in &self.arena.flowers {
            mix_u64(fl.id as u64);
            mix_f32(&mut mix_u64, fl.x);
            mix_f32(&mut mix_u64, fl.z);
            mix_f32(&mut mix_u64, fl.radius);
        }
        mix_u64(self.arena.pending_caveins.len() as u64);
        for &(delay, cx, cz) in &self.arena.pending_caveins {
            mix_f32(&mut mix_u64, delay);
            mix_f32(&mut mix_u64, cx);
            mix_f32(&mut mix_u64, cz);
        }
        mix_u64(self.arena.next_entity_id as u64);
        mix_u64(self.arena.pillars.len() as u64);
        for pl in &self.arena.pillars {
            mix_u64(pl.id as u64);
            mix_f32(&mut mix_u64, pl.x);
            mix_f32(&mut mix_u64, pl.z);
            mix_u64(((pl.permanent as u64) << 3) | ((pl.falling as u64) << 2) | ((pl.barrier as u64) << 1) | pl.breaking as u64);
            mix_f32(&mut mix_u64, pl.falling_timer);
            mix_f32(&mut mix_u64, pl.settle_timer);
            mix_f32(&mut mix_u64, pl.cooldown);
            mix_f32(&mut mix_u64, pl.break_timer);
        }

        // Shadows & Tentacles
        mix_u64(self.shadows.len() as u64);
        for s in &self.shadows {
            mix_u64(s.id as u64);
            mix_u64(s.kind as u64);
            mix_f32(&mut mix_u64, s.x);
            mix_f32(&mut mix_u64, s.z);
            mix_f32(&mut mix_u64, s.hp);
            mix_u64(((s.attacking as u64) << 2) | ((s.atk_impact_done as u64) << 1) | s.horn_windup as u64);
            mix_f32(&mut mix_u64, s.atk_elapsed);
            mix_f32(&mut mix_u64, s.cooldown);
            mix_f32(&mut mix_u64, s.dash_rem);
            mix_f32(&mut mix_u64, s.dash_dx);
            mix_f32(&mut mix_u64, s.dash_dz);
            mix_f32(&mut mix_u64, s.rot_rad);
            mix_u64(((s.aggro_engaged as u64) << 1) | s.deaggro_started as u64);
            mix_f32(&mut mix_u64, s.provoked_rem);
            mix_f32(&mut mix_u64, s.deaggro_rem);
        }
        mix_u64(self.tentacles.len() as u64);
        for t in &self.tentacles {
            mix_u64(t.id as u64);
            mix_u64(t.state as u64);
            mix_f32(&mut mix_u64, t.x);
            mix_f32(&mut mix_u64, t.z);
            mix_f32(&mut mix_u64, t.state_timer);
            mix_u64(t.state_ticks as u64);
            mix_f32(&mut mix_u64, t.lifetime);
            mix_f32(&mut mix_u64, t.cooldown);
        }
        h
    }

    /// Advance 1 policy step (10 Hz = `TICKS_PER_ACTION` = 3 simulation ticks at 30 Hz).
    pub fn step(&mut self, action: PolicyAction) -> StepResult {
        if self.done {
            // If `step_single_tick()` reached a terminal state before `step()`, still deliver
            // the unpaid terminal transition and reward strictly ONCE.
            if !self.terminal_paid {
                let prev_ag_dmg = self.ag.total_damage_taken;
                let mut reward = (5.0 * (prev_ag_dmg / AG_MAX_HP) - self.reward_damage_paid).max(0.0);
                self.reward_damage_paid += reward;
                self.terminal_paid = true;
                match self.outcome {
                    Outcome::AgKilled => reward += 10.0,
                    Outcome::WilsonDied | Outcome::Timeout => reward -= 10.0,
                    Outcome::Ongoing => {}
                }
                return StepResult {
                    obs: self.observe(),
                    reward,
                    done: true,
                    outcome: self.outcome,
                    mask: ActionMask::dead(),
                };
            }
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

    fn apply_action(&mut self, cmd: PolicyAction) {
        if self.player.dead {
            return;
        }
        self.active_move_dir = cmd.move_dir;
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
            self.pending_shadow_target = None;
        }

        if cmd.verb == VerbAction::None {
            return;
        }
        // Any verb other than shadow attack cancels an earlier out-of-range shadow pursuit.
        if !matches!(cmd.verb, VerbAction::AttackNearestBeak | VerbAction::AttackNearestCrawler) {
            self.pending_shadow_target = None;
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
                if self.player.glow_cnt > 0 && !self.player.is_busy() && !self.player.swing_active {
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
                if self.player.blue_cnt > 0 && !self.player.is_busy() && !self.player.swing_active {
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
                if self.player.can_craft_hat() && !self.player.is_busy() && !self.player.swing_active {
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
                if self.player.can_craft_torch() && !self.player.is_busy() && !self.player.swing_active {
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
            if !self.player.can_see_point(&self.arena, self.ag.fire_pos(), s.x, s.z) {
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
        if !self.player.can_see_point(&self.arena, self.ag.fire_pos(), tx, tz) {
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
        // Mirror combat.lua SetTarget + StartAttack: retain only already-engaged shadows in Shadow::tick,
        // never provoke a neutral shadow before Wilson's impact frame lands.
        if self.player.combat_target != Some(target) {
            self.player.last_combat_target = self.player.combat_target;
            self.player.combat_target = Some(target);
        }
        self.player.last_start_attack_rem = SHADOW_RECENT_ATTACK_SECS;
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
            let move_vec = if let Some(id) = self.pending_shadow_target {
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

        // 2. Player melee swing resolution (Frame 8 hit / Frame 14 chainattack_cb).
        if !self.player.dead && self.player.swing_active {
            self.player.swing_timer += DT;
            if !self.player.swing_hit_done && self.player.swing_timer >= WILSON_HIT_FRAME_SECS {
                self.player.swing_hit_done = true;
                self.resolve_player_hit();
                if self.done {
                    self.player.update_lighting(&self.arena, self.ag.fire_pos());
                    return;
                }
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

        // 3. Survival / lighting / Charlie tick (with bigshadowtentacle & shadowcreature sanity auras).
        let mut extra_san_drain = 0.0f32;
        for t in &self.tentacles {
            if t.state != shadows::TentacleState::BloodPuddle && t.state != shadows::TentacleState::Despawn {
                let d = dist(self.player.x, self.player.z, t.x, t.z);
                if d <= 12.0 {
                    extra_san_drain += SANITYAURA_MED_PER_SEC * (1.0 / d.max(1.0).powi(2)).min(1.0);
                }
            }
        }
        if self.player.insane {
            for s in &self.shadows {
                let d = dist(self.player.x, self.player.z, s.x, s.z);
                if d <= 15.0 {
                    extra_san_drain += SANITYAURA_LARGE_PER_SEC * (1.0 / d.max(1.0).powi(2)).min(1.0);
                }
            }
        }
        self.player.tick_survival(DT, &self.arena, self.ag.fire_pos(), extra_san_drain, &mut self.rng);
        if self.player.dead {
            self.done = true;
            self.outcome = Outcome::WilsonDied;
            self.player.update_lighting(&self.arena, self.ag.fire_pos());
            return;
        }

        // 4. Arena scheduled/falling cave-ins & obstacle timers.
        let impacts = self.arena.tick(DT);
        for (ix, iz) in impacts {
            if !self.player.dead && dist(self.player.x, self.player.z, ix, iz) <= PILLAR_FALLING_HIT_RADIUS {
                self.player.apply_damage(PILLAR_FALLING_RAW_DAMAGE);
                self.cavein_hits_taken += 1;
            }
        }
        if self.player.dead {
            self.done = true;
            self.outcome = Outcome::WilsonDied;
            self.player.update_lighting(&self.arena, self.ag.fire_pos());
            return;
        }

        // 5. Ancient Guardian tick (fire DPS can kill AG here).
        let ag_ev = self.ag.tick(DT, self.player.x, self.player.z, &mut self.arena, &mut self.rng);
        if self.ag.state == AgState::Dead {
            self.done = true;
            self.outcome = Outcome::AgKilled;
            self.player.update_lighting(&self.arena, self.ag.fire_pos());
            return;
        }
        if ag_ev.player_raw_dmg > 0.0 && !self.player.dead {
            self.player.apply_damage(ag_ev.player_raw_dmg);
            self.ag_hits_taken += 1;
        }
        if let Some((kx, kz)) = ag_ev.player_knockback {
            let (nx, nz) = self.arena.resolve_player_pos(self.player.x + kx, self.player.z + kz);
            self.player.x = nx;
            self.player.z = nz;
        }
        if self.player.dead {
            self.done = true;
            self.outcome = Outcome::WilsonDied;
            self.player.update_lighting(&self.arena, self.ag.fire_pos());
            return;
        }

        // 6. Phase 2 `minotaur.lua` `checkfortentacledrop`: every 0.2 s (6t),
        //    chance = Remap(hp_pct, 0, 0.6, 0.05, 0.01); SpawnBigBloodDrop checks < 5 within 5u, radius = 4u.
        if self.ag.phase2 && self.ag.state != AgState::Dead {
            self.tentacle_check_ticks = self.tentacle_check_ticks.saturating_add(1);
            if self.tentacle_check_ticks >= TENTACLE_CHECK_TICKS {
                self.tentacle_check_ticks = 0;
                let hp_pct = (self.ag.hp / AG_MAX_HP).clamp(0.0, 0.6);
                let chance = TENTACLE_SPAWN_CHANCE_MAX
                    + (hp_pct / 0.6) * (TENTACLE_SPAWN_CHANCE_MIN - TENTACLE_SPAWN_CHANCE_MAX);
                if self.rng.chance(chance) {
                    let local_cnt = self
                        .tentacles
                        .iter()
                        .filter(|t| {
                            t.state != shadows::TentacleState::BloodPuddle
                                && t.state != shadows::TentacleState::Despawn
                                && dist(t.x, t.z, self.ag.x, self.ag.z) <= TENTACLE_LOCAL_CAP_RADIUS
                        })
                        .count();
                    if local_cnt < TENTACLE_LOCAL_CAP && self.tentacles.len() < MAX_TENTACLES {
                        let ang = self.rng.range_f32(0.0, std::f32::consts::TAU);
                        let (tx, tz) = self.arena.clamp(
                            self.ag.x + ang.cos() * TENTACLE_SPAWN_R,
                            self.ag.z + ang.sin() * TENTACLE_SPAWN_R,
                        );
                        let tid = self.arena.alloc_id();
                        self.tentacles.push(Tentacle::spawn_blood_puddle(tid, tx, tz));
                    }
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
        if self.player.dead {
            self.done = true;
            self.outcome = Outcome::WilsonDied;
            self.player.update_lighting(&self.arena, self.ag.fire_pos());
            return;
        }

        // 8. Sanity nightmare population & spawn (`shadowcreaturespawner.lua` + `tuning.lua`).
        let san_pct = self.player.sanity / WILSON_MAX_SANITY;
        let (maxpop, inc_ch, dec_ch) = if san_pct > SHADOW_SPAWN_PCT_LOW {
            (0usize, 0.0f32, 0.0f32)
        } else if san_pct > SHADOW_SPAWN_PCT_HIGH {
            let inc = if self.shadow_target_pop >= 1 { 0.0 } else { SHADOW_POP_INC_LOW };
            let dec = if self.shadow_target_pop >= 1 { SHADOW_POP_DEC_LOW } else { 0.0 };
            (1usize, inc, dec)
        } else {
            let inc = if self.shadow_target_pop >= 2 { 0.0 } else { SHADOW_POP_INC_HIGH };
            let dec = if self.shadow_target_pop <= 0 { 0.0 } else { SHADOW_POP_DEC_HIGH };
            (2usize, inc, dec)
        };
        let prev_target_pop = self.shadow_target_pop;
        self.shadow_pop_cd -= DT;
        if self.shadow_pop_cd <= 0.0 {
            if self.shadow_target_pop > maxpop {
                self.shadow_target_pop -= 1;
            } else if inc_ch > 0.0 && self.rng.chance(inc_ch) {
                if self.shadow_target_pop < maxpop {
                    self.shadow_target_pop += 1;
                }
            } else if dec_ch > 0.0 && self.rng.chance(dec_ch) {
                if self.shadow_target_pop < maxpop {
                    self.shadow_target_pop -= 1;
                }
            }
            if self.shadow_target_pop != prev_target_pop {
                // StartSpawn: only schedule immediately when no spawntask is already pending.
                if self.shadow_spawn_cd.is_none() {
                    self.shadow_spawn_cd = Some(0.0);
                }
            }
            self.shadow_pop_cd = self.rng.range_f32(SHADOW_POP_CHANGE_MIN, SHADOW_POP_CHANGE_MAX);
        }
        if self.shadows.len() == self.shadow_target_pop {
            self.shadow_spawn_cd = None;
        } else if !self.player.dead {
            if let Some(rem) = self.shadow_spawn_cd.as_mut() {
                *rem -= DT;
                if *rem <= 0.0 {
                    if self.shadows.len() < self.shadow_target_pop && self.shadows.len() < MAX_SHADOWS {
                        let kind = if self.config.spawn_ruins_nightmare && self.ag.phase2 && self.rng.chance(0.25) {
                            ShadowKind::RuinsNightmare
                        } else if san_pct < SHADOW_SPAWN_PCT_HIGH && self.rng.chance(0.5) {
                            ShadowKind::Terrorbeak
                        } else {
                            ShadowKind::CrawlingHorror
                        };
                        let ang = self.rng.range_f32(0.0, std::f32::consts::TAU);
                        let r = self.rng.range_f32(9.0, 15.0);
                        let (sx, sz) = self.arena.clamp(
                            self.player.x + ang.cos() * r,
                            self.player.z + ang.sin() * r,
                        );
                        let sid = self.arena.alloc_id();
                        self.shadows.push(Shadow::spawn(sid, kind, sx, sz));
                        self.shadow_spawn_cd = if self.shadows.len() != self.shadow_target_pop {
                            Some(self.rng.range_f32(SHADOW_SPAWN_INTERVAL_MIN, SHADOW_SPAWN_INTERVAL_MAX))
                        } else {
                            None
                        };
                    } else if self.shadows.len() > self.shadow_target_pop {
                        if let Some(pos) = self.shadows.iter().rposition(|s| !s.is_engaged() && !s.attacking) {
                            self.shadows.remove(pos);
                        }
                        if self.shadows.len() == self.shadow_target_pop {
                            self.shadow_spawn_cd = None;
                        }
                    }
                }
            } else if self.shadows.len() < self.shadow_target_pop {
                self.shadow_spawn_cd = Some(self.rng.range_f32(SHADOW_SPAWN_INTERVAL_MIN, SHADOW_SPAWN_INTERVAL_MAX));
            }
        }

        // 9. Shadows tick (insane Wilson or bounded provoked/recent-attack/deaggro retention).
        let is_insane = self.player.insane;
        let px = self.player.x;
        let pz = self.player.z;
        let combat_target = self.player.combat_target;
        let last_combat_target = self.player.last_combat_target;
        let attack_active = self.player.last_start_attack_rem > 0.0;
        for s in &mut self.shadows {
            let tgt = Some(SwingTarget::Shadow(s.id));
            let recent_attack_active =
                attack_active && (combat_target == tgt || last_combat_target == tgt);
            if let Some(raw_dmg) = s.tick(
                DT,
                px,
                pz,
                &self.arena,
                is_insane,
                recent_attack_active,
            ) {
                if !self.player.dead {
                    self.player.apply_damage(raw_dmg);
                    self.shadow_hits_taken += 1;
                }
            }
        }

        // Refresh derived lighting so obs/replay always agree with post-tick AG fire & player position.
        self.player.update_lighting(&self.arena, self.ag.fire_pos());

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
                    && self.player.can_see_point(&self.arena, self.ag.fire_pos(), self.ag.x, self.ag.z)
                {
                    let (killed, _p2) = self.ag.take_damage(dmg);
                    if !killed && self.player.hands == HandItem::Torch && self.player.torch_fuel > 0.0 {
                        // TORCH_ATTACK_IGNITE_PERCENT = 1.0 (torch.lua + tuning.lua)
                        self.ag.ignite();
                    }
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
                        && self.player.can_see_point(&self.arena, self.ag.fire_pos(), s.x, s.z)
                    {
                        let (killed, _tele, sg) =
                            s.take_hit(dmg, self.player.x, self.player.z, &self.arena, &mut self.rng);
                        if killed {
                            killed_idx = Some(idx);
                            san_gain = sg;
                        }
                    }
                }
                if killed_idx.is_some() {
                    let idx = killed_idx.unwrap();
                    self.shadows.remove(idx);
                    self.shadow_kills += 1;
                    self.player.sanity = (self.player.sanity + san_gain).min(WILSON_MAX_SANITY);
                    self.player.sync_insanity();
                    // StopTracking: schedule randomized 5..15s replacement if under target and no task exists.
                    if self.shadows.len() != self.shadow_target_pop {
                        if self.shadow_spawn_cd.is_none() {
                            self.shadow_spawn_cd = Some(self.rng.range_f32(
                                SHADOW_SPAWN_INTERVAL_MIN,
                                SHADOW_SPAWN_INTERVAL_MAX,
                            ));
                        }
                    } else {
                        self.shadow_spawn_cd = None;
                    }
                }
            }
        }
    }
}
