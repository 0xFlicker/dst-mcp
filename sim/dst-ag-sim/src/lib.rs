//! Clean-room 30 Hz Rust Ancient Guardian Arena simulator (`dst-ag-sim`).
//!
//! Public API:
//! - `ArenaEnv::new(config)` / `reset(seed)`
//! - `step(action)` (10 Hz = 3 ticks of 30 Hz simulation with Lag-Comp-OFF RTT queue)
//! - `step_single_tick()` (30 Hz exact discrete tick for parity/determinism checks)
//! - `observe()` -> `[f32; 196]` (camera-invariant client-visible features)
//! - `action_mask()` -> `ActionMask` (`alive == false` when done)

pub mod arena;
pub mod baseline;
pub mod config;
pub mod ffi;
pub mod guardian;
pub mod json;
pub mod latency;
pub mod obs;
pub mod player;
pub mod replay;
pub mod rng;
pub mod shadows;
pub mod spiders;

use arena::{dist, Arena, GroundLantern};
use config::*;
use guardian::{AgState, AgTarget, AncientGuardian};
use latency::{LatencyQueue, PolicyAction, VerbAction};
use obs::{build_action_mask, build_obs, ActionMask};
use player::{CraftKind, EatKind, HandItem, Player, ShortActionKind, SwingTarget};
use rng::Rng;
use shadows::{Shadow, ShadowKind, Tentacle, TentacleState};
use spiders::{Spider, SpiderTarget};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Ongoing,
    AgKilled,
    ChestOpened,
    WilsonDied,
    Timeout,
}

impl Outcome {
    #[inline]
    pub fn is_win(self) -> bool {
        matches!(self, Self::AgKilled | Self::ChestOpened)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PendingGroundAction {
    PickupLantern,
    RefuelLantern,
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
    pub spiders: Vec<Spider>,
    pub latency: LatencyQueue,

    pub tick: u64,
    pub done: bool,
    pub terminal_paid: bool,
    pub outcome: Outcome,

    // Post-AG-kill `minotaurchest` objective (`minotaur.lua:686` exact 90-tick spawn deadline).
    pub chest_spawn_tick: Option<u64>,
    pub chest_pos: Option<(f32, f32)>,
    pub chest_opened: bool,

    // Shadow population & spawn task (shadowcreaturespawner.lua) & AG tentacle check ticks (minotaur.lua: 0.2s).
    pub shadow_target_pop: usize,
    pub shadow_pop_cd: f32,
    pub shadow_spawn_cd: Option<f32>,
    pub tentacle_check_ticks: u32,

    // Telemetry / truth-gate counters
    pub ag_hits_landed: u32,
    pub shadow_kills: u32,
    pub shadow_hits_taken: u32,
    pub spider_kills: u32,
    pub spider_hits_taken: u32,
    pub ag_hits_taken: u32,
    pub cavein_hits_taken: u32,
    pub tentacle_hits_taken: u32,
    pub total_verbs_issued: u32,
    pub total_verbs_ok: u32,
    pub pending_ag_target: bool,
    pub pending_shadow_target: Option<u32>,
    pub pending_spider_target: Option<u32>,
    pub pending_ground_action: Option<PendingGroundAction>,
    pub pending_ground_stall_ticks: u8,
    pub takeovers: u32, // Strictly 0 (no bot takeover or AFK kick ever exists)
    pub reward_damage_paid: f32,

    // Cached current active movement delivered from latency queue
    active_move_dir: u8,
}

impl ArenaEnv {
    pub fn new(mut config: SimConfig, seed: u64) -> Self {
        config.ticks_per_step = config.effective_ticks_per_step();
        let mut rng = Rng::seed(seed);
        let kit = Self::sample_kit(&config, &mut rng);
        let effective_spiders = if config.randomize && config.spawn_spiders {
            rng.chance(0.5)
        } else {
            config.spawn_spiders
        };
        let arena = if config.randomize {
            Arena::procedural_randomized(&mut rng, config.pillar_jitter, effective_spiders)
        } else {
            Arena::world7_configured(&mut rng, 0.0, effective_spiders)
        };
        let mut player = Player::from_kit(&kit);
        player.torch_skill = config.torch_skill;
        if config.randomize {
            // Spawn Wilson at the procedural arena's randomized connector entry side.
            player.x = arena.spawn_x;
            player.z = arena.spawn_z;
        }
        let ag = if config.spawn_idle_wakeup {
            let wake_ticks = if config.randomize {
                AG_WAKE_IDLE_MIN_TICKS
                    + rng.range_u32(AG_WAKE_IDLE_MAX_TICKS - AG_WAKE_IDLE_MIN_TICKS + 1)
            } else {
                AG_WAKE_IDLE_DEFAULT_TICKS
            };
            AncientGuardian::spawn_idle_wakeup(kit.ag_x, kit.ag_z, wake_ticks)
        } else {
            AncientGuardian::spawn(kit.ag_x, kit.ag_z)
        };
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
            spiders: Vec::with_capacity(MAX_SPIDERS),
            latency,
            tick: 0,
            done: false,
            terminal_paid: false,
            outcome: Outcome::Ongoing,
            chest_spawn_tick: None,
            chest_pos: None,
            chest_opened: false,
            shadow_target_pop: 0,
            // Native shadowcreaturespawner evaluates population immediately; spawntask starts on target change.
            shadow_pop_cd: 0.0,
            shadow_spawn_cd: None,
            tentacle_check_ticks: 0,
            ag_hits_landed: 0,
            shadow_kills: 0,
            shadow_hits_taken: 0,
            spider_kills: 0,
            spider_hits_taken: 0,
            ag_hits_taken: 0,
            cavein_hits_taken: 0,
            tentacle_hits_taken: 0,
            total_verbs_issued: 0,
            total_verbs_ok: 0,
            pending_ag_target: false,
            pending_shadow_target: None,
            pending_spider_target: None,
            pending_ground_action: None,
            pending_ground_stall_ticks: 0,
            takeovers: 0,
            reward_damage_paid: 0.0,
            active_move_dir: 0,
        }
    }

    fn apply_loadout_preset(kit: &mut StartingKit, preset: u8, randomize: bool, rng: &mut Rng) {
        match preset {
            1 => {
                // Fresh Ham Bat + Footballhat + Bluecaps + Lesser Glow
                kit.melee_kind = MeleeKind::Hambat;
                kit.melee_spares = 0;
                kit.hambat_freshness = if randomize { rng.range_f32(0.85, 1.00) } else { 1.0 };
                kit.armor_tier = ArmorTier::Footballhat;
                kit.head_pct = if randomize { rng.range_f32(0.60, 1.00) } else { 1.0 };
                kit.spare_hats = 1;
                kit.heal_kind = HealKind::Bluecap;
                kit.blue_cnt = if randomize { 6 + rng.range_u32(9) } else { 10 };
                kit.glow_kind = GlowKind::Lesser;
                kit.glow_cnt = 2;
            }
            2 => {
                // Stale Ham Bat + Log Suit + Bluecaps + Lesser Glow
                kit.melee_kind = MeleeKind::Hambat;
                kit.melee_spares = 0;
                kit.hambat_freshness = if randomize { rng.range_f32(0.40, 0.65) } else { 0.50 };
                kit.armor_tier = ArmorTier::Armorwood;
                kit.head_pct = if randomize { rng.range_f32(0.60, 1.00) } else { 1.0 };
                kit.spare_hats = 1;
                kit.heal_kind = HealKind::Bluecap;
                kit.blue_cnt = if randomize { 6 + rng.range_u32(9) } else { 10 };
                kit.glow_kind = GlowKind::Lesser;
                kit.glow_cnt = 2;
            }
            3 => {
                // Full Thulecite Ruins-Rush: Thulecite Club + Crown & Suit + Pierogi + Greater Glow
                kit.melee_kind = MeleeKind::RuinsBat;
                kit.melee_spares = 1;
                kit.hambat_freshness = 1.0;
                kit.armor_tier = ArmorTier::ThuleciteFull;
                kit.head_pct = if randomize { rng.range_f32(0.70, 1.00) } else { 1.0 };
                kit.spare_hats = 1;
                kit.heal_kind = HealKind::Pierogi;
                kit.blue_cnt = if randomize { 3 + rng.range_u32(6) } else { 6 };
                kit.glow_kind = GlowKind::Greater;
                kit.glow_cnt = 2;
            }
            4 => {
                // Dark Sword + Thulecite Suit + Pierogi + Greater Glow
                kit.melee_kind = MeleeKind::Nightsword;
                kit.melee_spares = 1;
                kit.hambat_freshness = 1.0;
                kit.armor_tier = ArmorTier::Armorruins;
                kit.head_pct = if randomize { rng.range_f32(0.70, 1.00) } else { 1.0 };
                kit.spare_hats = 1;
                kit.heal_kind = HealKind::Pierogi;
                kit.blue_cnt = if randomize { 3 + rng.range_u32(6) } else { 6 };
                kit.glow_kind = GlowKind::Greater;
                kit.glow_cnt = 2;
            }
            5 => {
                // Glass Cutter + Thulecite Crown + Bluecaps + Greater Glow
                kit.melee_kind = MeleeKind::Glasscutter;
                kit.melee_spares = 2;
                kit.hambat_freshness = 1.0;
                kit.armor_tier = ArmorTier::Ruinshat;
                kit.head_pct = if randomize { rng.range_f32(0.70, 1.00) } else { 1.0 };
                kit.spare_hats = 1;
                kit.heal_kind = HealKind::Bluecap;
                kit.blue_cnt = if randomize { 6 + rng.range_u32(9) } else { 10 };
                kit.glow_kind = GlowKind::Greater;
                kit.glow_cnt = 2;
            }
            _ => {}
        }
    }

    fn sample_kit(config: &SimConfig, rng: &mut Rng) -> StartingKit {
        let mut kit = config.kit.clone();
        if config.loadout_preset > 0 {
            Self::apply_loadout_preset(&mut kit, config.loadout_preset, config.randomize, rng);
            if config.start_hambat_freshness > 0.0 {
                kit.hambat_freshness = config.start_hambat_freshness.clamp(0.01, 1.0);
            }
            if config.start_bluecaps >= 0 {
                kit.blue_cnt = config.start_bluecaps as u32;
            }
            if config.randomize {
                kit.hp = rng.range_f32(90.0, 150.0);
                kit.sanity = rng.range_f32(0.0, 120.0);
                kit.lantern_pct = rng.range_f32(0.40, 1.00);
                let ang = rng.range_f32(0.0, std::f32::consts::TAU);
                let r = rng.range_f32(13.0, 19.0);
                kit.start_x = (CAVEIN_CENTER_X + ang.cos() * r).clamp(ARENA_CENTER_X - (ARENA_HALF_X - 2.0), ARENA_CENTER_X + (ARENA_HALF_X - 2.0));
                kit.start_z = (CAVEIN_CENTER_Z + ang.sin() * r).clamp(ARENA_CENTER_Z - (ARENA_HALF_Z - 2.0), ARENA_CENTER_Z + (ARENA_HALF_Z - 2.0));
            }
            return kit;
        }
        if config.diverse_loadouts {
            if config.randomize {
                // Sample independently across the full Ruins-rush loadout matrix:
                // Weapon: 25% Fresh Hambat, 15% Stale Hambat, 25% RuinsBat, 20% Nightsword, 15% Glasscutter
                let w_roll = rng.range_u32(100);
                if w_roll < 25 {
                    kit.melee_kind = MeleeKind::Hambat;
                    kit.melee_spares = 0;
                    kit.hambat_freshness = rng.range_f32(0.85, 1.00);
                } else if w_roll < 40 {
                    kit.melee_kind = MeleeKind::Hambat;
                    kit.melee_spares = 0;
                    kit.hambat_freshness = rng.range_f32(0.40, 0.65);
                } else if w_roll < 65 {
                    kit.melee_kind = MeleeKind::RuinsBat;
                    kit.melee_spares = 1;
                    kit.hambat_freshness = rng.range_f32(0.75, 1.00);
                } else if w_roll < 85 {
                    kit.melee_kind = MeleeKind::Nightsword;
                    kit.melee_spares = 1;
                    kit.hambat_freshness = rng.range_f32(0.75, 1.00);
                } else {
                    kit.melee_kind = MeleeKind::Glasscutter;
                    kit.melee_spares = 2;
                    kit.hambat_freshness = rng.range_f32(0.75, 1.00);
                }
                // Armor: 25% Footballhat, 15% Armorwood, 20% Ruinshat, 20% Armorruins, 20% ThuleciteFull
                let a_roll = rng.range_u32(100);
                if a_roll < 25 {
                    kit.armor_tier = ArmorTier::Footballhat;
                    kit.spare_hats = 1 + rng.range_u32(2);
                } else if a_roll < 40 {
                    kit.armor_tier = ArmorTier::Armorwood;
                    kit.spare_hats = 1;
                } else if a_roll < 60 {
                    kit.armor_tier = ArmorTier::Ruinshat;
                    kit.spare_hats = 1;
                } else if a_roll < 80 {
                    kit.armor_tier = ArmorTier::Armorruins;
                    kit.spare_hats = 1;
                } else {
                    kit.armor_tier = ArmorTier::ThuleciteFull;
                    kit.spare_hats = 1;
                }
                kit.head_pct = rng.range_f32(0.50, 1.00);
                // Heals: 50% Bluecap (6..=14), 50% Pierogi (3..=8)
                if rng.chance(0.50) {
                    kit.heal_kind = HealKind::Bluecap;
                    kit.blue_cnt = 6 + rng.range_u32(9);
                } else {
                    kit.heal_kind = HealKind::Pierogi;
                    kit.blue_cnt = 3 + rng.range_u32(6);
                }
                // Glowberries: 50% Greater wormlight (240s), 50% Lesser wormlight_lesser (60s)
                kit.glow_kind = if rng.chance(0.50) {
                    GlowKind::Greater
                } else {
                    GlowKind::Lesser
                };
                kit.glow_cnt = 1 + rng.range_u32(3);
                kit.hp = rng.range_f32(90.0, 150.0);
                kit.sanity = rng.range_f32(0.0, 120.0);
                kit.lantern_pct = rng.range_f32(0.40, 1.00);
                let ang = rng.range_f32(0.0, std::f32::consts::TAU);
                let r = rng.range_f32(13.0, 19.0);
                kit.start_x = (CAVEIN_CENTER_X + ang.cos() * r).clamp(ARENA_CENTER_X - (ARENA_HALF_X - 2.0), ARENA_CENTER_X + (ARENA_HALF_X - 2.0));
                kit.start_z = (CAVEIN_CENTER_Z + ang.sin() * r).clamp(ARENA_CENTER_Z - (ARENA_HALF_Z - 2.0), ARENA_CENTER_Z + (ARENA_HALF_Z - 2.0));
            } else {
                // Deterministic diverse default: cycle evenly across presets 1..=5 by RNG seed
                let p = 1 + (rng.range_u32(5) as u8);
                Self::apply_loadout_preset(&mut kit, p, false, rng);
            }
            return kit;
        }
        if config.start_hambat_freshness > 0.0 {
            kit.hambat_freshness = config.start_hambat_freshness.clamp(0.01, 1.0);
        }
        if config.start_bluecaps >= 0 {
            kit.blue_cnt = config.start_bluecaps as u32;
        }
        if config.randomize {
            kit.hp = rng.range_f32(90.0, 150.0);
            kit.sanity = rng.range_f32(0.0, 80.0);
            if config.start_hambat_freshness > 0.0 {
                let hi = config.start_hambat_freshness.clamp(0.01, 1.0);
                let lo = (hi - 0.15).max(0.01);
                kit.hambat_freshness = rng.range_f32(lo, hi);
            } else {
                kit.hambat_freshness = rng.range_f32(0.25, 0.90);
            }
            if config.start_bluecaps >= 0 {
                let center = config.start_bluecaps as u32;
                let lo = center.saturating_sub(4);
                let hi = center.saturating_add(4);
                kit.blue_cnt = lo + rng.range_u32(hi - lo + 1);
            }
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

    /// True once `minotaurchest` has spawned and no non-despawning tentacle sits within 4.0u of it.
    pub fn chest_clear_of_tentacles(&self) -> bool {
        let Some((cx, cz)) = self.chest_pos else {
            return false;
        };
        !self.tentacles.iter().any(|t| {
            t.state != TentacleState::Despawn
                && dist(t.x, t.z, cx, cz) <= CHEST_TENTACLE_CLEAR_RADIUS
        })
    }

    pub fn observe(&self) -> [f32; OBS_DIM] {
        let mut out = [0.0f32; OBS_DIM];
        build_obs(
            &self.player,
            &self.ag,
            &self.arena,
            &self.shadows,
            &self.tentacles,
            &self.spiders,
            self.chest_pos,
            self.chest_clear_of_tentacles(),
            &mut out,
        );
        out
    }

    pub fn observe_into(&self, out: &mut [f32; OBS_DIM]) {
        build_obs(
            &self.player,
            &self.ag,
            &self.arena,
            &self.shadows,
            &self.tentacles,
            &self.spiders,
            self.chest_pos,
            self.chest_clear_of_tentacles(),
            out,
        );
    }

    pub fn action_mask(&self) -> ActionMask {
        build_action_mask(
            &self.player,
            &self.ag,
            &self.shadows,
            &self.spiders,
            &self.arena,
            self.chest_pos,
            self.chest_clear_of_tentacles(),
            self.done,
        )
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
        mix_u64(self.pending_ag_target as u64);
        mix_u64(match self.pending_shadow_target { Some(id) => 1u64 << 32 | id as u64, None => 0 });
        mix_u64(match self.pending_spider_target { Some(id) => 1u64 << 32 | id as u64, None => 0 });
        mix_u64(match self.pending_ground_action {
            None => 0,
            Some(PendingGroundAction::PickupLantern) => 1,
            Some(PendingGroundAction::RefuelLantern) => 2,
        });
        mix_u64(self.pending_ground_stall_ticks as u64);
        match self.chest_spawn_tick {
            Some(tk) => {
                mix_u64(1);
                mix_u64(tk);
            }
            None => mix_u64(0),
        }
        match self.chest_pos {
            Some((cx, cz)) => {
                mix_u64(1);
                mix_f32(&mut mix_u64, cx);
                mix_f32(&mut mix_u64, cz);
            }
            None => mix_u64(0),
        }
        mix_u64(self.chest_opened as u64);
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
        let tps = self.config.effective_ticks_per_step();
        if tps != TICKS_PER_ACTION {
            mix_u64(tps as u64);
        }
        mix_u64(
            ((self.config.loadout_preset as u64) << 7)
                | ((self.config.diverse_loadouts as u64) << 6)
                | ((self.config.spawn_idle_wakeup as u64) << 5)
                | ((self.config.randomize as u64) << 4)
                | ((self.config.spawn_ruins_nightmare as u64) << 3)
                | ((self.config.torch_skill as u64) << 2)
                | ((self.config.spawn_spiders as u64) << 1)
                | (self.config.require_chest_open as u64),
        );
        mix_f32(&mut mix_u64, self.config.pillar_jitter);
        if self.config.start_hambat_freshness >= 0.0 {
            mix_f32(&mut mix_u64, self.config.start_hambat_freshness);
        }
        if self.config.start_bluecaps >= 0 {
            mix_u64(self.config.start_bluecaps as u64);
        }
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
        mix_u64(p.melee_kind as u64);
        mix_f32(&mut mix_u64, p.melee_uses);
        mix_f32(&mut mix_u64, p.melee_max_uses);
        mix_u64(p.melee_spares as u64);
        mix_f32(&mut mix_u64, p.hambat_freshness);
        mix_u64(p.swing_active as u64);
        mix_f32(&mut mix_u64, p.swing_timer);
        mix_u64(p.swing_hit_done as u64);
        mix_u64(p.chain_armed as u64);
        mix_f32(&mut mix_u64, p.swing_cd);
        let mix_target = |mix: &mut dyn FnMut(u64), t: Option<SwingTarget>| {
            mix(match t {
                None => 0,
                Some(SwingTarget::Ag) => 1,
                Some(SwingTarget::Shadow(id)) => 2 | ((id as u64) << 8),
                Some(SwingTarget::Spider(id)) => 3 | ((id as u64) << 8),
            });
        };
        mix_target(&mut mix_u64, p.swing_target);
        mix_target(&mut mix_u64, p.next_swing_target);
        mix_target(&mut mix_u64, p.combat_target);
        mix_target(&mut mix_u64, p.last_combat_target);
        mix_f32(&mut mix_u64, p.last_start_attack_rem);
        mix_f32(&mut mix_u64, p.flinch_rem);
        mix_u64(match p.craft_kind { None => 0, Some(CraftKind::Footballhat) => 1, Some(CraftKind::Torch) => 2 });
        mix_f32(&mut mix_u64, p.craft_rem);
        mix_u64(match p.eat_kind { None => 0, Some(EatKind::Glowberry) => 1, Some(EatKind::Bluecap) => 2 });
        mix_f32(&mut mix_u64, p.eat_rem);
        match p.short_action {
            None => mix_u64(0),
            Some(ShortActionKind::RefuelLantern) => mix_u64(1),
            Some(ShortActionKind::TossTorch {
                target_x,
                target_z,
                prev_hands,
                released,
            }) => {
                mix_u64(2);
                mix_f32(&mut mix_u64, target_x);
                mix_f32(&mut mix_u64, target_z);
                mix_u64(((prev_hands as u64) << 1) | released as u64);
            }
            Some(ShortActionKind::PickupTorch) => mix_u64(3),
            Some(ShortActionKind::OpenChest) => mix_u64(4),
            Some(ShortActionKind::DropLantern) => mix_u64(5),
            Some(ShortActionKind::PickupLantern) => mix_u64(6),
            Some(ShortActionKind::Cancelled) => mix_u64(7),
        }
        mix_u64(p.short_action_ticks as u64);
        mix_u64(p.torch_skill as u64);
        mix_u64(p.armor_tier as u64);
        mix_f32(&mut mix_u64, p.head_durability);
        mix_u64(p.spare_hats as u64);
        mix_u64(p.has_lantern_carried as u64);
        mix_f32(&mut mix_u64, p.lantern_fuel);
        mix_u64(p.ground_lantern.is_some() as u64);
        if let Some(gl) = &p.ground_lantern {
            mix_f32(&mut mix_u64, gl.x);
            mix_f32(&mut mix_u64, gl.z);
            mix_u64(gl.lit as u64);
        }
        mix_u64(p.torch_fuels.len() as u64);
        for &tf in &p.torch_fuels {
            mix_f32(&mut mix_u64, tf);
        }
        mix_f32(&mut mix_u64, p.glow_rem);
        mix_f32(&mut mix_u64, p.glow_max_secs);
        mix_u64(((p.glow_kind as u64) << 8) | (p.heal_kind as u64));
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
        mix_u64(p.fire_taking_damage as u64);
        mix_f32(&mut mix_u64, p.fire_exposure_secs);
        mix_f32(&mut mix_u64, p.fire_cooldown_secs);

        // AG state
        let a = &self.ag;
        mix_f32(&mut mix_u64, a.x);
        mix_f32(&mut mix_u64, a.z);
        mix_f32(&mut mix_u64, a.rot_rad);
        mix_f32(&mut mix_u64, a.hp);
        mix_u64(a.phase2 as u64);
        mix_u64(a.state as u64);
        mix_u64(a.state_ticks as u64);
        mix_u64(match a.target {
            AgTarget::None => 0,
            AgTarget::Wilson => 1,
            AgTarget::Spider(id) => 2 | ((id as u64) << 8),
        });
        mix_u64(a.retarget_ticks as u64);
        mix_u64(((a.wake_taunt_pending as u64) << 32) | a.wake_idle_rem_ticks as u64);
        mix_f32(&mut mix_u64, a.atk_cd);
        mix_f32(&mut mix_u64, a.leap_cd);
        mix_f32(&mut mix_u64, a.rammed_cd);
        mix_u64(a.has_rammed as u64);
        mix_u64(a.walk_cycle_ticks as u64);
        mix_u64(a.melee_hit_done as u64);
        mix_u64(
            ((a.gore_hit_done as u64) << 9)
                | ((a.gore_knockback as u64) << 8)
                | a.gore_hit_tick as u64,
        );
        mix_f32(&mut mix_u64, a.charge_dx);
        mix_f32(&mut mix_u64, a.charge_dz);
        mix_f32(&mut mix_u64, a.charge_start_x);
        mix_f32(&mut mix_u64, a.charge_start_z);
        mix_u64(a.charge_ticks as u64);
        mix_u64(a.stun_target_ticks as u64);
        mix_u64(a.stun_total_ticks as u64);
        mix_f32(&mut mix_u64, a.burn_rem);
        mix_f32(&mut mix_u64, a.burn_delay);
        mix_u64(a.fire_pulse_ticks as u64);
        mix_u64(a.flower_fire_taking as u64);
        mix_f32(&mut mix_u64, a.flower_fire_exposure_secs);
        mix_f32(&mut mix_u64, a.flower_fire_cooldown_secs);
        mix_u64(a.leap_locked as u64);
        mix_f32(&mut mix_u64, a.leap_start_x);
        mix_f32(&mut mix_u64, a.leap_start_z);
        mix_f32(&mut mix_u64, a.leap_tx);
        mix_f32(&mut mix_u64, a.leap_tz);
        mix_u64(((a.ring2_active as u64) << 1) | a.ring2_hit_done as u64);
        mix_u64(a.ring2_elapsed_ticks as u64);
        mix_u64(a.ring2_hit_spiders.len() as u64);
        for &sid in &a.ring2_hit_spiders {
            mix_u64(sid as u64);
        }
        mix_u64(a.charges_started as u64);
        mix_f32(&mut mix_u64, a.total_damage_taken);

        // Arena bounds, passable footprint, perimeter blockers, flowers, ground torches, dropperweb & pillars
        mix_f32(&mut mix_u64, self.arena.center_x);
        mix_f32(&mut mix_u64, self.arena.center_z);
        mix_f32(&mut mix_u64, self.arena.half_x);
        mix_f32(&mut mix_u64, self.arena.half_z);
        mix_u64(self.arena.world7_exact_bounds as u64);
        mix_f32(&mut mix_u64, self.arena.grid_origin_x);
        mix_f32(&mut mix_u64, self.arena.grid_origin_z);
        for &row in &self.arena.passable_grid {
            mix_u64(row);
        }
        mix_u64(self.arena.blockers.len() as u64);
        for &(bx, bz, br) in &self.arena.blockers {
            mix_f32(&mut mix_u64, bx);
            mix_f32(&mut mix_u64, bz);
            mix_f32(&mut mix_u64, br);
        }
        mix_u64(self.arena.flowers.len() as u64);
        for fl in &self.arena.flowers {
            mix_u64(fl.id as u64);
            mix_f32(&mut mix_u64, fl.x);
            mix_f32(&mut mix_u64, fl.z);
            mix_f32(&mut mix_u64, fl.base_radius);
            mix_f32(&mut mix_u64, fl.radius);
            mix_u64(fl.state as u64);
            mix_f32(&mut mix_u64, fl.state_timer);
            mix_f32(&mut mix_u64, fl.tween_dur);
            mix_f32(&mut mix_u64, fl.tween_elapsed);
            mix_f32(&mut mix_u64, fl.heat);
            mix_f32(&mut mix_u64, fl.smolder_rem);
            mix_f32(&mut mix_u64, fl.smolder_tick_rem);
            mix_f32(&mut mix_u64, fl.burn_rem);
            mix_u64(fl.prop_pulse_ticks as u64);
            mix_f32(&mut mix_u64, fl.heat_this_update);
            mix_f32(&mut mix_u64, fl.max_heat_this_update);
        }
        mix_u64(self.arena.ground_torches.len() as u64);
        for gt in &self.arena.ground_torches {
            mix_u64(gt.id as u64);
            mix_f32(&mut mix_u64, gt.x);
            mix_f32(&mut mix_u64, gt.y);
            mix_f32(&mut mix_u64, gt.z);
            mix_f32(&mut mix_u64, gt.vx);
            mix_f32(&mut mix_u64, gt.vy);
            mix_f32(&mut mix_u64, gt.vz);
            mix_u64(gt.landed as u64);
            mix_f32(&mut mix_u64, gt.fuel);
            mix_f32(&mut mix_u64, gt.fuel_rate_mult);
            mix_f32(&mut mix_u64, gt.radius);
        }
        let dw = &self.arena.dropper_web;
        mix_u64(((dw.active as u64) << 16) | ((dw.children_inside as u64) << 8) | dw.max_children as u64);
        mix_f32(&mut mix_u64, dw.x);
        mix_f32(&mut mix_u64, dw.z);
        mix_f32(&mut mix_u64, dw.regen_timer);
        mix_f32(&mut mix_u64, dw.trigger_cd);
        mix_u64(self.arena.pending_caveins.len() as u64);
        for &(delay, cx, cz) in &self.arena.pending_caveins {
            mix_f32(&mut mix_u64, delay);
            mix_f32(&mut mix_u64, cx);
            mix_f32(&mut mix_u64, cz);
        }
        mix_u64(self.arena.pending_miniquake.len() as u64);
        for &(rem, mx, mz) in &self.arena.pending_miniquake {
            mix_f32(&mut mix_u64, rem);
            mix_f32(&mut mix_u64, mx);
            mix_f32(&mut mix_u64, mz);
        }
        mix_u64(self.arena.next_entity_id as u64);
        mix_u64(self.arena.pillars.len() as u64);
        for pl in &self.arena.pillars {
            mix_u64(pl.id as u64);
            mix_f32(&mut mix_u64, pl.x);
            mix_f32(&mut mix_u64, pl.z);
            mix_u64(
                ((pl.permanent as u64) << 4)
                    | ((pl.falling as u64) << 3)
                    | ((pl.barrier as u64) << 2)
                    | ((pl.player_passthrough as u64) << 1)
                    | pl.breaking as u64,
            );
            mix_f32(&mut mix_u64, pl.falling_timer);
            mix_u64(pl.settle_ticks as u64);
            mix_f32(&mut mix_u64, pl.player_radius);
            mix_u64(pl.obstacle_update_ticks as u64);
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
        mix_u64(self.spiders.len() as u64);
        for sp in &self.spiders {
            mix_u64(sp.id as u64);
            mix_f32(&mut mix_u64, sp.x);
            mix_f32(&mut mix_u64, sp.z);
            mix_f32(&mut mix_u64, sp.rot_rad);
            mix_f32(&mut mix_u64, sp.hp);
            mix_u64(((sp.target as u64) << 4) | (sp.atk_target as u64));
            mix_f32(&mut mix_u64, sp.atk_period);
            mix_f32(&mut mix_u64, sp.drop_rem);
            mix_u64(((sp.attacking as u64) << 2) | ((sp.is_leap as u64) << 1) | sp.hit_done as u64);
            mix_u64(sp.atk_ticks as u64);
            mix_f32(&mut mix_u64, sp.leap_dx);
            mix_f32(&mut mix_u64, sp.leap_dz);
            mix_f32(&mut mix_u64, sp.cooldown);
            mix_u64(sp.fire_taking_damage as u64);
            mix_f32(&mut mix_u64, sp.fire_exposure_secs);
            mix_f32(&mut mix_u64, sp.fire_cooldown_secs);
        }
        h
    }

    /// Advance 1 policy step (`config.effective_ticks_per_step()` ticks at 30 Hz; default 3 = 10 Hz, 2 = 15 Hz).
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
                    Outcome::AgKilled | Outcome::ChestOpened => reward += 10.0,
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

        let tps = self.config.effective_ticks_per_step();
        for _ in 0..tps {
            if self.done {
                break;
            }
            self.step_single_tick();
        }

        let mut reward = if tps == TICKS_PER_ACTION {
            -0.0005
        } else {
            -0.0005 * ((tps as f32) / (TICKS_PER_ACTION as f32))
        };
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
                Outcome::AgKilled | Outcome::ChestOpened => reward += 10.0,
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

        let busy_at_arrival = self.player.is_busy();
        let is_attack_verb = matches!(
            cmd.verb,
            VerbAction::AttackAg
                | VerbAction::AttackNearestBeak
                | VerbAction::AttackNearestCrawler
                | VerbAction::AttackNearestSpider
        );
        let has_attack_target = match cmd.verb {
            VerbAction::AttackAg => {
                self.ag.state != AgState::Dead
                    && dist(self.player.x, self.player.z, self.ag.x, self.ag.z) <= AG_OBS_RANGE
                    && self
                        .player
                        .can_see_point(&self.arena, self.ag.fire_pos(), self.ag.x, self.ag.z)
            }
            VerbAction::AttackNearestBeak => self.find_nearest_shadow(true).is_some(),
            VerbAction::AttackNearestCrawler => self.find_nearest_shadow(false).is_some(),
            VerbAction::AttackNearestSpider => self.find_nearest_spider().is_some(),
            _ => false,
        };
        // Match `modmain.lua`: `None`, `Equip*`, and target-missing `Attack*` fallback dispatch
        // `DirectWalking` / `StopWalking`; targeted `Attack*` sends `StopWalking` + `LeftClick(ATTACK)`
        // (never `DirectWalking`, even if rejected while busy!).
        let dispatches_move = matches!(
            cmd.verb,
            VerbAction::None | VerbAction::EquipHambat | VerbAction::EquipLantern | VerbAction::EquipTorch
        ) || (is_attack_verb && !has_attack_target);
        let is_non_locomoting_verb = !is_attack_verb && !dispatches_move;

        // Non-locomoting item/craft/eat/lantern/chest verbs preserve active movement, craft/eat,
        // swing, and target pursuit when rejected at arrival; they stop movement and clear pursuit
        // only once their arrival-time prerequisites pass (matching `modmain.lua:rl_commit_non_loco`).
        if dispatches_move {
            if cmd.move_dir != 0 {
                // Explicit movement always cancels pending target pursuit immediately (even during hit flinch),
                // preserving the requested direction for post-flinch recovery. Cancellation of active craft/eat/
                // short actions/swing recovery and immediate locomotion wait until flinch ends.
                self.pending_ag_target = false;
                self.pending_shadow_target = None;
                self.pending_spider_target = None;
                self.pending_ground_action = None;
                self.pending_ground_stall_ticks = 0;
                if cmd.verb == VerbAction::None {
                    self.player.chain_armed = false;
                    self.player.next_swing_target = None;
                }
                self.player.move_dir = cmd.move_dir;
                if self.player.flinch_rem <= 0.0 {
                    if self.player.craft_kind.is_some() {
                        self.player.craft_kind = None;
                        self.player.craft_rem = 0.0;
                    }
                    if self.player.eat_kind.is_some() {
                        self.player.eat_kind = None;
                        self.player.eat_rem = 0.0;
                    }
                    // Klei `PlayerController:DoDirectWalking` on the server (`ismastersim == true`,
                    // where `CanLocomote()` returns true even while `"busy"`) calls `ClearBufferedAction()`,
                    // clearing any in-flight `doshortaction` (but NOT `TossTorch` `throw_keep_equip`)
                    // while `SGwilson` keeps Wilson `"busy"` until Frame 6 without performing the action.
                    if matches!(
                        self.player.short_action,
                        Some(
                            ShortActionKind::RefuelLantern
                                | ShortActionKind::PickupTorch
                                | ShortActionKind::OpenChest
                                | ShortActionKind::DropLantern
                                | ShortActionKind::PickupLantern
                        )
                    ) {
                        self.player.short_action = Some(ShortActionKind::Cancelled);
                    }
                    // Klei `SGwilson.lua:locomote`: `DirectWalking` interrupts `"attack"` (no `"busy"` tag).
                    if self.player.swing_active {
                        self.player.exit_swing();
                    }
                    self.player.moving = true;
                }
            } else {
                // Direction 0 (STOP/HOLD) always stops directional movement even when paired with a verb
                // (e.g. `(0, EquipHambat)`). Pure STOP (`VerbAction::None`) additionally cancels pending
                // pursuit and any queued chain follow-up.
                self.player.move_dir = 0;
                self.player.moving = false;
                if cmd.verb == VerbAction::None {
                    self.pending_ag_target = false;
                    self.pending_shadow_target = None;
                    self.pending_spider_target = None;
                    // Match `modmain.lua`: ordinary `(0, None)` HOLD cancels PickupLantern
                    // approach while allowing an in-progress ground-lantern RefuelLantern walk to finish.
                    if self.pending_ground_action == Some(PendingGroundAction::PickupLantern) {
                        self.pending_ground_action = None;
                        self.pending_ground_stall_ticks = 0;
                    }
                    self.player.chain_armed = false;
                    self.player.next_swing_target = None;
                }
            }
        } else if is_attack_verb && !busy_at_arrival {
            // Targeted attack sends `StopWalking` (never `DirectWalking`) only when accepted;
            // a rejected attack arriving while busy never clears a queued flinch dodge or pending refuel.
            self.player.move_dir = 0;
            self.player.moving = false;
        }

        if cmd.verb == VerbAction::None {
            return;
        }
        // Any locomoting/accepted attack verb other than its matching attack cancels an earlier pursuit.
        if dispatches_move || (is_attack_verb && !busy_at_arrival) {
            if cmd.verb != VerbAction::AttackAg {
                self.pending_ag_target = false;
            }
            if !matches!(cmd.verb, VerbAction::AttackNearestBeak | VerbAction::AttackNearestCrawler) {
                self.pending_shadow_target = None;
            }
            if cmd.verb != VerbAction::AttackNearestSpider {
                self.pending_spider_target = None;
            }
            self.pending_ground_action = None;
            self.pending_ground_stall_ticks = 0;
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
                if !busy_at_arrival
                    && self.player.has_hambat
                    && self.player.hands != HandItem::Hambat
                {
                    // Klei `SGwilson.lua:attack`: `EventHandler("equip"/"unequip")` exits `"attack"` immediately.
                    self.player.exit_swing();
                    self.player.hands = HandItem::Hambat;
                    true
                } else {
                    false
                }
            }
            VerbAction::EquipLantern => {
                if !busy_at_arrival
                    && self.player.has_lantern_carried
                    && self.player.lantern_fuel > 0.0
                    && self.player.hands != HandItem::Lantern
                {
                    self.player.exit_swing();
                    self.player.hands = HandItem::Lantern;
                    true
                } else {
                    false
                }
            }
            VerbAction::EquipTorch => {
                if !busy_at_arrival
                    && self.player.torch_cnt() > 0
                    && self.player.hands != HandItem::Torch
                {
                    self.player.exit_swing();
                    self.player.hands = HandItem::Torch;
                    true
                } else {
                    false
                }
            }
            VerbAction::DropLantern => {
                if !busy_at_arrival
                    && self.player.has_lantern_carried
                    && self.player.ground_lantern.is_none()
                {
                    // Klei `inventory.lua:DropItemFromInvTile` + `SGwilson.lua:ActionHandler(ACTIONS.DROP)`
                    // enters `doshortaction` (6 ticks busy, stops movement/pursuit, cancels any active swing).
                    self.pending_ag_target = false;
                    self.pending_shadow_target = None;
                    self.pending_spider_target = None;
                    self.pending_ground_action = None;
                    self.pending_ground_stall_ticks = 0;
                    self.player.exit_swing();
                    self.player.moving = false;
                    self.player.move_dir = 0;
                    self.player.short_action = Some(ShortActionKind::DropLantern);
                    self.player.short_action_ticks = WILSON_SHORT_ACTION_TICKS;
                    true
                } else {
                    false
                }
            }
            VerbAction::PickupLantern => {
                let ag_fire = self.ag.fire_pos();
                if !busy_at_arrival
                    && self.player.ground_lantern.as_ref().map_or(false, |gl| {
                        dist(self.player.x, self.player.z, gl.x, gl.z) <= 3.2
                            && self.player.can_see_point(&self.arena, ag_fire, gl.x, gl.z)
                    })
                {
                    // Klei `LeftClick(PICKUP)`: stop any prior directional walk and walk into native
                    // interact reach (<= 1.2u) before entering 6-tick busy `doshortaction`.
                    self.pending_ag_target = false;
                    self.pending_shadow_target = None;
                    self.pending_spider_target = None;
                    self.player.exit_swing();
                    self.player.moving = false;
                    self.player.move_dir = 0;
                    let d_gl = self
                        .player
                        .ground_lantern
                        .as_ref()
                        .map(|gl| dist(self.player.x, self.player.z, gl.x, gl.z))
                        .unwrap_or(99.0);
                    if d_gl <= 1.2 {
                        self.pending_ground_action = None;
                        self.pending_ground_stall_ticks = 0;
                        self.player.short_action = Some(ShortActionKind::PickupLantern);
                        self.player.short_action_ticks = WILSON_SHORT_ACTION_TICKS;
                    } else {
                        if self.pending_ground_action != Some(PendingGroundAction::PickupLantern) {
                            self.pending_ground_stall_ticks = 0;
                        }
                        self.pending_ground_action = Some(PendingGroundAction::PickupLantern);
                    }
                    true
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
                let ag_fire = self.ag.fire_pos();
                // Match live executor + obs.rs: ground refueling requires a lit ground lantern with
                // >= 1.5% fuel (`LANTERN_GROUND_REFUEL_MIN_SECS = 7.02s`) so it cannot burn out
                // during the approach or doshortaction animation.
                let gl_vis_dist = self.player.ground_lantern.as_ref().and_then(|gl| {
                    let d = dist(self.player.x, self.player.z, gl.x, gl.z);
                    (gl.lit
                        && self.player.lantern_fuel >= LANTERN_GROUND_REFUEL_MIN_SECS
                        && d <= 3.2
                        && self.player.can_see_point(&self.arena, ag_fire, gl.x, gl.z))
                    .then_some(d)
                });
                let near_gl = gl_vis_dist.is_some();
                if !self.player.is_busy()
                    && !self.player.swing_active
                    && self.player.bulb_cnt > 0
                    && self.player.lantern_fuel < LANTERN_FULL_SECS - 1.0
                    && (self.player.has_lantern_carried || near_gl)
                {
                    self.player.moving = false;
                    self.player.move_dir = 0;
                    if self.player.has_lantern_carried || gl_vis_dist.unwrap_or(99.0) <= 1.15 {
                        self.pending_ground_action = None;
                        self.pending_ground_stall_ticks = 0;
                        self.player.short_action = Some(ShortActionKind::RefuelLantern);
                        self.player.short_action_ticks = WILSON_SHORT_ACTION_TICKS;
                    } else {
                        if self.pending_ground_action != Some(PendingGroundAction::RefuelLantern) {
                            self.pending_ground_stall_ticks = 0;
                        }
                        self.pending_ground_action = Some(PendingGroundAction::RefuelLantern);
                    }
                    true
                } else {
                    false
                }
            }
            VerbAction::TossTorch => {
                if !self.player.is_busy()
                    && !self.player.swing_active
                    && self.player.torch_skill
                    && self.player.torch_cnt() > 0
                {
                    let (ux, uz, d) = if let Some((mx, mz)) = PolicyAction::move_vec(cmd.move_dir) {
                        (mx, mz, TORCH_TOSS_MOVE_DIST)
                    } else {
                        (self.player.rot_rad.cos(), self.player.rot_rad.sin(), TORCH_TOSS_STAND_DIST)
                    };
                    let (tx, tz) = self.arena.clamp(self.player.x + ux * d, self.player.z + uz * d);
                    let prev_hands = self.player.hands;
                    self.player.moving = false;
                    self.player.move_dir = 0;
                    self.player.rot_rad = uz.atan2(ux);
                    // `SGwilson.lua` `throw_keep_equip`: temporarily equip thrown torch during Frames 1..7,
                    // then restore `prev_hands` at Frame 7 release and stay busy through Frame 14.
                    self.player.hands = HandItem::Torch;
                    self.player.short_action = Some(ShortActionKind::TossTorch {
                        target_x: tx,
                        target_z: tz,
                        prev_hands,
                        released: false,
                    });
                    self.player.short_action_ticks = TORCH_TOSS_CAST_TICKS;
                    true
                } else {
                    false
                }
            }
            VerbAction::PickupTorch => {
                if !self.player.is_busy()
                    && !self.player.swing_active
                    && self.arena.has_landed_torch_within(self.player.x, self.player.z, 3.2)
                {
                    self.player.moving = false;
                    self.player.move_dir = 0;
                    self.player.short_action = Some(ShortActionKind::PickupTorch);
                    self.player.short_action_ticks = WILSON_SHORT_ACTION_TICKS;
                    true
                } else {
                    false
                }
            }
            VerbAction::AttackNearestSpider => {
                match self.find_nearest_spider() {
                    Some(id) => self.issue_attack_target(SwingTarget::Spider(id)),
                    None => false,
                }
            }
            VerbAction::OpenChest => {
                if !self.player.is_busy()
                    && !self.player.swing_active
                    && self.chest_clear_of_tentacles()
                    && self.chest_pos.map_or(false, |(cx, cz)| {
                        dist(self.player.x, self.player.z, cx, cz) <= CHEST_INTERACT_RANGE
                            && self.player.can_see_point(&self.arena, self.ag.fire_pos(), cx, cz)
                    })
                {
                    self.player.moving = false;
                    self.player.move_dir = 0;
                    self.player.short_action = Some(ShortActionKind::OpenChest);
                    self.player.short_action_ticks = WILSON_SHORT_ACTION_TICKS;
                    true
                } else {
                    false
                }
            }
        };
        if ok {
            self.total_verbs_ok += 1;
            if is_non_locomoting_verb {
                self.pending_ag_target = false;
                self.pending_shadow_target = None;
                self.pending_spider_target = None;
                if !matches!(cmd.verb, VerbAction::PickupLantern | VerbAction::RefuelLantern) {
                    self.pending_ground_action = None;
                    self.pending_ground_stall_ticks = 0;
                }
            }
        }
    }

    fn find_nearest_shadow(&self, want_beak: bool) -> Option<u32> {
        let mut best: Option<(f32, u32)> = None;
        for s in &self.shadows {
            let is_beak = matches!(s.kind, ShadowKind::Terrorbeak | ShadowKind::RuinsNightmare);
            if is_beak != want_beak {
                continue;
            }
            let d = dist(self.player.x, self.player.z, s.x, s.z);
            if d > ENTITY_OBS_RANGE {
                continue;
            }
            if !self.player.can_see_point(&self.arena, self.ag.fire_pos(), s.x, s.z) {
                continue;
            }
            if best.map_or(true, |(bd, _)| d < bd) {
                best = Some((d, s.id));
            }
        }
        best.map(|(_, id)| id)
    }

    fn find_nearest_spider(&self) -> Option<u32> {
        let mut best: Option<(f32, u32)> = None;
        for sp in &self.spiders {
            if sp.hp <= 0.0 || sp.drop_rem > 0.0 {
                continue;
            }
            let d = dist(self.player.x, self.player.z, sp.x, sp.z);
            if d > ENTITY_OBS_RANGE {
                continue;
            }
            if !self.player.can_see_point(&self.arena, self.ag.fire_pos(), sp.x, sp.z) {
                continue;
            }
            if best.map_or(true, |(bd, _)| d < bd) {
                best = Some((d, sp.id));
            }
        }
        best.map(|(_, id)| id)
    }

    fn issue_attack_target(&mut self, target: SwingTarget) -> bool {
        if self.player.is_busy() {
            return false;
        }
        let (tx, tz, range, max_obs_range) = match target {
            SwingTarget::Ag => {
                if self.ag.state == AgState::Dead {
                    return false;
                }
                (
                    self.ag.x,
                    self.ag.z,
                    WILSON_BASE_ATTACK_RANGE + AG_PHYSICS_RADIUS,
                    AG_OBS_RANGE,
                )
            }
            SwingTarget::Shadow(id) => match self.shadows.iter().find(|s| s.id == id) {
                Some(s) => (s.x, s.z, SHADOW_ATK_HIT_REACH + 0.9, ENTITY_OBS_RANGE),
                None => return false,
            },
            SwingTarget::Spider(id) => {
                match self.spiders.iter().find(|s| s.id == id && s.hp > 0.0 && s.drop_rem <= 0.0) {
                    Some(s) => (s.x, s.z, WILSON_BASE_ATTACK_RANGE + 1.5, ENTITY_OBS_RANGE),
                    None => return false,
                }
            }
        };
        let d = dist(self.player.x, self.player.z, tx, tz);
        // Share exact observation range & visibility bounds across direct AND chained attacks (F-023, F-024).
        if d > max_obs_range || !self.player.can_see_point(&self.arena, self.ag.fire_pos(), tx, tz) {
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
        if d > range {
            // Mirror DST RPC.AttackButton / LeftClick(ATTACK): BufferedAction(ATTACK) walks Wilson
            // into melee range (`GoToEntity`) for AG, shadows, and spiders alike.
            self.pending_ag_target = false;
            self.pending_shadow_target = None;
            self.pending_spider_target = None;
            match target {
                SwingTarget::Ag => self.pending_ag_target = true,
                SwingTarget::Shadow(id) => self.pending_shadow_target = Some(id),
                SwingTarget::Spider(id) => self.pending_spider_target = Some(id),
            }
            return true;
        }
        self.pending_ag_target = false;
        self.pending_shadow_target = None;
        self.pending_spider_target = None;
        // Mirror combat.lua SetTarget + StartAttack: preserve last_combat_target when combat_target is empty;
        // retain only already-engaged shadows in Shadow::tick, never provoke a neutral shadow before impact.
        if let Some(prev) = self.player.combat_target.replace(target) {
            if prev != target {
                self.player.last_combat_target = Some(prev);
            }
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

    /// Record Guardian death immediately (scheduling chest spawn if configured), while deferring
    /// kill-only victory finalization to end-of-tick step 10 so all same-tick damage phases on
    /// Wilson resolve first and `WilsonDied` always takes precedence over `AgKilled` (F-026).
    fn on_ag_died(&mut self) {
        if self.player.dead {
            return;
        }
        if self.config.require_chest_open && self.chest_spawn_tick.is_none() && self.chest_pos.is_none() {
            self.chest_spawn_tick = Some(self.tick + CHEST_SPAWN_DELAY_TICKS as u64);
        }
    }

    fn advance_physics_tick(&mut self) {
        self.tick += 1;

        // 0a. Wilson short actions (ADDFUEL, TOSS Frame 7 release / Frame 14 recovery, PickupTorch, OpenChest).
        //     Evaluated before ground torches & survival/lighting so releasing a torch burns continuously
        //     from tick 7 with zero skipped fuel ticks and protects Wilson on a Charlie tick!
        if !self.player.dead {
            if let Some(done_act) = self.player.tick_short_action() {
                match done_act {
                    ShortActionKind::RefuelLantern => {
                        let near_gl = self.player.ground_lantern.as_ref().map_or(false, |gl| {
                            gl.lit && dist(self.player.x, self.player.z, gl.x, gl.z) <= 3.2
                        });
                        if self.player.bulb_cnt > 0
                            && self.player.lantern_fuel < LANTERN_FULL_SECS - 1.0
                            && (self.player.has_lantern_carried || near_gl)
                        {
                            self.player.bulb_cnt -= 1;
                            self.player.lantern_fuel = (self.player.lantern_fuel
                                + LANTERN_BULB_REFUEL_SECS)
                                .min(LANTERN_FULL_SECS);
                        }
                    }
                    ShortActionKind::TossTorch {
                        target_x,
                        target_z,
                        prev_hands,
                        released: false,
                    } => {
                        let restored = if prev_hands == HandItem::Torch {
                            HandItem::None
                        } else {
                            prev_hands
                        };
                        if self.player.torch_skill {
                            if let Some(fuel) = self.player.pop_active_torch() {
                                self.player.hands = restored;
                                let rate = self.player.torch_fuel_rate_mult();
                                let rad = self.player.torch_light_radius();
                                self.arena.spawn_ground_torch(
                                    self.player.x,
                                    self.player.z,
                                    target_x,
                                    target_z,
                                    fuel,
                                    rate,
                                    rad,
                                );
                            } else {
                                self.player.hands = restored;
                            }
                        } else {
                            self.player.hands = restored;
                        }
                    }
                    ShortActionKind::TossTorch { released: true, .. } => {}
                    ShortActionKind::PickupTorch => {
                        if let Some(fuel) = self.arena.pickup_nearest_torch(self.player.x, self.player.z, 3.2) {
                            self.player.push_torch_fuel(fuel);
                        }
                    }
                    ShortActionKind::OpenChest => {
                        if !self.chest_opened
                            && self.chest_clear_of_tentacles()
                            && self.chest_pos.map_or(false, |(cx, cz)| {
                                dist(self.player.x, self.player.z, cx, cz) <= CHEST_INTERACT_RANGE
                                    && self.player.can_see_point(
                                        &self.arena,
                                        self.ag.fire_pos(),
                                        cx,
                                        cz,
                                    )
                            })
                        {
                            self.chest_opened = true;
                        }
                    }
                    ShortActionKind::DropLantern => {
                        if self.player.has_lantern_carried && self.player.ground_lantern.is_none() {
                            self.player.has_lantern_carried = false;
                            self.player.ground_lantern = Some(GroundLantern {
                                x: self.player.x,
                                z: self.player.z,
                                lit: self.player.lantern_fuel > 0.0,
                            });
                            if self.player.hands == HandItem::Lantern {
                                self.player.hands = HandItem::None;
                            }
                        }
                    }
                    ShortActionKind::PickupLantern => {
                        if let Some(gl) = &self.player.ground_lantern {
                            if dist(self.player.x, self.player.z, gl.x, gl.z) <= 3.2 {
                                self.player.ground_lantern = None;
                                self.player.has_lantern_carried = true;
                            }
                        }
                    }
                    ShortActionKind::Cancelled => {}
                }
            }
        }

        // 0b. Active ground torches (ballistic flight + fuel burn).
        self.arena.tick_ground_torches(DT);

        // 1. Player movement (6.0 u/s) if not busy/flinching/swinging.
        if self.player.flinch_rem > 0.0 && self.pending_ground_action.is_some() {
            self.pending_ground_action = None;
            self.pending_ground_stall_ticks = 0;
            self.player.moving = false;
        }
        let prev_px = self.player.x;
        let prev_pz = self.player.z;
        if !self.player.dead && !self.player.is_busy() && !self.player.swing_active {
            let ag_fire = self.ag.fire_pos();
            let move_vec = if self.pending_ag_target {
                let gd = dist(self.player.x, self.player.z, self.ag.x, self.ag.z);
                if self.ag.state == AgState::Dead
                    || gd > AG_OBS_RANGE
                    || !self.player.can_see_point(&self.arena, ag_fire, self.ag.x, self.ag.z)
                {
                    self.pending_ag_target = false;
                    self.player.moving = false;
                    None
                } else if gd <= WILSON_BASE_ATTACK_RANGE + AG_PHYSICS_RADIUS {
                    self.pending_ag_target = false;
                    let _ = self.issue_attack_target(SwingTarget::Ag);
                    None
                } else {
                    Some(((self.ag.x - self.player.x) / gd, (self.ag.z - self.player.z) / gd))
                }
            } else if let Some(id) = self.pending_shadow_target {
                if let Some(s) = self.shadows.iter().find(|s| s.id == id) {
                    let sd = dist(self.player.x, self.player.z, s.x, s.z);
                    // F-024: Revalidate observation radius & lighting before pursuing a retained target!
                    if sd > ENTITY_OBS_RANGE || !self.player.can_see_point(&self.arena, ag_fire, s.x, s.z) {
                        self.pending_shadow_target = None;
                        self.player.moving = false;
                        None
                    } else if sd <= 3.55 {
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
            } else if let Some(id) = self.pending_spider_target {
                if let Some(sp) = self.spiders.iter().find(|s| s.id == id && s.hp > 0.0 && s.drop_rem <= 0.0) {
                    let sd = dist(self.player.x, self.player.z, sp.x, sp.z);
                    // F-024: Revalidate observation radius & lighting before pursuing a retained target!
                    if sd > ENTITY_OBS_RANGE || !self.player.can_see_point(&self.arena, ag_fire, sp.x, sp.z) {
                        self.pending_spider_target = None;
                        self.player.moving = false;
                        None
                    } else if sd <= WILSON_BASE_ATTACK_RANGE + 1.5 {
                        self.pending_spider_target = None;
                        let _ = self.issue_attack_target(SwingTarget::Spider(id));
                        None
                    } else {
                        Some(((sp.x - self.player.x) / sd, (sp.z - self.player.z) / sd))
                    }
                } else {
                    self.pending_spider_target = None;
                    None
                }
            } else if let Some(ga) = self.pending_ground_action {
                let can_continue = match ga {
                    PendingGroundAction::PickupLantern => !self.player.has_lantern_carried,
                    PendingGroundAction::RefuelLantern => {
                        !self.player.has_lantern_carried
                            && self.player.bulb_cnt > 0
                            && self.player.lantern_fuel < LANTERN_FULL_SECS - 1.0
                            && self.player.ground_lantern.as_ref().map_or(false, |gl| gl.lit)
                    }
                };
                let reach = match ga {
                    PendingGroundAction::PickupLantern => 1.2,
                    PendingGroundAction::RefuelLantern => 1.15,
                };
                if let Some(gl) = self.player.ground_lantern.clone().filter(|_| can_continue) {
                    let gd = dist(self.player.x, self.player.z, gl.x, gl.z);
                    if gd > 3.5 {
                        self.pending_ground_action = None;
                        self.pending_ground_stall_ticks = 0;
                        self.player.moving = false;
                        None
                    } else if gd <= reach {
                        self.pending_ground_action = None;
                        self.pending_ground_stall_ticks = 0;
                        self.player.moving = false;
                        self.player.move_dir = 0;
                        self.player.short_action = Some(match ga {
                            PendingGroundAction::PickupLantern => ShortActionKind::PickupLantern,
                            PendingGroundAction::RefuelLantern => ShortActionKind::RefuelLantern,
                        });
                        self.player.short_action_ticks = WILSON_SHORT_ACTION_TICKS;
                        None
                    } else {
                        Some(((gl.x - self.player.x) / gd, (gl.z - self.player.z) / gd))
                    }
                } else {
                    self.pending_ground_action = None;
                    self.pending_ground_stall_ticks = 0;
                    self.player.moving = false;
                    None
                }
            } else if self.player.moving || self.player.move_dir != 0 {
                PolicyAction::move_vec(self.player.move_dir)
            } else {
                None
            };

            if let Some((ux, uz)) = move_vec {
                let spd = self.player.move_speed();
                let raw_x = self.player.x + ux * spd * DT;
                let raw_z = self.player.z + uz * spd * DT;
                let (mut nx, mut nz) = self.arena.resolve_player_move(prev_px, prev_pz, raw_x, raw_z);
                // Prevent walking straight inside AG's solid center capsule (2.3u).
                // Airborne `JumpAtkLoop` uses world-only collision (`SGminotaur.lua:leap_attack`).
                if !matches!(self.ag.state, AgState::Dead | AgState::JumpAtkLoop) {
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
                if self.pending_ground_action.is_some() {
                    if dist(prev_px, prev_pz, nx, nz) < 0.05 {
                        self.pending_ground_stall_ticks = self.pending_ground_stall_ticks.saturating_add(1);
                        if self.pending_ground_stall_ticks >= 6 {
                            self.pending_ground_action = None;
                            self.pending_ground_stall_ticks = 0;
                            self.player.moving = false;
                        }
                    } else {
                        self.pending_ground_stall_ticks = 0;
                    }
                }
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
            }
            if self.player.swing_timer >= WILSON_CHAIN_FRAME_SECS {
                if self.player.chain_armed {
                    let next_tgt = self.player.next_swing_target.take().or(self.player.swing_target);
                    self.player.exit_swing();
                    self.player.swing_cd = 0.0;
                    if let Some(t) = next_tgt {
                        let _ = self.issue_attack_target(t);
                    }
                } else {
                    self.player.exit_swing();
                }
            }
        }

        // 2.5. Advance `flower_cave*` light cycles (`flower_cave.lua`: 90s ON / 110s RECHARGING / CHARGED).
        let mut ext_lights: Vec<(f32, f32, f32)> = Vec::with_capacity(5);
        if !self.player.dead {
            if self.player.hands == HandItem::Lantern && self.player.lantern_fuel > 0.0 {
                ext_lights.push((self.player.x, self.player.z, self.player.lantern_radius()));
            }
            if self.player.hands == HandItem::Torch && self.player.active_torch_fuel() > 0.0 {
                ext_lights.push((self.player.x, self.player.z, self.player.torch_light_radius()));
            }
            if self.player.glow_rem > 0.0 {
                ext_lights.push((self.player.x, self.player.z, self.player.glow_radius()));
            }
        }
        if let Some(gl) = &self.player.ground_lantern {
            if gl.lit && self.player.lantern_fuel > 0.0 {
                ext_lights.push((gl.x, gl.z, self.player.lantern_radius()));
            }
        }
        if let Some((fx, fz)) = self.ag.fire_pos() {
            ext_lights.push((fx, fz, AG_BURN_LIGHT_RADIUS));
        }
        let ag_fire_pulse = self.ag.step_fire_pulse(&mut self.rng);
        let flower_fire_pulses = self
            .arena
            .tick_flowers(DT, &ext_lights, ag_fire_pulse, &mut self.rng);

        // 3. Survival / lighting / Charlie tick (with tentacle, spider_dropper & shadowcreature sanity auras).
        let mut extra_san_drain = 0.0f32;
        for t in &self.tentacles {
            if t.state != shadows::TentacleState::BloodPuddle && t.state != shadows::TentacleState::Despawn {
                let d = dist(self.player.x, self.player.z, t.x, t.z);
                if d <= 12.0 {
                    extra_san_drain += SANITYAURA_MED_PER_SEC * (1.0 / d.max(1.0).powi(2)).min(1.0);
                }
            }
        }
        for sp in &self.spiders {
            if sp.hp > 0.0 && sp.drop_rem <= 0.0 {
                let d = dist(self.player.x, self.player.z, sp.x, sp.z);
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
        self.player.tick_survival(
            DT,
            &self.arena,
            self.ag.fire_pos(),
            ag_fire_pulse,
            &flower_fire_pulses,
            extra_san_drain,
            &mut self.rng,
        );
        if self.player.dead {
            self.done = true;
            self.outcome = Outcome::WilsonDied;
            self.player.update_lighting(&self.arena, self.ag.fire_pos());
            return;
        }
        let (ag_killed_by_flower_fire, _) =
            self.ag.apply_flower_fire_pulses(DT, ag_fire_pulse, &flower_fire_pulses);
        if ag_killed_by_flower_fire {
            self.on_ag_died();
        }
        for sp in &mut self.spiders {
            sp.apply_fire_pulses(DT, ag_fire_pulse, &flower_fire_pulses);
        }
        self.spiders.retain(|sp| sp.hp > 0.0);

        // 4. Arena scheduled/falling cave-ins, ms_miniquake debris & obstacle timers.
        let impacts = self.arena.tick(DT);
        let mq_impacts = self.arena.tick_miniquake(DT);
        self.arena.update_cavein_passthrough(self.player.x, self.player.z);
        for (ix, iz) in impacts {
            if !self.player.dead && dist(self.player.x, self.player.z, ix, iz) <= PILLAR_FALLING_HIT_RADIUS {
                self.player.apply_damage(PILLAR_FALLING_RAW_DAMAGE);
                self.cavein_hits_taken += 1;
            }
        }
        for (mx, mz) in mq_impacts {
            if !self.player.dead && dist(self.player.x, self.player.z, mx, mz) <= MINIQUAKE_HIT_RADIUS {
                self.player.apply_damage(MINIQUAKE_RAW_DAMAGE);
                self.cavein_hits_taken += 1;
            }
            for sp in &mut self.spiders {
                if sp.hp > 0.0 && sp.drop_rem <= 0.0 && dist(sp.x, sp.z, mx, mz) <= MINIQUAKE_HIT_RADIUS {
                    sp.hp = (sp.hp - MINIQUAKE_RAW_DAMAGE).max(0.0);
                }
            }
        }
        self.spiders.retain(|sp| sp.hp > 0.0);
        if self.player.dead {
            self.done = true;
            self.outcome = Outcome::WilsonDied;
            self.player.update_lighting(&self.arena, self.ag.fire_pos());
            return;
        }

        // 5. Ancient Guardian tick (fire DPS can kill AG here; multi-target cross-aggro with spiders).
        let ag_was_alive = self.ag.state != AgState::Dead;
        let ag_ev = self.ag.tick_with_spiders(
            DT,
            self.player.x,
            self.player.z,
            self.player.dead,
            &self.spiders,
            &mut self.arena,
            &mut self.rng,
        );
        if ag_was_alive && self.ag.state == AgState::Dead {
            self.on_ag_died();
        }
        if !ag_ev.spider_hits.is_empty() {
            let mut share_pts: Vec<(u32, f32, f32)> = Vec::new();
            for (sid, raw_dmg) in ag_ev.spider_hits {
                if let Some(sp) = self.spiders.iter_mut().find(|s| s.id == sid && s.hp > 0.0) {
                    let sx = sp.x;
                    let sz = sp.z;
                    let _ = sp.take_damage(raw_dmg, SpiderTarget::Ag);
                    share_pts.push((sid, sx, sz));
                }
            }
            for (sid, sx, sz) in share_pts {
                spiders::share_target(&mut self.spiders, sid, sx, sz, SpiderTarget::Ag);
            }
            self.spiders.retain(|s| s.hp > 0.0);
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

        // 7.5. Optional `dropperweb` trigger & `spider_dropper` ticks (`dropperweb.lua` + `spider.lua`).
        if self.arena.dropper_web.active {
            if self.arena.dropper_web.trigger_cd > 0.0 {
                self.arena.dropper_web.trigger_cd = (self.arena.dropper_web.trigger_cd - DT).max(0.0);
            }
            let total_web_spiders = self.spiders.len() + self.arena.dropper_web.children_inside as usize;
            if self.arena.dropper_web.children_inside < self.arena.dropper_web.max_children
                && total_web_spiders < self.arena.dropper_web.max_children as usize
            {
                self.arena.dropper_web.regen_timer -= DT;
                if self.arena.dropper_web.regen_timer <= 0.0 {
                    self.arena.dropper_web.children_inside += 1;
                    self.arena.dropper_web.regen_timer = DROPPERWEB_REGEN_SECS;
                }
            }
            if self.arena.dropper_web.trigger_cd <= 0.0
                && self.arena.dropper_web.children_inside > 0
                && self.spiders.len() < MAX_SPIDERS
            {
                let wx = self.arena.dropper_web.x;
                let wz = self.arena.dropper_web.z;
                let wilson_d = dist(self.player.x, self.player.z, wx, wz);
                let ag_d = dist(self.ag.x, self.ag.z, wx, wz);
                let wilson_on_web = !self.player.dead && wilson_d <= DROPPERWEB_CREEP_RADIUS;
                let ag_on_web = self.ag.state != AgState::Dead && ag_d <= DROPPERWEB_CREEP_RADIUS;
                if wilson_on_web || ag_on_web {
                    let to_release = (self.arena.dropper_web.children_inside.min(2) as usize)
                        .min(MAX_SPIDERS - self.spiders.len());
                    // `dropperweb.lua` `SpawnInvestigators`: forward triggering entity as initial target;
                    // when both overlap the creep, pick closer (Wilson on exact tie).
                    let init_tgt = match (wilson_on_web, ag_on_web) {
                        (true, true) => {
                            if wilson_d <= ag_d {
                                SpiderTarget::Wilson
                            } else {
                                SpiderTarget::Ag
                            }
                        }
                        (true, false) => SpiderTarget::Wilson,
                        (false, true) => SpiderTarget::Ag,
                        (false, false) => SpiderTarget::None,
                    };
                    for _ in 0..to_release {
                        let ang = self.rng.range_f32(0.0, std::f32::consts::TAU);
                        let r = self.rng.range_f32(0.5, 3.0);
                        let (sx, sz) = self.arena.resolve_player_pos(wx + ang.cos() * r, wz + ang.sin() * r);
                        let sid = self.arena.alloc_id();
                        self.spiders.push(Spider::spawn(sid, sx, sz, init_tgt, &mut self.rng));
                        self.arena.dropper_web.children_inside -= 1;
                    }
                    self.arena.dropper_web.trigger_cd = DROPPERWEB_TRIGGER_COOLDOWN;
                }
            }
        }
        let px_sp = self.player.x;
        let pz_sp = self.player.z;
        let wilson_dead_sp = self.player.dead;
        let ag_x_sp = self.ag.x;
        let ag_z_sp = self.ag.z;
        let ag_dead_sp = self.ag.state == AgState::Dead;
        let mut ag_hits_from_spiders: Vec<(u32, f32)> = Vec::new();
        for sp in &mut self.spiders {
            let sev = sp.tick(
                DT,
                px_sp,
                pz_sp,
                wilson_dead_sp,
                ag_x_sp,
                ag_z_sp,
                ag_dead_sp,
                &self.arena,
            );
            if sev.dmg_wilson > 0.0 && !self.player.dead {
                self.player.apply_damage(sev.dmg_wilson);
                self.spider_hits_taken += 1;
            }
            if sev.dmg_ag > 0.0 {
                ag_hits_from_spiders.push((sp.id, sev.dmg_ag));
            }
        }
        let mut ag_killed_by_spider = false;
        for (sid, dmg) in ag_hits_from_spiders {
            if self.ag.state != AgState::Dead {
                let (killed, _) = self.ag.take_damage(dmg);
                self.ag.target = AgTarget::Spider(sid);
                if killed {
                    ag_killed_by_spider = true;
                }
            }
        }
        // Simultaneous lethal precedence: if Wilson died on this tick, `WilsonDied` always wins over `AgKilled`.
        if self.player.dead {
            self.done = true;
            self.outcome = Outcome::WilsonDied;
            self.player.update_lighting(&self.arena, self.ag.fire_pos());
            return;
        }
        if ag_killed_by_spider {
            self.on_ag_died();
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

        // 9.5. Post-AG-kill `minotaurchest` exact integer deadline (`death_tick + 90`), evaluated
        //      uniformly after player melee, burn, and spider kills.
        if self.ag.state == AgState::Dead
            && self.config.require_chest_open
            && self.chest_pos.is_none()
            && self.chest_spawn_tick == Some(self.tick)
        {
            self.chest_spawn_tick = None;
            self.chest_pos = Some((self.ag.x, self.ag.z));
        }

        // Refresh derived lighting so obs/replay always agree with post-tick AG fire & player position.
        self.player.update_lighting(&self.arena, self.ag.fire_pos());

        // 10. Terminal checks (WilsonDied takes strict precedence over AgKilled).
        if self.player.dead {
            self.done = true;
            self.outcome = Outcome::WilsonDied;
        } else if self.ag.state == AgState::Dead && !self.config.require_chest_open {
            self.done = true;
            self.outcome = Outcome::AgKilled;
        } else if self.chest_opened {
            self.done = true;
            self.outcome = Outcome::ChestOpened;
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
                if d <= WILSON_BASE_ATTACK_RANGE + AG_PHYSICS_RADIUS
                    && self.player.can_see_point(&self.arena, self.ag.fire_pos(), self.ag.x, self.ag.z)
                {
                    let (killed, _p2) = self.ag.take_damage(dmg);
                    self.ag.target = AgTarget::Wilson;
                    if !killed && self.player.hands == HandItem::Torch && self.player.active_torch_fuel() > 0.0 {
                        // TORCH_ATTACK_IGNITE_PERCENT = 1.0 (torch.lua + tuning.lua)
                        self.ag.ignite();
                    }
                    self.player.consume_melee_use(false);
                    self.ag_hits_landed += 1;
                    if killed {
                        self.on_ag_died();
                    }
                }
            }
            SwingTarget::Shadow(id) => {
                let mut killed_idx = None;
                let mut san_gain = 0.0;
                let mut hit_landed = false;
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
                        hit_landed = true;
                        let (killed, _tele, sg) =
                            s.take_hit(dmg, self.player.x, self.player.z, &self.arena, &mut self.rng);
                        if killed {
                            killed_idx = Some(idx);
                            san_gain = sg;
                        }
                    }
                }
                if hit_landed {
                    self.player.consume_melee_use(true);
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
            SwingTarget::Spider(id) => {
                let mut hit_pos = None;
                let mut killed = false;
                if let Some(sp) = self.spiders.iter_mut().find(|s| s.id == id && s.hp > 0.0 && s.drop_rem <= 0.0) {
                    let d = dist(self.player.x, self.player.z, sp.x, sp.z);
                    if d <= WILSON_BASE_ATTACK_RANGE + 1.5
                        && self.player.can_see_point(&self.arena, self.ag.fire_pos(), sp.x, sp.z)
                    {
                        hit_pos = Some((sp.x, sp.z));
                        killed = sp.take_damage(dmg, SpiderTarget::Wilson);
                    }
                }
                if let Some((sx, sz)) = hit_pos {
                    self.player.consume_melee_use(false);
                    spiders::share_target(&mut self.spiders, id, sx, sz, SpiderTarget::Wilson);
                    if killed {
                        self.spiders.retain(|s| s.hp > 0.0);
                        self.spider_kills += 1;
                    }
                }
            }
        }
    }
}
