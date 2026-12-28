//! Clean-room 30 Hz general DST combat simulator (`dst-combat-sim`, frozen contract `combat_v2`).
//!
//! Public API:
//! - `CombatEnv::new(bank, config, seed)` / `reset(seed)`
//! - `step(PolicyAction)` (10 Hz = 3 ticks of 30 Hz sim with Lag-Comp-OFF FIFO RTT ring buffer)
//! - `step_single_tick()` (exact 30 Hz discrete tick for parity & determinism tests)
//! - `observe()` -> `[f32; 965]` (100% client-visible `combat_v2` tensor)
//! - `action_mask()` -> `ActionMask` (`move_ok[17]`, `verb_ok[44]`)

pub mod arena;
pub mod baseline;
pub mod config;
pub mod ffi;
pub mod hazards;
pub mod json;
pub mod latency;
pub mod mobs;
pub mod obs;
pub mod player;
pub mod replay;
pub mod rng;
pub mod scenarios;

use std::sync::Arc;

use arena::{dist, dist_sq, ArenaBank, ArenaState};
use config::*;
use hazards::{HazardWorld, LootKind, ProjectileKind};
use latency::{LatencyQueue, PolicyAction, VerbAction};
use mobs::{apply_share_target, spawn_death_loot, Mob, MobState, MobTickEvents};
use obs::{
    build_action_mask, build_obs, collect_burning_mob_lights, is_loot_pickup_allowed, ActionMask,
    ObsBuildMeta,
};
use player::{CraftKind, EatKind, GroundLantern, Player, ShortActionKind, WeaponKind};
use rng::Rng;
use scenarios::{build_scenario, GoalDirective, WaveSpawn};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Outcome {
    Ongoing = 0,
    Won = 1,
    Escaped = 2,
    WilsonDied = 3,
    Timeout = 4,
}

impl Outcome {
    #[inline]
    pub fn is_success(self) -> bool {
        matches!(self, Self::Won | Self::Escaped)
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Ongoing => "ongoing",
            Self::Won => "won",
            Self::Escaped => "escaped",
            Self::WilsonDied => "died",
            Self::Timeout => "timeout",
        }
    }
}

#[derive(Clone, Debug)]
pub struct HitReceipt {
    pub kind: &'static str, // "mob_hit" or "wilson_hit"
    pub target_id: u32,
    pub dmg: f32,
    pub killed: bool,
}

#[derive(Clone, Debug)]
pub struct StepResult {
    pub obs: [f32; OBS_DIM],
    pub reward: f32,
    /// Fires strictly ONCE on transition into a terminal state.
    pub done: bool,
    pub outcome: Outcome,
    pub mask: ActionMask,
}

/// Exact 64-byte C-ABI step/episode summary struct (`docs/COMBAT_ONTOLOGY.md` §4.5 & `env.py`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StepInfo {
    pub won: u8,
    pub died: u8,
    pub escaped: u8,
    pub timed_out: u8,
    pub hits_taken: u16,
    pub hits_landed: u16,
    pub kills: u16,
    pub mobs_remaining: u16,
    pub hp_end: f32,
    pub dmg_taken: f32,
    pub armor_lost: f32,
    pub steps: u32,
    pub scenario_id: u32,
    pub arena_id: u32,
    pub illegal_action_attempts: u16,
    pub flags: u16,
    pub reserved: [u32; 6],
}
const _: () = assert!(std::mem::size_of::<StepInfo>() == 64);

#[derive(Clone, Debug)]
pub struct CombatEnv {
    pub config: SimConfig,
    pub bank: Arc<ArenaBank>,
    pub seed: u64,
    pub scenario_id: u32,
    pub rng: Rng,
    pub arena: ArenaState,
    pub player: Player,
    pub mobs: Vec<Mob>,
    pub hazards: HazardWorld,
    pub goal: GoalDirective,
    pub pending_waves: Vec<WaveSpawn>,
    pub latency: LatencyQueue,

    pub tick: u64,
    pub step_count: u32,
    /// `rev 12`: post-clear loot cleanup grace slice (6.0 s = 180t, refreshed on each pickup)
    /// paired with a 15.0 s = 450t hard total cap matching live `modmain.lua:7880` & `serve.py`!
    pub post_clear_loot_ticks: u32,
    pub post_clear_loot_total_ticks: u32,
    pub done: bool,
    pub terminal_paid: bool,
    pub outcome: Outcome,

    // Movement & pursuit state
    active_move_dir: u8,
    pub pending_attack_guid: u32,
    /// CX-10e: bound ground pickup/interact target approached to `<= 1.6u` before `6t` `doshortaction`.
    pub pending_interact: Option<(ShortActionKind, f32, f32)>,
    pub last_obs_meta: ObsBuildMeta,

    // Telemetry & reward bookkeeping
    pub hits_landed: u16,
    pub kills: u16,
    pub illegal_action_attempts: u16,
    pub takeovers: u32, // Strictly 0 (Truth Gate #3)
    pub cum_reward: f32,
    pub initial_hostile_hp: f32,
    pub initial_mob_count: u16,
    pub has_waves: bool,
    pub reward_dmg_paid: f32,
    /// CX-02: actual positive damage dealt by Wilson this policy step (never raw alive-HP delta!).
    pub step_player_dmg_dealt: f32,
    /// `rev 13`: optional anti-swap-thrash & negative-craft trackers (active ONLY when config penalties > 0).
    last_hand_swap_tick: Option<u64>,
    swung_since_last_hand_swap: bool,
    moved_since_last_hand_swap: f32,
    step_swap_thrash_count: u16,
    step_craft_waste_count: u16,
    pub start_x: f32,
    pub start_z: f32,
    pub next_mob_id: u32,
    pub step_hit_receipts: Vec<HitReceipt>,
}

impl CombatEnv {
    pub fn new(bank: Arc<ArenaBank>, mut config: SimConfig, seed: u64) -> Self {
        config.ticks_per_step = config.effective_ticks_per_step();
        let mut rng = Rng::seed(seed);
        let built = build_scenario(Arc::clone(&bank), &config, &mut rng);
        let mut player = Player::from_kit(&built.kit, built.player_x, built.player_z);
        player.on_web = built.arena.is_on_web(player.x, player.z);
        player.on_road = built.arena.is_on_road(player.x, player.z);
        let mut hazards = HazardWorld::new();
        for &(lx, lz, item, is_urgent, is_wanted) in &built.initial_loot {
            hazards.spawn_loot(lx, lz, item, is_urgent, is_wanted);
        }
        let mut burn_buf = [(0.0f32, 0.0f32, 0.0f32); 16];
        let bn = collect_burning_mob_lights(&built.mobs, &mut burn_buf);
        player.update_lighting(&built.arena, &hazards, &burn_buf[..bn]);

        let latency = LatencyQueue::new(config.latency, &mut rng);
        let initial_hostile_hp: f32 = built
            .mobs
            .iter()
            .filter(|m| m.alive())
            .map(|m| m.max_hp)
            .sum::<f32>()
            .max(100.0);
        let initial_mob_count = built.mobs.len() as u16;
        let has_waves = !built.pending_waves.is_empty();

        let mut env = Self {
            config,
            bank,
            seed,
            scenario_id: built.scenario_id,
            rng,
            arena: built.arena,
            player,
            mobs: built.mobs,
            hazards,
            goal: built.goal,
            pending_waves: built.pending_waves,
            latency,
            tick: 0,
            step_count: 0,
            post_clear_loot_ticks: 0,
            post_clear_loot_total_ticks: 0,
            done: false,
            terminal_paid: false,
            outcome: Outcome::Ongoing,
            active_move_dir: 0,
            pending_attack_guid: 0,
            pending_interact: None,
            last_obs_meta: ObsBuildMeta::default(),
            hits_landed: 0,
            kills: 0,
            illegal_action_attempts: 0,
            takeovers: 0,
            cum_reward: 0.0,
            initial_hostile_hp,
            initial_mob_count,
            has_waves,
            reward_dmg_paid: 0.0,
            step_player_dmg_dealt: 0.0,
            last_hand_swap_tick: None,
            swung_since_last_hand_swap: true,
            moved_since_last_hand_swap: 10.0,
            step_swap_thrash_count: 0,
            step_craft_waste_count: 0,
            start_x: built.player_x,
            start_z: built.player_z,
            next_mob_id: 2000,
            step_hit_receipts: Vec::with_capacity(8),
        };
        let mut tmp = [0.0f32; OBS_DIM];
        env.last_obs_meta = build_obs(
            &env.player,
            &env.goal,
            &env.arena,
            &env.mobs,
            &env.hazards,
            env.tick,
            &mut tmp,
        );
        env
    }

    pub fn reset(&mut self, seed: u64) -> [f32; OBS_DIM] {
        let bank = Arc::clone(&self.bank);
        let cfg = self.config.clone();
        *self = Self::new(bank, cfg, seed);
        self.observe()
    }

    #[inline]
    pub fn sim_time(&self) -> f32 {
        (self.tick as f32) * DT
    }

    pub fn observe(&mut self) -> [f32; OBS_DIM] {
        let mut out = [0.0f32; OBS_DIM];
        self.observe_into(&mut out);
        out
    }

    pub fn observe_into(&mut self, out: &mut [f32; OBS_DIM]) {
        self.last_obs_meta = build_obs(
            &self.player,
            &self.goal,
            &self.arena,
            &self.mobs,
            &self.hazards,
            self.tick,
            out,
        );
    }

    pub fn observe_readonly(&self, out: &mut [f32; OBS_DIM]) -> ObsBuildMeta {
        build_obs(
            &self.player,
            &self.goal,
            &self.arena,
            &self.mobs,
            &self.hazards,
            self.tick,
            out,
        )
    }

    pub fn action_mask(&self) -> ActionMask {
        build_action_mask(
            &self.player,
            &self.goal,
            &self.arena,
            &self.mobs,
            &self.hazards,
            &self.last_obs_meta,
            self.done,
        )
    }

    pub fn step_info(&self) -> StepInfo {
        let mobs_rem = self.mobs.iter().filter(|m| m.alive()).count() as u16
            + self.pending_waves.iter().map(|w| w.count as u16).sum::<u16>();
        let mut flags = 0u16;
        if self.player.charlie_hits > 0 {
            flags |= 1;
        }
        if self.player.slurper_on_head {
            flags |= 2;
        }
        if self.arena.obstacles_shattered > 0 {
            flags |= 4;
        }
        StepInfo {
            won: (self.outcome == Outcome::Won) as u8,
            died: (self.outcome == Outcome::WilsonDied) as u8,
            escaped: (self.outcome == Outcome::Escaped) as u8,
            timed_out: (self.outcome == Outcome::Timeout) as u8,
            hits_taken: self.player.hits_taken,
            hits_landed: self.hits_landed,
            kills: self.kills,
            mobs_remaining: mobs_rem,
            hp_end: self.player.hp,
            dmg_taken: self.player.total_dmg_taken,
            armor_lost: self.player.total_armor_lost,
            steps: self.step_count,
            scenario_id: self.scenario_id,
            arena_id: self.arena.record().id,
            illegal_action_attempts: self.illegal_action_attempts,
            flags,
            reserved: [0; 6],
        }
    }

    /// Deterministic state fingerprint covering all transition-relevant variables.
    pub fn state_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |v: u64| {
            h ^= v;
            h = h.wrapping_mul(0x0100_0000_01b3);
        };
        mix(self.tick);
        mix(self.step_count as u64);
        let tps = self.config.effective_ticks_per_step();
        if tps != TICKS_PER_ACTION {
            mix(tps as u64);
        }
        mix(self.post_clear_loot_ticks as u64);
        mix(self.post_clear_loot_total_ticks as u64);
        mix(self.last_hand_swap_tick.unwrap_or(u64::MAX));
        mix(self.swung_since_last_hand_swap as u64);
        mix(self.moved_since_last_hand_swap.to_bits() as u64);
        mix(self.done as u64);
        mix(self.outcome as u64);
        mix(self.scenario_id as u64);
        mix(self.arena.arena_idx as u64);
        for w in self.arena.obs_destroyed {
            mix(w);
        }
        mix(self.arena.pending_shatters.len() as u64);
        for w in self.rng.state_words() {
            mix(w);
        }
        mix(self.latency.last_deliver_tick());
        mix(self.latency.pending_len() as u64);
        for (dtk, mv, vb, tg) in self.latency.iter_pending() {
            mix(dtk);
            mix(((mv as u64) << 40) | ((vb as u64) << 32) | (tg as u64));
        }
        let p = &self.player;
        mix(p.x.to_bits() as u64);
        mix(p.z.to_bits() as u64);
        mix(p.hp.to_bits() as u64);
        mix(p.hunger.to_bits() as u64);
        mix(p.sanity.to_bits() as u64);
        mix(p.head_durability().to_bits() as u64);
        mix(p.body_durability().to_bits() as u64);
        mix(
            ((p.head_insulated as u64) << 2)
                | ((p.body_insulated as u64) << 1)
                | (p.wearing_yellowamulet as u64),
        );
        mix(p.yellowamulet_fuel.to_bits() as u64);
        mix(p.hands as u64);
        mix(p.swing_ticks as u64);
        mix(p.attack_ready_tick);
        mix(p.flinch_ticks as u64);
        mix(p.electrocute_ticks as u64);
        mix(p.frozen_ticks as u64);
        mix(self.mobs.len() as u64);
        for m in &self.mobs {
            mix(m.id as u64);
            mix(m.x.to_bits() as u64);
            mix(m.z.to_bits() as u64);
            mix(m.home_x.to_bits() as u64);
            mix(m.home_z.to_bits() as u64);
            mix(m.hp.to_bits() as u64);
            mix(m.state as u64);
            mix(m.state_ticks as u64);
            mix(m.atk_cd_ticks as u64);
            mix(m.runcancels as u64);
            mix(((m.chase_active as u64) << 8) | ((m.need_rearm_chase_bc as u64) << 4) | (m.bt_visit_ticks as u64));
            mix(m.battlecry_cd.to_bits() as u64);
            mix(m.sleeper_testperiod.to_bits() as u64);
            mix(m.last_hit_tick.unwrap_or(u64::MAX));
            mix(m.ticks_since_last_hit as u64);
            mix(m.walk_cycle_tick as u64);
            mix(m.target_loot_id as u64);
            mix(m.steal_cd_secs.to_bits() as u64);
            mix(m.stolen_item_count as u64);
            mix(((m.beefalo_idle_ticks as u64) << 32) | ((m.beefalo_idle_thresh_ticks as u64) << 16) | (m.beefalo_lock_ticks as u64));
            mix(m.obs_secs_since_last_attack.to_bits() as u64);
            mix(m.obs_prev_in_attack as u64);
        }
        mix(self.hazards.projectiles.len() as u64);
        mix(self.hazards.bishop_reticles.len() as u64);
        mix(self.hazards.bishop_blasts.len() as u64);
        mix(self.hazards.horn_pincers.len() as u64);
        mix(self.hazards.fires.len() as u64);
        mix(self.hazards.loot.len() as u64);
        mix(((self.hazards.urgent_loot_collected as u64) << 32) | (self.hazards.urgent_loot_lost as u64));
        h
    }

    /// Advance 1 policy step (`10 Hz` = `3` simulation ticks at `30 Hz`).
    pub fn step(&mut self, mut action: PolicyAction) -> StepResult {
        self.step_hit_receipts.clear();
        if self.done {
            if !self.terminal_paid {
                self.terminal_paid = true;
                let rew = self.terminal_reward();
                self.cum_reward += rew;
                let obs = self.observe();
                return StepResult {
                    obs,
                    reward: rew,
                    done: true,
                    outcome: self.outcome,
                    mask: ActionMask::dead(),
                };
            }
            let obs = self.observe();
            return StepResult {
                obs,
                reward: 0.0,
                done: false, // Fires strictly ONCE!
                outcome: self.outcome,
                mask: ActionMask::dead(),
            };
        }

        // Check legality at send time & resolve pointer `ATTACK(slot_k)` / `PICKUP_LOOT(slot_j)` to exact GUID!
        let pre_mask = self.action_mask();
        let mv_idx = action.move_dir as usize;
        let vb_idx = action.verb as usize;
        if mv_idx >= MOVE_ACTIONS || !pre_mask.move_ok[mv_idx] {
            self.illegal_action_attempts = self.illegal_action_attempts.saturating_add(1);
            action.move_dir = 0;
        }
        if vb_idx >= VERB_ACTIONS || !pre_mask.verb_ok[vb_idx] {
            self.illegal_action_attempts = self.illegal_action_attempts.saturating_add(1);
            action.verb = VerbAction::None;
            action.target_guid = 0;
        } else if let Some(slot) = action.verb.pointer_slot() {
            if action.target_guid == 0 {
                action.target_guid = self.last_obs_meta.slot_guids[slot];
            }
        } else if let Some(slot) = action.verb.loot_slot() {
            if action.target_guid == 0 {
                action.target_guid = self.last_obs_meta.loot_guids[slot];
            }
        }

        let prev_hp = self.player.hp;
        let prev_dmg_taken = self.player.total_dmg_taken;
        let prev_hits_taken = self.player.hits_taken;
        let prev_armor_breaks = self.player.armor_breaks;
        let prev_kills = self.kills;
        let prev_urgent_collected = self.hazards.urgent_loot_collected;
        let prev_wanted_collected = self.hazards.wanted_loot_collected;
        let prev_urgent_lost = self.hazards.urgent_loot_lost;
        let prev_escape_d = if self.goal.has_flee_bearing {
            (self.player.x - self.start_x) * self.goal.flee_dx
                + (self.player.z - self.start_z) * self.goal.flee_dz
        } else {
            dist(self.player.x, self.player.z, self.start_x, self.start_z)
        };
        self.step_player_dmg_dealt = 0.0;
        self.step_swap_thrash_count = 0;
        self.step_craft_waste_count = 0;

        self.latency.push(self.tick, action, &mut self.rng);
        self.step_count += 1;

        let tps = self.config.effective_ticks_per_step();
        for _ in 0..tps {
            if self.done {
                break;
            }
            self.step_single_tick();
        }

        // `combat_v2` anti-face-tanking convex hit penalty & loot/armor shaping (`hp_heal <= 0.9 * hp_loss`)
        let small_kiteable = self.initial_mob_count <= 2 && !self.has_waves;
        let mut dense = if tps == TICKS_PER_ACTION {
            -0.001f32
        } else {
            -0.001f32 * ((tps as f32) / (TICKS_PER_ACTION as f32))
        };
        let dmg_dealt = self.step_player_dmg_dealt.max(0.0);
        if dmg_dealt > 0.0 && self.goal.mode != GoalMode::EvadeAndEscape {
            let cap_rem = (4.0 - self.reward_dmg_paid).max(0.0);
            let r_dmg = (3.5 * (dmg_dealt / self.initial_hostile_hp)).min(cap_rem);
            dense += r_dmg;
            self.reward_dmg_paid += r_dmg;
        }
        if self.kills > prev_kills && self.goal.mode != GoalMode::EvadeAndEscape {
            dense += 0.5 * ((self.kills - prev_kills) as f32);
        }
        let dmg_loss = (self.player.total_dmg_taken - prev_dmg_taken).max(0.0);
        if dmg_loss > 0.0 {
            dense -= 0.025 * dmg_loss;
        }
        // Convex per-hit penalty on kiteable 1-2 mob encounters (`-1.2, -2.5, -4.5+`); linear `-0.9` on dense waves
        if self.player.hits_taken > prev_hits_taken {
            for h in (prev_hits_taken + 1)..=self.player.hits_taken {
                if small_kiteable {
                    dense -= match h {
                        1 => 1.2,
                        2 => 2.5,
                        _ => 4.5,
                    };
                } else {
                    dense -= 0.9;
                }
            }
            if self.config.glass_cannon_hit_penalty > 0.0 {
                dense -= self.config.glass_cannon_hit_penalty
                    * ((self.player.hits_taken - prev_hits_taken) as f32);
            }
        }
        if self.step_swap_thrash_count > 0 && self.config.swap_thrash_penalty > 0.0 {
            dense -= self.config.swap_thrash_penalty * (self.step_swap_thrash_count as f32);
        }
        if self.step_craft_waste_count > 0 && self.config.craft_waste_penalty > 0.0 {
            dense -= self.config.craft_waste_penalty * (self.step_craft_waste_count as f32);
        }
        if self.player.armor_breaks > prev_armor_breaks {
            dense -= 3.0 * ((self.player.armor_breaks - prev_armor_breaks) as f32);
        }
        if self.hazards.urgent_loot_collected > prev_urgent_collected {
            dense += 3.0 * ((self.hazards.urgent_loot_collected - prev_urgent_collected) as f32);
        }
        if self.hazards.wanted_loot_collected > prev_wanted_collected {
            dense += 1.0 * ((self.hazards.wanted_loot_collected - prev_wanted_collected) as f32);
        }
        if self.hazards.urgent_loot_lost > prev_urgent_lost {
            dense -= 5.0 * ((self.hazards.urgent_loot_lost - prev_urgent_lost) as f32);
        }
        let hp_heal = (self.player.hp - prev_hp).max(0.0);
        if hp_heal > 0.0 {
            // Strictly <= 0.9 * hp_loss_coef -> zero heal-farming loophole!
            dense += 0.012 * hp_heal;
        }
        if self.goal.mode == GoalMode::EvadeAndEscape {
            let cur_escape_d = if self.goal.has_flee_bearing {
                (self.player.x - self.start_x) * self.goal.flee_dx
                    + (self.player.z - self.start_z) * self.goal.flee_dz
            } else {
                dist(self.player.x, self.player.z, self.start_x, self.start_z)
            };
            let delta = (cur_escape_d - prev_escape_d).clamp(-2.0, 2.0);
            dense += 0.04 * delta;
        }

        let mut reward = dense * self.config.dense_reward_scale;
        let mut emit_done = false;
        if self.done && !self.terminal_paid {
            self.terminal_paid = true;
            emit_done = true;
            reward += self.terminal_reward();
        }
        self.cum_reward += reward;

        let obs = self.observe();
        let mask = self.action_mask();
        StepResult {
            obs,
            reward,
            done: emit_done,
            outcome: self.outcome,
            mask,
        }
    }

    #[inline]
    fn terminal_reward(&self) -> f32 {
        match self.outcome {
            Outcome::Won | Outcome::Escaped => {
                let small_kiteable = self.initial_mob_count <= 2 && !self.has_waves;
                let low_hit_bonus = if small_kiteable {
                    match self.player.hits_taken {
                        0 => 24.0,
                        1 => 12.0,
                        2 => 4.0,
                        _ => 0.0,
                    }
                } else {
                    match self.player.hits_taken {
                        0 => 12.0,
                        1 => 8.0,
                        2 => 5.0,
                        3 => 2.5,
                        _ => 0.0,
                    }
                };
                let gc_zero = if self.player.hits_taken == 0 {
                    self.config.glass_cannon_zero_hit_bonus
                } else {
                    0.0
                };
                10.0 + low_hit_bonus + gc_zero
            }
            Outcome::WilsonDied => -10.0,
            Outcome::Timeout => -5.0,
            Outcome::Ongoing => 0.0,
        }
    }

    /// Deliver ready RPCs and advance exactly one 30 Hz simulation tick.
    pub fn step_single_tick(&mut self) {
        if self.done {
            return;
        }
        while let Some(cmd) = self.latency.pop_ready(self.tick) {
            self.apply_action(cmd);
        }
        self.advance_tick();
    }

    fn apply_action(&mut self, cmd: PolicyAction) {
        if self.player.dead {
            return;
        }
        self.active_move_dir = cmd.move_dir;
        self.player.last_verb = cmd.verb;

        let is_attack = cmd.verb.is_attack();
        let is_instant = cmd.verb.is_instant_equip();
        let dispatches_move = cmd.verb == VerbAction::None || is_instant;

        // Movement dispatch (aborts craft F4..29, aborts swing F0..7, cancels short action F0..5)
        if dispatches_move {
            if cmd.move_dir != 0 {
                self.pending_attack_guid = 0;
                self.pending_interact = None;
                self.player.move_dir = cmd.move_dir;
                if !self.player.is_move_locked() {
                    if self.player.craft_kind.is_some() {
                        self.player.craft_kind = None;
                        self.player.craft_ticks = 0;
                    }
                    if self.player.swing_active {
                        self.player.exit_swing();
                    }
                    self.player.moving = true;
                } else if matches!(
                    self.player.short_action,
                    Some(
                        ShortActionKind::DropLantern
                            | ShortActionKind::PickupLantern
                            | ShortActionKind::RefuelLantern
                            | ShortActionKind::PickupTorch { .. }
                            | ShortActionKind::PickupLoot { .. }
                    )
                ) {
                    // Server DoDirectWalking clears buffered doshortaction while staying busy to F6
                    self.player.short_action = Some(ShortActionKind::Cancelled);
                }
            } else {
                self.player.move_dir = 0;
                self.player.moving = false;
                self.player.vx = 0.0;
                self.player.vz = 0.0;
                if cmd.verb == VerbAction::None {
                    self.pending_attack_guid = 0;
                    self.pending_interact = None;
                    self.player.chain_armed = false;
                }
            }
        }

        if cmd.verb == VerbAction::None {
            return;
        }

        // Busy guard (`is_busy()` blocks ALL verbs, incl. `build_pre`/`build_loop`!)
        if self.player.is_busy() {
            return;
        }

        let mut burn_buf = [(0.0f32, 0.0f32, 0.0f32); 16];
        let bn = collect_burning_mob_lights(&self.mobs, &mut burn_buf);
        let burning_lights = &burn_buf[..bn];

        // Dispatch verb!
        if is_attack {
            if self.goal.mode == GoalMode::EvadeAndEscape {
                return;
            }
            let target_guid = cmd.target_guid;
            let Some(m) = self.mobs.iter().find(|m| m.id == target_guid && m.alive()) else {
                return;
            };
            if !m.can_be_targeted(&self.player)
                || !self.player.can_see_point(&self.arena, &self.hazards, burning_lights, m.x, m.z)
            {
                return;
            }
            if self.goal.mode == GoalMode::DefendOnly
                && !m.targeting_player()
                && !m.is_hostile_to_player(&self.player)
                && !m.is_goal_target
            {
                return;
            }
            self.pending_interact = None;
            let d = dist(self.player.x, self.player.z, m.x, m.z);
            let reach = self.player.eq_weapon_range() + m.phys_radius();
            let (mx, mz) = (m.x, m.z);
            let void_ok = melee_void_ok(&self.arena, self.player.x, self.player.z, mx, mz);
            if self.player.swing_active {
                self.pending_attack_guid = 0;
                self.player.chain_armed = true;
                self.player.next_swing_target_guid = target_guid;
            } else if d <= reach && void_ok && self.player.can_attack_now(self.tick) {
                self.pending_attack_guid = 0;
                self.player.start_swing(self.tick, target_guid, mx, mz);
            } else {
                self.pending_attack_guid = target_guid;
                self.player.moving = d > reach || !void_ok;
            }
            return;
        }

        // Pointer `PICKUP_LOOT(slot_j)` (`36..=43`) — auto-approach `<= 8.0u` to `<= 1.6u` then `6t` `doshortaction`!
        if cmd.verb.is_pickup_loot() {
            if self.player.swing_active {
                return;
            }
            let target_guid = cmd.target_guid;
            let Some((gx, gz)) = self
                .hazards
                .peek_loot_by_id(target_guid, self.player.x, self.player.z, LOOT_INTERACT_RANGE)
                .filter(|g| {
                    is_loot_pickup_allowed(g, &self.goal)
                        && self.player.can_pickup_loot(g)
                        && self.player.can_see_point(&self.arena, &self.hazards, burning_lights, g.x, g.z)
                })
                .map(|g| (g.x, g.z))
            else {
                return;
            };
            self.pending_attack_guid = 0;
            self.player.chain_armed = false;
            self.player.next_swing_target_guid = 0;
            let kind = ShortActionKind::PickupLoot { target_id: target_guid };
            if dist(self.player.x, self.player.z, gx, gz) <= 1.6 {
                self.start_short_action(kind, SHORT_ACTION_TICKS);
            } else {
                self.pending_interact = Some((kind, gx, gz));
                self.player.moving = true;
            }
            return;
        }

        // Utility verbs `1..=19` — CX-01: ANY equipment swap or utility action clears `pending_attack_guid`
        // and `chain_armed` so stationary swaps NEVER refund CD into an unsolicited swing!
        self.pending_attack_guid = 0;
        self.pending_interact = None;
        self.player.chain_armed = false;
        self.player.next_swing_target_guid = 0;
        match cmd.verb {
            VerbAction::EquipBestWeapon => {
                if self.player.equip_best_weapon() {
                    self.record_hand_swap();
                }
            }
            VerbAction::EquipSpeedItem => {
                if self.player.equip_speed_item() {
                    self.record_hand_swap();
                }
            }
            VerbAction::EquipBestHeadArmor => {
                let _ = self.player.equip_best_head_armor();
            }
            VerbAction::EquipBestBodyArmor => {
                let _ = self
                    .player
                    .equip_best_body_armor(self.goal.preserve_backpack, &mut self.hazards);
            }
            VerbAction::DetachHead => {
                if self.player.slurper_on_head {
                    self.player.exit_swing();
                    self.player.slurper_on_head = false;
                    let shp = self.player.slurper_hp.max(1.0);
                    let rem_cd_ticks = self.player.slurper_atk_ready_tick.saturating_sub(self.tick) as u32;
                    let sid = self.player.slurper_mob_id;
                    if let Some(m) = self
                        .mobs
                        .iter_mut()
                        .find(|m| m.absorbed_on_head && (sid == 0 || m.id == sid))
                    {
                        m.absorbed_on_head = false;
                        m.x = self.player.x + 0.6;
                        m.z = self.player.z;
                        m.hp = shp;
                        m.atk_cd_ticks = rem_cd_ticks;
                        m.atk_cd = (rem_cd_ticks as f32) * DT;
                        m.enter_state(MobState::Idle, 0);
                    } else {
                        let id = self.next_mob_id;
                        self.next_mob_id += 1;
                        let mut m = Mob::spawn(
                            id,
                            SpeciesId::Slurper,
                            self.player.x + 0.6,
                            self.player.z,
                            true,
                            false,
                            &mut self.rng,
                        );
                        m.hp = shp;
                        m.atk_cd_ticks = rem_cd_ticks;
                        m.atk_cd = (rem_cd_ticks as f32) * DT;
                        self.mobs.push(m);
                    }
                }
            }
            VerbAction::EquipLantern => {
                if self.player.has_lantern_carried
                    && self.player.lantern_fuel > 0.0
                    && self.player.hands != WeaponKind::Lantern
                {
                    let was_empty = self.player.hands == WeaponKind::None;
                    self.player.exit_swing();
                    self.player.hands = WeaponKind::Lantern;
                    if was_empty {
                        self.player.inv_free_slots = (self.player.inv_free_slots + 1).min(15);
                    }
                    self.record_hand_swap();
                }
            }
            VerbAction::EquipTorch => {
                if self.player.torch_cnt() > 0 && self.player.hands != WeaponKind::Torch {
                    let was_empty = self.player.hands == WeaponKind::None;
                    self.player.exit_swing();
                    self.player.hands = WeaponKind::Torch;
                    if was_empty {
                        self.player.inv_free_slots = (self.player.inv_free_slots + 1).min(15);
                    }
                    self.record_hand_swap();
                }
            }
            VerbAction::DropLantern => {
                if self.player.has_lantern_carried
                    && self.player.lantern_fuel > 0.0
                    && self.player.ground_lantern.is_none()
                {
                    self.player.exit_swing();
                    self.start_short_action(ShortActionKind::DropLantern, SHORT_ACTION_TICKS);
                }
            }
            VerbAction::PickupLantern => {
                if let Some(gl) = &self.player.ground_lantern {
                    let (gx, gz) = (gl.x, gl.z);
                    let d = dist(self.player.x, self.player.z, gx, gz);
                    if d <= INTERACT_RANGE {
                        self.player.exit_swing();
                        if d <= 1.6 {
                            self.start_short_action(ShortActionKind::PickupLantern, SHORT_ACTION_TICKS);
                        } else {
                            self.pending_interact = Some((ShortActionKind::PickupLantern, gx, gz));
                            self.player.moving = true;
                        }
                    }
                }
            }
            VerbAction::TossTorch => {
                if !self.player.swing_active && self.player.torch_skill && self.player.torch_cnt() > 0 {
                    let prev_hands = self.player.hands;
                    self.player.hands = WeaponKind::Torch;
                    let (dx, dz) = PolicyAction::move_vec(cmd.move_dir)
                        .unwrap_or((self.player.rot_rad.cos(), self.player.rot_rad.sin()));
                    let toss_d = if cmd.move_dir != 0 { 4.0 } else { 1.5 };
                    self.start_short_action(
                        ShortActionKind::TossTorch {
                            target_x: self.player.x + dx * toss_d,
                            target_z: self.player.z + dz * toss_d,
                            prev_hands,
                            released: false,
                        },
                        TORCH_TOSS_RELEASE_TICKS,
                    );
                }
            }
            VerbAction::PickupTorch => {
                if !self.player.swing_active {
                    if let Some((tid, tx, tz)) =
                        self.hazards.nearest_landed_torch(self.player.x, self.player.z, INTERACT_RANGE)
                    {
                        let kind = ShortActionKind::PickupTorch { target_id: tid };
                        if dist(self.player.x, self.player.z, tx, tz) <= 1.6 {
                            self.start_short_action(kind, SHORT_ACTION_TICKS);
                        } else {
                            self.pending_interact = Some((kind, tx, tz));
                            self.player.moving = true;
                        }
                    }
                }
            }
            VerbAction::RefuelLantern => {
                let can_refuel = self.player.bulb_cnt > 0
                    && ((self.player.has_lantern_carried && self.player.lantern_pct() < 0.995)
                        || self.player.ground_lantern.as_ref().map_or(false, |gl| {
                            gl.lit
                                && self.player.lantern_fuel >= LANTERN_GROUND_REFUEL_MIN_SECS
                                && self.player.lantern_pct() < 0.995
                                && dist(self.player.x, self.player.z, gl.x, gl.z) <= INTERACT_RANGE
                        }));
                if !self.player.swing_active && can_refuel {
                    self.start_short_action(ShortActionKind::RefuelLantern, SHORT_ACTION_TICKS);
                }
            }
            VerbAction::EatGlowberry => {
                if !self.player.swing_active && self.player.glow_cnt > 0 {
                    self.stop_for_channel();
                    self.player.eat_kind = Some(EatKind::Glowberry);
                    self.player.eat_ticks = QUICKEAT_TICKS;
                    self.player.eat_applied = false;
                }
            }
            VerbAction::EatHealQuick => {
                if !self.player.swing_active
                    && self.goal.heal_allowed
                    && self.player.hp < 148.0
                    && self.player.quick_heal_cnt() > 0
                {
                    self.stop_for_channel();
                    self.player.eat_kind = Some(EatKind::QuickHeal);
                    self.player.eat_ticks = QUICKEAT_TICKS;
                    self.player.eat_applied = false;
                }
            }
            VerbAction::EatHealMeat => {
                if !self.player.swing_active
                    && self.goal.heal_allowed
                    && self.player.hp < 148.0
                    && self.player.slow_heal_cnt() > 0
                {
                    self.stop_for_channel();
                    self.player.eat_kind = Some(EatKind::MeatHeal);
                    self.player.eat_ticks = MEAT_EAT_BUSY_TICKS;
                    self.player.eat_applied = false;
                }
            }
            VerbAction::PlayPanflute => {
                // `SGwilson.lua:9288`: `"attack"` is non-busy -> `PLAY_PANFLUTE` cleanly cancels swing!
                if self.goal.allow_panflute && self.player.panflute_uses > 0 {
                    self.player.exit_swing();
                    self.stop_for_channel();
                    self.player.panflute_ticks = PANFLUTE_BUSY_TICKS;
                    self.player.panflute_pulsed = false;
                }
            }
            VerbAction::CraftTorch => {
                if !self.player.swing_active && self.goal.allow_incombat_craft && self.player.can_craft_torch() {
                    self.stop_for_channel();
                    self.player.craft_kind = Some(CraftKind::Torch);
                    self.player.craft_ticks = CRAFT_TICKS;
                }
            }
            VerbAction::CraftArmor => {
                if !self.player.swing_active && self.goal.allow_incombat_craft {
                    if let Some(kind) = self.player.select_craft_armor(self.goal.preserve_backpack) {
                        let already_well_armored = (self.player.head_pct() >= 0.50
                            && (self.player.body_pct() >= 0.50
                                || self.player.wearing_backpack
                                || self.player.wearing_yellowamulet
                                || self.player.spare_head_cnt() > 0))
                            || (self.player.body_pct() >= 0.50
                                && (self.player.head_insulated || self.player.spare_body_cnt() > 0));
                        if already_well_armored {
                            self.step_craft_waste_count = self.step_craft_waste_count.saturating_add(1);
                        }
                        self.stop_for_channel();
                        self.player.craft_kind = Some(kind);
                        self.player.craft_ticks = CRAFT_TICKS;
                    }
                }
            }
            VerbAction::CraftWeapon => {
                if !self.player.swing_active && self.goal.allow_incombat_craft {
                    if let Some(kind) = self.player.select_craft_weapon() {
                        if self.player.hands.is_combat_melee()
                            && self.player.eq_weapon_hits_rem() >= 25.0
                            && self.player.eq_weapon_damage() >= self.player.best_craft_weapon_damage() - 0.5
                        {
                            self.step_craft_waste_count = self.step_craft_waste_count.saturating_add(1);
                        }
                        self.stop_for_channel();
                        self.player.craft_kind = Some(kind);
                        self.player.craft_ticks = CRAFT_TICKS;
                    }
                }
            }
            _ => {}
        }
    }

    #[inline]
    fn record_hand_swap(&mut self) {
        if let Some(prev_t) = self.last_hand_swap_tick {
            if self.tick.saturating_sub(prev_t) <= 12
                && !self.swung_since_last_hand_swap
                && self.moved_since_last_hand_swap < 1.5
            {
                self.step_swap_thrash_count = self.step_swap_thrash_count.saturating_add(1);
            }
        }
        self.last_hand_swap_tick = Some(self.tick);
        self.swung_since_last_hand_swap = false;
        self.moved_since_last_hand_swap = 0.0;
    }

    fn stop_for_channel(&mut self) {
        self.pending_attack_guid = 0;
        self.pending_interact = None;
        self.player.moving = false;
        self.player.vx = 0.0;
        self.player.vz = 0.0;
    }

    fn start_short_action(&mut self, kind: ShortActionKind, ticks: u32) {
        self.stop_for_channel();
        self.player.short_action = Some(kind);
        self.player.short_action_ticks = ticks;
    }

    fn advance_tick(&mut self) {
        self.tick += 1;
        // CX-05: advance 2-frame deferred workable shatters
        self.arena.tick_pending_shatters();

        // 1. Dusk -> Night transition & staggered wave spawns
        if let Some(nt) = self.arena.night_start_tick {
            if self.tick >= nt {
                self.arena.needs_light = true;
            }
        }
        if !self.pending_waves.is_empty() {
            let mut triggered = Vec::new();
            let mut keep = Vec::new();
            for w in self.pending_waves.drain(..) {
                if self.tick >= w.trigger_tick {
                    triggered.push(w);
                } else {
                    keep.push(w);
                }
            }
            self.pending_waves = keep;
            for w in triggered {
                for _ in 0..w.count {
                    let ang = self.rng.range_f32(0.0, std::f32::consts::TAU);
                    let r = self.rng.range_f32(12.0, 18.0);
                    let (sx, sz) = self
                        .arena
                        .clamp_passable(self.player.x + ang.cos() * r, self.player.z + ang.sin() * r);
                    let id = self.next_mob_id;
                    self.next_mob_id += 1;
                    self.mobs.push(Mob::spawn(id, w.species, sx, sz, true, false, &mut self.rng));
                }
            }
        }

        // 2. Player movement & target/interact pursuit
        let prev_px = self.player.x;
        let prev_pz = self.player.z;
        self.player.on_web = self.arena.is_on_web(self.player.x, self.player.z);
        self.player.on_road = self.arena.is_on_road(self.player.x, self.player.z);

        if !self.player.dead && !self.player.is_move_locked() && !self.player.swing_active {
            if let Some((ikind, ix, iz)) = self.pending_interact {
                // Cancel loot approach cleanly if a mob ate/stole the loot before Wilson arrived!
                let loot_still_alive = match ikind {
                    ShortActionKind::PickupLoot { target_id } => {
                        self.hazards.find_loot_pos(target_id).is_some()
                    }
                    _ => true,
                };
                if !loot_still_alive {
                    self.pending_interact = None;
                    self.player.moving = false;
                } else {
                    // CX-10e: approach bound pickup target until `<= 1.6u`, then begin `6t` `doshortaction`
                    let d = dist(self.player.x, self.player.z, ix, iz);
                    if d <= 1.6 {
                        self.pending_interact = None;
                        self.start_short_action(ikind, SHORT_ACTION_TICKS);
                    } else {
                        let spd = self.player.move_speed();
                        let dx = ix - self.player.x;
                        let dz = iz - self.player.z;
                        let len = d.max(1e-4);
                        self.player.rot_rad = dz.atan2(dx);
                        let step = (spd * DT).min(d);
                        let nx = self.player.x + (dx / len) * step;
                        let nz = self.player.z + (dz / len) * step;
                        let (rx, rz) = self.arena.resolve_move(
                            self.player.x,
                            self.player.z,
                            nx,
                            nz,
                            WILSON_PHYSICS_RADIUS,
                            false,
                        );
                        self.player.x = rx;
                        self.player.z = rz;
                        self.player.moving = true;
                    }
                }
            } else if self.pending_attack_guid != 0 {
                if let Some((mx, mz, mr)) = self
                    .mobs
                    .iter()
                    .find(|m| m.id == self.pending_attack_guid && m.alive() && m.can_be_targeted(&self.player))
                    .map(|m| (m.x, m.z, m.phys_radius()))
                {
                    let d = dist(self.player.x, self.player.z, mx, mz);
                    let reach = WILSON_BASE_ATTACK_RANGE + mr;
                    let void_ok = melee_void_ok(&self.arena, self.player.x, self.player.z, mx, mz);
                    if d <= reach && void_ok {
                        if self.player.can_attack_now(self.tick) {
                            // CX-01: consume `pending_attack_guid` immediately on swing start!
                            let tgt = self.pending_attack_guid;
                            self.pending_attack_guid = 0;
                            self.player.start_swing(self.tick, tgt, mx, mz);
                        } else {
                            // CX-25c: stop & face at melee reach while waiting on cooldown (no `0.9*reach` drift!)
                            let dx = mx - self.player.x;
                            let dz = mz - self.player.z;
                            if dx * dx + dz * dz > 1e-6 {
                                self.player.rot_rad = dz.atan2(dx);
                            }
                            self.player.moving = false;
                        }
                    } else {
                        // `rev 6`: corner-sliding approach so `d <= reach && !void_ok` around labyrinth
                        // void corners slides around the notch instead of deadlocking!
                        self.advance_player_toward_target_corner_slide(mx, mz, d, reach);
                    }
                } else {
                    self.pending_attack_guid = 0;
                    self.player.moving = false;
                }
            } else if self.player.moving {
                if let Some((dx, dz)) = PolicyAction::move_vec(self.player.move_dir) {
                    let spd = self.player.move_speed();
                    self.player.rot_rad = dz.atan2(dx);
                    let nx = self.player.x + dx * spd * DT;
                    let nz = self.player.z + dz * spd * DT;
                    let (rx, rz) = self.arena.resolve_move(
                        self.player.x,
                        self.player.z,
                        nx,
                        nz,
                        WILSON_PHYSICS_RADIUS,
                        false,
                    );
                    self.player.x = rx;
                    self.player.z = rz;
                }
            }
        }
        self.player.vx = (self.player.x - prev_px) / DT;
        self.player.vz = (self.player.z - prev_pz) / DT;
        self.moved_since_last_hand_swap =
            (self.moved_since_last_hand_swap + dist(prev_px, prev_pz, self.player.x, self.player.z)).min(100.0);
        if self.player.swing_active {
            self.swung_since_last_hand_swap = true;
        }
        self.player.on_web = self.arena.is_on_web(self.player.x, self.player.z);
        self.player.on_road = self.arena.is_on_road(self.player.x, self.player.z);

        // 3. Player swing progression (`F8` impact, `F13`/`F24` `chainattack_cb`)
        if self.player.swing_active && !self.player.dead {
            self.player.swing_ticks += 1;
            if self.player.swing_ticks == WILSON_HIT_TICK && !self.player.swing_hit_done {
                self.player.swing_hit_done = true;
                self.resolve_player_melee_hit();
            }
            if self.player.swing_ticks >= self.player.swing_total_ticks {
                let chain = self.player.chain_armed;
                let next_guid = self.player.next_swing_target_guid;
                self.player.swing_active = false;
                self.player.swing_ticks = 0;
                self.player.swing_hit_done = false;
                self.player.chain_armed = false;
                self.player.next_swing_target_guid = 0;
                if chain && next_guid != 0 {
                    if let Some((mx, mz, mr)) = self
                        .mobs
                        .iter()
                        .find(|m| m.id == next_guid && m.alive() && m.can_be_targeted(&self.player))
                        .map(|m| (m.x, m.z, m.phys_radius()))
                    {
                        if dist(self.player.x, self.player.z, mx, mz) <= WILSON_BASE_ATTACK_RANGE + mr
                            && melee_void_ok(&self.arena, self.player.x, self.player.z, mx, mz)
                        {
                            self.player.start_swing(self.tick, next_guid, mx, mz);
                        }
                    }
                }
            }
        }

        // 4. Player short actions (`6t` doshortaction, `7t`/`14t` TossTorch)
        if let Some(sa) = self.player.short_action {
            if self.player.short_action_ticks > 0 {
                self.player.short_action_ticks -= 1;
            }
            if self.player.short_action_ticks == 0 {
                match sa {
                    ShortActionKind::TossTorch {
                        target_x,
                        target_z,
                        prev_hands,
                        released: false,
                    } => {
                        if !self.player.torch_fuels.is_empty() {
                            let fuel = self.player.torch_fuels.remove(0);
                            if prev_hands != WeaponKind::Torch || !self.player.torch_fuels.is_empty() {
                                self.player.inv_free_slots = (self.player.inv_free_slots + 1).min(15);
                            }
                            self.hazards.spawn_ground_torch(
                                self.player.x,
                                self.player.z,
                                target_x,
                                target_z,
                                fuel,
                                self.player.torch_fuel_rate_mult(),
                                self.player.torch_light_radius(),
                            );
                        }
                        self.player.hands = if prev_hands == WeaponKind::Torch
                            && self.player.torch_fuels.is_empty()
                        {
                            WeaponKind::None
                        } else {
                            prev_hands
                        };
                        self.player.short_action = Some(ShortActionKind::TossTorch {
                            target_x,
                            target_z,
                            prev_hands,
                            released: true,
                        });
                        self.player.short_action_ticks =
                            TORCH_TOSS_TOTAL_TICKS - TORCH_TOSS_RELEASE_TICKS;
                    }
                    ShortActionKind::TossTorch { released: true, .. }
                    | ShortActionKind::Cancelled => {
                        self.player.short_action = None;
                    }
                    ShortActionKind::DropLantern => {
                        self.player.short_action = None;
                        if self.player.has_lantern_carried && self.player.ground_lantern.is_none() {
                            self.player.has_lantern_carried = false;
                            let was_equipped = self.player.hands == WeaponKind::Lantern;
                            if was_equipped {
                                self.player.hands = WeaponKind::None;
                            }
                            let lid = self.hazards.alloc_id();
                            self.player.ground_lantern = Some(GroundLantern {
                                id: lid,
                                x: self.player.x,
                                z: self.player.z,
                                lit: self.player.lantern_fuel > 0.0,
                                age_secs: 0.0,
                            });
                            // Dropping an equipped hand lantern frees HANDS, not a main-inventory slot!
                            if !was_equipped {
                                self.player.inv_free_slots = (self.player.inv_free_slots + 1).min(15);
                            }
                        }
                    }
                    ShortActionKind::PickupLantern => {
                        self.player.short_action = None;
                        if let Some(gl) = self.player.ground_lantern.take() {
                            if self.player.inv_free_slots > 0
                                && dist(self.player.x, self.player.z, gl.x, gl.z) <= INTERACT_RANGE + 0.5
                            {
                                self.player.has_lantern_carried = true;
                                self.player.inv_free_slots = self.player.inv_free_slots.saturating_sub(1);
                                // `rev 15`: refresh 6.0s post-clear slice on dropped lantern recovery!
                                self.post_clear_loot_ticks = 0;
                            } else {
                                self.player.ground_lantern = Some(gl);
                            }
                        }
                    }
                    ShortActionKind::RefuelLantern => {
                        self.player.short_action = None;
                        if self.player.bulb_cnt > 0 && self.player.lantern_fuel < LANTERN_FULL_SECS {
                            self.player.bulb_cnt -= 1;
                            if self.player.bulb_cnt == 0 {
                                self.player.inv_free_slots = (self.player.inv_free_slots + 1).min(15);
                            }
                            self.player.lantern_fuel =
                                (self.player.lantern_fuel + LANTERN_BULB_REFUEL_SECS)
                                    .min(LANTERN_FULL_SECS);
                        }
                    }
                    ShortActionKind::PickupTorch { target_id } => {
                        self.player.short_action = None;
                        if self.player.inv_free_slots > 0 {
                            if let Some(fuel) = self.hazards.take_landed_torch_by_id(
                                target_id,
                                self.player.x,
                                self.player.z,
                                INTERACT_RANGE + 0.5,
                            ) {
                                self.player.torch_fuels.push(fuel);
                                self.player.inv_free_slots = self.player.inv_free_slots.saturating_sub(1);
                            }
                        }
                    }
                    ShortActionKind::PickupLoot { target_id } => {
                        self.player.short_action = None;
                        if let Some(peek_loot) = self.hazards.peek_loot_by_id(
                            target_id,
                            self.player.x,
                            self.player.z,
                            LOOT_INTERACT_RANGE + 0.5,
                        ) {
                            if self.player.can_pickup_loot(peek_loot) {
                                if let Some(loot) = self.hazards.take_loot_by_id(
                                    target_id,
                                    self.player.x,
                                    self.player.z,
                                    LOOT_INTERACT_RANGE + 0.5,
                                ) {
                                    self.player.pickup_loot_item(loot.item, &mut self.hazards);
                                    // `rev 12`: refresh 6.0s post-clear slice on active loot pickup (up to 15.0s hard cap!)
                                    self.post_clear_loot_ticks = 0;
                                }
                            }
                        }
                    }
                }
            }
        }

        // 5. Player survival tick (fuel, hunger, sanity, craft, eat, panflute, Charlie)
        let extra_san_drain = self.compute_mob_sanity_aura();
        let mut burn_buf = [(0.0f32, 0.0f32, 0.0f32); 16];
        let bn = collect_burning_mob_lights(&self.mobs, &mut burn_buf);
        let (charlie_hp_dmg, panflute_pulse) = self.player.tick_survival(
            self.tick,
            &self.arena,
            &mut self.hazards,
            &burn_buf[..bn],
            extra_san_drain,
            &mut self.rng,
        );
        if charlie_hp_dmg > 0.0 {
            // CX-22b: record actual resolved Charlie HP delta (`100.05` unarmored, `20.01` armored!)
            self.step_hit_receipts.push(HitReceipt {
                kind: "wilson_hit",
                target_id: 0,
                dmg: charlie_hp_dmg,
                killed: self.player.dead,
            });
        }
        if panflute_pulse {
            for m in &mut self.mobs {
                if m.alive()
                    && dist(self.player.x, self.player.z, m.x, m.z) <= PANFLUTE_RANGE
                {
                    let _ = m.apply_panflute(&mut self.hazards);
                }
            }
        }

        // 6. Mobs tick + cross-mob events (runs before hazards so newly spawned F31 bishop blasts
        //    and projectiles evaluate on their exact spawn tick!)
        let bat_flock = self
            .mobs
            .iter()
            .filter(|m| m.alive() && m.species == SpeciesId::Bat && m.targeting_player())
            .count();
        let mut events = MobTickEvents::default();
        let prev_p_hp = self.player.hp;
        for i in 0..self.mobs.len() {
            self.mobs[i].tick(
                self.tick,
                i,
                &mut self.player,
                &mut self.arena,
                &mut self.hazards,
                self.config.spring_combat_mod,
                bat_flock,
                &mut self.rng,
                &mut events,
            );
        }
        if self.player.hp < prev_p_hp {
            self.step_hit_receipts.push(HitReceipt {
                kind: "wilson_hit",
                target_id: 0,
                dmg: prev_p_hp - self.player.hp,
                killed: self.player.dead,
            });
        }

        self.kills = self.kills.saturating_add(events.kills);
        for (sp, mx, mz, was_burning) in events.env_deaths {
            spawn_death_loot(
                sp,
                mx,
                mz,
                was_burning,
                self.goal.loot_mode_urgent,
                self.goal.loot_mode_wanted,
                &self.arena,
                &mut self.hazards,
                &mut self.rng,
            );
        }
        for (hx, hz, item, rew_elig) in events.env_death_hoard {
            self.hazards.spawn_hoarded_loot_scattered(
                hx,
                hz,
                item,
                rew_elig,
                &self.arena,
                &mut self.rng,
            );
        }
        if events.sanity_gain > 0.0 {
            self.player.sanity = (self.player.sanity + events.sanity_gain).min(WILSON_MAX_SANITY);
            self.player.sync_insanity();
        }
        for (src_idx, rad, max_allies) in events.share_aggro_from {
            apply_share_target(&mut self.mobs, src_idx, rad, max_allies, &mut self.rng);
        }
        // CX-05 (`SGrook.lua:92-127`): Rook `90 dmg` ram collateral against non-chess mobs
        // using strict `< 2.0 + r_target` and strict `< 75°` (with coincident `(0,0)` pass)!
        for (rook_idx, rx, rz, dir_x, dir_z) in events.rook_ram_mob_hits {
            let rook_rot = dir_z.atan2(dir_x);
            for j in 0..self.mobs.len() {
                if j == rook_idx || !self.mobs[j].alive() || self.mobs[j].species.is_chess() {
                    continue;
                }
                if j < 32 && (self.mobs[rook_idx].rook_hit_mobs_mask & (1u32 << j)) != 0 {
                    continue;
                }
                let m = &self.mobs[j];
                let dx = m.x - rx;
                let dz = m.z - rz;
                let d2 = dx * dx + dz * dz;
                let r_lim = 2.0 + m.phys_radius();
                let coincident = d2 < 1e-8;
                let hit_ok = if coincident {
                    true
                } else if d2 < r_lim * r_lim {
                    let ang = dz.atan2(dx);
                    let mut diff = (rook_rot - ang) % std::f32::consts::TAU;
                    if diff > std::f32::consts::PI {
                        diff -= std::f32::consts::TAU;
                    } else if diff < -std::f32::consts::PI {
                        diff += std::f32::consts::TAU;
                    }
                    diff.abs() < 75.0_f32.to_radians()
                } else {
                    false
                };
                if hit_ok {
                    if j < 32 {
                        self.mobs[rook_idx].rook_hit_mobs_mask |= 1u32 << j;
                    }
                    let (dmg, died, _) = self.mobs[j].take_hit_at(
                        self.tick,
                        ROOK_MOB_DAMAGE,
                        false,
                        false,
                        false,
                        rx,
                        rz,
                        self.config.spring_combat_mod,
                        &self.arena,
                        &mut self.hazards,
                        &mut self.rng,
                    );
                    if died {
                        self.on_mob_killed(j, false);
                    }
                    if dmg > 0.0 {
                        self.step_hit_receipts.push(HitReceipt {
                            kind: "mob_hit",
                            target_id: self.mobs[j].id,
                            dmg,
                            killed: died,
                        });
                    }
                }
            }
        }
        // Slurtle / Snurtle `300 dmg` fire blast (`3.0u` radius; CX-16c: `lightonexplode = false`!)
        for (ex, ez) in events.slurtle_explosions {
            if dist(self.player.x, self.player.z, ex, ez) <= SLURTLE_EXPLODE_RADIUS {
                self.player.apply_damage_ext(self.tick, SLURTLE_EXPLODE_DMG, false, false, false);
            }
            for j in 0..self.mobs.len() {
                if self.mobs[j].alive() && dist(self.mobs[j].x, self.mobs[j].z, ex, ez) <= SLURTLE_EXPLODE_RADIUS {
                    let (_, died, _) = self.mobs[j].take_hit_at(
                        self.tick,
                        SLURTLE_EXPLODE_DMG,
                        false,
                        false, // CX-16c: `explosive.lightonexplode = false` (no chain-ignition!)
                        false,
                        ex,
                        ez,
                        self.config.spring_combat_mod,
                        &self.arena,
                        &mut self.hazards,
                        &mut self.rng,
                    );
                    if died {
                        self.on_mob_killed(j, false);
                    }
                }
            }
        }
        for (fx, fz) in events.firehound_deaths {
            self.hazards.spawn_firehound_fires(fx, fz, &mut self.rng);
        }
        for (ix, iz) in events.icehound_deaths {
            self.apply_icehound_cold_blast(ix, iz);
        }
        // CX-10a: process ALL same-tick frog steals (not overwritten single `Option`!)
        for (fx, fz) in events.frog_steal_pos {
            let _ = self.player.steal_one_item(fx, fz, &mut self.hazards);
        }
        // `rev 14`: process ALL same-tick Marotter `ACTIONS.STEAL` food drops (0 damage!)
        for (ox, oz) in events.otter_steal_pos {
            let _ = self.player.steal_one_meat_food(ox, oz, &mut self.hazards);
        }
        if let Some(sidx) = events.slurper_attach_idx {
            let sid = self.mobs[sidx].id;
            let shp = self.mobs[sidx].hp;
            let ready_tick = self.tick.saturating_add(self.mobs[sidx].atk_cd_ticks as u64);
            self.player.attach_slurper(sid, shp, ready_tick, &mut self.hazards);
        }

        // 6b. CX-19a: Pairwise mass-weighted grounded character physics separation
        self.resolve_character_collisions();

        // 7. Dynamic Hazards tick (projectiles, pincers, bishop blasts, houndfire, debris, torches)
        self.tick_hazards();

        // Klei `SGwilson` hit/shock/frozen `onenter` calls `ClearBufferedAction()` + `locomotor:Stop()`.
        if self.player.is_flinching() {
            self.pending_attack_guid = 0;
            self.pending_interact = None;
            self.player.moving = false;
        }

        // 8. Check episode terminal condition!
        self.check_outcome();
    }

    /// CX-22c (`hound.lua:677-687`): `icehound` death `+2` coldness in `4.0u` applies to Wilson
    /// AND all nearby freezable mobs!
    fn apply_icehound_cold_blast(&mut self, ix: f32, iz: f32) {
        if dist(self.player.x, self.player.z, ix, iz) <= ICEHOUND_BLAST_RADIUS {
            self.player.add_coldness(ICEHOUND_COLDNESS_ADD);
        }
        for m in &mut self.mobs {
            if m.alive() && dist(m.x, m.z, ix, iz) <= ICEHOUND_BLAST_RADIUS {
                m.add_coldness(ICEHOUND_COLDNESS_ADD);
            }
        }
    }

    /// CX-19a (`standardcomponents.lua:411-450`): deterministic mass-weighted pairwise push-out for
    /// grounded, non-ghost, non-leaping/non-charging actors so herds & packs body-block authentically.
    fn resolve_character_collisions(&mut self) {
        #[inline]
        fn mob_mass(sp: SpeciesId) -> f32 {
            match sp {
                SpeciesId::Rook | SpeciesId::RookNightmare => 2000.0,
                SpeciesId::Worm => 1000.0, // Build 768999 `worm.lua:275`: `MakeCharacterPhysics(1000, 0.5)`!
                SpeciesId::Slurtle | SpeciesId::Snurtle => 150.0,
                SpeciesId::Beefalo
                | SpeciesId::LightningGoat
                | SpeciesId::LightningGoatCharged
                | SpeciesId::Knight
                | SpeciesId::KnightNightmare
                | SpeciesId::Bishop
                | SpeciesId::BishopNightmare => 100.0,
                SpeciesId::Bunnyman | SpeciesId::BunnymanBeardlord | SpeciesId::Merm => 75.0,
                SpeciesId::Werepig | SpeciesId::Frankenpig | SpeciesId::Pigman => 50.0,
                SpeciesId::MonkeyNormal | SpeciesId::MonkeyNightmare | SpeciesId::Frog => 20.0,
                SpeciesId::Tallbird | SpeciesId::Otter => 10.0,
                _ => 40.0,
            }
        }
        #[inline]
        fn mob_collides(m: &Mob) -> bool {
            // Build 768999 (`worm.lua:275`, `SGworm.lua:87-140,260-276,373-458`): Depth Worm keeps
            // `CHARACTERS` physics (`r=0.5, m=1000`) ACTIVE while burrowing (`BurrowIdle | BurrowMove`),
            // disabling character collision ONLY during `Lure` (`ChangeToInventoryPhysics`) and `Dead`!
            let worm_underground_collides =
                m.species == SpeciesId::Worm && matches!(m.state, MobState::BurrowIdle | MobState::BurrowMove);
            m.alive()
                && !m.species.is_ghost_physics()
                && (!m.is_invisible_tag || worm_underground_collides)
                && !matches!(
                    m.state,
                    MobState::Lure
                        | MobState::RookCharge
                        | MobState::SlurperHeadslurp
                        | MobState::DropperEnter
                )
                && !(m.species != SpeciesId::Worm
                    && matches!(m.state, MobState::BurrowIdle | MobState::BurrowMove))
                && !(m.state == MobState::Attack && m.atk_mode == mobs::AttackMode::WarriorLeap)
        }

        // 1. Player vs grounded mobs
        if !self.player.dead {
            let pw_inv = 1.0 / 75.0;
            for m in &mut self.mobs {
                if !mob_collides(m) {
                    continue;
                }
                let min_d = WILSON_PHYSICS_RADIUS + m.phys_radius();
                let dx = self.player.x - m.x;
                let dz = self.player.z - m.z;
                let d2 = dx * dx + dz * dz;
                if d2 < min_d * min_d {
                    let (ux, uz, pen) = if d2 > 1e-8 {
                        let d = d2.sqrt();
                        (dx / d, dz / d, min_d - d)
                    } else {
                        (1.0, 0.0, min_d * 0.5)
                    };
                    let mw_inv = 1.0 / mob_mass(m.species);
                    let sum_inv = pw_inv + mw_inv;
                    let p_push = pen * (pw_inv / sum_inv);
                    let m_push = pen * (mw_inv / sum_inv);
                    let px_n = self.player.x + ux * p_push;
                    let pz_n = self.player.z + uz * p_push;
                    if self.arena.is_passable(px_n, pz_n) {
                        self.player.x = px_n;
                        self.player.z = pz_n;
                    }
                    let mx_n = m.x - ux * m_push;
                    let mz_n = m.z - uz * m_push;
                    if self.arena.is_passable(mx_n, mz_n) {
                        m.x = mx_n;
                        m.z = mz_n;
                    }
                }
            }
        }

        // 2. Mob vs Mob grounded separation (deterministic `i < j` order)
        let n = self.mobs.len();
        for i in 0..n {
            if !mob_collides(&self.mobs[i]) {
                continue;
            }
            for j in (i + 1)..n {
                if !mob_collides(&self.mobs[j]) {
                    continue;
                }
                let min_d = self.mobs[i].phys_radius() + self.mobs[j].phys_radius();
                let dx = self.mobs[i].x - self.mobs[j].x;
                let dz = self.mobs[i].z - self.mobs[j].z;
                let d2 = dx * dx + dz * dz;
                if d2 < min_d * min_d {
                    let (ux, uz, pen) = if d2 > 1e-8 {
                        let d = d2.sqrt();
                        (dx / d, dz / d, min_d - d)
                    } else {
                        (1.0, 0.0, min_d * 0.5)
                    };
                    let inv_i = 1.0 / mob_mass(self.mobs[i].species);
                    let inv_j = 1.0 / mob_mass(self.mobs[j].species);
                    let s = inv_i + inv_j;
                    let pi = pen * (inv_i / s);
                    let pj = pen * (inv_j / s);
                    let xi = self.mobs[i].x + ux * pi;
                    let zi = self.mobs[i].z + uz * pi;
                    if self.arena.is_passable(xi, zi) {
                        self.mobs[i].x = xi;
                        self.mobs[i].z = zi;
                    }
                    let xj = self.mobs[j].x - ux * pj;
                    let zj = self.mobs[j].z - uz * pj;
                    if self.arena.is_passable(xj, zj) {
                        self.mobs[j].x = xj;
                        self.mobs[j].z = zj;
                    }
                }
            }
        }
    }

    fn resolve_player_melee_hit(&mut self) {
        let target_guid = self.player.swing_target_guid;
        let Some(idx) = self.mobs.iter().position(|m| m.id == target_guid && m.alive()) else {
            return;
        };
        if !self.mobs[idx].can_be_targeted(&self.player) {
            return;
        }
        // P2-6 (`combat.lua:1032-1035,1089`): exact `2.0 + target_phys_radius` (zero +0.15u margin!)
        let d = dist(self.player.x, self.player.z, self.mobs[idx].x, self.mobs[idx].z);
        if d > WILSON_BASE_ATTACK_RANGE + self.mobs[idx].phys_radius() {
            return;
        }
        let dmg_raw = self.player.eq_weapon_damage();
        let is_torch = self.player.hands == WeaponKind::Torch;
        let is_hammer = self.player.hands == WeaponKind::Hammer;
        let (dmg, died, share_opt) = self.mobs[idx].take_hit_at(
            self.tick,
            dmg_raw,
            true,
            is_torch,
            is_hammer,
            self.player.x,
            self.player.z,
            self.config.spring_combat_mod,
            &self.arena,
            &mut self.hazards,
            &mut self.rng,
        );
        if dmg > 0.0 {
            self.hits_landed = self.hits_landed.saturating_add(1);
            self.step_player_dmg_dealt += dmg;
            if self.player.hands == WeaponKind::BatBat && self.player.hp < WILSON_MAX_HP {
                self.player.hp = (self.player.hp + BATBAT_HEAL_ON_HIT).min(WILSON_MAX_HP);
                self.player.sanity = (self.player.sanity - BATBAT_SANITY_COST_ON_HIT).max(0.0);
                self.player.sync_insanity();
            }
            let _ = self.player.consume_weapon_hit();
            self.step_hit_receipts.push(HitReceipt {
                kind: "mob_hit",
                target_id: target_guid,
                dmg,
                killed: died,
            });
            // `rev 12` / `rev 13` (`lightninggoat.lua:137-151`): uninsulated melee hit on Charged Volt Goat
            // immediately triggers electric retaliation (`25 * (1.5 + wetness)` + 20t electrocute stun)
            // via `apply_damage_retaliation` (exact HP/armor/stun WITHOUT incrementing `hits_taken`!).
            // Insulated Wilson (`eyebrellahat`/`raincoat`, `inventory:IsInsulated() == true`) is 100% immune!
            if self.mobs[idx].species == SpeciesId::LightningGoatCharged
                && !self.player.dead
                && !self.player.is_insulated()
            {
                let shock_dmg = self.player.apply_damage_retaliation(
                    self.tick,
                    SPECIES_SPECS[SpeciesId::LightningGoatCharged as usize].damage,
                    true,
                );
                if shock_dmg > 0.0 {
                    self.step_hit_receipts.push(HitReceipt {
                        kind: "wilson_hit",
                        target_id: 0,
                        dmg: shock_dmg,
                        killed: self.player.dead,
                    });
                }
            }
        }
        if let Some((rad, max_allies)) = share_opt {
            apply_share_target(&mut self.mobs, idx, rad, max_allies, &mut self.rng);
        }
        if died {
            self.on_mob_killed(idx, true);
        }
    }

    /// CX-23d: `kill_sanity_reward` (`+15`/`+33`) strictly requires `from_player == true`!
    fn on_mob_killed(&mut self, idx: usize, from_player: bool) {
        self.kills = self.kills.saturating_add(1);
        let sp = self.mobs[idx].species;
        let (mx, mz) = (self.mobs[idx].x, self.mobs[idx].z);
        let san_rew = sp.spec().kill_sanity_reward;
        if from_player && san_rew > 0.0 {
            self.player.sanity = (self.player.sanity + san_rew).min(WILSON_MAX_SANITY);
            self.player.sync_insanity();
        }
        if sp == SpeciesId::Firehound {
            self.hazards.spawn_firehound_fires(mx, mz, &mut self.rng);
        } else if sp == SpeciesId::Icehound {
            self.apply_icehound_cold_blast(mx, mz);
        }
        let was_burning = self.mobs[idx].burn_rem_secs > 0.0 || self.mobs[idx].is_burning_tag;
        spawn_death_loot(
            sp,
            mx,
            mz,
            was_burning,
            self.goal.loot_mode_urgent,
            self.goal.loot_mode_wanted,
            &self.arena,
            &mut self.hazards,
            &mut self.rng,
        );
        // `rev 14`: Drop any items stolen/hoarded by a dying Marotter back onto passable ground!
        let mut hoarded = [None; 4];
        std::mem::swap(&mut self.mobs[idx].stolen_items, &mut hoarded);
        self.mobs[idx].stolen_item_count = 0;
        for entry in hoarded.into_iter().flatten() {
            self.hazards.spawn_hoarded_loot_scattered(
                mx,
                mz,
                entry.0,
                entry.1,
                &self.arena,
                &mut self.rng,
            );
        }
    }

    fn compute_mob_sanity_aura(&self) -> f32 {
        let mut total = 0.0f32;
        for m in &self.mobs {
            if !m.alive() {
                continue;
            }
            let aura = m.species.spec().sanity_aura_per_sec;
            if aura <= 0.0 {
                continue;
            }
            // Sanity shadows drain sanity ONLY when crazy & targeting player; fissure shadows ALWAYS drain!
            if m.species.is_sanity_shadow() && !(self.player.insane && m.targeting_player()) {
                continue;
            }
            let d2 = dist_sq(self.player.x, self.player.z, m.x, m.z).max(1.0);
            if d2 <= 100.0 {
                total += aura / d2;
            }
        }
        total
    }

    fn tick_hazards(&mut self) {
        // 1. Projectiles (`SpiderSpit` & `MonkeyPoop`)
        // CX-21 (`projectile.lua:312-392`): check expiry BEFORE hit, and defer hidden-phase hits!
        for pr in &mut self.hazards.projectiles {
            if !pr.alive {
                continue;
            }
            pr.age_secs += DT;
            let was_hidden = pr.hidden_rem > 0.0;
            if pr.hidden_rem > 0.0 {
                pr.hidden_rem = (pr.hidden_rem - DT).max(0.0);
            }
            pr.x += pr.vx * DT;
            pr.z += pr.vz * DT;
            let dp = dist(pr.x, pr.z, self.player.x, self.player.z);
            if dp > pr.prev_dist_to_player {
                pr.stuck_secs += DT;
            } else {
                pr.stuck_secs = 0.0;
            }
            pr.prev_dist_to_player = dp;
            // Range/overshoot expiry runs BEFORE hit check!
            if dist(pr.x, pr.z, pr.start_x, pr.start_z) > pr.max_range || pr.stuck_secs >= 1.0 {
                pr.alive = false;
                continue;
            }
            // Do NOT collide while still hidden (`2.5f` breadcrumb delay on spitter spit!)
            if pr.hidden_rem > 0.0 {
                continue;
            }
            let hit_r = pr.hitdist + WILSON_PHYSICS_RADIUS;
            let mut hit_now = !self.player.dead && dp < hit_r;
            // If just revealed after hidden phase, check swept segment from start -> current
            if !hit_now && was_hidden && !self.player.dead {
                let seg_x = pr.x - pr.start_x;
                let seg_z = pr.z - pr.start_z;
                let seg_l2 = seg_x * seg_x + seg_z * seg_z;
                if seg_l2 > 1e-6 {
                    let t = (((self.player.x - pr.start_x) * seg_x + (self.player.z - pr.start_z) * seg_z) / seg_l2)
                        .clamp(0.0, 1.0);
                    let cx = pr.start_x + seg_x * t;
                    let cz = pr.start_z + seg_z * t;
                    hit_now = dist(cx, cz, self.player.x, self.player.z) < hit_r;
                }
            }
            if hit_now {
                match pr.kind {
                    ProjectileKind::SpitterSpit => {
                        self.player.apply_damage_ext(self.tick, pr.damage, false, false, false);
                    }
                    ProjectileKind::MonkeyPoop => {
                        self.player.apply_poop_hit();
                    }
                }
                pr.alive = false;
            }
        }
        self.hazards.projectiles.retain(|p| p.alive);

        // 2. Ruinsnightmare Horn Pincers (cubic `5.5 -> 13.5 u/s`, `1.25+r` offset `0.4u` fwd)
        // CX-08 (`ruinsnightmare_horn_attack.lua:55-76`, `rev 5` §6):
        // Step position FIRST, then check horn-to-fixed-center `d² < 3.0` (`1.732u`) BEFORE applying damage,
        // and immediately invalidate the partner horn inside the loop so neither horn can hit after clash!
        let n_horns = self.hazards.horn_pincers.len();
        for i in 0..n_horns {
            if !self.hazards.horn_pincers[i].alive {
                continue;
            }
            self.hazards.horn_pincers[i].age_secs += DT;
            if self.hazards.horn_pincers[i].clashing {
                if self.hazards.horn_pincers[i].post_ticks > 0 {
                    self.hazards.horn_pincers[i].post_ticks -= 1;
                }
                if self.hazards.horn_pincers[i].post_ticks == 0 {
                    self.hazards.horn_pincers[i].alive = false;
                }
                continue;
            }
            let (nx, nz, cx, cz, dir_x, dir_z, pair_id, dmg, hit_player, expired) = {
                let hp = &mut self.hazards.horn_pincers[i];
                hp.elapsed += DT;
                let t = (hp.elapsed / 0.7).clamp(0.0, 1.0);
                hp.speed = 5.5 + 8.0 * (t * t * t);
                hp.x += hp.dir_x * hp.speed * DT;
                hp.z += hp.dir_z * hp.speed * DT;
                (
                    hp.x,
                    hp.z,
                    hp.collision_x,
                    hp.collision_z,
                    hp.dir_x,
                    hp.dir_z,
                    hp.pair_id,
                    hp.damage,
                    hp.hit_player,
                    hp.elapsed >= 2.5,
                )
            };
            if dist_sq(nx, nz, cx, cz) < 3.0 {
                self.hazards.horn_pincers[i].clashing = true;
                self.hazards.horn_pincers[i].post_ticks = 20;
                for j in 0..n_horns {
                    if j != i && self.hazards.horn_pincers[j].id == pair_id {
                        self.hazards.horn_pincers[j].alive = false;
                    }
                }
                continue;
            }
            if !hit_player && !self.player.dead {
                let hx = nx + dir_x * HORN_PINCER_FWD_OFFSET;
                let hz = nz + dir_z * HORN_PINCER_FWD_OFFSET;
                if dist(hx, hz, self.player.x, self.player.z)
                    < HORN_PINCER_HITDIST + WILSON_PHYSICS_RADIUS
                {
                    self.hazards.horn_pincers[i].hit_player = true;
                    self.player.apply_damage_ext(self.tick, dmg, false, false, false);
                }
            }
            if expired {
                self.hazards.horn_pincers[i].alive = false;
            }
        }
        self.hazards.horn_pincers.retain(|p| p.alive);

        // 3. Bishop Reticles age update
        for br in &mut self.hazards.bishop_reticles {
            if !br.alive {
                continue;
            }
            br.age_secs += DT;
            if br.remaining_ticks > 0 {
                br.remaining_ticks -= 1;
            }
            if br.remaining_ticks == 0 {
                br.alive = false;
            }
        }
        self.hazards.bishop_reticles.retain(|r| r.alive);

        // 4. Bishop Blasts (`18f` lingering electric hitbox: strict `< 2.0 + r_target`, `60` dry / `100` wet + `20f` stun!)
        // CX-17 (`bishop_charge.lua:157-208`): route collateral through `take_hit_at` with 32-slot ledger & strict `<`!
        let mut blast_kills: Vec<usize> = Vec::new();
        for bb in &mut self.hazards.bishop_blasts {
            if !bb.alive {
                continue;
            }
            bb.age_secs += DT;
            if bb.active_ticks > 0 {
                if !bb.hit_player
                    && !self.player.dead
                    && dist(bb.x, bb.z, self.player.x, self.player.z)
                        < BISHOP_BLAST_BASE_RADIUS + WILSON_PHYSICS_RADIUS
                {
                    bb.hit_player = true;
                    // Build `768999` (`bishop_charge.lua:185-194`, `tuning.lua:603`):
                    // `IsEntityElectricImmune(v)` multiplies raw damage by `0.5` (`20.0` raw) and skips electrocute!
                    let raw_dmg = if self.player.is_insulated() {
                        BISHOP_ELECTRIC_BASE_DMG * BISHOP_INSULATED_DAMAGE_MULT
                    } else {
                        BISHOP_ELECTRIC_BASE_DMG
                    };
                    self.player.apply_damage_ext(self.tick, raw_dmg, true, false, false);
                }
                // Collateral electric damage to eligible non-chess mobs via `take_hit_at`!
                for j in 0..self.mobs.len() {
                    if !self.mobs[j].alive()
                        || self.mobs[j].species.is_chess()
                        || self.mobs[j].is_invisible_tag
                        || self.mobs[j].is_noattack_tag
                    {
                        continue;
                    }
                    let mid = self.mobs[j].id;
                    if bb.already_hit_mob(mid) {
                        continue;
                    }
                    if dist(bb.x, bb.z, self.mobs[j].x, self.mobs[j].z)
                        < BISHOP_BLAST_BASE_RADIUS + self.mobs[j].phys_radius()
                    {
                        bb.mark_hit_mob(mid);
                        // Route through `take_hit_at` with dummy empty hazards? No, `take_hit_at` only cancels reticles on bishop (already skipped by `is_chess()`!).
                        let mut dummy_haz = HazardWorld::default();
                        let (_, died, _) = self.mobs[j].take_hit_at(
                            self.tick,
                            BISHOP_ELECTRIC_BASE_DMG * 1.5,
                            false,
                            false,
                            false,
                            bb.x,
                            bb.z,
                            self.config.spring_combat_mod,
                            &self.arena,
                            &mut dummy_haz,
                            &mut self.rng,
                        );
                        if died {
                            blast_kills.push(j);
                        }
                    }
                }
                bb.active_ticks -= 1;
            }
            if bb.total_ticks > 0 {
                bb.total_ticks -= 1;
            }
            if bb.total_ticks == 0 {
                bb.alive = false;
            }
        }
        self.hazards.bishop_blasts.retain(|b| b.alive);
        for j in blast_kills {
            self.on_mob_killed(j, false);
        }

        // 5. Houndfire (`CX-09`: `> 1.0s` continuous exposure gate, `0.5s` timeout, `120 DPS` cap, Spring `0.67x` radius!)
        let spring_fire_mult = if self.config.spring_combat_mod > 1.0 {
            SPRING_FIRE_RANGE_MOD
        } else {
            1.0
        };
        let fire_dmg_r = FIREHOUND_FIRE_RADIUS * spring_fire_mult;
        let fire_prop_r = 6.0 * spring_fire_mult;
        let mut fire_pulse_dmg = 0.0f32;
        let mut heat_cold_reduce = 0.0f32;
        for f in &mut self.hazards.fires {
            if !f.alive {
                continue;
            }
            f.age_secs += DT;
            f.rem_secs = (f.rem_secs - DT).max(0.0);
            if f.rem_secs <= 0.0 {
                f.alive = false;
                continue;
            }
            if f.pulse_ticks > 0 {
                f.pulse_ticks -= 1;
            }
            if f.pulse_ticks == 0 {
                f.pulse_ticks = 15; // 0.5s propagator pulse
                if !self.player.dead {
                    let dp = dist(self.player.x, self.player.z, f.x, f.z);
                    if dp < fire_prop_r {
                        heat_cold_reduce += 0.25 * 5.0 * 0.5;
                    }
                    if dp < fire_dmg_r {
                        fire_pulse_dmg += f.dps * 0.5;
                    }
                }
            }
        }
        self.hazards.fires.retain(|f| f.alive);
        if heat_cold_reduce > 0.0 && (self.player.coldness > 0.0 || self.player.frozen_ticks > 0) {
            self.player.coldness = (self.player.coldness - heat_cold_reduce).max(0.0);
            if self.player.frozen_ticks > 0 && self.player.coldness <= 0.0 {
                self.player.frozen_ticks = 0;
            }
        }
        if fire_pulse_dmg > 0.0 {
            let _ = self.player.apply_fire_pulse(self.tick, fire_pulse_dmg);
        } else if self.player.taking_fire_dmg {
            self.player.fire_cooldown_secs += DT;
            if (self.tick.saturating_sub(self.player.last_fire_tick) as f32) * DT > FIRE_TIMEOUT_SECS {
                self.player.taking_fire_dmg = false;
                self.player.fire_exposure_secs = 0.0;
            }
        }

        // 6. Falling debris
        for fd in &mut self.hazards.debris {
            if !fd.alive {
                continue;
            }
            fd.age_secs += DT;
            fd.rem_secs -= DT;
            if fd.rem_secs <= 0.0 {
                if !self.player.dead && dist(self.player.x, self.player.z, fd.x, fd.z) <= fd.radius {
                    self.player.apply_damage_ext(self.tick, fd.damage, false, false, false);
                }
                fd.alive = false;
            }
        }
        self.hazards.debris.retain(|d| d.alive);

        // 7. Ground torches & ground loot ages
        self.hazards.tick_torches(&self.arena);
        for g in &mut self.hazards.loot {
            if g.alive {
                g.age_secs += DT;
            }
        }
    }

    /// CX-25b: True if an active projectile, horn pincer, bishop blast, debris, or fire is
    /// currently threatening Wilson's position (prevents premature victory before mutual-kill resolution!).
    fn has_imminent_lethal_hazard(&self) -> bool {
        let (px, pz) = (self.player.x, self.player.z);
        for pr in &self.hazards.projectiles {
            if pr.alive && dist(px, pz, pr.x, pr.z) <= 8.0 {
                return true;
            }
        }
        for hp in &self.hazards.horn_pincers {
            if hp.alive && !hp.clashing && dist(px, pz, hp.x, hp.z) <= 12.0 {
                return true;
            }
        }
        for bb in &self.hazards.bishop_blasts {
            if bb.alive && bb.active_ticks > 0 && dist(px, pz, bb.x, bb.z) <= BISHOP_BLAST_BASE_RADIUS + 1.0 {
                return true;
            }
        }
        for fd in &self.hazards.debris {
            if fd.alive && dist(px, pz, fd.x, fd.z) <= fd.radius + 1.0 {
                return true;
            }
        }
        let spring_fire_mult = if self.config.spring_combat_mod > 1.0 {
            SPRING_FIRE_RANGE_MOD
        } else {
            1.0
        };
        let fire_dmg_r = FIREHOUND_FIRE_RADIUS * spring_fire_mult;
        if self.hazards.fires.iter().any(|f| f.alive && dist(px, pz, f.x, f.z) < fire_dmg_r) {
            return true;
        }
        false
    }

    /// `rev 6`: Smooth corner-sliding target approach matching DST `LocoMotor` so Wilson never
    /// deadlocks when `d <= reach && !melee_void_ok(...)` across a labyrinth/coast void corner.
    fn advance_player_toward_target_corner_slide(&mut self, mx: f32, mz: f32, d: f32, reach: f32) {
        let px = self.player.x;
        let pz = self.player.z;
        let spd = self.player.move_speed();
        let step = spd * DT;
        let dx = mx - px;
        let dz = mz - pz;
        let len = d.max(1e-4);
        let dir_x = dx / len;
        let dir_z = dz / len;
        let base_ang = dz.atan2(dx);

        // Try direct step first
        let (drx, drz) = self.arena.resolve_move(
            px,
            pz,
            px + dir_x * step,
            pz + dir_z * step,
            WILSON_PHYSICS_RADIUS,
            false,
        );
        let direct_moved = dist(px, pz, drx, drz);
        let direct_void_ok = melee_void_ok(&self.arena, drx, drz, mx, mz);
        let direct_d = dist(drx, drz, mx, mz);
        if direct_moved >= 0.35 * step
            && (direct_void_ok || (d > reach && direct_d < d - 0.05 * step))
        {
            self.player.x = drx;
            self.player.z = drz;
            self.player.rot_rad = (drz - pz).atan2(drx - px);
            self.player.moving = true;
            return;
        }

        // Direct path hit a void notch/cliff or stalled with `!void_ok`: probe passable tangent
        // angles (`±30°, ±60°, ±90°, ±120°`) to slide cleanly around the corner!
        let prev_fx = self.player.rot_rad.cos();
        let prev_fz = self.player.rot_rad.sin();
        let mut best_pos = (drx, drz);
        let mut best_moved = direct_moved;
        let mut best_score = if direct_moved >= 0.25 * step {
            (if direct_void_ok { 10.0 } else { 0.0 }) - direct_d
        } else {
            -1e9
        };
        const OFFSETS: [f32; 8] = [
            0.523_598_8,  // +30 deg
            -0.523_598_8, // -30 deg
            1.047_197_6,  // +60 deg
            -1.047_197_6, // -60 deg
            1.570_796_4,  // +90 deg
            -1.570_796_4, // -90 deg
            2.094_395_2,  // +120 deg
            -2.094_395_2, // -120 deg
        ];
        for &off in &OFFSETS {
            let ang = base_ang + off;
            let ux = ang.cos();
            let uz = ang.sin();
            let (rx, rz) = self.arena.resolve_move(
                px,
                pz,
                px + ux * step,
                pz + uz * step,
                WILSON_PHYSICS_RADIUS,
                false,
            );
            let mv = dist(px, pz, rx, rz);
            if mv < 0.30 * step {
                continue;
            }
            let cand_void_ok = melee_void_ok(&self.arena, rx, rz, mx, mz);
            let look_x = px + ux * 1.4;
            let look_z = pz + uz * 1.4;
            let look_pass = self.arena.is_passable(look_x, look_z);
            let look_void_ok = look_pass && melee_void_ok(&self.arena, look_x, look_z, mx, mz);
            let cand_d = dist(rx, rz, mx, mz);
            let mom = ux * prev_fx + uz * prev_fz;
            let score = (if cand_void_ok { 12.0 } else { 0.0 })
                + (if look_void_ok { 4.0 } else { 0.0 })
                + (if look_pass { 1.2 } else { 0.0 })
                - cand_d
                + 0.35 * mom;
            if score > best_score {
                best_score = score;
                best_pos = (rx, rz);
                best_moved = mv;
            }
        }

        if best_moved > 1e-4 {
            self.player.x = best_pos.0;
            self.player.z = best_pos.1;
            self.player.rot_rad = (best_pos.1 - pz).atan2(best_pos.0 - px);
            self.player.moving = true;
        } else {
            self.player.rot_rad = base_ang;
            self.player.moving = false;
        }
    }

    fn check_outcome(&mut self) {
        if self.player.dead {
            self.done = true;
            self.outcome = Outcome::WilsonDied;
            return;
        }
        if self.config.glass_cannon_max_hits > 0
            && self.player.hits_taken >= self.config.glass_cannon_max_hits
        {
            self.done = true;
            self.outcome = Outcome::WilsonDied;
            return;
        }
        let no_waves = self.pending_waves.is_empty();
        let no_imminent_hazard = !self.has_imminent_lethal_hazard();
        // `rev 11` / `rev 15`: Always require recovery of involuntary urgent `DroppedGear` AND
        // any recoverable dropped `ground_lantern` (`<= 24u`, `!in_fire_danger`, `inv_free_slots > 0`)!
        // Anti-farming: NO positive `+3.0` on `PickupLantern`; abandoning it pays `-5.0` `urgent_loot_lost` + `Timeout`.
        let uncollected_lantern: u32 = self.player.ground_lantern.as_ref().map_or(0, |gl| {
            if self.player.inv_free_slots > 0
                && !self.hazards.is_in_fire_danger(gl.x, gl.z)
                && dist(self.player.x, self.player.z, gl.x, gl.z) <= 24.0
            {
                1
            } else {
                0
            }
        });
        let uncollected_urgent_cnt: u32 = self
            .hazards
            .loot
            .iter()
            .filter(|g| {
                g.alive
                    && g.is_urgent
                    && (self.goal.loot_mode_urgent || g.kind == LootKind::DroppedGear)
                    && !self.hazards.is_in_fire_danger(g.x, g.z)
                    && self.player.can_pickup_loot(g)
            })
            .count() as u32
            + uncollected_lantern;
        let urgent_loot_done = uncollected_urgent_cnt == 0;
        let wanted_loot_done = !self.goal.loot_mode_wanted
            || !self.hazards.loot.iter().any(|g| {
                g.alive
                    && (g.is_urgent || g.is_wanted)
                    && !self.hazards.is_in_fire_danger(g.x, g.z)
                    && self.player.can_pickup_loot(g)
            });
        let loot_done = urgent_loot_done && wanted_loot_done;
        let post_clear_grace_cap = 6 * TICK_RATE_HZ;
        let post_clear_total_cap = 15 * TICK_RATE_HZ;
        match self.goal.mode {
            GoalMode::EngageTarget => {
                // CX-02 / CX-25 (`rev 5`) / `rev 6`: attached slurper (goal OR non-goal!) MUST NOT
                // allow early `Won`, AND an aggroed non-goal bystander/herd partner prevents premature `Won`!
                let any_goal_alive = self
                    .mobs
                    .iter()
                    .any(|m| m.is_goal_target && (m.alive() || m.absorbed_on_head));
                let any_targeting_bystander = self
                    .mobs
                    .iter()
                    .any(|m| m.alive() && m.targeting_player());
                let combat_clear = !any_goal_alive
                    && !any_targeting_bystander
                    && !self.player.slurper_on_head
                    && no_waves
                    && no_imminent_hazard;
                if combat_clear {
                    if loot_done {
                        self.done = true;
                        self.outcome = Outcome::Won;
                        return;
                    }
                    if self.post_clear_loot_ticks >= post_clear_grace_cap
                        || self.post_clear_loot_total_ticks >= post_clear_total_cap
                    {
                        if uncollected_urgent_cnt > 0 {
                            self.hazards.urgent_loot_lost = self
                                .hazards
                                .urgent_loot_lost
                                .saturating_add(uncollected_urgent_cnt);
                            self.done = true;
                            self.outcome = Outcome::Timeout;
                            return;
                        }
                        self.done = true;
                        self.outcome = Outcome::Won;
                        return;
                    }
                    self.post_clear_loot_ticks = self.post_clear_loot_ticks.saturating_add(1);
                    self.post_clear_loot_total_ticks = self.post_clear_loot_total_ticks.saturating_add(1);
                } else {
                    self.post_clear_loot_ticks = 0;
                    self.post_clear_loot_total_ticks = 0;
                }
            }
            GoalMode::ClearHostiles => {
                let any_alive = self.mobs.iter().any(|m| m.alive()) || self.player.slurper_on_head;
                let combat_clear = !any_alive && no_waves && no_imminent_hazard;
                if combat_clear {
                    if loot_done {
                        self.done = true;
                        self.outcome = Outcome::Won;
                        return;
                    }
                    if self.post_clear_loot_ticks >= post_clear_grace_cap
                        || self.post_clear_loot_total_ticks >= post_clear_total_cap
                    {
                        if uncollected_urgent_cnt > 0 {
                            self.hazards.urgent_loot_lost = self
                                .hazards
                                .urgent_loot_lost
                                .saturating_add(uncollected_urgent_cnt);
                            self.done = true;
                            self.outcome = Outcome::Timeout;
                            return;
                        }
                        self.done = true;
                        self.outcome = Outcome::Won;
                        return;
                    }
                    self.post_clear_loot_ticks = self.post_clear_loot_ticks.saturating_add(1);
                    self.post_clear_loot_total_ticks = self.post_clear_loot_total_ticks.saturating_add(1);
                } else {
                    self.post_clear_loot_ticks = 0;
                    self.post_clear_loot_total_ticks = 0;
                }
            }
            GoalMode::DefendOnly => {
                // `rev 11`: unified 3-way `DefendOnly` clear predicate matching Lua & `serve.py`
                // (incl. non-goal `MonkeyNormal` exclusion)!
                let any_awake_targeting = self.mobs.iter().any(|m| {
                    m.alive()
                        && !m.is_sleeping_tag
                        && (m.species != SpeciesId::MonkeyNormal || m.is_goal_target)
                        && m.targeting_player()
                        && dist(self.player.x, self.player.z, m.x, m.z) <= 22.0
                });
                let any_awake_hostile = self.mobs.iter().any(|m| {
                    m.alive()
                        && !m.is_sleeping_tag
                        && (m.species != SpeciesId::MonkeyNormal || m.is_goal_target)
                        && (m.is_hostile_to_player(&self.player) || m.is_goal_target)
                        && dist(self.player.x, self.player.z, m.x, m.z) <= 14.0
                });
                let combat_clear = !any_awake_targeting
                    && !any_awake_hostile
                    && !self.player.slurper_on_head
                    && no_waves
                    && no_imminent_hazard
                    && self.tick >= 60;
                if combat_clear {
                    if loot_done {
                        self.done = true;
                        self.outcome = Outcome::Won;
                        return;
                    }
                    if self.post_clear_loot_ticks >= post_clear_grace_cap
                        || self.post_clear_loot_total_ticks >= post_clear_total_cap
                    {
                        if uncollected_urgent_cnt > 0 {
                            self.hazards.urgent_loot_lost = self
                                .hazards
                                .urgent_loot_lost
                                .saturating_add(uncollected_urgent_cnt);
                            self.done = true;
                            self.outcome = Outcome::Timeout;
                            return;
                        }
                        self.done = true;
                        self.outcome = Outcome::Won;
                        return;
                    }
                    self.post_clear_loot_ticks = self.post_clear_loot_ticks.saturating_add(1);
                    self.post_clear_loot_total_ticks = self.post_clear_loot_total_ticks.saturating_add(1);
                } else {
                    self.post_clear_loot_ticks = 0;
                    self.post_clear_loot_total_ticks = 0;
                }
            }
            GoalMode::EvadeAndEscape => {
                // `rev 7` (`#213`/`#214`): live-exact escape gate matching `modmain.lua` & `serve.py` —
                // NO premature `escaped_proj` or `12s` shortcuts while mobs actively pursue within `22u`!
                let any_close_targeting = self.mobs.iter().any(|m| {
                    m.alive()
                        && !m.is_sleeping_tag
                        && m.targeting_player()
                        && dist(self.player.x, self.player.z, m.x, m.z) <= 22.0
                });
                let any_close_hostile = self.mobs.iter().any(|m| {
                    m.alive()
                        && !m.is_sleeping_tag
                        && m.is_hostile_to_player(&self.player)
                        && dist(self.player.x, self.player.z, m.x, m.z) <= 14.0
                });
                let escaped_proj = if self.goal.has_flee_bearing {
                    (self.player.x - self.start_x) * self.goal.flee_dx
                        + (self.player.z - self.start_z) * self.goal.flee_dz
                } else {
                    dist(self.player.x, self.player.z, self.start_x, self.start_z)
                };
                let bearing_ok = !self.goal.has_flee_bearing || escaped_proj >= 6.0;
                let escaped_cleanly = !any_close_targeting
                    && !any_close_hostile
                    && bearing_ok
                    && self.tick >= TICK_RATE_HZ as u64;
                if !self.player.is_electrocuted_or_frozen()
                    && !self.player.slurper_on_head
                    && no_imminent_hazard
                    && escaped_cleanly
                {
                    self.done = true;
                    self.outcome = Outcome::Escaped;
                    return;
                }
            }
        }
        if self.goal.max_ticks > 0 && self.tick >= self.goal.max_ticks as u64 {
            self.done = true;
            self.outcome = Outcome::Timeout;
        }
    }
}

/// Exact Build `768999` `Combat:LocomotorCanAttack` (`combat.lua:813-824`) void-seam probe:
/// probes `1.0u` (`WILSON_BASE_ATTACK_RANGE * 0.5`) ahead of Wilson toward `(mx, mz)`,
/// gated on `arena.is_passable(mx, mz)` so void-hovering shadows/bats are NEVER blocked!
#[inline]
pub fn melee_void_ok(arena: &ArenaState, px: f32, pz: f32, mx: f32, mz: f32) -> bool {
    if !arena.is_passable(mx, mz) {
        return true;
    }
    let dx = mx - px;
    let dz = mz - pz;
    let d = dx.hypot(dz);
    if d <= 1e-4 {
        return true;
    }
    let step = WILSON_BASE_ATTACK_RANGE * 0.5;
    arena.is_passable(px + (dx / d) * step, pz + (dz / d) * step)
}
