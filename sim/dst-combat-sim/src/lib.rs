//! Clean-room 30 Hz general DST combat simulator (`dst-combat-sim`, frozen contract `combat_v1`).
//!
//! Public API:
//! - `CombatEnv::new(bank, config, seed)` / `reset(seed)`
//! - `step(PolicyAction)` (10 Hz = 3 ticks of 30 Hz sim with Lag-Comp-OFF FIFO RTT ring buffer)
//! - `step_single_tick()` (exact 30 Hz discrete tick for parity & determinism tests)
//! - `observe()` -> `[f32; 840]` (100% client-visible `combat_v1` tensor)
//! - `action_mask()` -> `ActionMask` (`move_ok[17]`, `verb_ok[40]`)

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
use hazards::{GearItem, HazardWorld, ProjectileKind};
use latency::{LatencyQueue, PolicyAction, VerbAction};
use mobs::{apply_share_target, Mob, MobState, MobTickEvents};
use obs::{build_action_mask, build_obs, collect_burning_mob_lights, ActionMask, ObsBuildMeta};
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
    pub done: bool,
    pub terminal_paid: bool,
    pub outcome: Outcome,

    // Movement & pursuit state
    active_move_dir: u8,
    pub pending_attack_guid: u32,
    pub last_obs_meta: ObsBuildMeta,

    // Telemetry & reward bookkeeping
    pub hits_landed: u16,
    pub kills: u16,
    pub illegal_action_attempts: u16,
    pub takeovers: u32, // Strictly 0 (Truth Gate #3)
    pub cum_reward: f32,
    pub initial_hostile_hp: f32,
    pub reward_dmg_paid: f32,
    pub start_x: f32,
    pub start_z: f32,
    pub next_mob_id: u32,
    pub step_hit_receipts: Vec<HitReceipt>,
}

impl CombatEnv {
    pub fn new(bank: Arc<ArenaBank>, config: SimConfig, seed: u64) -> Self {
        let mut rng = Rng::seed(seed);
        let built = build_scenario(Arc::clone(&bank), &config, &mut rng);
        let mut player = Player::from_kit(&built.kit, built.player_x, built.player_z);
        player.on_web = built.arena.is_on_web(player.x, player.z);
        player.on_road = built.arena.is_on_road(player.x, player.z);
        let hazards = HazardWorld::new();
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
            done: false,
            terminal_paid: false,
            outcome: Outcome::Ongoing,
            active_move_dir: 0,
            pending_attack_guid: 0,
            last_obs_meta: ObsBuildMeta::default(),
            hits_landed: 0,
            kills: 0,
            illegal_action_attempts: 0,
            takeovers: 0,
            cum_reward: 0.0,
            initial_hostile_hp,
            reward_dmg_paid: 0.0,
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
        mix(self.done as u64);
        mix(self.outcome as u64);
        mix(self.scenario_id as u64);
        mix(self.arena.arena_idx as u64);
        for w in self.arena.obs_destroyed {
            mix(w);
        }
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
        mix(p.head_durability.to_bits() as u64);
        mix(p.body_durability.to_bits() as u64);
        mix(p.hands as u64);
        mix(p.swing_ticks as u64);
        mix(p.flinch_ticks as u64);
        mix(p.electrocute_ticks as u64);
        mix(p.frozen_ticks as u64);
        mix(self.mobs.len() as u64);
        for m in &self.mobs {
            mix(m.id as u64);
            mix(m.x.to_bits() as u64);
            mix(m.z.to_bits() as u64);
            mix(m.hp.to_bits() as u64);
            mix(m.state as u64);
            mix(m.state_ticks as u64);
            mix(m.atk_cd.to_bits() as u64);
            mix(m.runcancels as u64);
        }
        mix(self.hazards.projectiles.len() as u64);
        mix(self.hazards.bishop_reticles.len() as u64);
        mix(self.hazards.bishop_blasts.len() as u64);
        mix(self.hazards.horn_pincers.len() as u64);
        mix(self.hazards.fires.len() as u64);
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

        // Check legality at send time & resolve pointer `ATTACK(slot_k)` to exact client-visible GUID!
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
        }

        let prev_hp = self.player.hp;
        let prev_dmg_taken = self.player.total_dmg_taken;
        let prev_kills = self.kills;
        let prev_mob_hp: f32 = self.mobs.iter().filter(|m| m.alive()).map(|m| m.hp).sum();
        let prev_escape_d = dist(self.player.x, self.player.z, self.start_x, self.start_z);

        self.latency.push(self.tick, action, &mut self.rng);
        self.step_count += 1;

        for _ in 0..TICKS_PER_ACTION {
            if self.done {
                break;
            }
            self.step_single_tick();
        }

        // Outcome-dominant reward with anti-reward-hacking dense shaping (`hp_heal <= 0.9 * hp_loss`)
        let mut dense = -0.001f32;
        let cur_mob_hp: f32 = self.mobs.iter().filter(|m| m.alive()).map(|m| m.hp).sum();
        let dmg_dealt = (prev_mob_hp - cur_mob_hp).max(0.0);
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
            dense -= 0.025 * dmg_loss; // -0.5 for 20 HP hit
        }
        let hp_heal = (self.player.hp - prev_hp).max(0.0);
        if hp_heal > 0.0 {
            // Strictly <= 0.9 * hp_loss_coef -> zero heal-farming loophole!
            dense += 0.012 * hp_heal;
        }
        if self.goal.mode == GoalMode::EvadeAndEscape {
            let cur_escape_d = dist(self.player.x, self.player.z, self.start_x, self.start_z);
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
                // Bonus for clean low-hit victory
                let low_hit_bonus = if self.player.hits_taken == 0 {
                    2.0
                } else if self.player.hits_taken == 1 {
                    1.0
                } else {
                    0.0
                };
                10.0 + low_hit_bonus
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
                            | ShortActionKind::PickupTorch
                            | ShortActionKind::PickupGroundGear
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
            let d = dist(self.player.x, self.player.z, m.x, m.z);
            let reach = WILSON_BASE_ATTACK_RANGE + m.phys_radius();
            let (mx, mz) = (m.x, m.z);
            self.pending_attack_guid = target_guid;
            if self.player.swing_active {
                // `chainattack_cb`!
                self.player.chain_armed = true;
                self.player.next_swing_target_guid = target_guid;
            } else if d <= reach && self.player.swing_cd <= 0.0 {
                self.player.start_swing(target_guid, mx, mz);
            } else {
                // Walk toward target until inside melee reach
                self.player.moving = true;
            }
            return;
        }

        // Utility verbs `1..=23`
        match cmd.verb {
            VerbAction::EquipHambat => {
                if self.player.has_hambat && self.player.hands != WeaponKind::Hambat {
                    self.player.exit_swing();
                    self.player.hands = WeaponKind::Hambat;
                }
            }
            VerbAction::EquipSpear => {
                if self.player.has_spear() && self.player.hands != WeaponKind::Spear {
                    self.player.exit_swing();
                    self.player.hands = WeaponKind::Spear;
                }
            }
            VerbAction::EquipAxe => {
                if self.player.has_axe_any()
                    && !matches!(self.player.hands, WeaponKind::Axe | WeaponKind::GoldenAxe)
                {
                    self.player.exit_swing();
                    if self.player.golden_axe_uses > 0.0 {
                        self.player.hands = WeaponKind::GoldenAxe;
                    } else {
                        if self.player.axe_uses <= 0.0 && self.player.spare_axes > 0 {
                            self.player.spare_axes -= 1;
                            self.player.axe_uses = AXE_USES;
                        }
                        self.player.hands = WeaponKind::Axe;
                    }
                }
            }
            VerbAction::EquipPickaxe => {
                if self.player.has_pickaxe_any()
                    && !matches!(self.player.hands, WeaponKind::Pickaxe | WeaponKind::GoldenPickaxe)
                {
                    self.player.exit_swing();
                    if self.player.golden_pickaxe_uses > 0.0 {
                        self.player.hands = WeaponKind::GoldenPickaxe;
                    } else {
                        self.player.hands = WeaponKind::Pickaxe;
                    }
                }
            }
            VerbAction::UnequipHands => {
                if self.player.hands != WeaponKind::None && self.player.inv_free_slots > 0 {
                    self.player.exit_swing();
                    self.player.hands = WeaponKind::None;
                }
            }
            VerbAction::EquipFootballhat => {
                if !self.player.slurper_on_head
                    && self.player.spare_hats > 0
                    && (self.player.head_durability <= 0.0 || self.player.head_pct() < 0.25)
                {
                    self.player.exit_swing();
                    self.player.spare_hats -= 1;
                    self.player.head_durability = ARMOR_DURABILITY;
                }
            }
            VerbAction::EquipArmorwood => {
                if self.player.spare_armorwood > 0
                    && (self.player.body_durability <= 0.0 || self.player.body_pct() < 0.25)
                {
                    self.player.exit_swing();
                    if self.player.wearing_backpack {
                        self.player.wearing_backpack = false;
                        self.hazards
                            .spawn_dropped_gear(self.player.x, self.player.z, GearItem::Backpack);
                    }
                    self.player.spare_armorwood -= 1;
                    self.player.body_durability = ARMOR_DURABILITY;
                }
            }
            VerbAction::DetachHead => {
                // `0t` instant `UNEQUIP` ejects attached slurper live onto ground!
                if self.player.slurper_on_head {
                    self.player.exit_swing();
                    self.player.slurper_on_head = false;
                    let shp = self.player.slurper_hp.max(1.0);
                    // Re-activate existing absorbed slurper or spawn it at Wilson's feet
                    if let Some(m) = self
                        .mobs
                        .iter_mut()
                        .find(|m| m.species == SpeciesId::Slurper && m.absorbed_on_head)
                    {
                        m.absorbed_on_head = false;
                        m.x = self.player.x + 0.6;
                        m.z = self.player.z;
                        m.hp = shp;
                        m.atk_cd = 2.0;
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
                        m.atk_cd = 2.0;
                        self.mobs.push(m);
                    }
                }
            }
            VerbAction::PickupGroundGear => {
                if !self.player.swing_active
                    && self.hazards.has_gear_within(self.player.x, self.player.z, INTERACT_RANGE)
                {
                    self.start_short_action(ShortActionKind::PickupGroundGear, SHORT_ACTION_TICKS);
                }
            }
            VerbAction::EquipLantern => {
                if self.player.has_lantern_carried
                    && self.player.lantern_fuel > 0.0
                    && self.player.hands != WeaponKind::Lantern
                {
                    self.player.exit_swing();
                    self.player.hands = WeaponKind::Lantern;
                }
            }
            VerbAction::EquipTorch => {
                if self.player.torch_cnt() > 0 && self.player.hands != WeaponKind::Torch {
                    self.player.exit_swing();
                    self.player.hands = WeaponKind::Torch;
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
                    if dist(self.player.x, self.player.z, gl.x, gl.z) <= INTERACT_RANGE {
                        self.player.exit_swing();
                        self.start_short_action(ShortActionKind::PickupLantern, SHORT_ACTION_TICKS);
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
                if !self.player.swing_active
                    && self.hazards.has_landed_torch_within(self.player.x, self.player.z, INTERACT_RANGE)
                {
                    self.start_short_action(ShortActionKind::PickupTorch, SHORT_ACTION_TICKS);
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
                if !self.player.swing_active && self.goal.allow_panflute && self.player.panflute_uses > 0 {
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
            VerbAction::CraftFootballhat => {
                if !self.player.swing_active && self.goal.allow_incombat_craft && self.player.can_craft_hat() {
                    self.stop_for_channel();
                    let kind = if self.player.rope_cnt >= 1 {
                        CraftKind::Footballhat
                    } else {
                        CraftKind::RopeForHat
                    };
                    self.player.craft_kind = Some(kind);
                    self.player.craft_ticks = CRAFT_TICKS;
                }
            }
            VerbAction::CraftArmorwood => {
                if !self.player.swing_active && self.goal.allow_incombat_craft && self.player.can_craft_armorwood() {
                    self.stop_for_channel();
                    let kind = if self.player.rope_cnt >= 2 {
                        CraftKind::Armorwood
                    } else {
                        CraftKind::RopeForArmorwood
                    };
                    self.player.craft_kind = Some(kind);
                    self.player.craft_ticks = CRAFT_TICKS;
                }
            }
            _ => {}
        }
    }

    fn stop_for_channel(&mut self) {
        self.pending_attack_guid = 0;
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

        // 2. Player movement & target pursuit
        let prev_px = self.player.x;
        let prev_pz = self.player.z;
        self.player.on_web = self.arena.is_on_web(self.player.x, self.player.z);
        self.player.on_road = self.arena.is_on_road(self.player.x, self.player.z);

        if !self.player.dead && !self.player.is_move_locked() && !self.player.swing_active {
            if self.pending_attack_guid != 0 {
                if let Some((mx, mz, mr)) = self
                    .mobs
                    .iter()
                    .find(|m| m.id == self.pending_attack_guid && m.alive() && m.can_be_targeted(&self.player))
                    .map(|m| (m.x, m.z, m.phys_radius()))
                {
                    let d = dist(self.player.x, self.player.z, mx, mz);
                    let reach = WILSON_BASE_ATTACK_RANGE + mr;
                    if d <= reach && self.player.swing_cd <= 0.0 {
                        self.player.start_swing(self.pending_attack_guid, mx, mz);
                    } else if d > reach * 0.9 {
                        let spd = self.player.move_speed();
                        let dx = mx - self.player.x;
                        let dz = mz - self.player.z;
                        let len = d.max(1e-4);
                        self.player.rot_rad = dz.atan2(dx);
                        let nx = self.player.x + (dx / len) * spd * DT;
                        let nz = self.player.z + (dz / len) * spd * DT;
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
                        if dist(self.player.x, self.player.z, mx, mz) <= WILSON_BASE_ATTACK_RANGE + mr {
                            self.player.start_swing(next_guid, mx, mz);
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
                            if self.player.hands == WeaponKind::Lantern {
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
                        }
                    }
                    ShortActionKind::PickupLantern => {
                        self.player.short_action = None;
                        if let Some(gl) = self.player.ground_lantern.take() {
                            if dist(self.player.x, self.player.z, gl.x, gl.z) <= INTERACT_RANGE + 0.5 {
                                self.player.has_lantern_carried = true;
                            } else {
                                self.player.ground_lantern = Some(gl);
                            }
                        }
                    }
                    ShortActionKind::RefuelLantern => {
                        self.player.short_action = None;
                        if self.player.bulb_cnt > 0 && self.player.lantern_fuel < LANTERN_FULL_SECS {
                            self.player.bulb_cnt -= 1;
                            self.player.lantern_fuel =
                                (self.player.lantern_fuel + LANTERN_BULB_REFUEL_SECS)
                                    .min(LANTERN_FULL_SECS);
                        }
                    }
                    ShortActionKind::PickupTorch => {
                        self.player.short_action = None;
                        if let Some(fuel) = self
                            .hazards
                            .take_nearest_landed_torch(self.player.x, self.player.z, INTERACT_RANGE + 0.5)
                        {
                            self.player.torch_fuels.push(fuel);
                        }
                    }
                    ShortActionKind::PickupGroundGear => {
                        self.player.short_action = None;
                        if let Some(item) = self
                            .hazards
                            .take_nearest_gear(self.player.x, self.player.z, INTERACT_RANGE + 0.5)
                        {
                            self.player.pickup_gear_item(item);
                        }
                    }
                }
            }
        }

        // 5. Player survival tick (fuel, hunger, sanity, craft, eat, panflute, Charlie)
        let extra_san_drain = self.compute_mob_sanity_aura();
        let mut burn_buf = [(0.0f32, 0.0f32, 0.0f32); 16];
        let bn = collect_burning_mob_lights(&self.mobs, &mut burn_buf);
        let (charlie_hit, panflute_pulse) = self.player.tick_survival(
            &self.arena,
            &self.hazards,
            &burn_buf[..bn],
            extra_san_drain,
            &mut self.rng,
        );
        if charlie_hit {
            self.step_hit_receipts.push(HitReceipt {
                kind: "wilson_hit",
                target_id: 0,
                dmg: CHARLIE_RAW_DAMAGE * 0.2,
                killed: self.player.dead,
            });
        }
        if panflute_pulse {
            for m in &mut self.mobs {
                if m.alive()
                    && dist(self.player.x, self.player.z, m.x, m.z) <= PANFLUTE_RANGE
                {
                    let _ = m.apply_panflute();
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
        if events.sanity_gain > 0.0 {
            self.player.sanity = (self.player.sanity + events.sanity_gain).min(WILSON_MAX_SANITY);
            self.player.sync_insanity();
        }
        for (src_idx, rad, max_allies) in events.share_aggro_from {
            apply_share_target(&mut self.mobs, src_idx, rad, max_allies);
        }
        // Rook `90 dmg` ram collateral against non-chess mobs!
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
                let d = dist(rx, rz, m.x, m.z);
                if d <= 2.0 + m.phys_radius() {
                    let ang = (m.z - rz).atan2(m.x - rx);
                    let mut diff = (rook_rot - ang) % std::f32::consts::TAU;
                    if diff > std::f32::consts::PI {
                        diff -= std::f32::consts::TAU;
                    } else if diff < -std::f32::consts::PI {
                        diff += std::f32::consts::TAU;
                    }
                    if diff.abs() <= 75.0_f32.to_radians() {
                        if j < 32 {
                            self.mobs[rook_idx].rook_hit_mobs_mask |= 1u32 << j;
                        }
                        let (dmg, died, _) = self.mobs[j].take_hit(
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
                            self.on_mob_killed(j);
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
        }
        // Slurtle / Snurtle `300 dmg` fire blast (`3.0u` radius)
        for (ex, ez) in events.slurtle_explosions {
            if dist(self.player.x, self.player.z, ex, ez) <= SLURTLE_EXPLODE_RADIUS {
                self.player.apply_damage(SLURTLE_EXPLODE_DMG, false, false);
            }
            for j in 0..self.mobs.len() {
                if self.mobs[j].alive() && dist(self.mobs[j].x, self.mobs[j].z, ex, ez) <= SLURTLE_EXPLODE_RADIUS {
                    let (_, died, _) = self.mobs[j].take_hit(
                        SLURTLE_EXPLODE_DMG,
                        false,
                        true,
                        false,
                        ex,
                        ez,
                        self.config.spring_combat_mod,
                        &self.arena,
                        &mut self.hazards,
                        &mut self.rng,
                    );
                    if died {
                        self.on_mob_killed(j);
                    }
                }
            }
        }
        for (fx, fz) in events.firehound_deaths {
            self.hazards.spawn_firehound_fires(fx, fz, &mut self.rng);
        }
        for (ix, iz) in events.icehound_deaths {
            if dist(self.player.x, self.player.z, ix, iz) <= ICEHOUND_BLAST_RADIUS {
                self.player.add_coldness(ICEHOUND_COLDNESS_ADD);
            }
        }
        if let Some((fx, fz)) = events.frog_steal_pos {
            let _ = self.player.steal_one_item(fx, fz, &mut self.hazards);
        }
        if let Some(sidx) = events.slurper_attach_idx {
            let shp = self.mobs[sidx].hp;
            self.player.attach_slurper(shp, &mut self.hazards);
        }

        // 7. Dynamic Hazards tick (projectiles, pincers, bishop blasts, houndfire, debris, torches)
        self.tick_hazards();

        // Klei `SGwilson` hit/shock/frozen `onenter` calls `ClearBufferedAction()` + `locomotor:Stop()`.
        if self.player.is_flinching() {
            self.pending_attack_guid = 0;
            self.player.moving = false;
        }

        // 8. Check episode terminal condition!
        self.check_outcome();
    }

    fn resolve_player_melee_hit(&mut self) {
        let target_guid = self.player.swing_target_guid;
        let Some(idx) = self.mobs.iter().position(|m| m.id == target_guid && m.alive()) else {
            return;
        };
        if !self.mobs[idx].can_be_targeted(&self.player) {
            return;
        }
        let d = dist(self.player.x, self.player.z, self.mobs[idx].x, self.mobs[idx].z);
        if d > WILSON_BASE_ATTACK_RANGE + self.mobs[idx].phys_radius() + 0.15 {
            return;
        }
        let dmg_raw = self.player.eq_weapon_damage();
        let is_torch = self.player.hands == WeaponKind::Torch;
        let is_hammer = self.player.hands == WeaponKind::Hammer;
        let (dmg, died, share_opt) = self.mobs[idx].take_hit(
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
            let _ = self.player.consume_weapon_hit();
            self.step_hit_receipts.push(HitReceipt {
                kind: "mob_hit",
                target_id: target_guid,
                dmg,
                killed: died,
            });
        }
        if let Some((rad, max_allies)) = share_opt {
            apply_share_target(&mut self.mobs, idx, rad, max_allies);
        }
        if died {
            self.on_mob_killed(idx);
        }
    }

    fn on_mob_killed(&mut self, idx: usize) {
        self.kills = self.kills.saturating_add(1);
        let sp = self.mobs[idx].species;
        let (mx, mz) = (self.mobs[idx].x, self.mobs[idx].z);
        let san_rew = sp.spec().kill_sanity_reward;
        if san_rew > 0.0 {
            self.player.sanity = (self.player.sanity + san_rew).min(WILSON_MAX_SANITY);
            self.player.sync_insanity();
        }
        if sp == SpeciesId::Firehound {
            self.hazards.spawn_firehound_fires(mx, mz, &mut self.rng);
        } else if sp == SpeciesId::Icehound {
            if dist(self.player.x, self.player.z, mx, mz) <= ICEHOUND_BLAST_RADIUS {
                self.player.add_coldness(ICEHOUND_COLDNESS_ADD);
            }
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
        for pr in &mut self.hazards.projectiles {
            if !pr.alive {
                continue;
            }
            pr.age_secs += DT;
            if pr.hidden_rem > 0.0 {
                pr.hidden_rem = (pr.hidden_rem - DT).max(0.0);
            }
            pr.x += pr.vx * DT;
            pr.z += pr.vz * DT;
            let dp = dist(pr.x, pr.z, self.player.x, self.player.z);
            if !self.player.dead && dp < pr.hitdist + WILSON_PHYSICS_RADIUS {
                match pr.kind {
                    ProjectileKind::SpitterSpit => {
                        self.player.apply_damage(pr.damage, false, false);
                    }
                    ProjectileKind::MonkeyPoop => {
                        self.player.apply_poop_hit();
                    }
                }
                pr.alive = false;
                continue;
            }
            if dp > pr.prev_dist_to_player {
                pr.stuck_secs += DT;
            } else {
                pr.stuck_secs = 0.0;
            }
            pr.prev_dist_to_player = dp;
            if dist(pr.x, pr.z, pr.start_x, pr.start_z) > pr.max_range || pr.stuck_secs >= 1.0 {
                pr.alive = false;
            }
        }
        self.hazards.projectiles.retain(|p| p.alive);

        // 2. Ruinsnightmare Horn Pincers (cubic `5.5 -> 13.5 u/s`, `1.25+r` offset `0.4u` fwd)
        for hp in &mut self.hazards.horn_pincers {
            if !hp.alive {
                continue;
            }
            hp.age_secs += DT;
            if hp.clashing {
                if hp.post_ticks > 0 {
                    hp.post_ticks -= 1;
                }
                if hp.post_ticks == 0 {
                    hp.alive = false;
                }
                continue;
            }
            hp.elapsed += DT;
            let t = (hp.elapsed / 0.7).clamp(0.0, 1.0);
            hp.speed = 5.5 + 8.0 * (t * t * t);
            hp.x += hp.dir_x * hp.speed * DT;
            hp.z += hp.dir_z * hp.speed * DT;
            if !hp.hit_player && !self.player.dead {
                let hx = hp.x + hp.dir_x * HORN_PINCER_FWD_OFFSET;
                let hz = hp.z + hp.dir_z * HORN_PINCER_FWD_OFFSET;
                if dist(hx, hz, self.player.x, self.player.z)
                    <= HORN_PINCER_HITDIST + WILSON_PHYSICS_RADIUS
                {
                    hp.hit_player = true;
                    self.player.apply_damage(hp.damage, false, false);
                }
            }
            if hp.elapsed >= 2.5 {
                hp.alive = false;
            }
        }
        // Detect opposite pincer pair clash (`distsq < 3.0`)
        let n_hp = self.hazards.horn_pincers.len();
        for i in 0..n_hp {
            for j in (i + 1)..n_hp {
                if !self.hazards.horn_pincers[i].clashing
                    && !self.hazards.horn_pincers[j].clashing
                    && self.hazards.horn_pincers[i].owner_id == self.hazards.horn_pincers[j].owner_id
                    && dist_sq(
                        self.hazards.horn_pincers[i].x,
                        self.hazards.horn_pincers[i].z,
                        self.hazards.horn_pincers[j].x,
                        self.hazards.horn_pincers[j].z,
                    ) < 3.0
                {
                    self.hazards.horn_pincers[i].clashing = true;
                    self.hazards.horn_pincers[i].post_ticks = 20;
                    self.hazards.horn_pincers[j].clashing = true;
                    self.hazards.horn_pincers[j].post_ticks = 20;
                }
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

        // 4. Bishop Blasts (`18f` lingering electric hitbox: `2.0 + r_target`, `60` dry / `100` wet + `24f` stun!)
        for bb in &mut self.hazards.bishop_blasts {
            if !bb.alive {
                continue;
            }
            bb.age_secs += DT;
            if bb.active_ticks > 0 {
                if !bb.hit_player
                    && !self.player.dead
                    && dist(bb.x, bb.z, self.player.x, self.player.z)
                        <= BISHOP_BLAST_BASE_RADIUS + WILSON_PHYSICS_RADIUS
                {
                    bb.hit_player = true;
                    self.player.apply_damage(BISHOP_ELECTRIC_BASE_DMG, true, false);
                }
                // Collateral electric damage to non-chess mobs
                for j in 0..self.mobs.len() {
                    if !self.mobs[j].alive() || self.mobs[j].species.is_chess() {
                        continue;
                    }
                    let mid = self.mobs[j].id;
                    if bb.already_hit_mob(mid) {
                        continue;
                    }
                    if dist(bb.x, bb.z, self.mobs[j].x, self.mobs[j].z)
                        <= BISHOP_BLAST_BASE_RADIUS + self.mobs[j].phys_radius()
                    {
                        bb.mark_hit_mob(mid);
                        self.mobs[j].hp = (self.mobs[j].hp - BISHOP_ELECTRIC_BASE_DMG * 1.5).max(0.0);
                        if self.mobs[j].hp <= 0.0 {
                            self.mobs[j].enter_state(MobState::Dead, 25);
                            self.kills = self.kills.saturating_add(1);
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

        // 5. Houndfire (`3.0u` unarmored fire damage, `6.0..9.5 DPS` per fire)
        let mut fire_pulse_dmg = 0.0f32;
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
                f.pulse_ticks = 15; // 0.5s pulse
                if !self.player.dead && dist(self.player.x, self.player.z, f.x, f.z) <= FIREHOUND_FIRE_RADIUS {
                    fire_pulse_dmg += f.dps * 0.5;
                }
            }
        }
        self.hazards.fires.retain(|f| f.alive);
        if fire_pulse_dmg > 0.0 {
            self.player.taking_fire_dmg = true;
            self.player.fire_cooldown_secs = 0.0;
            self.player.apply_damage(fire_pulse_dmg.min(60.0), false, true);
        } else if self.player.taking_fire_dmg {
            self.player.fire_cooldown_secs += DT;
            if self.player.fire_cooldown_secs > 0.6 {
                self.player.taking_fire_dmg = false;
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
                    self.player.apply_damage(fd.damage, false, false);
                }
                fd.alive = false;
            }
        }
        self.hazards.debris.retain(|d| d.alive);

        // 7. Ground torches & dropped gear ages
        self.hazards.tick_torches(&self.arena);
        for g in &mut self.hazards.dropped_gear {
            g.age_secs += DT;
        }
    }

    fn check_outcome(&mut self) {
        if self.player.dead {
            self.done = true;
            self.outcome = Outcome::WilsonDied;
            return;
        }
        let no_waves = self.pending_waves.is_empty();
        match self.goal.mode {
            GoalMode::EngageTarget => {
                let any_goal_alive = self.mobs.iter().any(|m| m.is_goal_target && m.alive());
                if !any_goal_alive && no_waves {
                    self.done = true;
                    self.outcome = Outcome::Won;
                    return;
                }
            }
            GoalMode::ClearHostiles => {
                let any_alive = self.mobs.iter().any(|m| m.alive()) || self.player.slurper_on_head;
                if !any_alive && no_waves {
                    self.done = true;
                    self.outcome = Outcome::Won;
                    return;
                }
            }
            GoalMode::DefendOnly => {
                let any_threat = self.mobs.iter().any(|m| {
                    m.alive() && (m.targeting_player() || m.is_hostile_to_player(&self.player) || m.is_goal_target)
                }) || self.player.slurper_on_head;
                if !any_threat && no_waves && self.tick >= 60 {
                    self.done = true;
                    self.outcome = Outcome::Won;
                    return;
                }
            }
            GoalMode::EvadeAndEscape => {
                let nearest_awake = self
                    .mobs
                    .iter()
                    .filter(|m| m.alive() && !m.is_sleeping_tag)
                    .map(|m| dist(self.player.x, self.player.z, m.x, m.z))
                    .fold(f32::INFINITY, f32::min);
                let escaped_proj = if self.goal.has_flee_bearing {
                    (self.player.x - self.start_x) * self.goal.flee_dx
                        + (self.player.z - self.start_z) * self.goal.flee_dz
                } else {
                    dist(self.player.x, self.player.z, self.start_x, self.start_z)
                };
                if !self.player.is_electrocuted_or_frozen()
                    && !self.player.slurper_on_head
                    && ((escaped_proj >= self.goal.escape_target_dist && nearest_awake >= 6.0)
                        || (self.tick >= 12 * TICK_RATE_HZ as u64 && nearest_awake >= 14.0))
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
