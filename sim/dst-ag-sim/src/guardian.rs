//! Ancient Guardian (`minotaur`) Phase 1 & Phase 2 stategraph:
//! walk, melee bite/gore, `paw_loop` -> straight-line `atk` charge, pillar collision +
//! scaled stun + falling ceiling cave-ins, Phase 2 `jump_atk_pre` (exact 1.00 s target
//! lock + 2.0 u overshoot) -> 2-ring GroundPound (`4.0 u` / `5.35 u`), and
//! `bigshadowtentacle` spawns.

use crate::arena::{dist, Arena};
use crate::config::*;
use crate::rng::Rng;
use crate::spiders::Spider;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AgTarget {
    None,
    Wilson,
    Spider(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AgState {
    Idle,
    Walk,
    Bite,
    Gore,
    PawLoop,
    Charge,
    HitRecoil,
    StunPre,
    StunJumpPre,
    StunLoop,
    StunPst,
    JumpAtkPre,
    JumpAtkLoop,
    JumpAtkPst,
    Taunt,
    Dead,
}

impl AgState {
    pub fn anim_name(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Walk => "walk_loop",
            Self::Bite => "bite",
            Self::Gore => "gore",
            Self::PawLoop => "paw_loop",
            Self::Charge => "atk",
            Self::HitRecoil => "hit",
            Self::StunPre => "stun_pre",
            Self::StunJumpPre => "stun_jump_pre",
            Self::StunLoop => "stun_loop",
            Self::StunPst => "stun_pst",
            Self::JumpAtkPre => "jump_atk_pre",
            Self::JumpAtkLoop => "jump_atk_loop",
            Self::JumpAtkPst => "jump_atk_pst",
            Self::Taunt => "taunt",
            Self::Dead => "death",
        }
    }

    pub fn anim_onehot_index(self) -> usize {
        // 11 slots: idle/walk/paw/charge/melee/stun_pre/stun_loop/stun_pst/jump_pre/jump_loop/dead
        match self {
            Self::Idle => 0,
            Self::Walk | Self::HitRecoil => 1,
            Self::PawLoop => 2,
            Self::Charge => 3,
            Self::Bite | Self::Gore => 4,
            Self::StunPre | Self::StunJumpPre => 5,
            Self::StunLoop => 6,
            Self::StunPst | Self::JumpAtkPst | Self::Taunt => 7,
            Self::JumpAtkPre => 8,
            Self::JumpAtkLoop => 9,
            Self::Dead => 10,
        }
    }

    pub fn is_stunned(self) -> bool {
        matches!(self, Self::StunPre | Self::StunJumpPre | Self::StunLoop)
    }

    pub fn is_attack_active(self) -> bool {
        matches!(self, Self::Bite | Self::Gore | Self::Charge | Self::JumpAtkLoop)
    }
}

#[derive(Clone, Debug, Default)]
pub struct AgTickEvents {
    pub player_raw_dmg: f32,
    pub player_knockback: Option<(f32, f32)>,
    pub spider_hits: Vec<(u32, f32)>,
    pub pillar_slammed: bool,
    pub leap_landed: bool,
    pub leap_hit_player: bool,
    pub entered_phase2: bool,
}

#[derive(Clone, Debug)]
pub struct AncientGuardian {
    pub x: f32,
    pub z: f32,
    pub vx: f32,
    pub vz: f32,
    pub rot_rad: f32,
    pub hp: f32,
    pub phase2: bool,
    pub state: AgState,
    pub state_timer: f32,
    pub state_ticks: u32,

    // Combat timers & targeting (`minotaur.lua` Retarget every 90 ticks across character/monster)
    pub target: AgTarget,
    pub retarget_ticks: u32,
    /// `rev 13` live World 7 opening wake-up (`Idle` -> `Taunt` ~3.0s or on approach <= `14.0u`).
    pub wake_idle_rem_ticks: u32,
    pub wake_taunt_pending: bool,
    pub atk_cd: f32,
    pub leap_cd: f32,
    pub rammed_cd: f32,
    pub has_rammed: bool,
    pub walk_cycle_ticks: u32,
    pub melee_hit_done: bool,
    pub gore_hit_done: bool,
    pub gore_hit_tick: u32,
    pub gore_knockback: bool,
    pub charge_dx: f32,
    pub charge_dz: f32,
    pub charge_start_x: f32,
    pub charge_start_z: f32,
    pub charge_ticks: u32,
    pub stun_target_ticks: u32,
    pub stun_total_ticks: u32,
    pub burn_rem: f32,
    pub burn_delay: f32,
    /// Countdown (30 Hz ticks) to next `PROPAGATOR_DT` (0.5s) fire propagation/damage pulse.
    pub fire_pulse_ticks: u32,
    /// `health.lua` external burning-flower proximity fire tracking (`fire_timestart = 1s`, `FIRE_TIMEOUT = 0.5s`).
    pub flower_fire_taking: bool,
    pub flower_fire_exposure_secs: f32,
    pub flower_fire_cooldown_secs: f32,

    // Phase 2 Leap + 2-ring GroundPound (exact integer tick deadlines avoid f32 accumulation drift).
    pub leap_locked: bool,
    pub leap_start_x: f32,
    pub leap_start_z: f32,
    pub leap_tx: f32,
    pub leap_tz: f32,
    pub ring2_elapsed_ticks: u32,
    pub ring2_active: bool,
    pub ring2_hit_done: bool,
    pub ring2_hit_spiders: Vec<u32>,

    // Counters (telemetry/truth gates)
    pub charges_started: u32,
    pub column_stuns: u32,
    pub leap_stuns: u32,
    pub hits_dealt: u32,
    pub total_damage_taken: f32,
}

impl AncientGuardian {
    pub fn spawn(x: f32, z: f32) -> Self {
        Self {
            x,
            z,
            vx: 0.0,
            vz: 0.0,
            rot_rad: 0.0,
            hp: AG_MAX_HP,
            phase2: false,
            state: AgState::Walk,
            state_timer: 0.0,
            state_ticks: 0,
            target: AgTarget::Wilson,
            retarget_ticks: 0,
            wake_idle_rem_ticks: 0,
            wake_taunt_pending: false,
            atk_cd: 0.5,
            leap_cd: 0.0,
            rammed_cd: 0.0,
            has_rammed: false,
            walk_cycle_ticks: 0,
            melee_hit_done: false,
            gore_hit_done: false,
            gore_hit_tick: AG_GORE_RUN_HIT_TICK,
            gore_knockback: false,
            charge_dx: 0.0,
            charge_dz: 0.0,
            charge_start_x: x,
            charge_start_z: z,
            charge_ticks: 0,
            stun_target_ticks: 0,
            stun_total_ticks: 0,
            burn_rem: 0.0,
            burn_delay: 0.0,
            fire_pulse_ticks: 0,
            flower_fire_taking: false,
            flower_fire_exposure_secs: 0.0,
            flower_fire_cooldown_secs: 0.0,
            leap_locked: false,
            leap_start_x: x,
            leap_start_z: z,
            leap_tx: x,
            leap_tz: z,
            ring2_elapsed_ticks: 0,
            ring2_active: false,
            ring2_hit_done: false,
            ring2_hit_spiders: Vec::new(),
            charges_started: 0,
            column_stuns: 0,
            leap_stuns: 0,
            hits_dealt: 0,
            total_damage_taken: 0.0,
        }
    }

    /// Spawn AG in `rev 13` real World 7 idle wake-up state (`Idle` -> `Taunt` on approach <= `14.0u`
    /// or after `wake_idle_ticks` when target is within `25.0u`, or immediately on being attacked).
    pub fn spawn_idle_wakeup(x: f32, z: f32, wake_idle_ticks: u32) -> Self {
        let mut ag = Self::spawn(x, z);
        ag.state = AgState::Idle;
        ag.target = AgTarget::None;
        ag.wake_idle_rem_ticks = wake_idle_ticks;
        ag.wake_taunt_pending = true;
        ag
    }

    pub fn anim_frame(&self) -> u32 {
        (self.state_timer * 30.0) as u32
    }

    pub fn ignite(&mut self) {
        // burnable.lua: already-burning entities do not restart their burn timer.
        if self.state == AgState::Dead || self.burn_rem > 0.0 {
            return;
        }
        self.burn_rem = AG_BURN_SECS;
        // Share `Health:DoFireDamage` warmup: if a burning flower already warmed AG past
        // `fire_timestart`, self-burn begins without a second 1.0s delay.
        self.burn_delay = if self.flower_fire_taking
            && self.flower_fire_exposure_secs > PLAYER_FIRE_TIMESTART_SECS + 1e-4
        {
            0.0
        } else {
            AG_BURN_DELAY_SECS
        };
        // 0 triggers exact Klei `StartUpdating` initial delay (`0.5 + U(0, 0.67)`) on next step.
        self.fire_pulse_ticks = 0;
    }

    /// Advance AG's `PROPAGATOR_DT` (0.5s / 15-tick) propagator pulse timer (`propagator.lua:94`:
    /// initial delay `0.5 + U(0, 0.67)`, subsequent period `0.5s`); returns `Some((x, z))` on pulse ticks.
    pub fn step_fire_pulse(&mut self, rng: &mut Rng) -> Option<(f32, f32)> {
        if self.burn_rem <= 0.0 || self.state == AgState::Dead {
            self.fire_pulse_ticks = 0;
            return None;
        }
        if self.fire_pulse_ticks == 0 {
            let jitter_ticks = (rng.range_f32(0.0, PROPAGATOR_INIT_JITTER_SECS) * 30.0).round() as u32;
            self.fire_pulse_ticks = PROPAGATOR_PULSE_TICKS + jitter_ticks;
        }
        self.fire_pulse_ticks -= 1;
        if self.fire_pulse_ticks == 0 {
            self.fire_pulse_ticks = PROPAGATOR_PULSE_TICKS;
            Some((self.x, self.z))
        } else {
            None
        }
    }

    #[inline]
    pub fn fire_pos(&self) -> Option<(f32, f32)> {
        if self.burn_rem > 0.0 && self.state != AgState::Dead {
            Some((self.x, self.z))
        } else {
            None
        }
    }

    /// Apply `PROPAGATOR_DT = 0.5s` burning-flower fire proximity damage to AG (`propagator.lua:219-233`,
    /// `health.lua:189-254`: `damagerange = 2.0u`, `heatoutput = 4.0 HP/s`, `1.0s` warmup, `0.5s` reset).
    /// Shares `Health:DoFireDamage` warmup/timeout timing with AG's own actual `ag_fire_pulse` so
    /// overlapping fires start warmup on the first actual pulse rather than early at `burn_delay == 0`.
    /// Returns `(killed, entered_phase2)`.
    pub fn apply_flower_fire_pulses(
        &mut self,
        dt: f32,
        ag_fire_pulse: Option<(f32, f32)>,
        flower_fire_pulses: &[(f32, f32)],
    ) -> (bool, bool) {
        if self.state == AgState::Dead {
            return (false, false);
        }
        if self.flower_fire_taking {
            self.flower_fire_exposure_secs += dt;
            self.flower_fire_cooldown_secs += dt;
        }
        let mut flower_dmg = 0.0f32;
        for &(fx, fz) in flower_fire_pulses {
            if dist(self.x, self.z, fx, fz) < FLOWER_CAVE_FIRE_DAMAGE_RANGE {
                flower_dmg += FLOWER_CAVE_HEAT_OUTPUT * PROPAGATOR_DT_SECS;
            }
        }
        let any_fire_pulse = flower_dmg > 0.0 || ag_fire_pulse.is_some();
        if any_fire_pulse {
            if !self.flower_fire_taking || self.flower_fire_cooldown_secs > PLAYER_FIRE_DECAY_SECS + 1e-4 {
                self.flower_fire_taking = true;
                self.flower_fire_exposure_secs = 0.0;
            }
            self.flower_fire_cooldown_secs = 0.0;
            if flower_dmg > 0.0 && self.flower_fire_exposure_secs > PLAYER_FIRE_TIMESTART_SECS + 1e-4 {
                return self.take_damage(flower_dmg);
            }
        } else if self.flower_fire_taking && self.flower_fire_cooldown_secs > PLAYER_FIRE_DECAY_SECS + 1e-4 {
            self.flower_fire_taking = false;
            self.flower_fire_exposure_secs = 0.0;
            self.flower_fire_cooldown_secs = 0.0;
        }
        (false, false)
    }

    pub fn take_damage(&mut self, dmg: f32) -> (bool, bool) {
        if self.state == AgState::Dead || dmg <= 0.0 {
            return (false, false);
        }
        let applied = dmg.min(self.hp);
        self.hp -= applied;
        self.total_damage_taken += applied;
        let mut entered_p2 = false;
        if !self.phase2 && self.hp <= AG_PHASE2_HP {
            self.phase2 = true;
            entered_p2 = true;
        }
        if self.hp <= 0.0 {
            self.hp = 0.0;
            self.state = AgState::Dead;
            self.state_timer = 0.0;
            self.vx = 0.0;
            self.vz = 0.0;
            return (true, entered_p2);
        }
        (false, entered_p2)
    }

    /// `minotaurbrain.lua:closetopillar` — blocks starting a new ram while within 4.0u of a permanent pillar.
    fn close_to_pillar(&self, arena: &Arena) -> bool {
        arena
            .pillars
            .iter()
            .any(|p| p.permanent && dist(self.x, self.z, p.x, p.z) <= AG_CLOSE_TO_PILLAR_RADIUS)
    }

    /// `minotaurbrain.lua:shouldjumpattack` — Phase 2 leap eligibility (0..15u, cooldown rule,
    /// and no permanent `quake_on_charge` pillar closer than target within +/-90 deg).
    fn should_jump_attack(&self, tx: f32, tz: f32, gd: f32, arena: &Arena) -> bool {
        if !self.phase2 || gd >= AG_LEAP_MAX_RANGE {
            return false;
        }
        if self.leap_cd > 0.0 && gd < AG_MELEE_TRIGGER_DIST {
            return false;
        }
        let dtx = tx - self.x;
        let dtz = tz - self.z;
        for p in &arena.pillars {
            if !p.permanent {
                continue;
            }
            let pd = dist(self.x, self.z, p.x, p.z);
            if pd < AG_LEAP_MAX_RANGE && pd < gd {
                let dot = (p.x - self.x) * dtx + (p.z - self.z) * dtz;
                if dot > 0.0 {
                    return false;
                }
            }
        }
        true
    }

    /// Advance Ancient Guardian stategraph for one 30 Hz tick (no spiders convenience wrapper).
    pub fn tick(
        &mut self,
        dt: f32,
        px: f32,
        pz: f32,
        arena: &mut Arena,
        rng: &mut Rng,
    ) -> AgTickEvents {
        self.tick_with_spiders(dt, px, pz, false, &[], arena, rng)
    }

    /// Advance Ancient Guardian stategraph for one 30 Hz tick with optional `spider_dropper` targets.
    #[allow(clippy::too_many_arguments)]
    pub fn tick_with_spiders(
        &mut self,
        dt: f32,
        px: f32,
        pz: f32,
        wilson_dead: bool,
        spiders: &[Spider],
        arena: &mut Arena,
        rng: &mut Rng,
    ) -> AgTickEvents {
        let mut ev = AgTickEvents::default();
        if self.state == AgState::Dead {
            self.vx = 0.0;
            self.vz = 0.0;
            return ev;
        }

        self.state_ticks = self.state_ticks.saturating_add(1);
        self.state_timer = (self.state_ticks as f32) * DT;
        // Snap sub-1e-4 f32 subtraction residuals to exact 0.0 so fixed 30 Hz cooldowns
        // (e.g. 2.0s = 60t atk_cd, 3.0s = 90t rammed_cd, 10.0s = 300t leap_cd) expire on the exact tick.
        let dec_cd = |cd: f32| -> f32 {
            if dt <= 0.0 {
                cd.max(0.0)
            } else {
                let rem = cd - dt;
                if rem <= 1e-4 { 0.0 } else { rem }
            }
        };
        self.atk_cd = dec_cd(self.atk_cd);
        self.leap_cd = dec_cd(self.leap_cd);
        self.rammed_cd = dec_cd(self.rammed_cd);
        self.retarget_ticks = self.retarget_ticks.saturating_add(1);
        if self.burn_rem > 0.0 {
            self.burn_rem = (self.burn_rem - dt).max(0.0);
            if self.burn_delay > 0.0 {
                self.burn_delay = (self.burn_delay - dt).max(0.0);
            } else {
                let (killed, p2) = self.take_damage(AG_BURN_DPS * dt);
                if p2 {
                    ev.entered_phase2 = true;
                }
                if killed {
                    return ev;
                }
            }
        }
        let prev_x = self.x;
        let prev_z = self.z;

        // Validate current target; clear dead/missing targets to explicit `AgTarget::None`.
        let cur_target_invalid = match self.target {
            AgTarget::None => false,
            AgTarget::Wilson => wilson_dead,
            AgTarget::Spider(sid) => !spiders.iter().any(|s| s.id == sid && s.hp > 0.0),
        };
        if cur_target_invalid {
            self.target = AgTarget::None;
        }
        // `combat.lua` `TryRetarget` -> `SuggestTarget`: every 90 ticks (3.0s), suggest a target
        // within `AG_TARGET_DIST` (25u) ONLY when `self.target == AgTarget::None` (never forcibly
        // drops a valid engaged target; direct retaliation sets target via OnAttacked).
        // Skip periodic retarget while waiting on `rev 13` opening `Idle -> Taunt` wake-up.
        if self.retarget_ticks >= AG_RETARGET_TICKS {
            self.retarget_ticks = 0;
            if !self.wake_taunt_pending
                && self.target == AgTarget::None
                && !matches!(self.state, AgState::Charge | AgState::JumpAtkLoop)
            {
                let mut best_target = AgTarget::None;
                let mut best_d = f32::INFINITY;
                if !wilson_dead {
                    let pd_cur = dist(self.x, self.z, px, pz);
                    if pd_cur <= AG_TARGET_DIST {
                        best_d = pd_cur;
                        best_target = AgTarget::Wilson;
                    }
                }
                for sp in spiders {
                    if sp.hp <= 0.0 || sp.drop_rem > 0.0 {
                        continue;
                    }
                    let sd = dist(self.x, self.z, sp.x, sp.z);
                    if sd <= AG_TARGET_DIST && sd < best_d {
                        best_d = sd;
                        best_target = AgTarget::Spider(sp.id);
                    }
                }
                self.target = best_target;
            }
        }

        let target_pos: Option<(f32, f32)> = match self.target {
            AgTarget::None => None,
            AgTarget::Wilson if !wilson_dead => Some((px, pz)),
            AgTarget::Wilson => None,
            AgTarget::Spider(sid) => spiders
                .iter()
                .find(|s| s.id == sid && s.hp > 0.0)
                .map(|s| (s.x, s.z)),
        };
        let (tx, tz) = target_pos.unwrap_or((self.x + self.rot_rad.cos(), self.z + self.rot_rad.sin()));
        let gd = target_pos.map_or(f32::INFINITY, |(x, z)| dist(self.x, self.z, x, z));
        let pd = dist(self.x, self.z, px, pz);

        // Persistent GroundPound Ring 2 (inclusive ticks AG_LEAP_RING2_START_TICK..=AG_LEAP_RING2_END_TICK).
        if self.ring2_active {
            self.ring2_elapsed_ticks = self.ring2_elapsed_ticks.saturating_add(1);
            let t = self.ring2_elapsed_ticks;
            if (AG_LEAP_RING2_START_TICK..=AG_LEAP_RING2_END_TICK).contains(&t) {
                if !wilson_dead && !self.ring2_hit_done && pd <= AG_LEAP_RING2_RADIUS {
                    self.ring2_hit_done = true;
                    ev.player_raw_dmg += AG_LEAP_RAW_DAMAGE;
                    self.hits_dealt += 1;
                    let l = pd.max(0.1);
                    ev.player_knockback = Some(((px - self.x) / l * 1.5, (pz - self.z) / l * 1.5));
                }
                for sp in spiders {
                    if sp.hp > 0.0
                        && sp.drop_rem <= 0.0
                        && !self.ring2_hit_spiders.contains(&sp.id)
                        && dist(self.x, self.z, sp.x, sp.z) <= AG_LEAP_RING2_RADIUS
                    {
                        self.ring2_hit_spiders.push(sp.id);
                        ev.spider_hits.push((sp.id, AG_LEAP_RAW_DAMAGE));
                        self.hits_dealt += 1;
                    }
                }
            }
            if t >= AG_LEAP_RING2_END_TICK {
                self.ring2_active = false;
                self.ring2_hit_spiders.clear();
            }
        }

        let enter_state = |ag: &mut AncientGuardian, st: AgState| {
            ag.state = st;
            ag.state_ticks = 0;
            ag.state_timer = 0.0;
            if st == AgState::Walk {
                ag.walk_cycle_ticks = 0;
            }
        };

        match self.state {
            AgState::Idle => {
                if self.wake_taunt_pending {
                    let close_wake = !wilson_dead && pd <= AG_WAKE_AGGRO_DIST;
                    let timed_wake = self.wake_idle_rem_ticks == 0 && !wilson_dead && pd <= AG_TARGET_DIST;
                    if target_pos.is_some() || close_wake || timed_wake {
                        if self.target == AgTarget::None && !wilson_dead {
                            self.target = AgTarget::Wilson;
                            self.rot_rad = (pz - self.z).atan2(px - self.x);
                        } else if let Some((wtx, wtz)) = target_pos {
                            self.rot_rad = (wtz - self.z).atan2(wtx - self.x);
                        }
                        self.wake_taunt_pending = false;
                        self.wake_idle_rem_ticks = 0;
                        enter_state(self, AgState::Taunt);
                    } else {
                        self.wake_idle_rem_ticks = self.wake_idle_rem_ticks.saturating_sub(1);
                    }
                } else if target_pos.is_some() {
                    enter_state(self, AgState::Walk);
                }
            }
            AgState::Walk => {
                if target_pos.is_none() {
                    enter_state(self, AgState::Idle);
                } else {
                    self.rot_rad = (tz - self.z).atan2(tx - self.x);
                    // `minotaurbrain.lua` PriorityNode: 1. JumpAttack, 2. RamAttack, 3. ChaseAndAttack (walk + bite).
                    if self.should_jump_attack(tx, tz, gd, arena) {
                        enter_state(self, AgState::JumpAtkPre);
                        self.has_rammed = true;
                        self.leap_locked = false;
                    } else {
                        let start_ram = if self.has_rammed && gd <= AG_HASRAMMED_MELEE_DIST {
                            self.has_rammed = false;
                            false
                        } else {
                            self.rammed_cd <= 0.0 && !self.close_to_pillar(arena)
                        };
                        if start_ram {
                            enter_state(self, AgState::PawLoop);
                        } else if gd <= AG_MELEE_TRIGGER_DIST && self.atk_cd <= 0.0 {
                            enter_state(self, AgState::Bite);
                            self.melee_hit_done = false;
                        } else if gd > 2.6 {
                            // `SGminotaur.lua:AddWalkStates` stutter-step stride (moves frames 7..20 of 26).
                            let stride_tick = self.walk_cycle_ticks % AG_WALK_CYCLE_TICKS;
                            self.walk_cycle_ticks = (stride_tick + 1) % AG_WALK_CYCLE_TICKS;
                            if (AG_WALK_MOVE_START_TICK..AG_WALK_MOVE_END_TICK).contains(&stride_tick) {
                                let ux = (tx - self.x) / gd;
                                let uz = (tz - self.z) / gd;
                                let (nx, nz) = arena.resolve_ag_walk_pos(
                                    self.x + ux * AG_WALK_SPEED * dt,
                                    self.z + uz * AG_WALK_SPEED * dt,
                                );
                                self.x = nx;
                                self.z = nz;
                            }
                        }
                    }
                }
            }
            AgState::Bite => {
                if !self.melee_hit_done && self.state_ticks >= AG_MELEE_HIT_TICKS {
                    self.melee_hit_done = true;
                    match self.target {
                        AgTarget::None => {}
                        AgTarget::Wilson if !wilson_dead => {
                            if pd <= AG_MELEE_HIT_RADIUS {
                                ev.player_raw_dmg += AG_MELEE_RAW_DAMAGE;
                                self.hits_dealt += 1;
                            }
                        }
                        AgTarget::Wilson => {}
                        AgTarget::Spider(sid) => {
                            if let Some(sp) = spiders.iter().find(|s| s.id == sid && s.hp > 0.0) {
                                if dist(self.x, self.z, sp.x, sp.z) <= AG_MELEE_HIT_RADIUS {
                                    ev.spider_hits.push((sid, AG_MELEE_RAW_DAMAGE));
                                    self.hits_dealt += 1;
                                }
                            }
                        }
                    }
                }
                if self.state_ticks >= AG_MELEE_DUR_TICKS {
                    enter_state(self, AgState::Walk);
                    self.atk_cd = AG_MELEE_COOLDOWN_SECS;
                }
            }
            AgState::Gore => {
                if !self.gore_hit_done && self.state_ticks >= self.gore_hit_tick {
                    self.gore_hit_done = true;
                    match self.target {
                        AgTarget::None => {}
                        AgTarget::Wilson if !wilson_dead => {
                            if pd <= AG_MELEE_HIT_RADIUS {
                                ev.player_raw_dmg += AG_CHARGE_RAW_DAMAGE;
                                self.hits_dealt += 1;
                                if self.gore_knockback {
                                    ev.player_knockback = Some((
                                        self.charge_dx * AG_CHARGE_KNOCKBACK,
                                        self.charge_dz * AG_CHARGE_KNOCKBACK,
                                    ));
                                }
                            }
                        }
                        AgTarget::Wilson => {}
                        AgTarget::Spider(sid) => {
                            if let Some(sp) = spiders
                                .iter()
                                .find(|s| s.id == sid && s.hp > 0.0 && s.drop_rem <= 0.0)
                            {
                                if dist(self.x, self.z, sp.x, sp.z) <= AG_MELEE_HIT_RADIUS {
                                    ev.spider_hits.push((sid, AG_CHARGE_RAW_DAMAGE));
                                    self.hits_dealt += 1;
                                }
                            }
                        }
                    }
                }
                if self.state_ticks >= AG_GORE_DUR_TICKS {
                    enter_state(self, AgState::Walk);
                }
            }
            AgState::PawLoop => {
                // Tracks heading during paw_loop before committing straight-line charge.
                if target_pos.is_some() {
                    self.rot_rad = (tz - self.z).atan2(tx - self.x);
                }
                if self.state_ticks >= AG_PAW_LOOP_TICKS {
                    if target_pos.is_some() {
                        let l = gd.max(0.1);
                        self.charge_dx = (tx - self.x) / l;
                        self.charge_dz = (tz - self.z) / l;
                        self.rot_rad = self.charge_dz.atan2(self.charge_dx);
                    } else {
                        self.charge_dx = self.rot_rad.cos();
                        self.charge_dz = self.rot_rad.sin();
                    }
                    self.charge_start_x = self.x;
                    self.charge_start_z = self.z;
                    self.charge_ticks = 0;
                    if self.rammed_cd <= 0.0 {
                        self.rammed_cd = AG_RAMMED_COOLDOWN_SECS;
                    }
                    self.charges_started = self.charges_started.saturating_add(1);
                    enter_state(self, AgState::Charge);
                }
            }
            AgState::Charge => {
                if self.charge_ticks == 0 {
                    self.charge_start_x = self.x;
                    self.charge_start_z = self.z;
                    if self.rammed_cd <= 0.0 {
                        self.rammed_cd = AG_RAMMED_COOLDOWN_SECS;
                    }
                }
                self.charge_ticks = self.charge_ticks.saturating_add(1);
                let raw_x = self.x + self.charge_dx * AG_CHARGE_SPEED * dt;
                let raw_z = self.z + self.charge_dz * AG_CHARGE_SPEED * dt;
                let (mut cand_x, mut cand_z) = arena.clamp(raw_x, raw_z);
                let hit_wall = (cand_x - raw_x).abs() > 0.01 || (cand_z - raw_z).abs() > 0.01;

                // Resolve solid cooldown pillars first (`minotaur.lua`: `recentlycharged` skips
                // stun/quake callbacks, NOT `COLLISION.OBSTACLES`), then check ready barrier
                // pillars (`pillar_ruins` 4.15 u / `ruins_cavein_obstacle` 2.80 u) at the resolved
                // position so simultaneous cooldown-pillar + ready-rock contact never leaves AG
                // embedded inside a solid cooldown pillar.
                let (sx, sz) = arena.resolve_ag_cooldown_pillars(
                    cand_x,
                    cand_z,
                    self.charge_dx,
                    self.charge_dz,
                );
                cand_x = sx;
                cand_z = sz;
                let hit_pillar = arena
                    .pillars
                    .iter()
                    .find(|p| {
                        p.barrier
                            && !p.falling
                            && !p.breaking
                            && p.cooldown <= 0.0
                            && dist(cand_x, cand_z, p.x, p.z) <= p.ag_collide_radius()
                    })
                    .map(|p| (p.id, p.permanent, p.x, p.z, p.ag_collide_radius()));
                if let Some((_, true, plx, plz, rad)) = hit_pillar {
                    // Project onto the solid permanent pillar surface so AG never stops sunk inside it.
                    let dx = cand_x - plx;
                    let dz = cand_z - plz;
                    let d2 = dx * dx + dz * dz;
                    let (ux, uz) = if d2 > 1e-12 {
                        let d = d2.sqrt();
                        (dx / d, dz / d)
                    } else {
                        let pdx = self.x - plx;
                        let pdz = self.z - plz;
                        let pd2 = pdx * pdx + pdz * pdz;
                        if pd2 > 1e-12 {
                            let pd = pd2.sqrt();
                            (pdx / pd, pdz / pd)
                        } else {
                            let cl = self.charge_dx.hypot(self.charge_dz);
                            if cl > 1e-6 {
                                (-self.charge_dx / cl, -self.charge_dz / cl)
                            } else {
                                (1.0, 0.0)
                            }
                        }
                    };
                    let (px_out, pz_out) = arena.clamp(plx + ux * rad, plz + uz * rad);
                    cand_x = px_out;
                    cand_z = pz_out;
                }
                self.x = cand_x;
                self.z = cand_z;

                // `chaseandram.lua:124` + `SGminotaur.lua` `runningattack`: calls `combat:TryAttack()`
                // (gated by `atk_cd <= 0.0` and `CalcAttackRange = 4.10u`) ONLY against the current
                // `combat.target`, NOT collateral bystanders (`minotaur.lua` `breakobjects` only
                // smashes `workable`/`smashable` obstacles, never calls `DoAttack` on mobs).
                let hit_target_wilson = self.atk_cd <= 0.0
                    && self.target == AgTarget::Wilson
                    && !wilson_dead
                    && dist(self.x, self.z, px, pz) <= AG_CHARGE_HIT_RADIUS;
                let hit_target_spider = if self.atk_cd <= 0.0 {
                    match self.target {
                        AgTarget::Spider(sid) => spiders
                            .iter()
                            .find(|s| {
                                s.id == sid
                                    && s.hp > 0.0
                                    && s.drop_rem <= 0.0
                                    && dist(self.x, self.z, s.x, s.z) <= AG_CHARGE_HIT_RADIUS
                            })
                            .map(|s| s.id),
                        _ => None,
                    }
                } else {
                    None
                };

                if let Some((pid, is_perm, _plx, _plz, _rad)) = hit_pillar {
                    arena.shatter_pillar(pid);
                    ev.pillar_slammed = true;
                    if is_perm {
                        // minotaur.lua startobstacledrop: 3..4 falling rocks with bounded retries (8)
                        // and independent 0.3..2.3s delays within r <= 20u of (-634.0, 562.1).
                        let count = CAVEIN_MIN_PER_SLAM
                            + rng.range_u32(CAVEIN_MAX_PER_SLAM - CAVEIN_MIN_PER_SLAM + 1);
                        for _ in 0..count {
                            let mut chosen = None;
                            for _ in 0..CAVEIN_SAMPLE_RETRIES {
                                let ang = rng.range_f32(0.0, std::f32::consts::TAU);
                                let r = rng.range_f32(0.0, 1.0).sqrt() * CAVEIN_SPAWN_RADIUS;
                                let rock_x = CAVEIN_CENTER_X + ang.cos() * r;
                                let rock_z = CAVEIN_CENTER_Z + ang.sin() * r;
                                if arena.is_passable(rock_x, rock_z)
                                    && !arena.pillars.iter().any(|p| p.permanent && dist(rock_x, rock_z, p.x, p.z) < CAVEIN_PILLAR_CLEARANCE)
                                {
                                    chosen = Some((rock_x, rock_z));
                                    break;
                                }
                            }
                            if let Some((rx, rz)) = chosen {
                                let delay = rng.range_f32(CAVEIN_DELAY_MIN_SECS, CAVEIN_DELAY_MAX_SECS);
                                arena.schedule_cavein(delay, rx, rz);
                            }
                        }
                        // minotaur.lua:209: permanent pillar slams also fire ms_miniquake.
                        arena.schedule_miniquake_debris(self.x, self.z, rng);
                    }
                    if self.charge_ticks >= AG_CHARGE_STUN_MIN_TICKS {
                        // Exact integer tick total stun from StunPre entry (no 6.0 s cap; empirical max 7.60s).
                        self.stun_target_ticks = self
                            .charge_ticks
                            .saturating_mul(AG_STUN_MULT_TICKS)
                            .max(AG_STUN_MIN_TICKS);
                        self.stun_total_ticks = 0;
                        enter_state(self, AgState::StunPre);
                        self.column_stuns += 1;
                    } else {
                        enter_state(self, AgState::HitRecoil);
                        self.atk_cd = 1.2;
                    }
                } else if hit_target_wilson || hit_target_spider.is_some() {
                    // `SGminotaur.lua` `runningattack`: calls `StartAttack()` on entry and resolves
                    // `DoAttack()` on Frame 1 (`AG_GORE_RUN_HIT_TICK`), checking live target/range there.
                    self.gore_hit_done = false;
                    self.gore_hit_tick = AG_GORE_RUN_HIT_TICK;
                    self.gore_knockback = true;
                    self.atk_cd = AG_MELEE_COOLDOWN_SECS;
                    enter_state(self, AgState::Gore);
                } else {
                    let charge_dist = dist(self.x, self.z, self.charge_start_x, self.charge_start_z);
                    let overshot = target_pos.map_or(false, |(tpx, tpz)| {
                        let d = dist(self.x, self.z, tpx, tpz);
                        d >= AG_CHARGE_GIVEUP_DIST
                            && ((tpx - self.x) * self.charge_dx + (tpz - self.z) * self.charge_dz)
                                / d
                                < AG_CHARGE_GIVEUP_COS
                    });
                    if hit_wall
                        || overshot
                        || charge_dist >= AG_CHARGE_MAX_DIST
                        || self.charge_ticks >= AG_CHARGE_MAX_TICKS
                    {
                        // `SGminotaur.lua` `run_stop`: stops charge, swings on Frame 5 without restarting `atk_cd`.
                        self.gore_hit_done = false;
                        self.gore_hit_tick = AG_GORE_STOP_HIT_TICK;
                        self.gore_knockback = false;
                        enter_state(self, AgState::Gore);
                    }
                }
            }
            AgState::HitRecoil => {
                if self.state_timer >= AG_HIT_RECOIL_SECS {
                    enter_state(self, AgState::Walk);
                }
            }
            AgState::StunPre => {
                self.stun_total_ticks = self.stun_total_ticks.saturating_add(1);
                if self.state_ticks >= AG_STUN_PRE_TICKS {
                    enter_state(self, AgState::StunLoop);
                }
            }
            AgState::StunJumpPre => {
                self.stun_total_ticks = self.stun_total_ticks.saturating_add(1);
                if self.state_ticks >= AG_STUN_JUMP_PRE_TICKS {
                    enter_state(self, AgState::StunLoop);
                }
            }
            AgState::StunLoop => {
                self.stun_total_ticks = self.stun_total_ticks.saturating_add(1);
                if self.stun_total_ticks >= self.stun_target_ticks {
                    enter_state(self, AgState::StunPst);
                }
            }
            AgState::StunPst => {
                if self.state_ticks >= AG_STUN_PST_TICKS {
                    self.atk_cd = 0.6;
                    // minotaur.lua:481-484 + minotaurbrain.lua:70-102: ChaseAndRam becomes
                    // RUNNING during stun_pst while shouldjumpattack is blocked by "busy",
                    // so idle immediately preempts into PawLoop when ram-eligible.
                    let preempt_ram = target_pos.is_some()
                        && !(self.has_rammed && gd <= AG_HASRAMMED_MELEE_DIST)
                        && self.rammed_cd <= 0.0
                        && !self.close_to_pillar(arena);
                    if preempt_ram {
                        self.rot_rad = (tz - self.z).atan2(tx - self.x);
                        enter_state(self, AgState::PawLoop);
                    } else {
                        enter_state(self, AgState::Walk);
                    }
                }
            }
            AgState::JumpAtkPre => {
                if !self.leap_locked {
                    self.rot_rad = (tz - self.z).atan2(tx - self.x);
                    if self.state_ticks >= AG_LEAP_LOCK_TICKS {
                        self.leap_locked = true;
                        let l = gd.max(0.1);
                        let ux = (tx - self.x) / l;
                        let uz = (tz - self.z) / l;
                        let (ltx, ltz) = arena.clamp(
                            tx + ux * AG_LEAP_OVERSHOOT,
                            tz + uz * AG_LEAP_OVERSHOOT,
                        );
                        self.leap_tx = ltx;
                        self.leap_tz = ltz;
                    }
                }
                if self.state_ticks >= AG_LEAP_LAUNCH_TICKS {
                    self.leap_start_x = self.x;
                    self.leap_start_z = self.z;
                    self.leap_cd = AG_LEAP_COOLDOWN_SECS;
                    enter_state(self, AgState::JumpAtkLoop);
                }
            }
            AgState::JumpAtkLoop => {
                if self.state_ticks == 1 {
                    self.leap_start_x = self.x;
                    self.leap_start_z = self.z;
                }
                if self.state_ticks < AG_LEAP_AIR_TICKS {
                    let frac = (self.state_ticks as f32) / (AG_LEAP_AIR_TICKS as f32);
                    let (nx, nz) = arena.clamp(
                        self.leap_start_x + (self.leap_tx - self.leap_start_x) * frac,
                        self.leap_start_z + (self.leap_tz - self.leap_start_z) * frac,
                    );
                    self.x = nx;
                    self.z = nz;
                }
                if self.state_ticks >= AG_LEAP_AIR_TICKS {
                    self.x = self.leap_tx;
                    self.z = self.leap_tz;
                    self.ring2_active = true;
                    self.ring2_elapsed_ticks = 0;
                    self.ring2_hit_done = false;
                    self.ring2_hit_spiders.clear();
                    ev.leap_landed = true;
                    // Phase 2 `minotaur_blood_big` puddles spawn continuously on a timer around AG
                    // (see `lib.rs` step 6), not unconditionally on every leap landing.
                    let mut hit_any = false;
                    if !wilson_dead && dist(self.x, self.z, px, pz) <= AG_LEAP_RING1_RADIUS {
                        hit_any = true;
                        ev.leap_hit_player = true;
                        self.ring2_hit_done = true; // Do not double-hit the same leap across Ring 1 + Ring 2
                        ev.player_raw_dmg += AG_LEAP_RAW_DAMAGE;
                        self.hits_dealt += 1;
                        let d = dist(self.x, self.z, px, pz).max(0.1);
                        ev.player_knockback = Some(((px - self.x) / d * 2.0, (pz - self.z) / d * 2.0));
                    }
                    for sp in spiders {
                        if sp.hp > 0.0
                            && sp.drop_rem <= 0.0
                            && dist(self.x, self.z, sp.x, sp.z) <= AG_LEAP_RING1_RADIUS
                        {
                            hit_any = true;
                            self.ring2_hit_spiders.push(sp.id);
                            ev.spider_hits.push((sp.id, AG_LEAP_RAW_DAMAGE));
                            self.hits_dealt += 1;
                        }
                    }
                    if hit_any {
                        enter_state(self, AgState::JumpAtkPst);
                    } else {
                        self.stun_target_ticks = AG_LEAP_LAND_STUN_TICKS;
                        self.stun_total_ticks = 0;
                        enter_state(self, AgState::StunJumpPre);
                        self.leap_stuns += 1;
                    }
                    self.leap_locked = false;
                }
            }
            AgState::JumpAtkPst => {
                if self.state_ticks >= AG_JUMP_ATK_PST_TICKS {
                    // SGminotaur leap_attack_pst transitions into taunt on animover.
                    enter_state(self, AgState::Taunt);
                }
            }
            AgState::Taunt => {
                if self.state_ticks >= AG_TAUNT_TICKS {
                    enter_state(self, AgState::Walk);
                    self.atk_cd = 1.2;
                }
            }
            AgState::Dead => {}
        }

        if dt > 0.0 {
            self.vx = (self.x - prev_x) / dt;
            self.vz = (self.z - prev_z) / dt;
        }
        ev
    }
}
