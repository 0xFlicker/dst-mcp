//! Ancient Guardian (`minotaur`) Phase 1 & Phase 2 stategraph:
//! walk, melee bite/gore, `paw_loop` -> straight-line `atk` charge, pillar collision +
//! scaled stun + falling ceiling cave-ins, Phase 2 `jump_atk_pre` (exact 1.00 s target
//! lock + 2.0 u overshoot) -> 2-ring GroundPound (`4.0 u` / `5.35 u`), and
//! `bigshadowtentacle` spawns.

use crate::arena::{dist, Arena};
use crate::config::*;
use crate::rng::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AgState {
    Idle,
    Walk,
    Bite,
    PawLoop,
    Charge,
    HitRecoil,
    StunPre,
    StunJumpPre,
    StunLoop,
    StunPst,
    JumpAtkPre,
    JumpAtkLoop,
    Dead,
}

impl AgState {
    pub fn anim_name(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Walk => "walk_loop",
            Self::Bite => "bite",
            Self::PawLoop => "paw_loop",
            Self::Charge => "atk",
            Self::HitRecoil => "hit",
            Self::StunPre => "stun_pre",
            Self::StunJumpPre => "stun_jump_pre",
            Self::StunLoop => "stun_loop",
            Self::StunPst => "stun_pst",
            Self::JumpAtkPre => "jump_atk_pre",
            Self::JumpAtkLoop => "jump_atk_loop",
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
            Self::Bite => 4,
            Self::StunPre | Self::StunJumpPre => 5,
            Self::StunLoop => 6,
            Self::StunPst => 7,
            Self::JumpAtkPre => 8,
            Self::JumpAtkLoop => 9,
            Self::Dead => 10,
        }
    }

    pub fn is_stunned(self) -> bool {
        matches!(self, Self::StunPre | Self::StunJumpPre | Self::StunLoop)
    }

    pub fn is_attack_active(self) -> bool {
        matches!(self, Self::Bite | Self::Charge | Self::JumpAtkLoop)
    }
}

#[derive(Clone, Debug, Default)]
pub struct AgTickEvents {
    pub player_raw_dmg: f32,
    pub player_knockback: Option<(f32, f32)>,
    pub pillar_slammed: bool,
    pub leap_landed: bool,
    pub leap_hit_player: bool,
    pub entered_phase2: bool,
    pub spawn_tentacle_at: Option<(f32, f32)>,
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

    // Combat timers
    pub atk_cd: f32,
    pub leap_cd: f32,
    pub melee_hit_done: bool,
    pub charge_dx: f32,
    pub charge_dz: f32,
    pub charge_dur: f32,
    pub stun_target: f32,

    // Phase 2 Leap + 2-ring GroundPound (exact integer tick deadlines avoid f32 accumulation drift).
    pub leap_locked: bool,
    pub leap_tx: f32,
    pub leap_tz: f32,
    pub ring2_active_timer: f32,
    pub ring2_elapsed_ticks: u32,
    pub ring2_active: bool,
    pub ring2_hit_done: bool,

    // Counters (telemetry/truth gates)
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
            atk_cd: 0.5,
            leap_cd: 0.0,
            melee_hit_done: false,
            charge_dx: 0.0,
            charge_dz: 0.0,
            charge_dur: 0.0,
            stun_target: 0.0,
            leap_locked: false,
            leap_tx: x,
            leap_tz: z,
            ring2_active_timer: 0.0,
            ring2_elapsed_ticks: 0,
            ring2_active: false,
            ring2_hit_done: false,
            column_stuns: 0,
            leap_stuns: 0,
            hits_dealt: 0,
            total_damage_taken: 0.0,
        }
    }

    pub fn anim_frame(&self) -> u32 {
        (self.state_timer * 30.0) as u32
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

    /// Advance Ancient Guardian stategraph for one 30 Hz tick.
    pub fn tick(
        &mut self,
        dt: f32,
        px: f32,
        pz: f32,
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
        self.atk_cd = (self.atk_cd - dt).max(0.0);
        self.leap_cd = (self.leap_cd - dt).max(0.0);
        let prev_x = self.x;
        let prev_z = self.z;
        let gd = dist(self.x, self.z, px, pz);

        // Persistent GroundPound Ring 2 (inclusive ticks 8..=12 after landing @ 30 Hz = 0.267..0.400 s).
        if self.ring2_active {
            const RING2_START_TICK: u32 = 8; // ceil(0.25 * 30) = 8 ticks
            const RING2_END_TICK: u32 = 12; // round(0.40 * 30) = 12 ticks
            self.ring2_elapsed_ticks = self.ring2_elapsed_ticks.saturating_add(1);
            let t = self.ring2_elapsed_ticks;
            self.ring2_active_timer = (RING2_END_TICK.saturating_sub(t) as f32) * DT;
            if !self.ring2_hit_done && (RING2_START_TICK..=RING2_END_TICK).contains(&t) && gd <= AG_LEAP_RING2_RADIUS {
                self.ring2_hit_done = true;
                ev.player_raw_dmg += AG_LEAP_RAW_DAMAGE;
                self.hits_dealt += 1;
                let l = gd.max(0.1);
                ev.player_knockback = Some(((px - self.x) / l * 1.5, (pz - self.z) / l * 1.5));
            }
            if t >= RING2_END_TICK {
                self.ring2_active = false;
                self.ring2_active_timer = 0.0;
            }
        }

        let enter_state = |ag: &mut AncientGuardian, st: AgState| {
            ag.state = st;
            ag.state_ticks = 0;
            ag.state_timer = 0.0;
        };

        match self.state {
            AgState::Idle => {
                enter_state(self, AgState::Walk);
            }
            AgState::Walk => {
                self.rot_rad = (pz - self.z).atan2(px - self.x);
                if self.phase2
                    && self.leap_cd <= 0.0
                    && gd >= AG_LEAP_MIN_DIST
                    && gd <= AG_LEAP_MAX_DIST
                {
                    enter_state(self, AgState::JumpAtkPre);
                    self.leap_locked = false;
                } else if gd <= AG_MELEE_TRIGGER_DIST && self.atk_cd <= 0.0 {
                    enter_state(self, AgState::Bite);
                    self.melee_hit_done = false;
                } else if gd >= AG_CHARGE_MIN_TRIGGER_DIST && self.atk_cd <= 0.0 {
                    enter_state(self, AgState::PawLoop);
                } else if gd > 2.6 {
                    let ux = (px - self.x) / gd;
                    let uz = (pz - self.z) / gd;
                    let (nx, nz) = arena.resolve_ag_walk_pos(
                        self.x + ux * AG_WALK_SPEED * dt,
                        self.z + uz * AG_WALK_SPEED * dt,
                    );
                    self.x = nx;
                    self.z = nz;
                }
            }
            AgState::Bite => {
                if !self.melee_hit_done && self.state_ticks >= 16 {
                    self.melee_hit_done = true;
                    if gd <= AG_MELEE_HIT_RADIUS {
                        ev.player_raw_dmg += AG_MELEE_RAW_DAMAGE;
                        self.hits_dealt += 1;
                    }
                }
                if self.state_ticks >= 26 {
                    enter_state(self, AgState::Walk);
                    self.atk_cd = AG_MELEE_COOLDOWN_SECS;
                }
            }
            AgState::PawLoop => {
                // Tracks heading during paw_loop before committing straight-line charge.
                self.rot_rad = (pz - self.z).atan2(px - self.x);
                if self.state_ticks >= 44 {
                    let l = gd.max(0.1);
                    self.charge_dx = (px - self.x) / l;
                    self.charge_dz = (pz - self.z) / l;
                    self.rot_rad = self.charge_dz.atan2(self.charge_dx);
                    self.charge_dur = 0.0;
                    enter_state(self, AgState::Charge);
                }
            }
            AgState::Charge => {
                self.charge_dur += dt;
                let (nx, nz) = arena.clamp(
                    self.x + self.charge_dx * AG_CHARGE_SPEED * dt,
                    self.z + self.charge_dz * AG_CHARGE_SPEED * dt,
                );
                let hit_wall = (nx - (self.x + self.charge_dx * AG_CHARGE_SPEED * dt)).abs() > 0.01
                    || (nz - (self.z + self.charge_dz * AG_CHARGE_SPEED * dt)).abs() > 0.01;
                self.x = nx;
                self.z = nz;

                // Check pillar collision (`pillar_ruins` 3.6 u / `ruins_cavein_obstacle` 2.75 u).
                let hit_pillar = arena.pillars.iter().find(|p| {
                    p.barrier
                        && !p.falling
                        && !p.breaking
                        && p.cooldown <= 0.0
                        && dist(self.x, self.z, p.x, p.z) <= p.ag_collide_radius()
                }).map(|p| (p.id, p.permanent, p.x, p.z));

                if let Some((pid, is_perm, _plx, _plz)) = hit_pillar {
                    arena.shatter_pillar(pid);
                    ev.pillar_slammed = true;
                    if is_perm {
                        // Permanent pillar quake spawns falling ceiling debris near Wilson / arena.
                        let rock_x = px + rng.range_f32(-2.2, 2.2);
                        let rock_z = pz + rng.range_f32(-2.2, 2.2);
                        arena.spawn_cavein(rock_x, rock_z);
                    }
                    if self.charge_dur >= AG_CHARGE_STUN_MIN_DUR {
                        self.stun_target = (self.charge_dur * AG_STUN_SCALE)
                            .clamp(AG_STUN_MIN_SECS, AG_STUN_MAX_SECS);
                        enter_state(self, AgState::StunPre);
                        self.column_stuns += 1;
                    } else {
                        enter_state(self, AgState::HitRecoil);
                        self.atk_cd = 1.2;
                    }
                } else if dist(self.x, self.z, px, pz) <= AG_CHARGE_HIT_RADIUS {
                    ev.player_raw_dmg += AG_CHARGE_RAW_DAMAGE;
                    ev.player_knockback = Some((
                        self.charge_dx * AG_CHARGE_KNOCKBACK,
                        self.charge_dz * AG_CHARGE_KNOCKBACK,
                    ));
                    self.hits_dealt += 1;
                    enter_state(self, AgState::Walk);
                    self.atk_cd = 1.5;
                } else if hit_wall || self.charge_dur >= AG_CHARGE_MAX_DUR_SECS {
                    enter_state(self, AgState::Walk);
                    self.atk_cd = 1.0;
                }
            }
            AgState::HitRecoil => {
                if self.state_timer >= AG_HIT_RECOIL_SECS {
                    enter_state(self, AgState::Walk);
                }
            }
            AgState::StunPre => {
                if self.state_ticks >= 6 {
                    enter_state(self, AgState::StunLoop);
                }
            }
            AgState::StunJumpPre => {
                if self.state_ticks >= 6 {
                    enter_state(self, AgState::StunLoop);
                }
            }
            AgState::StunLoop => {
                if self.state_timer >= self.stun_target {
                    enter_state(self, AgState::StunPst);
                }
            }
            AgState::StunPst => {
                if self.state_ticks >= 41 {
                    enter_state(self, AgState::Walk);
                    self.atk_cd = 0.6;
                }
            }
            AgState::JumpAtkPre => {
                // Exact integer tick deadlines: lock at tick 30 (1.00 s), launch at tick 45 (1.50 s).
                const LEAP_LOCK_TICK: u32 = 30;
                const LEAP_LAUNCH_TICK: u32 = 45;
                if !self.leap_locked {
                    self.rot_rad = (pz - self.z).atan2(px - self.x);
                    if self.state_ticks >= LEAP_LOCK_TICK {
                        self.leap_locked = true;
                        let l = gd.max(0.1);
                        let ux = (px - self.x) / l;
                        let uz = (pz - self.z) / l;
                        let (ltx, ltz) = arena.clamp(
                            px + ux * AG_LEAP_OVERSHOOT,
                            pz + uz * AG_LEAP_OVERSHOOT,
                        );
                        self.leap_tx = ltx;
                        self.leap_tz = ltz;
                    }
                }
                if self.state_ticks >= LEAP_LAUNCH_TICK {
                    enter_state(self, AgState::JumpAtkLoop);
                }
            }
            AgState::JumpAtkLoop => {
                // Exact integer tick deadline: land at tick 14 (14/30 = 0.467 s).
                const LEAP_AIR_TICKS: u32 = 14;
                if self.state_ticks >= LEAP_AIR_TICKS {
                    self.x = self.leap_tx;
                    self.z = self.leap_tz;
                    self.leap_cd = AG_LEAP_COOLDOWN_SECS;
                    self.ring2_active = true;
                    self.ring2_elapsed_ticks = 0;
                    self.ring2_active_timer = 12.0 * DT;
                    self.ring2_hit_done = false;
                    ev.leap_landed = true;
                    // Phase 2 landings spawn a `minotaur_blood_big` -> `bigshadowtentacle` hazard nearby.
                    let off_ang = rng.range_f32(0.0, std::f32::consts::TAU);
                    let off_r = rng.range_f32(1.5, 4.0);
                    let (tx, tz) = arena.clamp(self.x + off_ang.cos() * off_r, self.z + off_ang.sin() * off_r);
                    ev.spawn_tentacle_at = Some((tx, tz));

                    if dist(self.x, self.z, px, pz) <= AG_LEAP_RING1_RADIUS {
                        ev.leap_hit_player = true;
                        self.ring2_hit_done = true; // Do not double-hit the same leap across Ring 1 + Ring 2
                        ev.player_raw_dmg += AG_LEAP_RAW_DAMAGE;
                        self.hits_dealt += 1;
                        let d = dist(self.x, self.z, px, pz).max(0.1);
                        ev.player_knockback = Some(((px - self.x) / d * 2.0, (pz - self.z) / d * 2.0));
                        enter_state(self, AgState::Walk);
                        self.atk_cd = 1.2;
                    } else {
                        self.stun_target = AG_LEAP_LAND_STUN_SECS;
                        enter_state(self, AgState::StunJumpPre);
                        self.leap_stuns += 1;
                    }
                    self.leap_locked = false;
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
