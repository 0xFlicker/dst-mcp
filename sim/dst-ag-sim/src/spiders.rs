//! Dangling Depth Dweller (`spider_dropper`) AI (`prefabs/spider.lua`, `SGspider.lua`,
//! `prefabs/dropperweb.lua`).
//!
//! Key DST mechanics reproduced clean-room:
//! - 400 HP, 20 damage, 4..6 s attack period, 6 u warrior leap (`Frame 8..20` @ 20 u/s,
//!   `Frame 19` impact within 3 u + target physics radius), 5 u/s run speed, -40/min sanity aura.
//! - Passively targets Wilson (`character`, within 10 u) and ignores `"monster"` (Ancient Guardian).
//! - Retaliates against any attacker (`OnAttacked -> SetTarget + ShareTarget(30u)`), enabling
//!   the live `run-06` distraction mechanic when AG charges/leaps/hits spiders!

use crate::arena::{dist, Arena};
use crate::config::*;
use crate::rng::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SpiderTarget {
    None = 0,
    Wilson = 1,
    Ag = 2,
}

#[derive(Clone, Debug, Default)]
pub struct SpiderTickEvents {
    pub dmg_wilson: f32,
    pub dmg_ag: f32,
}

#[derive(Clone, Debug)]
pub struct Spider {
    pub id: u32,
    pub x: f32,
    pub z: f32,
    pub rot_rad: f32,
    pub hp: f32,
    pub target: SpiderTarget,
    /// Victim snapshotted at attack entry (`SGspider.lua`: `statemem.target`) so mid-swing
    /// target switches never redirect an in-flight melee or leap attack.
    pub atk_target: SpiderTarget,
    /// Per-spider attack period sampled once at spawn (`spider.lua`: `4 + math.random() * 2`).
    pub atk_period: f32,
    pub drop_rem: f32,
    pub attacking: bool,
    pub is_leap: bool,
    pub atk_ticks: u32,
    pub leap_dx: f32,
    pub leap_dz: f32,
    pub hit_done: bool,
    pub cooldown: f32,
    /// `health.lua` fire proximity tracking (`fire_timestart = 1.0s`, `FIRE_TIMEOUT = 0.5s`).
    pub fire_taking_damage: bool,
    pub fire_exposure_secs: f32,
    pub fire_cooldown_secs: f32,
}

fn resolve_spider_pos(
    arena: &Arena,
    raw_x: f32,
    raw_z: f32,
    old_x: f32,
    old_z: f32,
    ag_x: f32,
    ag_z: f32,
    ag_dead: bool,
) -> (f32, f32) {
    let (mut nx, mut nz) = arena.resolve_player_pos(raw_x, raw_z);
    if !ag_dead {
        let min_d = AG_PHYSICS_RADIUS + SPIDER_DROPPER_PHYSICS_RADIUS;
        let d_new = dist(nx, nz, ag_x, ag_z);
        let d_old = dist(old_x, old_z, ag_x, ag_z);
        if d_new < min_d && d_new < d_old {
            let (ux, uz) = if d_new > 1e-4 {
                ((nx - ag_x) / d_new, (nz - ag_z) / d_new)
            } else {
                let dx = old_x - ag_x;
                let dz = old_z - ag_z;
                let dl = (dx * dx + dz * dz).sqrt();
                if dl > 1e-4 {
                    (dx / dl, dz / dl)
                } else {
                    (1.0, 0.0)
                }
            };
            let slid = arena.resolve_player_pos(
                ag_x + ux * (min_d + 0.01),
                ag_z + uz * (min_d + 0.01),
            );
            nx = slid.0;
            nz = slid.1;
        }
    }
    (nx, nz)
}

impl Spider {
    pub fn spawn(id: u32, x: f32, z: f32, initial_target: SpiderTarget, rng: &mut Rng) -> Self {
        let atk_period = rng.range_f32(SPIDER_DROPPER_ATK_PERIOD_MIN, SPIDER_DROPPER_ATK_PERIOD_MAX);
        Self::spawn_with_period(id, x, z, initial_target, atk_period)
    }

    pub fn spawn_with_period(
        id: u32,
        x: f32,
        z: f32,
        initial_target: SpiderTarget,
        atk_period: f32,
    ) -> Self {
        Self {
            id,
            x,
            z,
            rot_rad: 0.0,
            hp: SPIDER_DROPPER_MAX_HP,
            target: initial_target,
            atk_target: SpiderTarget::None,
            atk_period: atk_period.clamp(SPIDER_DROPPER_ATK_PERIOD_MIN, SPIDER_DROPPER_ATK_PERIOD_MAX),
            drop_rem: SPIDER_DROPPER_DROP_SECS,
            attacking: false,
            is_leap: false,
            atk_ticks: 0,
            leap_dx: 0.0,
            leap_dz: 0.0,
            hit_done: false,
            cooldown: 0.5,
            fire_taking_damage: false,
            fire_exposure_secs: 0.0,
            fire_cooldown_secs: 0.0,
        }
    }

    pub fn anim_name(&self) -> &'static str {
        if self.drop_rem > 0.0 {
            "dropper_enter"
        } else if self.attacking {
            if !self.is_leap {
                "atk"
            } else if self.atk_ticks <= SPIDER_DROPPER_LEAP_END_TICK {
                "warrior_atk"
            } else {
                "taunt"
            }
        } else {
            "run_loop"
        }
    }

    /// Apply damage to this spider. Returns `true` if killed.
    pub fn take_damage(&mut self, dmg: f32, attacker: SpiderTarget) -> bool {
        if self.hp <= 0.0 || dmg <= 0.0 {
            return self.hp <= 0.0;
        }
        self.hp = (self.hp - dmg).max(0.0);
        if self.hp <= 0.0 {
            return true;
        }
        if attacker != SpiderTarget::None {
            self.target = attacker;
        }
        false
    }

    /// Apply `PROPAGATOR_DT = 0.5s` fire proximity pulses from burning AG (`<3.0u`) and burning
    /// `flower_cave` plants (`<2.0u`) to a landed spider (`propagator.lua:219-233`, `health.lua:189-254`).
    pub fn apply_fire_pulses(
        &mut self,
        dt: f32,
        ag_fire_pulse: Option<(f32, f32)>,
        flower_fire_pulses: &[(f32, f32)],
    ) {
        if self.hp <= 0.0 || self.drop_rem > 0.0 {
            return;
        }
        if self.fire_taking_damage {
            self.fire_exposure_secs += dt;
            self.fire_cooldown_secs += dt;
        }
        let mut pulse_dmg = 0.0f32;
        if let Some((fx, fz)) = ag_fire_pulse {
            if dist(self.x, self.z, fx, fz) < AG_FIRE_DAMAGE_RANGE {
                pulse_dmg += AG_FIRE_PLAYER_DPS * PROPAGATOR_DT_SECS;
            }
        }
        for &(fx, fz) in flower_fire_pulses {
            if dist(self.x, self.z, fx, fz) < FLOWER_CAVE_FIRE_DAMAGE_RANGE {
                pulse_dmg += FLOWER_CAVE_HEAT_OUTPUT * PROPAGATOR_DT_SECS;
            }
        }
        if pulse_dmg > 0.0 {
            if !self.fire_taking_damage || self.fire_cooldown_secs > PLAYER_FIRE_DECAY_SECS + 1e-4 {
                self.fire_taking_damage = true;
                self.fire_exposure_secs = 0.0;
            }
            self.fire_cooldown_secs = 0.0;
            if self.fire_exposure_secs > PLAYER_FIRE_TIMESTART_SECS + 1e-4 {
                self.hp = (self.hp - pulse_dmg).max(0.0);
            }
        } else if self.fire_taking_damage && self.fire_cooldown_secs > PLAYER_FIRE_DECAY_SECS + 1e-4
        {
            self.fire_taking_damage = false;
            self.fire_exposure_secs = 0.0;
            self.fire_cooldown_secs = 0.0;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn tick(
        &mut self,
        dt: f32,
        px: f32,
        pz: f32,
        wilson_dead: bool,
        ag_x: f32,
        ag_z: f32,
        ag_dead: bool,
        arena: &Arena,
    ) -> SpiderTickEvents {
        let mut ev = SpiderTickEvents::default();
        if self.hp <= 0.0 {
            return ev;
        }
        self.cooldown = (self.cooldown - dt).max(0.0);
        if self.drop_rem > 0.0 {
            self.drop_rem = (self.drop_rem - dt).max(0.0);
            return ev;
        }
        if (self.target == SpiderTarget::Wilson && wilson_dead)
            || (self.target == SpiderTarget::Ag && ag_dead)
        {
            self.target = SpiderTarget::None;
        }
        // Passive WarriorRetarget: aggro Wilson within 10u; never passively aggro `"monster"` AG.
        if self.target == SpiderTarget::None
            && !wilson_dead
            && dist(self.x, self.z, px, pz) <= SPIDER_DROPPER_TARGET_DIST
        {
            self.target = SpiderTarget::Wilson;
        }

        if self.attacking {
            self.atk_ticks = self.atk_ticks.saturating_add(1);
            if self.is_leap
                && (SPIDER_DROPPER_LEAP_START_TICK..=SPIDER_DROPPER_LEAP_END_TICK)
                    .contains(&self.atk_ticks)
            {
                let (nx, nz) = resolve_spider_pos(
                    arena,
                    self.x + self.leap_dx * SPIDER_DROPPER_LEAP_SPEED * dt,
                    self.z + self.leap_dz * SPIDER_DROPPER_LEAP_SPEED * dt,
                    self.x,
                    self.z,
                    ag_x,
                    ag_z,
                    ag_dead,
                );
                self.x = nx;
                self.z = nz;
            }
            let impact_tick = if self.is_leap {
                SPIDER_DROPPER_IMPACT_TICK
            } else {
                SPIDER_DROPPER_MELEE_IMPACT_TICK
            };
            let dur_ticks = if self.is_leap {
                SPIDER_DROPPER_ATK_DUR_TICKS
            } else {
                SPIDER_DROPPER_MELEE_DUR_TICKS
            };
            if !self.hit_done && self.atk_ticks >= impact_tick {
                self.hit_done = true;
                // Resolve strictly against snapshotted `atk_target` (`SGspider.lua` `statemem.target`)
                // using `combat.lua` `CalcHitRangeSq` = hitrange + victim:GetPhysicsRadius(0).
                match self.atk_target {
                    SpiderTarget::Wilson if !wilson_dead => {
                        if dist(self.x, self.z, px, pz)
                            <= SPIDER_DROPPER_HIT_RANGE + WILSON_PHYSICS_RADIUS
                        {
                            ev.dmg_wilson = SPIDER_DROPPER_DAMAGE;
                        }
                    }
                    SpiderTarget::Ag if !ag_dead => {
                        if dist(self.x, self.z, ag_x, ag_z)
                            <= SPIDER_DROPPER_HIT_RANGE + AG_PHYSICS_RADIUS
                        {
                            ev.dmg_ag = SPIDER_DROPPER_DAMAGE;
                        }
                    }
                    _ => {}
                }
            }
            if self.atk_ticks >= dur_ticks {
                self.attacking = false;
                self.is_leap = false;
                self.atk_target = SpiderTarget::None;
                self.atk_ticks = 0;
                self.hit_done = false;
            }
            return ev;
        }

        let (tx, tz, extra_r) = match self.target {
            SpiderTarget::Wilson if !wilson_dead => (px, pz, WILSON_PHYSICS_RADIUS),
            SpiderTarget::Ag if !ag_dead => (ag_x, ag_z, AG_PHYSICS_RADIUS),
            _ => return ev,
        };
        let d = dist(self.x, self.z, tx, tz);
        // `combat.lua` `CalcAttackRangeSq` = attackrange + victim:GetPhysicsRadius(0).
        let atk_reach = SPIDER_DROPPER_ATK_RANGE + extra_r;
        if d <= atk_reach && self.cooldown <= 0.0 {
            let l = d.max(0.1);
            self.leap_dx = (tx - self.x) / l;
            self.leap_dz = (tz - self.z) / l;
            self.rot_rad = self.leap_dz.atan2(self.leap_dx);
            // `SGspider.lua:49-56`: `not inst:IsNear(target, SPIDER_WARRIOR_MELEE_RANGE)` -> leap; else stationary melee.
            self.is_leap = d >= SPIDER_DROPPER_MELEE_RANGE;
            self.atk_target = self.target;
            self.attacking = true;
            self.atk_ticks = 0;
            self.hit_done = false;
            // `combat.lua` `StartAttack`: cooldown begins on attack entry using spawn-sampled period.
            self.cooldown = self.atk_period;
            return ev;
        }
        if d > SPIDER_DROPPER_PHYSICS_RADIUS + extra_r + 0.15 {
            let ux = (tx - self.x) / d;
            let uz = (tz - self.z) / d;
            self.rot_rad = uz.atan2(ux);
            let (nx, nz) = resolve_spider_pos(
                arena,
                self.x + ux * SPIDER_DROPPER_RUN_SPEED * dt,
                self.z + uz * SPIDER_DROPPER_RUN_SPEED * dt,
                self.x,
                self.z,
                ag_x,
                ag_z,
                ag_dead,
            );
            self.x = nx;
            self.z = nz;
        }
        ev
    }
}

/// Mirror `spider.lua` `OnAttacked -> ShareTarget(attacker, 30, ...)` (`combat.lua:188-238`):
/// `SuggestTarget` only assigns `attacker` to other living spiders whose target is currently `None`.
pub fn share_target(
    spiders: &mut [Spider],
    src_id: u32,
    src_x: f32,
    src_z: f32,
    attacker: SpiderTarget,
) {
    if attacker == SpiderTarget::None {
        return;
    }
    for sp in spiders.iter_mut() {
        if sp.id != src_id
            && sp.hp > 0.0
            && sp.target == SpiderTarget::None
            && dist(sp.x, sp.z, src_x, src_z) <= SPIDER_SHARE_TARGET_DIST
        {
            sp.target = attacker;
        }
    }
}
