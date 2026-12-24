//! Sanity nightmare creatures (`crawlinghorror`, `terrorbeak`, `ruinsnightmare`)
//! with exact `SGshadowcreature` `animqueueover` hit-teleport timing, plus Phase 2
//! `bigshadowtentacle` / `minotaur_blood_big` hazards.

use crate::arena::{dist, Arena};
use crate::config::*;
use crate::rng::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShadowKind {
    CrawlingHorror,
    Terrorbeak,
    RuinsNightmare,
}

impl ShadowKind {
    pub fn prefab(self) -> &'static str {
        match self {
            Self::CrawlingHorror => "crawlinghorror",
            Self::Terrorbeak => "terrorbeak",
            Self::RuinsNightmare => "ruinsnightmare",
        }
    }

    pub fn max_hp(self) -> f32 {
        match self {
            Self::CrawlingHorror => CRAWLER_MAX_HP,
            Self::Terrorbeak => BEAK_MAX_HP,
            Self::RuinsNightmare => RUINS_NIGHTMARE_MAX_HP,
        }
    }

    pub fn speed(self) -> f32 {
        match self {
            Self::CrawlingHorror => CRAWLER_SPEED,
            Self::Terrorbeak => BEAK_SPEED,
            Self::RuinsNightmare => RUINS_NIGHTMARE_SPEED,
        }
    }

    pub fn raw_damage(self) -> f32 {
        match self {
            Self::CrawlingHorror => CRAWLER_RAW_DAMAGE,
            Self::Terrorbeak => BEAK_RAW_DAMAGE,
            Self::RuinsNightmare => RUINS_NIGHTMARE_RAW_DAMAGE,
        }
    }

    pub fn sanity_gain(self) -> f32 {
        match self {
            Self::CrawlingHorror => CRAWLER_SANITY_GAIN,
            Self::Terrorbeak => BEAK_SANITY_GAIN,
            Self::RuinsNightmare => RUINS_NIGHTMARE_SANITY_GAIN,
        }
    }

    pub fn atk_cooldown(self) -> f32 {
        match self {
            Self::CrawlingHorror => CRAWLER_ATK_COOLDOWN,
            Self::Terrorbeak => BEAK_ATK_COOLDOWN,
            Self::RuinsNightmare => BEAK_ATK_COOLDOWN,
        }
    }

    pub fn animqueueover_secs(self) -> f32 {
        match self {
            Self::CrawlingHorror => CRAWLER_ATK_DUR_SECS,
            Self::Terrorbeak => BEAK_ATK_DUR_SECS,
            Self::RuinsNightmare => SHADOW_ANIMQUEUEOVER_SECS,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Shadow {
    pub id: u32,
    pub kind: ShadowKind,
    pub x: f32,
    pub z: f32,
    pub rot_rad: f32,
    pub hp: f32,
    /// True while inside `State "attack"` (held until `animqueueover` ~1.10 s).
    /// Suppresses hit-teleport so swings only teleport on pre-hit or post-`animqueueover`.
    pub attacking: bool,
    pub atk_elapsed: f32,
    pub atk_impact_done: bool,
    pub cooldown: f32,
    pub teleports: u32,
    pub horn_windup: bool,
    pub dash_rem: f32,
    pub dash_dx: f32,
    pub dash_dz: f32,
    /// Bounded retaliation & sane-target disengagement (`shadowcreature.lua` keeptargetfn):
    /// `aggro_engaged` mirrors `combat.target == wilson`; `provoked_rem` (6.0s from hit);
    /// `deaggro_started` / `deaggro_rem` (2.5s after leaving insanity).
    pub aggro_engaged: bool,
    pub provoked_rem: f32,
    pub deaggro_started: bool,
    pub deaggro_rem: f32,
}

impl Shadow {
    pub fn spawn(id: u32, kind: ShadowKind, x: f32, z: f32) -> Self {
        Self {
            id,
            kind,
            x,
            z,
            rot_rad: 0.0,
            hp: kind.max_hp(),
            attacking: false,
            atk_elapsed: 0.0,
            atk_impact_done: false,
            cooldown: 0.4,
            teleports: 0,
            horn_windup: false,
            dash_rem: 0.0,
            dash_dx: 0.0,
            dash_dz: 0.0,
            aggro_engaged: false,
            provoked_rem: 0.0,
            deaggro_started: false,
            deaggro_rem: 0.0,
        }
    }

    pub fn anim_name(&self) -> &'static str {
        if self.horn_windup {
            "atk_walk_pre"
        } else if self.dash_rem > 0.0 {
            "atk"
        } else if self.attacking {
            if self.atk_elapsed < SHADOW_ATK_IMPACT_SECS {
                "atk_pre"
            } else {
                "atk"
            }
        } else {
            "walk_loop"
        }
    }

    pub fn anim_frame(&self) -> u32 {
        if self.attacking || self.horn_windup {
            (self.atk_elapsed * 30.0) as u32
        } else {
            0
        }
    }

    /// Apply player melee hit.
    /// Returns `(killed, teleported, sanity_gain)`.
    pub fn take_hit(
        &mut self,
        dmg: f32,
        px: f32,
        pz: f32,
        arena: &Arena,
        rng: &mut Rng,
    ) -> (bool, bool, f32) {
        self.hp -= dmg;
        self.aggro_engaged = true;
        self.provoked_rem = SHADOW_PROVOKED_SECS;
        if self.hp <= 0.0 {
            return (true, false, self.kind.sanity_gain());
        }
        // Exact `SGshadowcreature` rule: hit teleports EXCEPT while `StateTag("attack")`
        // is held until `animqueueover` (Crawler 0.87 s, Terrorbeak 0.73 s, RuinsNightmare 1.10 s).
        let suppressed_by_attack_tag =
            self.attacking && self.atk_elapsed < self.kind.animqueueover_secs();
        if !suppressed_by_attack_tag {
            self.teleport_away(px, pz, arena, rng);
            return (false, true, 0.0);
        }
        (false, false, 0.0)
    }

    pub fn teleport_away(&mut self, px: f32, pz: f32, arena: &Arena, rng: &mut Rng) {
        let ang = rng.range_f32(0.0, std::f32::consts::TAU);
        let r = rng.range_f32(SHADOW_TELEPORT_MIN_DIST, SHADOW_TELEPORT_MAX_DIST);
        let (nx, nz) = arena.clamp(px + ang.cos() * r, pz + ang.sin() * r);
        self.x = nx;
        self.z = nz;
        self.attacking = false;
        self.atk_elapsed = 0.0;
        self.atk_impact_done = false;
        self.horn_windup = false;
        self.dash_rem = 0.0;
        self.cooldown = self.cooldown.max(0.5);
        self.teleports += 1;
    }

    #[inline]
    pub fn is_engaged(&self) -> bool {
        self.aggro_engaged
            || self.provoked_rem > 0.0
            || self.deaggro_rem > 0.0
    }

    /// Advance shadow AI for one 30 Hz tick.
    /// `player_insane`: Wilson insanity hysteresis (30/35).
    /// `recent_attack_active`: true iff this shadow matches Wilson's `combat.target` or
    /// `lasttargetGUID` within 5.0s of Wilson starting an attack (`shadowcreature.lua`
    /// `keeptargetfn`). Applies only to an already-engaged shadow; neutral shadows acquire
    /// Wilson only via insanity or `take_hit`.
    /// Returns `Some(raw_damage)` if the shadow landed a strike on Wilson this tick.
    pub fn tick(
        &mut self,
        dt: f32,
        px: f32,
        pz: f32,
        arena: &Arena,
        player_insane: bool,
        recent_attack_active: bool,
    ) -> Option<f32> {
        self.cooldown = (self.cooldown - dt).max(0.0);
        if self.provoked_rem > 0.0 {
            self.provoked_rem = (self.provoked_rem - dt).max(0.0);
        }
        if player_insane {
            self.aggro_engaged = true;
            self.deaggro_started = false;
            self.deaggro_rem = 0.0;
        } else {
            if self.deaggro_started {
                self.deaggro_rem = (self.deaggro_rem - dt).max(0.0);
            } else if self.aggro_engaged {
                // First tick sane while engaged: mirror `_deaggrotime = t` (2.5s window).
                self.deaggro_started = true;
                self.deaggro_rem = SHADOW_DEAGGRO_SECS;
            } else if self.deaggro_rem > 0.0 {
                self.deaggro_rem = (self.deaggro_rem - dt).max(0.0);
            }
            if self.aggro_engaged
                && self.provoked_rem <= 0.0
                && self.deaggro_rem <= 0.0
                && !recent_attack_active
            {
                self.aggro_engaged = false;
                self.provoked_rem = 0.0;
                self.deaggro_started = false;
                self.deaggro_rem = 0.0;
            }
        }
        let can_aggro = player_insane || self.is_engaged();
        let d = dist(self.x, self.z, px, pz);
        if !can_aggro && !self.attacking && self.dash_rem <= 0.0 {
            // Neutral or disengaged shadow creatures wait peacefully until Wilson turns insane or attacks them.
            return None;
        }

        if self.dash_rem > 0.0 {
            self.dash_rem -= dt;
            let (nx, nz) = arena.clamp(
                self.x + self.dash_dx * RUINS_NIGHTMARE_DASH_SPEED * dt,
                self.z + self.dash_dz * RUINS_NIGHTMARE_DASH_SPEED * dt,
            );
            self.x = nx;
            self.z = nz;
            let mut hit = None;
            if !self.atk_impact_done && dist(self.x, self.z, px, pz) <= 2.4 {
                self.atk_impact_done = true;
                hit = Some(self.kind.raw_damage());
            }
            if self.dash_rem <= 0.0 {
                self.dash_rem = 0.0;
                self.attacking = false;
                self.atk_elapsed = 0.0;
                self.atk_impact_done = false;
                self.cooldown = self.kind.atk_cooldown();
            }
            return hit;
        }

        if self.attacking {
            self.atk_elapsed += dt;
            if self.kind == ShadowKind::RuinsNightmare && self.horn_windup {
                if self.atk_elapsed >= RUINS_NIGHTMARE_HORN_TRIGGER_SECS {
                    self.horn_windup = false;
                    let len = d.max(0.1);
                    self.dash_dx = (px - self.x) / len;
                    self.dash_dz = (pz - self.z) / len;
                    self.dash_rem = 0.28;
                    self.atk_impact_done = false;
                }
                return None;
            }
            let mut hit = None;
            if !self.atk_impact_done && self.atk_elapsed >= SHADOW_ATK_IMPACT_SECS {
                self.atk_impact_done = true;
                if d <= SHADOW_ATK_HIT_REACH {
                    hit = Some(self.kind.raw_damage());
                }
            }
            if self.atk_elapsed >= self.kind.animqueueover_secs() {
                self.attacking = false;
                self.atk_elapsed = 0.0;
                self.atk_impact_done = false;
                self.cooldown = self.kind.atk_cooldown();
            }
            return hit;
        }

        // Start melee or ruinsnightmare horn windup when in trigger reach.
        if self.kind == ShadowKind::RuinsNightmare && d >= 4.0 && d <= 8.5 && self.cooldown <= 0.0 {
            self.attacking = true;
            self.horn_windup = true;
            self.atk_elapsed = 0.0;
            self.atk_impact_done = false;
            self.rot_rad = (pz - self.z).atan2(px - self.x);
            return None;
        }
        if d <= SHADOW_ATK_RANGE && self.cooldown <= 0.0 {
            self.attacking = true;
            self.horn_windup = false;
            self.atk_elapsed = 0.0;
            self.atk_impact_done = false;
            self.rot_rad = (pz - self.z).atan2(px - self.x);
            return None;
        }

        // Chase Wilson directly (shadows ignore pillar obstacles).
        if d > 0.2 {
            let spd = self.kind.speed();
            let ux = (px - self.x) / d;
            let uz = (pz - self.z) / d;
            self.rot_rad = uz.atan2(ux);
            let (nx, nz) = arena.clamp(self.x + ux * spd * dt, self.z + uz * spd * dt);
            self.x = nx;
            self.z = nz;
        }
        None
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TentacleState {
    BloodPuddle, // `minotaur_blood_big`, 21t (0.70s) before emerging
    BreachPre,   // `breach_pre`, ~0.67s
    Active,      // idle / retargeting at 4.0 u
    AtkPre,      // winding up whip (0.45 s)
    AtkLoop,     // `atk_loop` double-strike (SGbigshadowtentacle Frame 7 & Frame 17; loops inside 6.0u)
    Despawn,     // `atk_pst` / `breach_pst`
}

#[derive(Clone, Debug)]
pub struct Tentacle {
    pub id: u32,
    pub x: f32,
    pub z: f32,
    pub state: TentacleState,
    pub state_timer: f32,
    pub state_ticks: u32,
    pub lifetime: f32,
    pub cooldown: f32,
}

impl Tentacle {
    pub fn spawn_blood_puddle(id: u32, x: f32, z: f32) -> Self {
        Self {
            id,
            x,
            z,
            state: TentacleState::BloodPuddle,
            state_timer: TENTACLE_BLOOD_DELAY_SECS,
            state_ticks: 0,
            lifetime: TENTACLE_LIFETIME_SECS,
            cooldown: 0.0,
        }
    }

    pub fn prefab(&self) -> &'static str {
        if self.state == TentacleState::BloodPuddle {
            "minotaur_blood_big"
        } else {
            "bigshadowtentacle"
        }
    }

    pub fn anim_name(&self) -> &'static str {
        match self.state {
            TentacleState::BloodPuddle => "breach_pre",
            TentacleState::BreachPre => "breach_pre",
            TentacleState::Active => "idle_loop",
            TentacleState::AtkPre => "atk_pre",
            TentacleState::AtkLoop => "atk_loop",
            TentacleState::Despawn => "breach_pst",
        }
    }

    pub fn is_attacking(&self) -> bool {
        matches!(self.state, TentacleState::AtkPre)
            || (self.state == TentacleState::AtkLoop && self.state_ticks < 18)
    }

    /// Tick tentacle lifecycle. Returns `Some(raw_damage)` if whip strikes Wilson.
    /// Per `bigshadowtentacle.lua`: the 30s `testremove` timer starts on arrival (`BreachPre`)
    /// and defers removal by re-scheduling 30s if busy (not `Active`).
    pub fn tick(&mut self, dt: f32, px: f32, pz: f32) -> Option<f32> {
        self.cooldown = (self.cooldown - dt).max(0.0);
        if !matches!(self.state, TentacleState::BloodPuddle | TentacleState::Despawn) {
            self.lifetime -= dt;
            if self.lifetime <= 0.0 {
                if self.state == TentacleState::Active {
                    self.state = TentacleState::Despawn;
                    self.state_timer = 0.45;
                } else {
                    self.lifetime = TENTACLE_LIFETIME_SECS;
                }
            }
        }
        match self.state {
            TentacleState::BloodPuddle => {
                self.state_timer -= dt;
                if self.state_timer <= 0.0 {
                    self.state = TentacleState::BreachPre;
                    self.state_timer = TENTACLE_BREACH_PRE_SECS;
                }
                None
            }
            TentacleState::BreachPre => {
                self.state_timer -= dt;
                if self.state_timer <= 0.0 {
                    self.state = TentacleState::Active;
                    self.state_timer = 0.0;
                }
                None
            }
            TentacleState::Active => {
                if self.cooldown <= 0.0 && dist(self.x, self.z, px, pz) <= TENTACLE_RETARGET_RANGE {
                    self.state = TentacleState::AtkPre;
                    self.state_timer = TENTACLE_ATK_WINDUP_SECS;
                }
                None
            }
            TentacleState::AtkPre => {
                self.state_timer -= dt;
                if self.state_timer <= 0.0 {
                    self.state = TentacleState::AtkLoop;
                    self.state_ticks = 0;
                }
                None
            }
            TentacleState::AtkLoop => {
                self.state_ticks = self.state_ticks.saturating_add(1);
                let hit = if (self.state_ticks == TENTACLE_HIT1_TICK
                    || self.state_ticks == TENTACLE_HIT2_TICK)
                    && dist(self.x, self.z, px, pz) <= TENTACLE_HIT_RANGE
                {
                    Some(TENTACLE_RAW_DAMAGE)
                } else {
                    None
                };
                if self.state_ticks >= TENTACLE_ATK_LOOP_TICKS {
                    // SGbigshadowtentacle.lua:100-115: loops straight back into `attack` while
                    // target stays within `TENTACLE_STOPATTACK_DIST` (6.0u); once Wilson steps
                    // outside 6.0u, enters `attack_post` (`atk_pst`, 2.10s) and `Remove()`s!
                    if dist(self.x, self.z, px, pz) <= TENTACLE_STOPATTACK_RANGE {
                        self.state_ticks = 0;
                    } else {
                        self.state = TentacleState::Despawn;
                        self.state_timer = TENTACLE_ATK_PST_SECS;
                    }
                }
                hit
            }
            TentacleState::Despawn => {
                self.state_timer -= dt;
                None
            }
        }
    }

    pub fn expired(&self) -> bool {
        self.state == TentacleState::Despawn && self.state_timer <= 0.0
    }
}
