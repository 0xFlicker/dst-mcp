//! Wilson physics, melee cadence (Frame 8 hit / Frame 13 chainattack_cb),
//! hit flinch, armor absorption/wear, light sources, glowberry pinhole visibility,
//! crafting, eating, and Charlie darkness strikes.

use crate::arena::{dist, Arena, GroundLantern};
use crate::config::*;
use crate::latency::VerbAction;
use crate::rng::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HandItem {
    None,
    Hambat,
    Lantern,
    Torch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwingTarget {
    Ag,
    Shadow(u32),
    Spider(u32),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ShortActionKind {
    RefuelLantern,
    TossTorch {
        target_x: f32,
        target_z: f32,
        prev_hands: HandItem,
        released: bool,
    },
    PickupTorch,
    OpenChest,
    DropLantern,
    PickupLantern,
    /// Klei server `DoDirectWalking` called `ClearBufferedAction()` during `doshortaction`
    /// Frames 0..6: Wilson stays `"busy"` until Frame 6, then exits without performing the action.
    Cancelled,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CraftKind {
    Footballhat,
    Torch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EatKind {
    Glowberry,
    Bluecap,
}

#[derive(Clone, Debug)]
pub struct Player {
    pub x: f32,
    pub z: f32,
    pub vx: f32,
    pub vz: f32,
    pub rot_rad: f32,
    pub hp: f32,
    pub hunger: f32,
    pub sanity: f32,
    /// `sanity.lua` hysteresis: becomes true <= 30 (15%), clears >= 35 (17.5%).
    pub insane: bool,

    pub move_dir: u8, // 0 = stop, 1..=16 compass
    pub moving: bool,

    // Weapon / Attack cadence
    pub hands: HandItem,
    pub has_hambat: bool,
    pub melee_kind: MeleeKind,
    pub melee_uses: f32,
    pub melee_max_uses: f32,
    pub melee_spares: u32,
    pub hambat_freshness: f32, // 0.0..=1.0 (freshness for Hambat, uses/max_uses for finite melee)
    pub swing_active: bool,
    pub swing_timer: f32,
    pub swing_hit_done: bool,
    pub swing_target: Option<SwingTarget>,
    pub chain_armed: bool,
    pub next_swing_target: Option<SwingTarget>,
    pub swing_cd: f32, // Cooldown before next swing can start
    /// Mirrors `combat.lua` (`target`, `lasttargetGUID`, `laststartattacktime`) for
    /// `shadowcreature.lua` `IsRecentTarget` retention (5.0s from swing start).
    pub combat_target: Option<SwingTarget>,
    pub last_combat_target: Option<SwingTarget>,
    pub last_start_attack_rem: f32,

    // Stagger / busy windows
    pub flinch_rem: f32,
    pub craft_kind: Option<CraftKind>,
    pub craft_rem: f32,
    pub eat_kind: Option<EatKind>,
    pub eat_rem: f32,
    pub short_action: Option<ShortActionKind>,
    pub short_action_ticks: u32,
    /// Wilson Torch skill tree enabled (`wilson_torch_3` 0.5x fuel, `wilson_torch_6` radius 5, `wilson_torch_7` TOSS).
    pub torch_skill: bool,

    // Armor (Football Helmet / Log Suit 80%, Thulecite Crown / Suit / Full 90%).
    // Note: Because the 18-verb action space has no separate EQUIP_HELMET verb,
    // a broken armor automatically equips the next spare Football Helmet if carried
    // (downgrading `armor_tier` to `Footballhat` when higher-tier Ruins armor breaks).
    pub armor_tier: ArmorTier,
    pub head_durability: f32,
    pub spare_hats: u32,

    // Light inventory & state
    pub has_lantern_carried: bool,
    pub lantern_fuel: f32, // 0..=468 s
    pub ground_lantern: Option<GroundLantern>,
    /// Per-torch remaining fuel in seconds (`0..=75s`), active torch at index 0.
    pub torch_fuels: Vec<f32>,
    pub glow_rem: f32, // active glowberry remaining (0..=60s lesser, 0..=240s greater)
    pub glow_max_secs: f32, // duration denominator for linear radius shrink (60s or 240s)

    // Consumables & crafting mats
    pub glow_kind: GlowKind,
    pub glow_cnt: u32,
    pub heal_kind: HealKind,
    pub blue_cnt: u32,
    pub bulb_cnt: u32,
    pub grass_cnt: u32,
    pub twigs_cnt: u32,
    pub skin_cnt: u32,

    // Computed lighting & Charlie
    pub in_light: bool,
    pub light_val: f32, // 0..=1 normalized light intensity at Wilson
    pub vis_radius: f32, // effective CanEntitySeeTarget radius centered on Wilson
    pub dark_timer: f32,
    pub charlie_target: f32,
    pub charlie_warned: bool,
    pub charlie_has_struck: bool,
    pub charlie_hits: u32,
    pub dark_ticks: u32,
    /// `health.lua` fire proximity tracking (`fire_timestart = 1.0s`, `FIRE_TIMEOUT = 0.5s`).
    pub fire_taking_damage: bool,
    pub fire_exposure_secs: f32,
    pub fire_cooldown_secs: f32,

    pub last_verb: VerbAction,
    pub dead: bool,
}

impl Player {
    pub fn from_kit(kit: &StartingKit) -> Self {
        let lantern_fuel = (kit.lantern_pct.clamp(0.0, 1.0)) * LANTERN_FULL_SECS;
        let hands = if kit.start_with_lantern_equipped && lantern_fuel > 0.0 {
            HandItem::Lantern
        } else {
            HandItem::Hambat
        };
        let mut torch_fuels = Vec::with_capacity(kit.torch_cnt as usize);
        if kit.torch_cnt > 0 {
            torch_fuels.push(kit.torch_pct.clamp(0.01, 1.0) * TORCH_FULL_SECS);
            for _ in 1..kit.torch_cnt {
                torch_fuels.push(TORCH_FULL_SECS);
            }
        }
        let melee_max_uses = kit.melee_kind.max_uses();
        let (melee_uses, hambat_freshness) = if melee_max_uses > 0.0 {
            let pct = kit.hambat_freshness.clamp(0.05, 1.0);
            let uses = (pct * melee_max_uses).max(1.0);
            (uses, (uses / melee_max_uses).clamp(0.0, 1.0))
        } else {
            (0.0, kit.hambat_freshness.clamp(0.01, 1.0))
        };
        Self {
            x: kit.start_x,
            z: kit.start_z,
            vx: 0.0,
            vz: 0.0,
            rot_rad: 0.0,
            hp: kit.hp.clamp(1.0, WILSON_MAX_HP),
            hunger: kit.hunger.clamp(0.0, WILSON_MAX_HUNGER),
            sanity: kit.sanity.clamp(0.0, WILSON_MAX_SANITY),
            insane: kit.sanity.clamp(0.0, WILSON_MAX_SANITY) <= WILSON_MAX_SANITY * SANITY_BECOME_INSANE_PCT,
            move_dir: 0,
            moving: false,
            hands,
            has_hambat: true,
            melee_kind: kit.melee_kind,
            melee_uses,
            melee_max_uses,
            melee_spares: kit.melee_spares,
            hambat_freshness,
            swing_active: false,
            swing_timer: 0.0,
            swing_hit_done: false,
            swing_target: None,
            chain_armed: false,
            next_swing_target: None,
            swing_cd: 0.0,
            combat_target: None,
            last_combat_target: None,
            last_start_attack_rem: 0.0,
            flinch_rem: 0.0,
            craft_kind: None,
            craft_rem: 0.0,
            eat_kind: None,
            eat_rem: 0.0,
            short_action: None,
            short_action_ticks: 0,
            torch_skill: true,
            armor_tier: kit.armor_tier,
            head_durability: kit.head_pct.clamp(0.0, 1.0) * kit.armor_tier.max_durability(),
            spare_hats: kit.spare_hats,
            has_lantern_carried: true,
            lantern_fuel,
            ground_lantern: None,
            torch_fuels,
            glow_rem: 0.0,
            glow_max_secs: GLOWBERRY_DURATION_SECS,
            glow_kind: kit.glow_kind,
            glow_cnt: kit.glow_cnt,
            heal_kind: kit.heal_kind,
            blue_cnt: kit.blue_cnt,
            bulb_cnt: kit.bulb_cnt,
            grass_cnt: kit.grass_cnt,
            twigs_cnt: kit.twigs_cnt,
            skin_cnt: kit.skin_cnt,
            in_light: true,
            light_val: 1.0,
            vis_radius: LANTERN_MAX_RADIUS,
            dark_timer: 0.0,
            charlie_target: CHARLIE_FIRST_MIN_SECS,
            charlie_warned: false,
            charlie_has_struck: false,
            charlie_hits: 0,
            dark_ticks: 0,
            fire_taking_damage: false,
            fire_exposure_secs: 0.0,
            fire_cooldown_secs: 0.0,
            last_verb: VerbAction::None,
            dead: false,
        }
    }

    #[inline]
    pub fn is_busy(&self) -> bool {
        self.flinch_rem > 0.0
            || self.craft_kind.is_some()
            || self.eat_kind.is_some()
            || self.short_action.is_some()
    }

    #[inline]
    pub fn torch_fuel_rate_mult(&self) -> f32 {
        if self.torch_skill {
            WILSON_TORCH_FUEL_MULT
        } else {
            1.0
        }
    }

    #[inline]
    pub fn torch_light_radius(&self) -> f32 {
        if self.torch_skill {
            TORCH_SKILL_LIGHT_RADIUS
        } else {
            TORCH_LIGHT_RADIUS
        }
    }

    #[inline]
    pub fn torch_cnt(&self) -> u32 {
        self.torch_fuels.len() as u32
    }

    #[inline]
    pub fn active_torch_fuel(&self) -> f32 {
        self.torch_fuels.first().copied().unwrap_or(0.0)
    }

    /// Replace inventory torches with `cnt` torches (`active_fuel` for index 0, full for spares).
    pub fn set_torches(&mut self, cnt: u32, active_fuel: f32) {
        self.torch_fuels.clear();
        if cnt > 0 {
            let f0 = active_fuel.clamp(0.0, TORCH_FULL_SECS);
            if f0 > 0.0 {
                self.torch_fuels.push(f0);
            } else {
                self.torch_fuels.push(TORCH_FULL_SECS);
            }
            for _ in 1..cnt {
                self.torch_fuels.push(TORCH_FULL_SECS);
            }
        }
    }

    pub fn pop_active_torch(&mut self) -> Option<f32> {
        if self.torch_fuels.is_empty() {
            None
        } else {
            Some(self.torch_fuels.remove(0))
        }
    }

    pub fn push_torch_fuel(&mut self, fuel: f32) {
        let f = fuel.clamp(0.0, TORCH_FULL_SECS);
        if f > 0.0 {
            self.torch_fuels.push(f);
        }
    }

    /// Cancel an active short action / throw, restoring prior hand equipment if `TossTorch`
    /// was interrupted before its Frame-7 release.
    pub fn cancel_short_action(&mut self) {
        if let Some(ShortActionKind::TossTorch {
            prev_hands,
            released: false,
            ..
        }) = self.short_action
        {
            self.hands = prev_hands;
        }
        self.short_action = None;
        self.short_action_ticks = 0;
    }

    /// Advance active `doshortaction` / `throw_keep_equip` integer tick counter.
    /// `TossTorch` runs in two phases (`SGwilson.lua:10600-10652`):
    /// - Frame 7 (`released == false`): returns the release event and enters 7-frame recovery (`released == true`).
    /// - Frame 14 (`released == true`): clears `short_action` and returns to idle.
    pub fn tick_short_action(&mut self) -> Option<ShortActionKind> {
        let kind = self.short_action?;
        self.short_action_ticks = self.short_action_ticks.saturating_sub(1);
        if self.short_action_ticks == 0 {
            match kind {
                ShortActionKind::TossTorch {
                    target_x,
                    target_z,
                    prev_hands,
                    released: false,
                } => {
                    self.short_action = Some(ShortActionKind::TossTorch {
                        target_x,
                        target_z,
                        prev_hands,
                        released: true,
                    });
                    self.short_action_ticks = TORCH_TOSS_RECOVERY_TICKS;
                    Some(kind)
                }
                _ => {
                    self.short_action = None;
                    Some(kind)
                }
            }
        } else {
            None
        }
    }

    #[inline]
    pub fn armor_absorb(&self) -> f32 {
        self.armor_tier.absorb()
    }

    #[inline]
    pub fn armor_max_durability(&self) -> f32 {
        self.armor_tier.max_durability()
    }

    #[inline]
    pub fn armor_sanity_regen_per_sec(&self) -> f32 {
        if self.head_durability > 0.0 {
            self.armor_tier.sanity_regen_per_sec()
        } else {
            0.0
        }
    }

    #[inline]
    pub fn head_pct(&self) -> f32 {
        (self.head_durability / self.armor_max_durability().max(1.0)).clamp(0.0, 1.0)
    }

    #[inline]
    pub fn total_hats(&self) -> u32 {
        self.spare_hats + if self.head_durability > 0.0 { 1 } else { 0 }
    }

    #[inline]
    pub fn lantern_pct(&self) -> f32 {
        (self.lantern_fuel / LANTERN_FULL_SECS).clamp(0.0, 1.0)
    }

    #[inline]
    pub fn lantern_radius(&self) -> f32 {
        let pct = self.lantern_pct();
        if pct <= 0.0 {
            0.0
        } else {
            LANTERN_MIN_RADIUS + (LANTERN_MAX_RADIUS - LANTERN_MIN_RADIUS) * pct
        }
    }

    #[inline]
    pub fn glow_radius(&self) -> f32 {
        if self.glow_rem <= 0.0 {
            0.0
        } else {
            GLOWBERRY_MAX_RADIUS * (self.glow_rem / self.glow_max_secs.max(1.0)).clamp(0.0, 1.0)
        }
    }

    #[inline]
    pub fn move_speed(&self) -> f32 {
        if self.hands == HandItem::Hambat
            && self.has_hambat
            && self.melee_kind == MeleeKind::RuinsBat
        {
            WILSON_MOVE_SPEED * RUINS_BAT_SPEED_MULT
        } else {
            WILSON_MOVE_SPEED
        }
    }

    #[inline]
    pub fn weapon_damage(&self) -> f32 {
        match self.hands {
            HandItem::Hambat if self.has_hambat => match self.melee_kind {
                MeleeKind::Hambat => {
                    HAMBAT_BASE_DAMAGE
                        * (HAMBAT_MIN_MULT + (1.0 - HAMBAT_MIN_MULT) * self.hambat_freshness)
                }
                MeleeKind::RuinsBat => RUINS_BAT_DAMAGE,
                MeleeKind::Nightsword => NIGHTSWORD_DAMAGE,
                MeleeKind::Glasscutter => GLASSCUTTER_DAMAGE,
            },
            HandItem::Lantern => LANTERN_DAMAGE,
            HandItem::Torch => TORCH_DAMAGE,
            _ => UNARMED_DAMAGE,
        }
    }

    /// Consume finite melee weapon durability on a landed melee hit (`ruins_bat`, `nightsword`, `glasscutter`).
    /// `glasscutter` takes `0.5` wear against shadow creatures (`glasscutter.lua`).
    pub fn consume_melee_use(&mut self, is_shadow_target: bool) {
        if self.hands != HandItem::Hambat || !self.has_hambat || self.melee_max_uses <= 0.0 {
            return;
        }
        let wear = if self.melee_kind == MeleeKind::Glasscutter && is_shadow_target {
            GLASSCUTTER_SHADOW_WEAR
        } else {
            1.0
        };
        self.melee_uses -= wear;
        if self.melee_uses <= 0.0 {
            if self.melee_spares > 0 {
                self.melee_spares -= 1;
                self.melee_uses = self.melee_max_uses;
            } else {
                self.melee_uses = 0.0;
                self.has_hambat = false;
                self.hands = HandItem::None;
            }
        }
        self.hambat_freshness = (self.melee_uses / self.melee_max_uses).clamp(0.0, 1.0);
    }

    pub fn anim_name(&self) -> &'static str {
        if self.dead {
            "death"
        } else if self.flinch_rem > 0.0 {
            "hit"
        } else if self.eat_kind.is_some() {
            "quick_eat"
        } else if self.craft_kind.is_some() {
            "build_loop"
        } else if let Some(sa) = self.short_action {
            match sa {
                ShortActionKind::TossTorch { .. } => "throw",
                ShortActionKind::RefuelLantern
                | ShortActionKind::PickupTorch
                | ShortActionKind::OpenChest
                | ShortActionKind::DropLantern
                | ShortActionKind::PickupLantern
                | ShortActionKind::Cancelled => "doshortaction",
            }
        } else if self.swing_active {
            if self.swing_timer < 4.0 / 30.0 {
                "atk_pre"
            } else {
                "atk"
            }
        } else if self.moving {
            "run_loop"
        } else {
            "idle_loop"
        }
    }

    pub fn anim_frame(&self) -> u32 {
        if self.swing_active {
            (self.swing_timer * 30.0) as u32
        } else {
            0
        }
    }

    #[inline]
    pub fn sync_insanity(&mut self) {
        let pct = self.sanity / WILSON_MAX_SANITY;
        if !self.insane && pct <= SANITY_BECOME_INSANE_PCT {
            self.insane = true;
        } else if self.insane && pct >= SANITY_BECOME_SANE_PCT {
            self.insane = false;
        }
    }

    /// Exact DST `CanEntitySeeTarget` approximation for light/darkness combat rules.
    /// `wormlight_lesser` keeps `IsInLight()` true for 60s, but shrinks linearly so at
    /// `t >= 21s` (`r < 1.95u`) targets outside that pinhole vanish unless inside an
    /// ambient flower, burning AG, or ground lantern light!
    pub fn can_see_point(
        &self,
        arena: &Arena,
        ag_fire: Option<(f32, f32)>,
        tx: f32,
        tz: f32,
    ) -> bool {
        if self.hands == HandItem::Lantern
            && self.lantern_fuel > 0.0
            && dist(self.x, self.z, tx, tz) <= self.lantern_radius() + 10.0
        {
            return true;
        }
        if self.hands == HandItem::Torch
            && self.active_torch_fuel() > 0.0
            && dist(self.x, self.z, tx, tz) <= self.torch_light_radius() + 8.0
        {
            return true;
        }
        // Pinhole check: fresh glowberry (r >= 1.95u) grants full combat vision.
        if self.glow_radius() >= 1.95 {
            return true;
        }
        // Otherwise target itself must sit in a stationary/ambient or burning-AG light source.
        if let Some((fx, fz)) = ag_fire {
            if dist(tx, tz, fx, fz) <= AG_BURN_LIGHT_RADIUS + 0.5 {
                return true;
            }
        }
        if let Some(gl) = &self.ground_lantern {
            if gl.lit && self.lantern_fuel > 0.0 && dist(tx, tz, gl.x, gl.z) <= self.lantern_radius() + 0.5 {
                return true;
            }
        }
        if arena.max_ambient_light_at(tx, tz) > 0.25 {
            return true;
        }
        // Inside the fading glowberry's tiny remaining radius only.
        self.glow_radius() > 0.2 && dist(self.x, self.z, tx, tz) <= self.glow_radius()
    }

    /// Apply raw incoming damage through active armor (80% Footballhat/Armorwood, 90% Thulecite).
    /// Triggers hit-flinch (0.233s) and cancels active movement/crafting/eating.
    /// Returns actual HP lost.
    pub fn apply_damage(&mut self, raw_dmg: f32) -> f32 {
        if self.dead || raw_dmg <= 0.0 {
            return 0.0;
        }
        let hp_dmg = if self.head_durability > 0.0 {
            let abs = self.armor_absorb();
            let absorbed = raw_dmg * abs;
            self.head_durability -= absorbed;
            if self.head_durability <= 0.0 {
                if self.spare_hats > 0 {
                    self.spare_hats -= 1;
                    self.armor_tier = ArmorTier::Footballhat;
                    self.head_durability = FOOTBALLHAT_DURABILITY;
                } else {
                    self.head_durability = 0.0;
                }
            }
            raw_dmg * (1.0 - abs)
        } else {
            raw_dmg
        };
        self.hp = (self.hp - hp_dmg).max(0.0);
        // Hit flinch interrupts current action/craft/eat/swing!
        self.flinch_rem = WILSON_FLINCH_SECS;
        self.craft_kind = None;
        self.craft_rem = 0.0;
        self.eat_kind = None;
        self.eat_rem = 0.0;
        self.cancel_short_action();
        self.exit_swing();
        if self.hp <= 0.0 {
            self.dead = true;
            self.moving = false;
            self.vx = 0.0;
            self.vz = 0.0;
        }
        hp_dmg
    }

    pub fn update_lighting(&mut self, arena: &Arena, ag_fire: Option<(f32, f32)>) {
        let mut max_r = 0.0f32;
        let mut lit = false;
        if self.hands == HandItem::Lantern && self.lantern_fuel > 0.0 {
            let r = self.lantern_radius();
            max_r = max_r.max(r);
            lit = true;
        }
        if self.hands == HandItem::Torch && self.active_torch_fuel() > 0.0 {
            max_r = max_r.max(self.torch_light_radius());
            lit = true;
        }
        if self.glow_rem > 0.0 {
            let gr = self.glow_radius();
            max_r = max_r.max(gr);
            // `IsInLight()` stays true for the entire 60 s even at a 0.4 u pinhole.
            lit = true;
        }
        if let Some((fx, fz)) = ag_fire {
            let d = dist(self.x, self.z, fx, fz);
            if d <= AG_BURN_LIGHT_RADIUS {
                max_r = max_r.max(AG_BURN_LIGHT_RADIUS - d);
                lit = true;
            }
        }
        if let Some(gl) = &self.ground_lantern {
            if gl.lit && self.lantern_fuel > 0.0 {
                let d = dist(self.x, self.z, gl.x, gl.z);
                let lr = self.lantern_radius();
                if d <= lr {
                    max_r = max_r.max(lr - d);
                    lit = true;
                }
            }
        }
        let amb = arena.max_ambient_light_at(self.x, self.z);
        if amb > 0.0 {
            max_r = max_r.max(amb);
            lit = true;
        }
        self.in_light = lit;
        self.vis_radius = max_r;
        self.light_val = (max_r / LANTERN_MAX_RADIUS).clamp(0.0, 1.0);
    }

    /// Tick fuel, spoilage, hunger, sanity, Charlie, and busy/craft/eat timers.
    /// Returns true if Charlie struck this tick.
    pub fn tick_survival(
        &mut self,
        dt: f32,
        arena: &Arena,
        ag_fire: Option<(f32, f32)>,
        ag_fire_pulse: Option<(f32, f32)>,
        flower_fire_pulses: &[(f32, f32)],
        extra_sanity_drain_per_sec: f32,
        rng: &mut Rng,
    ) -> bool {
        if self.dead {
            return false;
        }
        // Ham Bat spoilage (only applies to perishable Hambat; finite weapons degrade on hit)
        if self.has_hambat && self.melee_kind == MeleeKind::Hambat {
            self.hambat_freshness = (self.hambat_freshness - dt / HAMBAT_SPOIL_SECS).max(0.0);
        }
        // Lantern fuel burns while carried equipped OR lit on the ground (`mininglantern.lua:nofuel`
        // calls `turnoff`, and `ontakefuel` leaves an unlit ground lantern off until equipped/re-dropped).
        let ground_lit = self.ground_lantern.as_ref().map_or(false, |gl| gl.lit);
        if (self.hands == HandItem::Lantern && self.has_lantern_carried) || ground_lit {
            if self.lantern_fuel > 0.0 {
                self.lantern_fuel = (self.lantern_fuel - dt).max(0.0);
            }
            if self.lantern_fuel <= 0.0 {
                if let Some(gl) = &mut self.ground_lantern {
                    gl.lit = false;
                }
            }
        }
        // Torch fuel burns while equipped (per-torch inventory fuel conservation).
        if self.hands == HandItem::Torch {
            let rate = self.torch_fuel_rate_mult();
            if let Some(f0) = self.torch_fuels.first_mut() {
                *f0 = (*f0 - dt * rate).max(0.0);
                if *f0 <= 0.0 {
                    self.torch_fuels.remove(0);
                    // F-025: If the active torch expires during TossTorch windup (before Frame 7),
                    // cancel the throw and restore valid prior equipment without substituting a spare.
                    if let Some(ShortActionKind::TossTorch {
                        prev_hands,
                        released: false,
                        ..
                    }) = self.short_action
                    {
                        self.short_action = None;
                        self.short_action_ticks = 0;
                        self.hands = if prev_hands == HandItem::Torch {
                            HandItem::None
                        } else {
                            prev_hands
                        };
                    } else if self.torch_fuels.is_empty() {
                        self.hands = HandItem::None;
                    }
                }
            } else {
                self.hands = HandItem::None;
            }
        }
        if self.glow_rem > 0.0 {
            self.glow_rem = (self.glow_rem - dt).max(0.0);
        }

        // Hunger drain (75/day); starving deals 1.25 HP/s.
        self.hunger = (self.hunger - WILSON_HUNGER_DRAIN_PER_SEC * dt).max(0.0);
        if self.hunger <= 0.0 {
            self.hp = (self.hp - 1.25 * dt).max(0.0);
            if self.hp <= 0.0 {
                self.dead = true;
                return false;
            }
        }

        // Fire proximity damage (`propagator.lua:3,92-102,219-233` + `health.lua:189-254`):
        // Propagators emit `PROPAGATOR_DT = 0.5s` pulses; each pulse inside `damagerange`
        // (`3.0u` AG -> `1.9375 HP`, `2.0u` flower -> `2.0 HP`) invokes `Health:DoFireDamage`.
        // First pulse starts `takingfiredamage` (`fire_exposure_secs = 0.0`); pulses after
        // `fire_timestart` (`> 1.0s`) deal unarmored fire damage; `Health:OnUpdate` clears
        // exposure strictly after `FIRE_TIMEOUT` (`> 0.5s`) without a pulse.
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
                if self.hp <= 0.0 {
                    self.dead = true;
                    return false;
                }
            }
        } else if self.fire_taking_damage && self.fire_cooldown_secs > PLAYER_FIRE_DECAY_SECS + 1e-4
        {
            self.fire_taking_damage = false;
            self.fire_exposure_secs = 0.0;
            self.fire_cooldown_secs = 0.0;
        }

        // Complete timers (including eating glowberries!) BEFORE lighting & Charlie checks
        // so a glowberry finishing on the exact Charlie strike tick illuminates and protects Wilson.
        if self.swing_cd > 0.0 {
            self.swing_cd = (self.swing_cd - dt).max(0.0);
        }
        if self.last_start_attack_rem > 0.0 {
            self.last_start_attack_rem = (self.last_start_attack_rem - dt).max(0.0);
        }
        if self.flinch_rem > 0.0 {
            self.flinch_rem = (self.flinch_rem - dt).max(0.0);
        }
        if let Some(kind) = self.craft_kind {
            self.craft_rem -= dt;
            if self.craft_rem <= 0.0 {
                self.craft_kind = None;
                self.craft_rem = 0.0;
                match kind {
                    CraftKind::Footballhat => {
                        if self.skin_cnt >= FOOTBALLHAT_RECIPE_PIGSKIN
                            && self.grass_cnt >= FOOTBALLHAT_RECIPE_GRASS
                        {
                            self.skin_cnt -= FOOTBALLHAT_RECIPE_PIGSKIN;
                            self.grass_cnt -= FOOTBALLHAT_RECIPE_GRASS;
                            if self.head_durability <= 0.0 {
                                self.armor_tier = ArmorTier::Footballhat;
                                self.head_durability = FOOTBALLHAT_DURABILITY;
                            } else {
                                self.spare_hats += 1;
                            }
                        }
                    }
                    CraftKind::Torch => {
                        if self.grass_cnt >= TORCH_RECIPE_GRASS
                            && self.twigs_cnt >= TORCH_RECIPE_TWIGS
                        {
                            self.grass_cnt -= TORCH_RECIPE_GRASS;
                            self.twigs_cnt -= TORCH_RECIPE_TWIGS;
                            if self.hands == HandItem::None {
                                // Vanilla DST auto-equips a crafted torch into empty HANDS.
                                self.torch_fuels.insert(0, TORCH_FULL_SECS);
                                self.hands = HandItem::Torch;
                            } else {
                                self.torch_fuels.push(TORCH_FULL_SECS);
                            }
                        }
                    }
                }
            }
        }
        if let Some(kind) = self.eat_kind {
            self.eat_rem -= dt;
            if self.eat_rem <= 0.0 {
                self.eat_kind = None;
                self.eat_rem = 0.0;
                match kind {
                    EatKind::Glowberry => {
                        if self.glow_cnt > 0 {
                            self.glow_cnt -= 1;
                            match self.glow_kind {
                                GlowKind::Lesser => {
                                    self.glow_max_secs = GLOWBERRY_DURATION_SECS;
                                    self.glow_rem = GLOWBERRY_DURATION_SECS;
                                    self.hp = (self.hp + GLOWBERRY_LESSER_HP_DELTA).min(WILSON_MAX_HP);
                                    self.sanity = (self.sanity + GLOWBERRY_SANITY_DELTA).max(0.0);
                                    self.sync_insanity();
                                    self.hunger = (self.hunger + GLOWBERRY_HUNGER_DELTA).min(WILSON_MAX_HUNGER);
                                }
                                GlowKind::Greater => {
                                    self.glow_max_secs = WORMLIGHT_GREATER_DURATION_SECS;
                                    self.glow_rem = WORMLIGHT_GREATER_DURATION_SECS;
                                    self.hp = (self.hp + WORMLIGHT_GREATER_HP_DELTA).min(WILSON_MAX_HP);
                                    self.sanity = (self.sanity + WORMLIGHT_GREATER_SANITY_DELTA).max(0.0);
                                    self.sync_insanity();
                                    self.hunger = (self.hunger + WORMLIGHT_GREATER_HUNGER_DELTA).min(WILSON_MAX_HUNGER);
                                }
                            }
                        }
                    }
                    EatKind::Bluecap => {
                        if self.blue_cnt > 0 {
                            self.blue_cnt -= 1;
                            match self.heal_kind {
                                HealKind::Bluecap => {
                                    self.hp = (self.hp + BLUECAP_HP_DELTA).min(WILSON_MAX_HP);
                                    self.sanity = (self.sanity + BLUECAP_SANITY_DELTA).max(0.0);
                                    self.sync_insanity();
                                    self.hunger = (self.hunger + BLUECAP_HUNGER_DELTA).min(WILSON_MAX_HUNGER);
                                }
                                HealKind::Pierogi => {
                                    self.hp = (self.hp + PIEROGI_HP_DELTA).min(WILSON_MAX_HP);
                                    self.sanity = (self.sanity + PIEROGI_SANITY_DELTA).clamp(0.0, WILSON_MAX_SANITY);
                                    self.sync_insanity();
                                    self.hunger = (self.hunger + PIEROGI_HUNGER_DELTA).min(WILSON_MAX_HUNGER);
                                }
                            }
                        }
                    }
                }
            }
        }

        // Update lighting after light-changing actions complete, before sanity & Charlie checks.
        self.update_lighting(arena, ag_fire);

        // Sanity drain: mutually exclusive lit-cave (5/min) vs darkness (50/min) rate + independent auras
        // + Nightsword equipped drain (-20/min) - Thulecite Suit regen (+3.33/min).
        // `minotaur.lua` has no `sanityaura` component.
        let base_san_drain = if self.in_light {
            WILSON_CAVE_SANITY_DRAIN_PER_SEC
        } else {
            WILSON_NIGHT_SANITY_DRAIN_PER_SEC
        };
        let weapon_san_drain = if self.hands == HandItem::Hambat
            && self.has_hambat
            && self.melee_kind == MeleeKind::Nightsword
        {
            NIGHTSWORD_SANITY_DRAIN_PER_SEC
        } else {
            0.0
        };
        let san_drain =
            base_san_drain + extra_sanity_drain_per_sec + weapon_san_drain - self.armor_sanity_regen_per_sec();
        self.sanity = (self.sanity - san_drain * dt).clamp(0.0, WILSON_MAX_SANITY);
        self.sync_insanity();

        // Charlie darkness strike timer (components/grue.lua: first 5..10s, repeat 5..11s).
        if !self.in_light {
            if self.dark_ticks == 0 {
                self.charlie_target = if self.charlie_has_struck {
                    rng.range_f32(CHARLIE_REPEAT_MIN_SECS, CHARLIE_REPEAT_MAX_SECS)
                } else {
                    rng.range_f32(CHARLIE_FIRST_MIN_SECS, CHARLIE_FIRST_MAX_SECS)
                };
            }
            self.dark_ticks += 1;
            self.dark_timer += dt;
            if !self.charlie_warned && self.dark_timer >= self.charlie_target * 0.6 {
                self.charlie_warned = true;
            }
            if self.dark_timer >= self.charlie_target {
                self.dark_timer = 0.0;
                self.charlie_has_struck = true;
                self.charlie_warned = false;
                self.charlie_hits += 1;
                self.charlie_target = rng.range_f32(CHARLIE_REPEAT_MIN_SECS, CHARLIE_REPEAT_MAX_SECS);
                self.sanity = (self.sanity + CHARLIE_SANITY_DELTA).max(0.0);
                self.sync_insanity();
                self.apply_damage(CHARLIE_RAW_DAMAGE);
                return true;
            }
        } else {
            self.dark_ticks = 0;
            self.dark_timer = 0.0;
            self.charlie_warned = false;
            self.charlie_has_struck = false;
        }
        false
    }

    /// Mirror `SGwilson.lua` attack state `onexit`: drop `combat_target` into
    /// `last_combat_target` (preserving the prior dropped target if already `None`),
    /// and cancel `last_start_attack_rem` when exiting before the Frame-8 execution frame.
    pub fn exit_swing(&mut self) {
        if !self.swing_active {
            return;
        }
        if !self.swing_hit_done {
            self.last_start_attack_rem = 0.0;
        }
        if let Some(tgt) = self.combat_target.take() {
            self.last_combat_target = Some(tgt);
        }
        self.swing_active = false;
        self.swing_timer = 0.0;
        self.swing_hit_done = false;
        self.swing_target = None;
        self.chain_armed = false;
        self.next_swing_target = None;
    }

    pub fn can_craft_hat(&self) -> bool {
        self.skin_cnt >= FOOTBALLHAT_RECIPE_PIGSKIN && self.grass_cnt >= FOOTBALLHAT_RECIPE_GRASS
    }

    pub fn can_craft_torch(&self) -> bool {
        self.grass_cnt >= TORCH_RECIPE_GRASS && self.twigs_cnt >= TORCH_RECIPE_TWIGS
    }
}
