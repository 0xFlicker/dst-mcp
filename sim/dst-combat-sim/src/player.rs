//! Authoritative 30 Hz Wilson engine (`combat_v1`, DST Build `768999`).
//!
//! Models exact weapon cadence (`13t` armed F8/F13 vs `24t` unarmed/lantern punch),
//! multi-armor `max=80%` HP absorption with `50/50` durability split, attached `slurper`
//! head-slot knockoff & `0t` instant `DETACH_HEAD`, full lighting + `wormlight_lesser`
//! `<1.95u` pinhole + Charlie darkness, `quickeat` (`12t`) vs MEAT `eat` (`30t`),
//! `PLAY_PANFLUTE` (`F30` pulse / `F52` busy), in-combat crafting (`30t`, F4 busy trap),
//! wetness, electrocute stun (`24t`), coldness/freeze (`+2` -> freeze at `4`), and frog steal.

use crate::arena::{dist, ArenaState};
use crate::config::*;
use crate::hazards::{GearItem, HazardWorld};
use crate::latency::VerbAction;
use crate::rng::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum WeaponKind {
    None = 0,
    Hambat = 1,
    Spear = 2,
    Axe = 3,
    GoldenAxe = 4,
    Pickaxe = 5,
    GoldenPickaxe = 6,
    Hammer = 7,
    Lantern = 8,
    Torch = 9,
}

impl WeaponKind {
    /// Maps to `self_state[20..28]` (`hands_onehot[8]`).
    #[inline]
    pub fn hands_onehot_idx(self) -> usize {
        match self {
            Self::None => 0,
            Self::Hambat => 1,
            Self::Spear => 2,
            Self::Axe | Self::GoldenAxe => 3,
            Self::Pickaxe | Self::GoldenPickaxe => 4,
            Self::Lantern => 5,
            Self::Torch => 6,
            Self::Hammer => 7,
        }
    }

    /// P1-9 (`SGwilson.lua:10942`, `mininglantern.lua:247`): `lantern` carries `"light"` tag ->
    /// `13t` swing cadence (`atk_pre`+`atk`), NOT `24t` unarmed `punch`! Only `None` uses `24t`.
    #[inline]
    pub fn is_armed_melee(self) -> bool {
        !matches!(self, Self::None)
    }

    pub fn prefab(self) -> Option<&'static str> {
        match self {
            Self::None => None,
            Self::Hambat => Some("hambat"),
            Self::Spear => Some("spear"),
            Self::Axe => Some("axe"),
            Self::GoldenAxe => Some("goldenaxe"),
            Self::Pickaxe => Some("pickaxe"),
            Self::GoldenPickaxe => Some("goldenpickaxe"),
            Self::Hammer => Some("hammer"),
            Self::Lantern => Some("lantern"),
            Self::Torch => Some("torch"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CraftKind {
    Torch,
    Footballhat,
    Armorwood,
    RopeForHat,
    RopeForArmorwood,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EatKind {
    Glowberry,
    QuickHeal,
    MeatHeal,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ShortActionKind {
    DropLantern,
    PickupLantern,
    RefuelLantern,
    TossTorch {
        target_x: f32,
        target_z: f32,
        prev_hands: WeaponKind,
        released: bool,
    },
    PickupTorch {
        target_id: u32,
    },
    PickupGroundGear {
        target_id: u32,
    },
    /// Klei `DoDirectWalking` called `ClearBufferedAction()` during `doshortaction` F0..5.
    Cancelled,
}

#[derive(Clone, Debug)]
pub struct GroundLantern {
    pub id: u32,
    pub x: f32,
    pub z: f32,
    pub lit: bool,
    pub age_secs: f32,
}

/// Complete starting kit specification for scenarios & randomization.
#[derive(Clone, Debug)]
pub struct StartingKit {
    pub hp: f32,
    pub hunger: f32,
    pub sanity: f32,
    pub wetness: f32,
    pub initial_hands: WeaponKind,
    pub has_hambat: bool,
    pub hambat_freshness: f32,
    pub spear_uses: f32,
    pub axe_uses: f32,
    pub spare_axes: u8,
    pub golden_axe_uses: f32,
    pub pickaxe_uses: f32,
    pub golden_pickaxe_uses: f32,
    pub hammer_uses: f32,
    pub head_pct: f32,
    pub spare_hats: u32,
    pub body_pct: f32,
    pub spare_armorwood: u32,
    pub wearing_backpack: bool,
    pub has_lantern_carried: bool,
    pub lantern_pct: f32,
    pub torch_cnt: u32,
    pub torch_pct: f32,
    pub panflute_uses: u32,
    // Quick heals (12t quickeat)
    pub trailmix_cnt: u32,
    pub muffin_cnt: u32,
    pub blue_cap_cnt: u32,
    pub wings_cnt: u32,
    // Explicitly tracked trap item (NEVER counted as HP heal!)
    pub blue_cap_cooked_cnt: u32,
    // Slow meat heals (30t eat — ALSO trigger bunnyman 8u meat aggro!)
    pub perogies_cnt: u32,
    pub jerky_cnt: u32,
    pub small_jerky_cnt: u32,
    pub raw_meat_or_egg_cnt: u32,
    // Light consumables & crafting materials
    pub glow_cnt: u32,
    pub bulb_cnt: u32,
    pub grass_cnt: u32,
    pub twigs_cnt: u32,
    pub logs_cnt: u32,
    pub rope_cnt: u32,
    pub pigskin_cnt: u32,
    pub knows_footballhat: bool,
    pub knows_armorwood: bool,
    pub inv_free_slots: u32,
    pub torch_skill: bool,
}

impl Default for StartingKit {
    fn default() -> Self {
        Self {
            hp: WILSON_MAX_HP,
            hunger: 140.0,
            sanity: 170.0,
            wetness: 0.0,
            initial_hands: WeaponKind::Axe,
            has_hambat: false,
            hambat_freshness: 0.0,
            spear_uses: 0.0,
            axe_uses: AXE_USES,
            spare_axes: 0,
            golden_axe_uses: 0.0,
            pickaxe_uses: 0.0,
            golden_pickaxe_uses: 0.0,
            hammer_uses: 0.0,
            head_pct: 0.0,
            spare_hats: 0,
            body_pct: 1.0,
            spare_armorwood: 0,
            wearing_backpack: false,
            has_lantern_carried: false,
            lantern_pct: 0.0,
            torch_cnt: 1,
            torch_pct: 1.0,
            panflute_uses: 0,
            trailmix_cnt: 0,
            muffin_cnt: 0,
            blue_cap_cnt: 0,
            wings_cnt: 0,
            blue_cap_cooked_cnt: 0,
            perogies_cnt: 0,
            jerky_cnt: 0,
            small_jerky_cnt: 0,
            raw_meat_or_egg_cnt: 0,
            glow_cnt: 0,
            bulb_cnt: 0,
            grass_cnt: 4,
            twigs_cnt: 4,
            logs_cnt: 0,
            rope_cnt: 0,
            pigskin_cnt: 0,
            knows_footballhat: true,
            knows_armorwood: true,
            inv_free_slots: 8,
            torch_skill: true,
        }
    }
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
    pub insane: bool,
    pub wetness: f32, // 0.0..=1.0
    pub coldness: f32, // 0.0..=4.0 (freezes at >= 4.0)
    pub cold_wearoff_rem: f32,
    pub chill_rem: f32, // Client-visible 3.0s timer after nearby icehound death

    pub move_dir: u8,
    pub moving: bool,
    pub on_road: bool,
    pub on_web: bool,

    // Weapons & Melee
    pub hands: WeaponKind,
    pub has_hambat: bool,
    pub hambat_freshness: f32,
    pub spear_uses: f32,
    pub axe_uses: f32,
    pub spare_axes: u8,
    pub golden_axe_uses: f32,
    pub pickaxe_uses: f32,
    pub golden_pickaxe_uses: f32,
    pub hammer_uses: f32,

    pub swing_active: bool,
    pub swing_ticks: u32,
    pub swing_total_ticks: u32, // 13 armed / 24 unarmed
    pub swing_hit_done: bool,
    pub swing_target_guid: u32,
    pub chain_armed: bool,
    pub next_swing_target_guid: u32,
    pub swing_cd: f32,
    /// Exact integer tick deadline (`cur_tick + 12`) eliminating same-tick `-1t` loss & `f32` drift (`CX-25a`).
    pub attack_ready_tick: u64,
    pub last_combat_target_guid: u32,
    pub last_start_attack_rem: f32,
    pub last_start_attack_tick: u64,

    // Busy / Stun / Action timers (30 Hz ticks)
    pub flinch_ticks: u32,
    pub electrocute_ticks: u32, // 20t (0.667s)
    pub electrocute_immune_until_tick: u64, // CX-22: prevents instant re-trigger during noelectrocute
    pub last_stun_tick: u64, // CX-22: `PLAYERSTUNLOCK.RARELY` (1.5s = 45t) for bees
    pub frozen_ticks: u32,      // 180t (6.0s)
    pub craft_kind: Option<CraftKind>,
    pub craft_ticks: u32, // 30t dolongaction
    pub eat_kind: Option<EatKind>,
    pub eat_ticks: u32, // 12t quickeat / 30t meat eat
    pub eat_applied: bool,
    pub short_action: Option<ShortActionKind>,
    pub short_action_ticks: u32,
    pub panflute_ticks: u32, // 1..=52 (F30 pulse, F52 busy clear)
    pub panflute_pulsed: bool,

    // Armor & Head Slurper (`CX-10`: spare durabilities preserved; `CX-02`: slurper identity & CD preserved!)
    pub head_durability: f32,
    pub spare_hats: u32,
    pub spare_hat_durs: Vec<f32>,
    pub body_durability: f32,
    pub spare_armorwood: u32,
    pub spare_armorwood_durs: Vec<f32>,
    pub wearing_backpack: bool,
    pub slurper_on_head: bool,
    pub slurper_mob_id: u32,
    pub slurper_hp: f32,
    pub slurper_atk_ready_tick: u64,
    pub slurper_drain_ticks: u32,

    // Light inventory & state
    pub has_lantern_carried: bool,
    pub lantern_fuel: f32,
    pub ground_lantern: Option<GroundLantern>,
    pub torch_fuels: Vec<f32>,
    pub glow_rem: f32,
    pub torch_skill: bool,

    // Consumables & Crafting mats
    pub panflute_uses: u32,
    pub trailmix_cnt: u32,
    pub muffin_cnt: u32,
    pub blue_cap_cnt: u32,
    pub wings_cnt: u32,
    pub blue_cap_cooked_cnt: u32,
    pub perogies_cnt: u32,
    pub jerky_cnt: u32,
    pub small_jerky_cnt: u32,
    pub raw_meat_or_egg_cnt: u32,
    pub glow_cnt: u32,
    pub bulb_cnt: u32,
    pub grass_cnt: u32,
    pub twigs_cnt: u32,
    pub logs_cnt: u32,
    pub rope_cnt: u32,
    pub pigskin_cnt: u32,
    pub knows_footballhat: bool,
    pub knows_armorwood: bool,
    pub inv_free_slots: u32,

    // Lighting, Charlie & Fire
    pub in_light: bool,
    pub light_val: f32,
    pub vis_radius: f32,
    pub dark_ticks: u32,
    pub dark_timer: f32,
    pub charlie_target: f32,
    pub charlie_has_struck: bool,
    pub charlie_hits: u32,
    pub taking_fire_dmg: bool,
    pub fire_exposure_secs: f32,
    pub fire_cooldown_secs: f32,
    pub fire_start_tick: u64,
    pub last_fire_tick: u64,
    pub fire_dmg_in_window: f32,
    pub fire_cap_reset_tick: u64,

    // Metrics
    pub total_dmg_taken: f32,
    pub total_armor_lost: f32,
    pub hits_taken: u16,
    pub last_verb: VerbAction,
    pub dead: bool,
}

impl Player {
    pub fn from_kit(kit: &StartingKit, start_x: f32, start_z: f32) -> Self {
        let mut torch_fuels = Vec::with_capacity(kit.torch_cnt as usize + 2);
        if kit.torch_cnt > 0 {
            torch_fuels.push(kit.torch_pct.clamp(0.01, 1.0) * TORCH_FULL_SECS);
            for _ in 1..kit.torch_cnt {
                torch_fuels.push(TORCH_FULL_SECS);
            }
        }
        let body_dur = if kit.wearing_backpack {
            0.0
        } else {
            kit.body_pct.clamp(0.0, 1.0) * ARMOR_DURABILITY
        };
        let san = kit.sanity.clamp(0.0, WILSON_MAX_SANITY);
        Self {
            x: start_x,
            z: start_z,
            vx: 0.0,
            vz: 0.0,
            rot_rad: 0.0,
            hp: kit.hp.clamp(1.0, WILSON_MAX_HP),
            hunger: kit.hunger.clamp(0.0, WILSON_MAX_HUNGER),
            sanity: san,
            insane: san <= SANITY_INSANE_THRESH,
            wetness: kit.wetness.clamp(0.0, 1.0),
            coldness: 0.0,
            cold_wearoff_rem: 0.0,
            chill_rem: 0.0,
            move_dir: 0,
            moving: false,
            on_road: false,
            on_web: false,
            hands: kit.initial_hands,
            has_hambat: kit.has_hambat,
            hambat_freshness: if kit.has_hambat {
                kit.hambat_freshness.clamp(0.01, 1.0)
            } else {
                0.0
            },
            spear_uses: kit.spear_uses.max(0.0),
            axe_uses: kit.axe_uses.max(0.0),
            spare_axes: kit.spare_axes,
            golden_axe_uses: kit.golden_axe_uses.max(0.0),
            pickaxe_uses: kit.pickaxe_uses.max(0.0),
            golden_pickaxe_uses: kit.golden_pickaxe_uses.max(0.0),
            hammer_uses: kit.hammer_uses.max(0.0),
            swing_active: false,
            swing_ticks: 0,
            swing_total_ticks: WILSON_ARMED_SWING_TICKS,
            swing_hit_done: false,
            swing_target_guid: 0,
            chain_armed: false,
            next_swing_target_guid: 0,
            swing_cd: 0.0,
            attack_ready_tick: 0,
            last_combat_target_guid: 0,
            last_start_attack_rem: 0.0,
            last_start_attack_tick: 0,
            flinch_ticks: 0,
            electrocute_ticks: 0,
            electrocute_immune_until_tick: 0,
            last_stun_tick: 0,
            frozen_ticks: 0,
            craft_kind: None,
            craft_ticks: 0,
            eat_kind: None,
            eat_ticks: 0,
            eat_applied: false,
            short_action: None,
            short_action_ticks: 0,
            panflute_ticks: 0,
            panflute_pulsed: false,
            head_durability: kit.head_pct.clamp(0.0, 1.0) * ARMOR_DURABILITY,
            spare_hats: kit.spare_hats,
            spare_hat_durs: vec![ARMOR_DURABILITY; kit.spare_hats as usize],
            body_durability: body_dur,
            spare_armorwood: kit.spare_armorwood,
            spare_armorwood_durs: vec![ARMOR_DURABILITY; kit.spare_armorwood as usize],
            wearing_backpack: kit.wearing_backpack && body_dur <= 0.0,
            slurper_on_head: false,
            slurper_mob_id: 0,
            slurper_hp: 200.0,
            slurper_atk_ready_tick: 0,
            slurper_drain_ticks: 0,
            has_lantern_carried: kit.has_lantern_carried,
            lantern_fuel: kit.lantern_pct.clamp(0.0, 1.0) * LANTERN_FULL_SECS,
            ground_lantern: None,
            torch_fuels,
            glow_rem: 0.0,
            torch_skill: kit.torch_skill,
            panflute_uses: kit.panflute_uses.min(PANFLUTE_MAX_USES),
            trailmix_cnt: kit.trailmix_cnt,
            muffin_cnt: kit.muffin_cnt,
            blue_cap_cnt: kit.blue_cap_cnt,
            wings_cnt: kit.wings_cnt,
            blue_cap_cooked_cnt: kit.blue_cap_cooked_cnt,
            perogies_cnt: kit.perogies_cnt,
            jerky_cnt: kit.jerky_cnt,
            small_jerky_cnt: kit.small_jerky_cnt,
            raw_meat_or_egg_cnt: kit.raw_meat_or_egg_cnt,
            glow_cnt: kit.glow_cnt,
            bulb_cnt: kit.bulb_cnt,
            grass_cnt: kit.grass_cnt,
            twigs_cnt: kit.twigs_cnt,
            logs_cnt: kit.logs_cnt,
            rope_cnt: kit.rope_cnt,
            pigskin_cnt: kit.pigskin_cnt,
            knows_footballhat: kit.knows_footballhat,
            knows_armorwood: kit.knows_armorwood,
            inv_free_slots: kit.inv_free_slots,
            in_light: true,
            light_val: 1.0,
            vis_radius: 10.0,
            dark_ticks: 0,
            dark_timer: 0.0,
            charlie_target: CHARLIE_FIRST_MIN_SECS,
            charlie_has_struck: false,
            charlie_hits: 0,
            taking_fire_dmg: false,
            fire_exposure_secs: 0.0,
            fire_cooldown_secs: 0.0,
            fire_start_tick: 0,
            last_fire_tick: 0,
            fire_dmg_in_window: 0.0,
            fire_cap_reset_tick: 0,
            total_dmg_taken: 0.0,
            total_armor_lost: 0.0,
            hits_taken: 0,
            last_verb: VerbAction::None,
            dead: false,
        }
    }

    /// True whenever Wilson cannot initiate a verb (`flinch`, `electrocuted`, `frozen`,
    /// `craft` incl. `build_pre`/`build_loop` F4..29!, `eat`, `short_action`, or `panflute`).
    #[inline]
    pub fn is_busy(&self) -> bool {
        self.flinch_ticks > 0
            || self.electrocute_ticks > 0
            || self.frozen_ticks > 0
            || self.craft_kind.is_some()
            || self.eat_kind.is_some()
            || self.short_action.is_some()
            || self.panflute_ticks > 0
    }

    /// True if Wilson is locked from moving (`flinch`, `electrocuted`, `frozen`, `eat`, `panflute`,
    /// `short_action`, or `dolongaction` F0..3 `"busy"` before F4 busy-clear!).
    /// P0-4 (`SGwilson.lua:8364-8398`): `dolongaction` removes `"busy"` at `4 * FRAMES` (F4), so
    /// F0..3 (`craft_ticks > CRAFT_TICKS - 4`) root Wilson and walk-cancel works ONLY on F4..29!
    #[inline]
    pub fn is_move_locked(&self) -> bool {
        self.flinch_ticks > 0
            || self.electrocute_ticks > 0
            || self.frozen_ticks > 0
            || self.eat_kind.is_some()
            || self.panflute_ticks > 0
            || self.short_action.is_some()
            || (self.craft_kind.is_some() && self.craft_ticks > (CRAFT_TICKS - 4))
    }

    #[inline]
    pub fn is_electrocuted_or_frozen(&self) -> bool {
        self.electrocute_ticks > 0 || self.frozen_ticks > 0
    }

    #[inline]
    pub fn is_flinching(&self) -> bool {
        self.flinch_ticks > 0 || self.electrocute_ticks > 0 || self.frozen_ticks > 0
    }

    #[inline]
    pub fn has_axe_any(&self) -> bool {
        self.golden_axe_uses > 0.0 || self.axe_uses > 0.0 || self.spare_axes > 0
    }

    #[inline]
    pub fn has_pickaxe_any(&self) -> bool {
        self.golden_pickaxe_uses > 0.0 || self.pickaxe_uses > 0.0
    }

    #[inline]
    pub fn has_spear(&self) -> bool {
        self.spear_uses > 0.0
    }

    #[inline]
    pub fn torch_cnt(&self) -> u32 {
        self.torch_fuels.len() as u32
    }

    #[inline]
    pub fn active_torch_fuel(&self) -> f32 {
        self.torch_fuels.first().copied().unwrap_or(0.0)
    }

    #[inline]
    pub fn torch_fuel_rate_mult(&self) -> f32 {
        if self.torch_skill {
            TORCH_SKILL_FUEL_MULT
        } else {
            1.0
        }
    }

    #[inline]
    pub fn torch_light_radius(&self) -> f32 {
        if self.torch_skill {
            TORCH_SKILL_RADIUS
        } else {
            TORCH_BASE_RADIUS
        }
    }

    #[inline]
    pub fn head_pct(&self) -> f32 {
        if self.slurper_on_head {
            0.0
        } else {
            (self.head_durability / ARMOR_DURABILITY).clamp(0.0, 1.0)
        }
    }

    #[inline]
    pub fn body_pct(&self) -> f32 {
        (self.body_durability / ARMOR_DURABILITY).clamp(0.0, 1.0)
    }

    #[inline]
    pub fn lantern_pct(&self) -> f32 {
        (self.lantern_fuel / LANTERN_FULL_SECS).clamp(0.0, 1.0)
    }

    #[inline]
    pub fn lantern_radius(&self) -> f32 {
        let p = self.lantern_pct();
        if p <= 0.0 {
            0.0
        } else {
            LANTERN_MIN_RADIUS + (LANTERN_MAX_RADIUS - LANTERN_MIN_RADIUS) * p
        }
    }

    #[inline]
    pub fn glow_radius(&self) -> f32 {
        if self.glow_rem <= 0.0 {
            0.0
        } else {
            GLOWBERRY_MAX_RADIUS * (self.glow_rem / GLOWBERRY_DURATION_SECS).clamp(0.0, 1.0)
        }
    }

    /// Excludes `blue_cap_cooked` (`-3 HP` trap!) strictly per Build `768999`.
    #[inline]
    pub fn quick_heal_cnt(&self) -> u32 {
        self.trailmix_cnt + self.muffin_cnt + self.blue_cap_cnt + self.wings_cnt
    }

    #[inline]
    pub fn slow_heal_cnt(&self) -> u32 {
        self.perogies_cnt + self.jerky_cnt + self.small_jerky_cnt
    }

    /// True if carrying ANY `FOODTYPE.MEAT` item (including Pierogi, Jerky, Eggs — NOT Ham Bat!).
    #[inline]
    pub fn carrying_meat(&self) -> bool {
        (self.perogies_cnt + self.jerky_cnt + self.small_jerky_cnt + self.raw_meat_or_egg_cnt) > 0
    }

    #[inline]
    pub fn hambat_damage(&self) -> f32 {
        if self.has_hambat {
            HAMBAT_BASE_DAMAGE * (HAMBAT_MIN_MULT + (1.0 - HAMBAT_MIN_MULT) * self.hambat_freshness)
        } else {
            0.0
        }
    }

    #[inline]
    pub fn eq_weapon_damage(&self) -> f32 {
        match self.hands {
            WeaponKind::Hambat if self.has_hambat => self.hambat_damage(),
            WeaponKind::Spear if self.spear_uses > 0.0 => SPEAR_DAMAGE,
            WeaponKind::Axe if self.axe_uses > 0.0 => AXE_DAMAGE,
            WeaponKind::GoldenAxe if self.golden_axe_uses > 0.0 => AXE_DAMAGE,
            WeaponKind::Pickaxe if self.pickaxe_uses > 0.0 => PICKAXE_DAMAGE,
            WeaponKind::GoldenPickaxe if self.golden_pickaxe_uses > 0.0 => PICKAXE_DAMAGE,
            WeaponKind::Hammer if self.hammer_uses > 0.0 => HAMMER_DAMAGE,
            WeaponKind::Torch if !self.torch_fuels.is_empty() => TORCH_DAMAGE,
            _ => UNARMED_DAMAGE,
        }
    }

    #[inline]
    pub fn eq_weapon_pct(&self) -> f32 {
        match self.hands {
            WeaponKind::None => 1.0,
            WeaponKind::Hambat => self.hambat_freshness,
            WeaponKind::Spear => (self.spear_uses / SPEAR_USES).clamp(0.0, 1.0),
            WeaponKind::Axe => (self.axe_uses / AXE_USES).clamp(0.0, 1.0),
            WeaponKind::GoldenAxe => (self.golden_axe_uses / GOLDENAXE_USES).clamp(0.0, 1.0),
            WeaponKind::Pickaxe => (self.pickaxe_uses / PICKAXE_USES).clamp(0.0, 1.0),
            WeaponKind::GoldenPickaxe => (self.golden_pickaxe_uses / GOLDENPICKAXE_USES).clamp(0.0, 1.0),
            WeaponKind::Hammer => (self.hammer_uses / HAMMER_USES).clamp(0.0, 1.0),
            WeaponKind::Lantern => self.lantern_pct(),
            WeaponKind::Torch => (self.active_torch_fuel() / TORCH_FULL_SECS).clamp(0.0, 1.0),
        }
    }

    #[inline]
    pub fn best_melee_damage(&self) -> f32 {
        let mut best = UNARMED_DAMAGE;
        if self.has_hambat {
            best = best.max(self.hambat_damage());
        }
        if self.has_spear() {
            best = best.max(SPEAR_DAMAGE);
        }
        if self.has_axe_any() {
            best = best.max(AXE_DAMAGE);
        }
        if self.has_pickaxe_any() {
            best = best.max(PICKAXE_DAMAGE);
        }
        if self.hammer_uses > 0.0 {
            best = best.max(HAMMER_DAMAGE);
        }
        best
    }

    #[inline]
    pub fn can_craft_torch(&self) -> bool {
        self.grass_cnt >= 2 && self.twigs_cnt >= 2
    }

    #[inline]
    pub fn can_craft_hat(&self) -> bool {
        self.knows_footballhat && self.pigskin_cnt >= 1 && (self.rope_cnt >= 1 || self.grass_cnt >= 3)
    }

    #[inline]
    pub fn can_craft_armorwood(&self) -> bool {
        self.knows_armorwood
            && self.logs_cnt >= 8
            && (self.rope_cnt >= 2 || (self.rope_cnt * 3 + self.grass_cnt) >= 6)
    }

    #[inline]
    pub fn move_speed(&self) -> f32 {
        // Build `768999` exact precedence: spiderweb `0.6x` overrides road `1.3x`!
        if self.on_web {
            WILSON_RUN_SPEED * WILSON_WEB_MULT
        } else if self.on_road {
            WILSON_RUN_SPEED * WILSON_ROAD_MULT
        } else {
            WILSON_RUN_SPEED
        }
    }

    #[inline]
    pub fn sync_insanity(&mut self) {
        if !self.insane && self.sanity <= SANITY_INSANE_THRESH {
            self.insane = true;
        } else if self.insane && self.sanity >= SANITY_SANE_THRESH {
            self.insane = false;
        }
    }

    /// Consume 1 hit of weapon durability (if applicable). Returns `true` if weapon broke.
    pub fn consume_weapon_hit(&mut self) -> bool {
        match self.hands {
            WeaponKind::Spear => {
                self.spear_uses = (self.spear_uses - 1.0).max(0.0);
                if self.spear_uses <= 0.0 {
                    self.hands = WeaponKind::None;
                    return true;
                }
            }
            WeaponKind::Axe => {
                self.axe_uses = (self.axe_uses - 1.0).max(0.0);
                if self.axe_uses <= 0.0 {
                    self.hands = WeaponKind::None;
                    // Move next spare axe into ready axe slot so `EQUIP_AXE` can equip it!
                    if self.spare_axes > 0 {
                        self.spare_axes -= 1;
                        self.axe_uses = AXE_USES;
                    }
                    return true;
                }
            }
            WeaponKind::GoldenAxe => {
                self.golden_axe_uses = (self.golden_axe_uses - 1.0).max(0.0);
                if self.golden_axe_uses <= 0.0 {
                    self.hands = WeaponKind::None;
                    return true;
                }
            }
            WeaponKind::Pickaxe => {
                self.pickaxe_uses = (self.pickaxe_uses - 1.0).max(0.0);
                if self.pickaxe_uses <= 0.0 {
                    self.hands = WeaponKind::None;
                    return true;
                }
            }
            WeaponKind::GoldenPickaxe => {
                self.golden_pickaxe_uses = (self.golden_pickaxe_uses - 1.0).max(0.0);
                if self.golden_pickaxe_uses <= 0.0 {
                    self.hands = WeaponKind::None;
                    return true;
                }
            }
            WeaponKind::Hammer => {
                self.hammer_uses = (self.hammer_uses - 1.0).max(0.0);
                if self.hammer_uses <= 0.0 {
                    self.hands = WeaponKind::None;
                    return true;
                }
            }
            _ => {}
        }
        false
    }

    /// Synchronize `spare_hats` & `spare_armorwood` counts with their exact durability bags (`CX-10`).
    #[inline]
    pub fn sync_spare_armor_counts(&mut self) {
        self.spare_hats = self.spare_hat_durs.len() as u32;
        self.spare_armorwood = self.spare_armorwood_durs.len() as u32;
    }

    /// Push a spare hat with its exact durability and adjust free slots (`CX-10`).
    pub fn push_spare_hat(&mut self, dur: f32) {
        self.spare_hat_durs.push(dur.clamp(0.01, ARMOR_DURABILITY));
        self.spare_hats = self.spare_hat_durs.len() as u32;
        self.inv_free_slots = self.inv_free_slots.saturating_sub(1);
    }

    /// Pop the highest-durability spare hat (`CX-10`).
    pub fn pop_best_spare_hat(&mut self) -> Option<f32> {
        if self.spare_hat_durs.is_empty() && self.spare_hats > 0 {
            self.spare_hat_durs = vec![ARMOR_DURABILITY; self.spare_hats as usize];
        }
        let (idx, _) = self
            .spare_hat_durs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))?;
        let d = self.spare_hat_durs.swap_remove(idx);
        self.spare_hats = self.spare_hat_durs.len() as u32;
        self.inv_free_slots = (self.inv_free_slots + 1).min(15);
        Some(d)
    }

    /// Push a spare armorwood with its exact durability and adjust free slots (`CX-10`).
    pub fn push_spare_armorwood(&mut self, dur: f32) {
        self.spare_armorwood_durs.push(dur.clamp(0.01, ARMOR_DURABILITY));
        self.spare_armorwood = self.spare_armorwood_durs.len() as u32;
        self.inv_free_slots = self.inv_free_slots.saturating_sub(1);
    }

    /// Pop the highest-durability spare armorwood (`CX-10`).
    pub fn pop_best_spare_armorwood(&mut self) -> Option<f32> {
        if self.spare_armorwood_durs.is_empty() && self.spare_armorwood > 0 {
            self.spare_armorwood_durs = vec![ARMOR_DURABILITY; self.spare_armorwood as usize];
        }
        let (idx, _) = self
            .spare_armorwood_durs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))?;
        let d = self.spare_armorwood_durs.swap_remove(idx);
        self.spare_armorwood = self.spare_armorwood_durs.len() as u32;
        self.inv_free_slots = (self.inv_free_slots + 1).min(15);
        Some(d)
    }

    #[inline]
    pub fn can_attack_now(&self, cur_tick: u64) -> bool {
        cur_tick >= self.attack_ready_tick && self.swing_cd <= 0.0
    }

    /// Exit active swing (Frame 0..7 invokes `CancelAttack` -> refunds `swing_cd = 0.0`).
    pub fn exit_swing(&mut self) {
        if self.swing_active && !self.swing_hit_done {
            self.swing_cd = 0.0;
            self.attack_ready_tick = 0;
        }
        self.swing_active = false;
        self.swing_ticks = 0;
        self.swing_hit_done = false;
        self.swing_target_guid = 0;
        self.chain_armed = false;
        self.next_swing_target_guid = 0;
    }

    pub fn start_swing(&mut self, cur_tick: u64, target_guid: u32, tx: f32, tz: f32) {
        let total_ticks = if self.hands.is_armed_melee() {
            WILSON_ARMED_SWING_TICKS
        } else {
            WILSON_UNARMED_SWING_TICKS
        };
        let dx = tx - self.x;
        let dz = tz - self.z;
        if dx * dx + dz * dz > 1e-6 {
            self.rot_rad = dz.atan2(dx);
        }
        self.moving = false;
        self.vx = 0.0;
        self.vz = 0.0;
        self.swing_active = true;
        self.swing_ticks = 0;
        self.swing_total_ticks = total_ticks;
        self.swing_hit_done = false;
        self.swing_target_guid = target_guid;
        self.chain_armed = false;
        self.next_swing_target_guid = 0;
        self.swing_cd = WILSON_ATTACK_PERIOD; // Exact Build 768999 `0.40s` (12t) minattackperiod for all swings!
        self.attack_ready_tick = cur_tick + WILSON_ATTACK_PERIOD_TICKS as u64;
        self.last_combat_target_guid = target_guid;
        self.last_start_attack_rem = 5.0;
        self.last_start_attack_tick = cur_tick;
    }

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

    pub fn interrupt_actions(&mut self) {
        self.craft_kind = None;
        self.craft_ticks = 0;
        self.eat_kind = None;
        self.eat_ticks = 0;
        self.eat_applied = false;
        self.panflute_ticks = 0;
        self.panflute_pulsed = false;
        self.cancel_short_action();
        self.exit_swing();
    }

    /// Apply raw incoming damage with exact Build `768999` multi-armor `max=80%` HP absorption
    /// and `50/50` durability split (`components/inventory.lua:408-499`).
    /// - `is_electric`: multiplies raw by `1.5 + 1.0 * wetness` (`60` dry / `100` wet) and applies `20t` stun.
    /// - `bypass_armor`: fire proximity damage (`100%` unarmored HP loss, no flinch).
    pub fn apply_damage(&mut self, raw_dmg: f32, is_electric: bool, bypass_armor: bool) -> f32 {
        self.apply_damage_ext(u64::MAX / 2, raw_dmg, is_electric, bypass_armor, false)
    }

    /// Extended damage intake supporting `PLAYERSTUNLOCK.RARELY` (`CX-22`: bees suppress repeat flinch
    /// for `1.5 s = 45t`) and electrocution F0..3 `noelectrocute` re-trigger suppression.
    pub fn apply_damage_ext(
        &mut self,
        cur_tick: u64,
        raw_dmg: f32,
        is_electric: bool,
        bypass_armor: bool,
        stunlock_rarely: bool,
    ) -> f32 {
        if self.dead || raw_dmg <= 0.0 {
            return 0.0;
        }
        let eff_raw = if is_electric {
            raw_dmg * (1.5 + self.wetness)
        } else {
            raw_dmg
        };
        let (hp_dmg, armor_wear) = if bypass_armor {
            (eff_raw, 0.0)
        } else {
            let a_head = if self.head_durability > 0.0 && !self.slurper_on_head {
                ARMOR_ABSORB
            } else {
                0.0
            };
            let a_body = if self.body_durability > 0.0 {
                ARMOR_ABSORB
            } else {
                0.0
            };
            let a_max = a_head.max(a_body);
            let absorbed = eff_raw * a_max;
            let a_sum = a_head + a_body;
            let mut wear = 0.0f32;
            if a_sum > 0.0 {
                if a_head > 0.0 {
                    let w = absorbed * (a_head / a_sum);
                    self.head_durability = (self.head_durability - w).max(0.0);
                    wear += w;
                }
                if a_body > 0.0 {
                    let w = absorbed * (a_body / a_sum);
                    self.body_durability = (self.body_durability - w).max(0.0);
                    wear += w;
                }
            }
            (eff_raw - absorbed, wear)
        };

        self.hp = (self.hp - hp_dmg).max(0.0);
        self.total_dmg_taken += hp_dmg;
        self.total_armor_lost += armor_wear;

        if !bypass_armor {
            self.hits_taken = self.hits_taken.saturating_add(1);
            let was_frozen = self.frozen_ticks > 0;
            if was_frozen {
                self.frozen_ticks = 0;
                self.flinch_ticks = WILSON_FROZEN_FLINCH_TICKS;
                self.last_stun_tick = cur_tick;
                self.interrupt_actions();
            } else if is_electric {
                // CX-22 (`SGwilson.lua:3467-3507`): suppress immediate re-electrocute during F0..3/noelectrocute
                let in_noelec = self.electrocute_ticks > (WILSON_ELECTROCUTE_TICKS - 4)
                    || cur_tick < self.electrocute_immune_until_tick;
                if !in_noelec {
                    self.electrocute_ticks = WILSON_ELECTROCUTE_TICKS;
                    self.electrocute_immune_until_tick = cur_tick.saturating_add(24);
                    self.last_stun_tick = cur_tick;
                    self.interrupt_actions();
                }
            } else {
                // CX-22 (`SGwilson.lua:1934-1976`): `PLAYERSTUNLOCK.RARELY` suppresses flinch within 1.5s (`45t`)
                let suppressed = stunlock_rarely
                    && self.last_stun_tick > 0
                    && cur_tick < self.last_stun_tick.saturating_add(WILSON_STUNLOCK_RARELY_TICKS as u64);
                if !suppressed {
                    self.flinch_ticks = self.flinch_ticks.max(WILSON_FLINCH_TICKS);
                    self.last_stun_tick = cur_tick;
                    self.interrupt_actions();
                }
            }
        }

        if self.hp <= 0.0 {
            self.dead = true;
            self.moving = false;
            self.vx = 0.0;
            self.vz = 0.0;
        }
        hp_dmg
    }

    /// CX-09 (`health.lua:189-239`): exact fire damage intake with `> 1.0 s` continuous exposure gate,
    /// `0.5 s` timeout (checked BEFORE applying a new pulse), and `120 DPS` rolling 1-second cap!
    pub fn apply_fire_pulse(&mut self, cur_tick: u64, raw_amt: f32) -> f32 {
        if self.dead || raw_amt <= 0.0 {
            return 0.0;
        }
        if self.taking_fire_dmg
            && (cur_tick.saturating_sub(self.last_fire_tick) as f32) * DT > FIRE_TIMEOUT_SECS
        {
            self.taking_fire_dmg = false;
            self.fire_exposure_secs = 0.0;
        }
        if !self.taking_fire_dmg {
            self.taking_fire_dmg = true;
            self.fire_start_tick = cur_tick;
            self.fire_exposure_secs = 0.0;
        }
        self.last_fire_tick = cur_tick;
        self.fire_cooldown_secs = 0.0;
        let elapsed_secs = (cur_tick.saturating_sub(self.fire_start_tick) as f32) * DT;
        self.fire_exposure_secs = elapsed_secs;
        // Strict `> FIRE_TIMESTART_SECS` (`> 1.0 s`) before HP damage begins!
        if elapsed_secs <= FIRE_TIMESTART_SECS {
            return 0.0;
        }
        if cur_tick >= self.fire_cap_reset_tick {
            self.fire_dmg_in_window = 0.0;
            self.fire_cap_reset_tick = cur_tick.saturating_add(TICK_RATE_HZ as u64);
        }
        let capped = raw_amt.min((MAX_FIRE_DPS - self.fire_dmg_in_window).max(0.0));
        if capped <= 0.0 {
            return 0.0;
        }
        self.fire_dmg_in_window += capped;
        self.apply_damage_ext(cur_tick, capped, false, true, false)
    }

    /// Apply monkey poop hit (`0 HP`, `-10 sanity`, `6t` flinch cancelling actions).
    pub fn apply_poop_hit(&mut self) {
        if self.dead {
            return;
        }
        self.sanity = (self.sanity - 10.0).max(0.0);
        self.sync_insanity();
        self.hits_taken = self.hits_taken.saturating_add(1);
        self.flinch_ticks = self.flinch_ticks.max(WILSON_FLINCH_TICKS);
        self.interrupt_actions();
    }

    /// Apply coldness (e.g. `+2` from `icehound` death within `4.0u`). Freezes at `>= 4.0`.
    /// P1-8 (`freezable.lua:15-19`): coldness decays `-1` per `3.0s` (`+2` persists `6.0s`!).
    pub fn add_coldness(&mut self, amt: f32) {
        if self.dead {
            return;
        }
        self.coldness += amt;
        self.cold_wearoff_rem = WILSON_COLDNESS_WEAROFF_SECS;
        self.chill_rem = self.coldness.ceil() * WILSON_COLDNESS_WEAROFF_SECS;
        if self.coldness >= WILSON_FREEZE_RESIST {
            self.coldness = 0.0;
            self.cold_wearoff_rem = 0.0;
            self.chill_rem = 0.0;
            self.frozen_ticks = WILSON_FREEZE_DURATION_TICKS;
            self.moving = false;
            self.vx = 0.0;
            self.vz = 0.0;
            self.interrupt_actions();
        }
    }

    /// Slurper `headslurp` attach: knocks off worn helmet onto ground as `DROPPED_GEAR`
    /// and attaches slurper into `EQUIPSLOTS.HEAD` while preserving its exact ID, HP, and
    /// absolute attack-ready tick (`CX-02` / `rev 5`: CD ticks down in real time while latched!).
    pub fn attach_slurper(
        &mut self,
        mob_id: u32,
        slurper_hp: f32,
        atk_ready_tick: u64,
        hazards: &mut HazardWorld,
    ) {
        if self.slurper_on_head {
            return;
        }
        if self.head_durability > 0.0 {
            let dur = self.head_durability;
            self.head_durability = 0.0;
            hazards.spawn_dropped_gear(self.x, self.z, GearItem::Footballhat { durability: dur });
        }
        self.slurper_on_head = true;
        self.slurper_mob_id = mob_id;
        self.slurper_hp = slurper_hp;
        self.slurper_atk_ready_tick = atk_ready_tick;
        self.slurper_drain_ticks = SLURPER_HUNGER_DRAIN_INTERVAL_TICKS;
    }

    /// Frog `StealItem`: drops 1 non-equipped main-inventory item onto ground as `DROPPED_GEAR`
    /// while preserving exact item identity & durability (`CX-10` — never turns Pierogi into grass!).
    pub fn steal_one_item(&mut self, fx: f32, fz: f32, hazards: &mut HazardWorld) -> bool {
        let dx = fx - self.x;
        let dz = fz - self.z;
        let d = dx.hypot(dz).max(1e-4);
        let gx = self.x + (dx / d) * 0.9;
        let gz = self.z + (dz / d) * 0.9;
        if let Some(dur) = self.pop_best_spare_hat() {
            hazards.spawn_dropped_gear(gx, gz, GearItem::Footballhat { durability: dur });
            return true;
        }
        if let Some(dur) = self.pop_best_spare_armorwood() {
            hazards.spawn_dropped_gear(gx, gz, GearItem::Armorwood { durability: dur });
            return true;
        }
        if self.trailmix_cnt > 0 {
            self.trailmix_cnt -= 1;
            if self.trailmix_cnt == 0 {
                self.inv_free_slots = (self.inv_free_slots + 1).min(15);
            }
            hazards.spawn_dropped_gear(gx, gz, GearItem::Trailmix);
            return true;
        }
        if self.perogies_cnt > 0 {
            self.perogies_cnt -= 1;
            if self.perogies_cnt == 0 {
                self.inv_free_slots = (self.inv_free_slots + 1).min(15);
            }
            hazards.spawn_dropped_gear(gx, gz, GearItem::Perogies);
            return true;
        }
        if self.spear_uses > 0.0 && self.hands != WeaponKind::Spear {
            let u = self.spear_uses;
            self.spear_uses = 0.0;
            self.inv_free_slots = (self.inv_free_slots + 1).min(15);
            hazards.spawn_dropped_gear(gx, gz, GearItem::Weapon { kind: WeaponKind::Spear, uses_or_fresh: u });
            return true;
        }
        if self.grass_cnt > 0 {
            self.grass_cnt -= 1;
            if self.grass_cnt == 0 {
                self.inv_free_slots = (self.inv_free_slots + 1).min(15);
            }
            hazards.spawn_dropped_gear(gx, gz, GearItem::CutGrass);
            return true;
        }
        false
    }

    /// True if Wilson has an open equipment slot, matching stack, or free main-inventory slot
    /// to pick up `item` without overflowing capacity (`rev 5` §6 pickup capacity check).
    pub fn can_pickup_gear(&self, item: &GearItem) -> bool {
        match item {
            GearItem::Footballhat { .. } => {
                (!self.slurper_on_head && self.head_durability <= 0.0) || self.inv_free_slots > 0
            }
            GearItem::Armorwood { .. } => {
                (self.body_durability <= 0.0 && !self.wearing_backpack) || self.inv_free_slots > 0
            }
            GearItem::Backpack => true, // Equips into BODY slot (displaced armor stows or drops safely)
            GearItem::Weapon { .. } => self.inv_free_slots > 0,
            GearItem::Trailmix => self.trailmix_cnt > 0 || self.inv_free_slots > 0,
            GearItem::Perogies => self.perogies_cnt > 0 || self.inv_free_slots > 0,
            GearItem::CutGrass => self.grass_cnt > 0 || self.inv_free_slots > 0,
        }
    }

    /// Pick up a ground gear item with full conservation of durability, item identity, and backpack (`CX-10`).
    pub fn pickup_gear_item(&mut self, item: GearItem, hazards: &mut HazardWorld) {
        match item {
            GearItem::Footballhat { durability } => {
                if !self.slurper_on_head && self.head_durability <= 0.0 {
                    self.head_durability = durability;
                } else {
                    self.push_spare_hat(durability);
                }
            }
            GearItem::Armorwood { durability } => {
                if self.body_durability <= 0.0 && !self.wearing_backpack {
                    self.body_durability = durability;
                } else {
                    self.push_spare_armorwood(durability);
                }
            }
            GearItem::Backpack => {
                // CX-10c: NEVER destroy a picked-up backpack when wearing body armor — swap worn armor into inventory/ground!
                if self.body_durability > 0.0 {
                    let prev_dur = self.body_durability;
                    self.body_durability = 0.0;
                    if self.inv_free_slots > 0 {
                        self.push_spare_armorwood(prev_dur);
                    } else {
                        hazards.spawn_dropped_gear(self.x, self.z, GearItem::Armorwood { durability: prev_dur });
                    }
                }
                self.wearing_backpack = true;
            }
            GearItem::Weapon { kind, uses_or_fresh } => {
                self.inv_free_slots = self.inv_free_slots.saturating_sub(1);
                match kind {
                    WeaponKind::Spear => self.spear_uses = uses_or_fresh,
                    WeaponKind::Axe => {
                        if self.axe_uses <= 0.0 {
                            self.axe_uses = uses_or_fresh;
                        } else {
                            self.spare_axes = self.spare_axes.saturating_add(1);
                        }
                    }
                    WeaponKind::Hambat => {
                        self.has_hambat = true;
                        self.hambat_freshness = uses_or_fresh;
                    }
                    _ => {}
                }
            }
            GearItem::Trailmix => {
                if self.trailmix_cnt == 0 {
                    self.inv_free_slots = self.inv_free_slots.saturating_sub(1);
                }
                self.trailmix_cnt += 1;
            }
            GearItem::Perogies => {
                if self.perogies_cnt == 0 {
                    self.inv_free_slots = self.inv_free_slots.saturating_sub(1);
                }
                self.perogies_cnt += 1;
            }
            GearItem::CutGrass => {
                if self.grass_cnt == 0 {
                    self.inv_free_slots = self.inv_free_slots.saturating_sub(1);
                }
                self.grass_cnt += 1;
            }
        }
    }

    /// Active personal light radius carried by Wilson himself (for `rays_16` light coverage).
    pub fn personal_light_radius(&self) -> f32 {
        let mut r = 0.0f32;
        if self.hands == WeaponKind::Lantern && self.lantern_fuel > 0.0 {
            r = r.max(self.lantern_radius());
        }
        if self.hands == WeaponKind::Torch && self.active_torch_fuel() > 0.0 {
            r = r.max(self.torch_light_radius());
        }
        if self.slurper_on_head {
            r = r.max(3.0);
        }
        if self.glow_rem > 0.0 {
            r = r.max(self.glow_radius());
        }
        r
    }

    /// Exact Build `768999` `CanEntitySeePoint` including the `wormlight_lesser` `< 1.95u` pinhole trap
    /// and P2-8 symmetric emitter vision reach for held vs. ground lanterns/torches (`simutil.lua:545`).
    pub fn can_see_point(
        &self,
        arena: &ArenaState,
        hazards: &HazardWorld,
        burning_mob_lights: &[(f32, f32, f32)],
        tx: f32,
        tz: f32,
    ) -> bool {
        if !arena.needs_light {
            return true;
        }
        if self.hands == WeaponKind::Lantern
            && self.lantern_fuel > 0.0
            && dist(self.x, self.z, tx, tz) <= self.lantern_radius() * 2.2
        {
            return true;
        }
        if self.hands == WeaponKind::Torch
            && self.active_torch_fuel() > 0.0
            && dist(self.x, self.z, tx, tz) <= self.torch_light_radius() * 2.0
        {
            return true;
        }
        if self.slurper_on_head && dist(self.x, self.z, tx, tz) <= 6.0 {
            return true;
        }
        // `wormlight_lesser` pinhole rule: `r >= 1.95u` grants combat targeting, `< 1.95u` blinds
        // targets outside the tiny shrinking radius unless another light illuminates the target!
        let gr = self.glow_radius();
        if gr >= GLOWBERRY_PINHOLE_VIS_MIN_R {
            return true;
        }
        if let Some(gl) = &self.ground_lantern {
            if gl.lit
                && self.lantern_fuel > 0.0
                && dist(tx, tz, gl.x, gl.z) <= self.lantern_radius() * 2.2
            {
                return true;
            }
        }
        for gt in &hazards.ground_torches {
            if gt.fuel > 0.0 && dist(tx, tz, gt.x, gt.z) <= gt.radius * 2.0 {
                return true;
            }
        }
        if hazards.fire_light_at(tx, tz) > 0.15 {
            return true;
        }
        if arena.ambient_light_at(tx, tz) > 0.25 {
            return true;
        }
        for &(lx, lz, lr) in burning_mob_lights {
            if dist(tx, tz, lx, lz) <= lr * 1.8 {
                return true;
            }
        }
        gr > 0.2 && dist(self.x, self.z, tx, tz) <= gr
    }

    pub fn update_lighting(
        &mut self,
        arena: &ArenaState,
        hazards: &HazardWorld,
        burning_mob_lights: &[(f32, f32, f32)],
    ) {
        if !arena.needs_light {
            self.in_light = true;
            self.light_val = 1.0;
            self.vis_radius = 12.0;
            return;
        }
        let mut max_r = 0.0f32;
        let mut lit = false;
        let pr = self.personal_light_radius();
        if pr > 0.0 {
            max_r = max_r.max(pr);
            lit = true;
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
        let fl = hazards.fire_light_at(self.x, self.z);
        if fl > 0.0 {
            max_r = max_r.max(fl);
            lit = true;
        }
        let amb = arena.ambient_light_at(self.x, self.z);
        if amb > 0.0 {
            max_r = max_r.max(amb);
            lit = true;
        }
        for &(lx, lz, lr) in burning_mob_lights {
            let d = dist(self.x, self.z, lx, lz);
            if d <= lr {
                max_r = max_r.max(lr - d);
                lit = true;
            }
        }
        self.in_light = lit;
        self.vis_radius = max_r;
        self.light_val = (max_r / LANTERN_MAX_RADIUS).clamp(0.0, 1.0);
    }

    pub fn anim_name(&self) -> &'static str {
        if self.dead {
            "death"
        } else if self.frozen_ticks > 0 {
            "frozen"
        } else if self.electrocute_ticks > 0 {
            "shock"
        } else if self.flinch_ticks > 0 {
            "hit"
        } else if self.panflute_ticks > 0 {
            "flute"
        } else if let Some(ek) = self.eat_kind {
            match ek {
                EatKind::MeatHeal => "eat",
                EatKind::Glowberry | EatKind::QuickHeal => "quick_eat",
            }
        } else if self.craft_kind.is_some() {
            if self.craft_ticks > CRAFT_TICKS - 4 {
                "build_pre"
            } else {
                "build_loop"
            }
        } else if let Some(sa) = self.short_action {
            match sa {
                ShortActionKind::TossTorch { .. } => "throw",
                _ => "doshortaction",
            }
        } else if self.swing_active {
            if !self.hands.is_armed_melee() {
                "punch"
            } else if self.swing_ticks < 4 {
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

    /// Tick survival systems (fuel, hunger, sanity, coldness wearoff, Charlie, craft/eat/panflute).
    /// Returns `(charlie_hp_dmg, panflute_pulsed_now)` (`CX-22b`: exact resolved Charlie damage!).
    pub fn tick_survival(
        &mut self,
        cur_tick: u64,
        arena: &ArenaState,
        hazards: &HazardWorld,
        burning_mob_lights: &[(f32, f32, f32)],
        extra_sanity_drain_ps: f32,
        rng: &mut Rng,
    ) -> (f32, bool) {
        if self.dead {
            return (0.0, false);
        }
        // Ham bat spoilage (`CX-25d`: expires to rot when freshness <= 0.0!)
        if self.has_hambat {
            self.hambat_freshness = (self.hambat_freshness - DT / HAMBAT_SPOIL_SECS).max(0.0);
            if self.hambat_freshness <= 0.0 {
                self.has_hambat = false;
                if self.hands == WeaponKind::Hambat {
                    self.hands = WeaponKind::None;
                }
            }
        }
        // Lantern fuel
        let ground_lit = self.ground_lantern.as_ref().map_or(false, |gl| gl.lit);
        if (self.hands == WeaponKind::Lantern && self.has_lantern_carried) || ground_lit {
            self.lantern_fuel = (self.lantern_fuel - DT).max(0.0);
            if self.lantern_fuel <= 0.0 {
                if let Some(gl) = &mut self.ground_lantern {
                    gl.lit = false;
                }
            }
        }
        if let Some(gl) = &mut self.ground_lantern {
            gl.age_secs += DT;
        }
        // Torch fuel
        if self.hands == WeaponKind::Torch {
            let rate = self.torch_fuel_rate_mult();
            if let Some(f0) = self.torch_fuels.first_mut() {
                *f0 = (*f0 - DT * rate).max(0.0);
                if *f0 <= 0.0 {
                    self.torch_fuels.remove(0);
                    if let Some(ShortActionKind::TossTorch {
                        prev_hands,
                        released: false,
                        ..
                    }) = self.short_action
                    {
                        self.short_action = None;
                        self.short_action_ticks = 0;
                        self.hands = if prev_hands == WeaponKind::Torch {
                            WeaponKind::None
                        } else {
                            prev_hands
                        };
                    } else if self.torch_fuels.is_empty() {
                        self.hands = WeaponKind::None;
                    }
                }
            } else {
                self.hands = WeaponKind::None;
            }
        }
        if self.glow_rem > 0.0 {
            self.glow_rem = (self.glow_rem - DT).max(0.0);
        }

        // Attached slurper hunger drain (`-3 hunger / 2s`)
        if self.slurper_on_head {
            if self.slurper_drain_ticks > 0 {
                self.slurper_drain_ticks -= 1;
            }
            if self.slurper_drain_ticks == 0 {
                self.slurper_drain_ticks = SLURPER_HUNGER_DRAIN_INTERVAL_TICKS;
                self.hunger = (self.hunger - SLURPER_HUNGER_DRAIN_AMT).max(0.0);
            }
        }

        // Hunger drain & starvation
        self.hunger = (self.hunger - WILSON_HUNGER_DRAIN_PER_SEC * DT).max(0.0);
        if self.hunger <= 0.0 {
            self.hp = (self.hp - WILSON_STARVE_DPS * DT).max(0.0);
            if self.hp <= 0.0 {
                self.dead = true;
                return (0.0, false);
            }
        }

        // Coldness wear-off: P1-8 (`freezable.lua:15-19`) decrements `-1` per `3.0s` (so `+2` persists `6.0s`!)
        if self.cold_wearoff_rem > 0.0 {
            self.cold_wearoff_rem = (self.cold_wearoff_rem - DT).max(0.0);
            if self.cold_wearoff_rem <= 0.0 && self.coldness > 0.0 {
                self.coldness = (self.coldness - 1.0).max(0.0);
                if self.coldness > 0.0 {
                    self.cold_wearoff_rem = WILSON_COLDNESS_WEAROFF_SECS;
                }
            }
        }
        if self.chill_rem > 0.0 {
            self.chill_rem = (self.chill_rem - DT).max(0.0);
        }

        // Timers (`CX-25a`: exact integer tick attack deadline!)
        self.swing_cd = (self.attack_ready_tick.saturating_sub(cur_tick) as f32) * DT;
        if self.last_start_attack_rem > 0.0 {
            self.last_start_attack_rem = (self.last_start_attack_rem - DT).max(0.0);
        }
        if self.flinch_ticks > 0 {
            self.flinch_ticks -= 1;
        }
        if self.electrocute_ticks > 0 {
            self.electrocute_ticks -= 1;
        }
        if self.frozen_ticks > 0 {
            self.frozen_ticks -= 1;
        }

        // Crafting completion (`30t`)
        if let Some(ck) = self.craft_kind {
            if self.craft_ticks > 0 {
                self.craft_ticks -= 1;
            }
            if self.craft_ticks == 0 {
                self.craft_kind = None;
                match ck {
                    CraftKind::Torch => {
                        if self.grass_cnt >= 2 && self.twigs_cnt >= 2 {
                            self.grass_cnt -= 2;
                            self.twigs_cnt -= 2;
                            if self.hands == WeaponKind::None {
                                self.torch_fuels.insert(0, TORCH_FULL_SECS);
                                self.hands = WeaponKind::Torch;
                            } else {
                                self.torch_fuels.push(TORCH_FULL_SECS);
                            }
                        }
                    }
                    CraftKind::RopeForHat | CraftKind::RopeForArmorwood => {
                        if self.grass_cnt >= 3 {
                            self.grass_cnt -= 3;
                            self.rope_cnt += 1;
                        }
                    }
                    CraftKind::Footballhat => {
                        if self.pigskin_cnt >= 1 && self.rope_cnt >= 1 {
                            self.pigskin_cnt -= 1;
                            self.rope_cnt -= 1;
                            if self.head_durability <= 0.0 && !self.slurper_on_head {
                                self.head_durability = ARMOR_DURABILITY;
                            } else {
                                self.push_spare_hat(ARMOR_DURABILITY);
                            }
                        }
                    }
                    CraftKind::Armorwood => {
                        if self.logs_cnt >= 8 && self.rope_cnt >= 2 {
                            self.logs_cnt -= 8;
                            self.rope_cnt -= 2;
                            if self.body_durability <= 0.0 && !self.wearing_backpack {
                                self.body_durability = ARMOR_DURABILITY;
                            } else {
                                self.push_spare_armorwood(ARMOR_DURABILITY);
                            }
                        }
                    }
                }
            }
        }

        // Eating completion (`quickeat` 12t vs MEAT `eat` 28t apply / 30t busy)
        if let Some(ek) = self.eat_kind {
            if self.eat_ticks > 0 {
                self.eat_ticks -= 1;
            }
            let should_apply = match ek {
                EatKind::Glowberry | EatKind::QuickHeal => self.eat_ticks == 0 && !self.eat_applied,
                EatKind::MeatHeal => {
                    self.eat_ticks <= (MEAT_EAT_BUSY_TICKS - MEAT_EAT_APPLY_TICKS) && !self.eat_applied
                }
            };
            if should_apply {
                self.eat_applied = true;
                match ek {
                    EatKind::Glowberry => {
                        if self.glow_cnt > 0 {
                            self.glow_cnt -= 1;
                            self.glow_rem = GLOWBERRY_DURATION_SECS;
                            self.hp = (self.hp + 3.0).min(WILSON_MAX_HP);
                            self.hunger = (self.hunger + 12.5).min(WILSON_MAX_HUNGER);
                            self.sanity = (self.sanity - 10.0).max(0.0);
                            self.sync_insanity();
                        }
                    }
                    EatKind::QuickHeal => {
                        // Priority: trailmix (+30) > butterflymuffin (+20) > blue_cap (+20/-15) > wings (+8)
                        if self.trailmix_cnt > 0 {
                            self.trailmix_cnt -= 1;
                            self.hp = (self.hp + 30.0).min(WILSON_MAX_HP);
                            self.hunger = (self.hunger + 12.5).min(WILSON_MAX_HUNGER);
                            self.sanity = (self.sanity + 5.0).min(WILSON_MAX_SANITY);
                            self.sync_insanity();
                        } else if self.muffin_cnt > 0 {
                            self.muffin_cnt -= 1;
                            self.hp = (self.hp + 20.0).min(WILSON_MAX_HP);
                            self.hunger = (self.hunger + 37.5).min(WILSON_MAX_HUNGER);
                            self.sanity = (self.sanity + 5.0).min(WILSON_MAX_SANITY);
                            self.sync_insanity();
                        } else if self.blue_cap_cnt > 0 {
                            self.blue_cap_cnt -= 1;
                            self.hp = (self.hp + 20.0).min(WILSON_MAX_HP);
                            self.hunger = (self.hunger + 12.5).min(WILSON_MAX_HUNGER);
                            self.sanity = (self.sanity - 15.0).max(0.0);
                            self.sync_insanity();
                        } else if self.wings_cnt > 0 {
                            self.wings_cnt -= 1;
                            self.hp = (self.hp + 8.0).min(WILSON_MAX_HP);
                            self.hunger = (self.hunger + 9.375).min(WILSON_MAX_HUNGER);
                        }
                    }
                    EatKind::MeatHeal => {
                        // Priority: perogies (+40) > meat_dried (+20/+15) > smallmeat_dried (+8/+10)
                        if self.perogies_cnt > 0 {
                            self.perogies_cnt -= 1;
                            self.hp = (self.hp + 40.0).min(WILSON_MAX_HP);
                            self.hunger = (self.hunger + 37.5).min(WILSON_MAX_HUNGER);
                            self.sanity = (self.sanity + 5.0).min(WILSON_MAX_SANITY);
                            self.sync_insanity();
                        } else if self.jerky_cnt > 0 {
                            self.jerky_cnt -= 1;
                            self.hp = (self.hp + 20.0).min(WILSON_MAX_HP);
                            self.hunger = (self.hunger + 25.0).min(WILSON_MAX_HUNGER);
                            self.sanity = (self.sanity + 15.0).min(WILSON_MAX_SANITY);
                            self.sync_insanity();
                        } else if self.small_jerky_cnt > 0 {
                            self.small_jerky_cnt -= 1;
                            self.hp = (self.hp + 8.0).min(WILSON_MAX_HP);
                            self.hunger = (self.hunger + 12.5).min(WILSON_MAX_HUNGER);
                            self.sanity = (self.sanity + 10.0).min(WILSON_MAX_SANITY);
                            self.sync_insanity();
                        }
                    }
                }
            }
            if self.eat_ticks == 0 {
                self.eat_kind = None;
                self.eat_applied = false;
            }
        }

        // Pan Flute (`F30` pulse, `F52` busy clear)
        let mut panflute_pulsed_now = false;
        if self.panflute_ticks > 0 {
            self.panflute_ticks -= 1;
            let elapsed = PANFLUTE_BUSY_TICKS - self.panflute_ticks;
            if elapsed >= PANFLUTE_PULSE_TICKS && !self.panflute_pulsed {
                self.panflute_pulsed = true;
                if self.panflute_uses > 0 {
                    self.panflute_uses -= 1;
                    panflute_pulsed_now = true;
                }
            }
            if self.panflute_ticks == 0 {
                self.panflute_pulsed = false;
            }
        }

        // Lighting update
        self.update_lighting(arena, hazards, burning_mob_lights);

        // Sanity drain
        let base_san = if !arena.needs_light {
            0.0
        } else if self.in_light {
            WILSON_LIT_SANITY_DRAIN_PS
        } else {
            WILSON_DARK_SANITY_DRAIN_PS
        };
        let total_san_drain = base_san + extra_sanity_drain_ps;
        if total_san_drain > 0.0 {
            self.sanity = (self.sanity - total_san_drain * DT).max(0.0);
            self.sync_insanity();
        }

        // Charlie darkness strike (`U(5, 10)s` first, `U(5, 11)s` repeat)
        let mut charlie_hp_dmg = 0.0f32;
        if !self.in_light {
            if self.dark_ticks == 0 {
                self.charlie_target = if self.charlie_has_struck {
                    rng.range_f32(CHARLIE_REPEAT_MIN_SECS, CHARLIE_REPEAT_MAX_SECS)
                } else {
                    rng.range_f32(CHARLIE_FIRST_MIN_SECS, CHARLIE_FIRST_MAX_SECS)
                };
            }
            self.dark_ticks += 1;
            self.dark_timer += DT;
            if self.dark_timer >= self.charlie_target {
                self.dark_timer = 0.0;
                self.charlie_has_struck = true;
                self.charlie_hits += 1;
                self.charlie_target = rng.range_f32(CHARLIE_REPEAT_MIN_SECS, CHARLIE_REPEAT_MAX_SECS);
                self.sanity = (self.sanity + CHARLIE_SANITY_DELTA).max(0.0);
                self.sync_insanity();
                charlie_hp_dmg = self.apply_damage_ext(cur_tick, CHARLIE_RAW_DAMAGE, false, false, false);
                // P1-11 (`SGwilson.lua:12868`): `hit_darkness` stuns for `24t` (`0.800s`), NOT `6t`!
                if !self.dead {
                    self.flinch_ticks = self.flinch_ticks.max(WILSON_CHARLIE_FLINCH_TICKS);
                }
            }
        } else {
            self.dark_ticks = 0;
            self.dark_timer = 0.0;
            self.charlie_has_struck = false;
        }

        (charlie_hp_dmg, panflute_pulsed_now)
    }
}
