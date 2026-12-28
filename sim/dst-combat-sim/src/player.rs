//! Authoritative 30 Hz Wilson engine (`combat_v2`, DST Build `768999`).
//!
//! Models exact weapon cadence (`13t` armed F8/F13 vs `24t` unarmed punch),
//! abstract weapon/armor stats (`ruins_bat`, `nightsword`, `hambat`, `tentaclespike`, `batbat`,
//! `spear`, `axe`, `goldenaxe`, `pickaxe`, `goldenpickaxe`, `shovel`, `hammer`, `cane`;
//! `armorgrass`, `armorwood`, `footballhat`, `armormarble`, `slurtlehat`, `ruinshat`, `armorruins`),
//! multi-armor `max(head, body)` HP absorption with proportional durability split, attached `slurper`
//! head-slot knockoff & `0t` instant `DETACH_HEAD`, full lighting + `wormlight_lesser` `<1.95u`
//! pinhole + Charlie darkness, `quickeat` (`12t`) vs MEAT `eat` (`30t`), `PLAY_PANFLUTE` (`F30`/`F52`),
//! field-craftable `CRAFT_TORCH`/`CRAFT_ARMOR`/`CRAFT_WEAPON` with exact `builder.lua:749-768`
//! auto-equip-only-if-empty rule, wetness, electrocute stun (`20t`), coldness/freeze, and loot pickup.

use crate::arena::{dist, ArenaState};
use crate::config::*;
use crate::hazards::{GearItem, GroundLoot, HazardWorld, LootItem};
use crate::latency::VerbAction;
use crate::rng::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum WeaponKind {
    None = 0,
    RuinsBat = 1,
    NightSword = 2,
    Hambat = 3,
    TentacleSpike = 4,
    BatBat = 5,
    Spear = 6,
    Axe = 7,
    GoldenAxe = 8,
    Pickaxe = 9,
    GoldenPickaxe = 10,
    Shovel = 11,
    Hammer = 12,
    Cane = 13,
    Lantern = 14,
    Torch = 15,
}

impl WeaponKind {
    /// Maps to `self_state[26..30]` (`hands_role_onehot[4]`):
    /// `0=unarmed`, `1=melee_weapon`, `2=light_source`, `3=speed_tool`.
    #[inline]
    pub fn hands_role_idx(self) -> usize {
        match self {
            Self::None => 0,
            Self::Lantern | Self::Torch => 2,
            Self::Cane => 3,
            _ => 1,
        }
    }

    /// True if this weapon is a primary combat melee weapon (not bare hands, light, or pure cane).
    #[inline]
    pub fn is_combat_melee(self) -> bool {
        !matches!(self, Self::None | Self::Lantern | Self::Torch | Self::Cane)
    }

    /// P1-9 (`SGwilson.lua:10942`, `mininglantern.lua:247`): ANY held item (`weapon`/`tool`/`light`)
    /// uses `13t` swing cadence (`atk_pre`+`atk`); only `None` uses `24t` unarmed `punch`.
    #[inline]
    pub fn is_armed_melee(self) -> bool {
        !matches!(self, Self::None)
    }

    /// Movement speed multiplier while equipped in `HANDS` (`cane` 1.25x, `ruins_bat` 1.10x).
    #[inline]
    pub fn speed_mult(self) -> f32 {
        match self {
            Self::Cane => CANE_SPEED_MULT,
            Self::RuinsBat => RUINS_BAT_SPEED_MULT,
            _ => 1.0,
        }
    }

    /// Sanity drain per second while held (`nightsword` `-20/min = -0.3333/s`).
    #[inline]
    pub fn sanity_drain_ps(self) -> f32 {
        match self {
            Self::NightSword => NIGHTSWORD_SANITY_DRAIN_PS,
            _ => 0.0,
        }
    }

    /// Base full durability uses (`0.0` for non-finite-use items like `hambat`/`cane`/`lantern`/`torch`).
    #[inline]
    pub fn max_uses(self) -> f32 {
        match self {
            Self::RuinsBat => RUINS_BAT_USES,
            Self::NightSword => NIGHTSWORD_USES,
            Self::TentacleSpike => TENTACLESPIKE_USES,
            Self::BatBat => BATBAT_USES,
            Self::Spear => SPEAR_USES,
            Self::Axe => AXE_USES,
            Self::GoldenAxe => GOLDENAXE_USES,
            Self::Pickaxe => PICKAXE_USES,
            Self::GoldenPickaxe => GOLDENPICKAXE_USES,
            Self::Shovel => SHOVEL_USES,
            Self::Hammer => HAMMER_USES,
            _ => 0.0,
        }
    }

    /// Base damage for a given weapon kind (hambat damage depends on freshness; returns max here).
    #[inline]
    pub fn base_damage(self) -> f32 {
        match self {
            Self::RuinsBat => RUINS_BAT_DAMAGE,
            Self::NightSword => NIGHTSWORD_DAMAGE,
            Self::Hambat => HAMBAT_BASE_DAMAGE,
            Self::TentacleSpike => TENTACLESPIKE_DAMAGE,
            Self::BatBat => BATBAT_DAMAGE,
            Self::Spear => SPEAR_DAMAGE,
            Self::Axe | Self::GoldenAxe => AXE_DAMAGE,
            Self::Pickaxe | Self::GoldenPickaxe => PICKAXE_DAMAGE,
            Self::Shovel => SHOVEL_DAMAGE,
            Self::Hammer => HAMMER_DAMAGE,
            Self::Cane => CANE_DAMAGE,
            Self::Torch => TORCH_DAMAGE,
            Self::Lantern | Self::None => UNARMED_DAMAGE,
        }
    }

    pub fn prefab(self) -> Option<&'static str> {
        match self {
            Self::None => None,
            Self::RuinsBat => Some("ruins_bat"),
            Self::NightSword => Some("nightsword"),
            Self::Hambat => Some("hambat"),
            Self::TentacleSpike => Some("tentaclespike"),
            Self::BatBat => Some("batbat"),
            Self::Spear => Some("spear"),
            Self::Axe => Some("axe"),
            Self::GoldenAxe => Some("goldenaxe"),
            Self::Pickaxe => Some("pickaxe"),
            Self::GoldenPickaxe => Some("goldenpickaxe"),
            Self::Shovel => Some("shovel"),
            Self::Hammer => Some("hammer"),
            Self::Cane => Some("cane"),
            Self::Lantern => Some("lantern"),
            Self::Torch => Some("torch"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ArmorKind {
    ArmorGrass = 0,
    ArmorWood = 1,
    FootballHat = 2,
    ArmorMarble = 3,
    SlurtleHat = 4,
    RuinsHat = 5,
    ArmorRuins = 6,
}

impl ArmorKind {
    #[inline]
    pub fn is_head(self) -> bool {
        matches!(self, Self::FootballHat | Self::SlurtleHat | Self::RuinsHat)
    }

    #[inline]
    pub fn is_body(self) -> bool {
        !self.is_head()
    }

    #[inline]
    pub fn absorb(self) -> f32 {
        match self {
            Self::ArmorGrass => ARMORGRASS_ABSORB,
            Self::ArmorWood | Self::FootballHat => ARMOR_ABSORB,
            Self::ArmorMarble => ARMORMARBLE_ABSORB,
            Self::SlurtleHat => SLURTLEHAT_ABSORB,
            Self::RuinsHat => RUINSHAT_ABSORB,
            Self::ArmorRuins => ARMORRUINS_ABSORB,
        }
    }

    #[inline]
    pub fn max_durability(self) -> f32 {
        match self {
            Self::ArmorGrass => ARMORGRASS_DURABILITY,
            Self::ArmorWood | Self::FootballHat => ARMOR_DURABILITY,
            Self::ArmorMarble => ARMORMARBLE_DURABILITY,
            Self::SlurtleHat => SLURTLEHAT_DURABILITY,
            Self::RuinsHat => RUINSHAT_DURABILITY,
            Self::ArmorRuins => ARMORRUINS_DURABILITY,
        }
    }

    #[inline]
    pub fn speed_mult(self) -> f32 {
        match self {
            Self::ArmorMarble => ARMORMARBLE_SPEED_MULT,
            _ => 1.0,
        }
    }

    #[inline]
    pub fn sanity_gain_ps(self) -> f32 {
        match self {
            Self::ArmorRuins => ARMORRUINS_SANITY_GAIN_PS,
            _ => 0.0,
        }
    }

    pub fn prefab(self) -> &'static str {
        match self {
            Self::ArmorGrass => "armorgrass",
            Self::ArmorWood => "armorwood",
            Self::FootballHat => "footballhat",
            Self::ArmorMarble => "armormarble",
            Self::SlurtleHat => "slurtlehat",
            Self::RuinsHat => "ruinshat",
            Self::ArmorRuins => "armorruins",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArmorPiece {
    pub kind: ArmorKind,
    pub durability: f32,
}

impl ArmorPiece {
    pub fn new(kind: ArmorKind, pct: f32) -> Self {
        Self {
            kind,
            durability: pct.clamp(0.01, 1.0) * kind.max_durability(),
        }
    }

    #[inline]
    pub fn full(kind: ArmorKind) -> Self {
        Self {
            kind,
            durability: kind.max_durability(),
        }
    }

    #[inline]
    pub fn pct(&self) -> f32 {
        (self.durability / self.kind.max_durability()).clamp(0.0, 1.0)
    }

    #[inline]
    pub fn score(&self) -> f32 {
        self.kind.absorb() * 100.0 + self.pct()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CraftKind {
    Torch,
    RopeForArmor,
    Footballhat,
    Armorwood,
    Armorgrass,
    RopeForWeapon,
    Hambat,
    Spear,
    Axe,
    Pickaxe,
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
    PickupLoot {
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

/// Complete starting kit specification for scenarios & randomization (`combat_v2`).
#[derive(Clone, Debug)]
pub struct StartingKit {
    pub hp: f32,
    pub hunger: f32,
    pub sanity: f32,
    pub wetness: f32,
    pub initial_hands: WeaponKind,
    // Abstract weapons
    pub ruins_bat_uses: f32,
    pub nightsword_uses: f32,
    pub has_hambat: bool,
    pub hambat_freshness: f32,
    pub tentaclespike_uses: f32,
    pub batbat_uses: f32,
    pub spear_uses: f32,
    pub axe_uses: f32,
    pub spare_axes: u8,
    pub golden_axe_uses: f32,
    pub pickaxe_uses: f32,
    pub golden_pickaxe_uses: f32,
    pub shovel_uses: f32,
    pub hammer_uses: f32,
    pub has_cane: bool,
    // Armor (abstract kinds + convenience footballhat/armorwood percentages)
    pub head_kind: ArmorKind,
    pub head_pct: f32,
    pub spare_hats: u32,
    pub spare_head_pieces: Vec<ArmorPiece>,
    pub body_kind: ArmorKind,
    pub body_pct: f32,
    pub spare_armorwood: u32,
    pub spare_body_pieces: Vec<ArmorPiece>,
    pub wearing_backpack: bool,
    /// `rev 13`: Electric-insulating HEAD equip (`eyebrellahat`: `absorb = 0.0`, `IsInsulated() = true`).
    pub head_insulated: bool,
    /// `rev 13`: Electric-insulating BODY equip (`raincoat`: `absorb = 0.0`, `IsInsulated() = true`).
    pub body_insulated: bool,
    /// `rev 13`: Magiluminescence (`yellowamulet` in BODY slot: `1.20x` speed, `2.0u` hands-free light, `+2/min` sanity, `480s` fuel).
    pub wearing_yellowamulet: bool,
    pub yellowamulet_pct: f32,
    // Lights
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
    /// Raw `meat` count (usable for Ham Bat craft & triggers bunnyman aggro — NEVER eggs!).
    pub raw_meat_or_egg_cnt: u32,
    /// Bird/tallbird egg count (`FOODTYPE.MEAT` -> triggers bunnyman aggro, NEVER crafts Ham Bat!).
    pub egg_cnt: u32,
    // Light consumables & crafting materials
    pub glow_cnt: u32,
    pub bulb_cnt: u32,
    pub grass_cnt: u32,
    pub twigs_cnt: u32,
    pub flint_cnt: u32,
    pub logs_cnt: u32,
    pub rope_cnt: u32,
    pub pigskin_cnt: u32,
    pub knows_rope: bool,
    pub knows_axe: bool,
    pub knows_footballhat: bool,
    pub knows_armorwood: bool,
    pub knows_armorgrass: bool,
    pub knows_spear: bool,
    pub knows_hambat: bool,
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
            ruins_bat_uses: 0.0,
            nightsword_uses: 0.0,
            has_hambat: false,
            hambat_freshness: 0.0,
            tentaclespike_uses: 0.0,
            batbat_uses: 0.0,
            spear_uses: 0.0,
            axe_uses: AXE_USES,
            spare_axes: 0,
            golden_axe_uses: 0.0,
            pickaxe_uses: 0.0,
            golden_pickaxe_uses: 0.0,
            shovel_uses: 0.0,
            hammer_uses: 0.0,
            has_cane: false,
            head_kind: ArmorKind::FootballHat,
            head_pct: 0.0,
            spare_hats: 0,
            spare_head_pieces: Vec::new(),
            body_kind: ArmorKind::ArmorWood,
            body_pct: 1.0,
            spare_armorwood: 0,
            spare_body_pieces: Vec::new(),
            wearing_backpack: false,
            head_insulated: false,
            body_insulated: false,
            wearing_yellowamulet: false,
            yellowamulet_pct: 0.0,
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
            egg_cnt: 0,
            glow_cnt: 0,
            bulb_cnt: 0,
            grass_cnt: 4,
            twigs_cnt: 4,
            flint_cnt: 0,
            logs_cnt: 0,
            rope_cnt: 0,
            pigskin_cnt: 0,
            knows_rope: true,
            knows_axe: true,
            knows_footballhat: true,
            knows_armorwood: true,
            knows_armorgrass: true,
            knows_spear: true,
            knows_hambat: false,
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
    pub wetness: f32,  // 0.0..=1.0
    pub coldness: f32, // 0.0..=4.0 (freezes at >= 4.0)
    pub cold_wearoff_rem: f32,
    pub chill_rem: f32, // Client-visible 3.0s timer after nearby icehound death

    pub move_dir: u8,
    pub moving: bool,
    pub on_road: bool,
    pub on_web: bool,

    // Weapons & Melee
    pub hands: WeaponKind,
    pub ruins_bat_uses: f32,
    pub nightsword_uses: f32,
    pub has_hambat: bool,
    pub hambat_freshness: f32,
    pub tentaclespike_uses: f32,
    pub batbat_uses: f32,
    pub spear_uses: f32,
    pub axe_uses: f32,
    pub golden_axe_uses: f32,
    pub pickaxe_uses: f32,
    pub golden_pickaxe_uses: f32,
    pub shovel_uses: f32,
    pub hammer_uses: f32,
    pub has_cane: bool,
    /// Stowed duplicate weapons (e.g. spare axes, freshly crafted replacements while holding a low-use weapon).
    pub spare_weapons: Vec<(WeaponKind, f32)>,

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
    pub electrocute_ticks: u32,            // 20t (0.667s)
    pub electrocute_immune_until_tick: u64, // CX-22: prevents instant re-trigger during noelectrocute
    pub last_stun_tick: u64,               // CX-22: `PLAYERSTUNLOCK.RARELY` (1.5s = 45t) for bees
    pub frozen_ticks: u32,                 // 180t (6.0s)
    pub craft_kind: Option<CraftKind>,
    pub craft_ticks: u32, // 30t dolongaction
    pub eat_kind: Option<EatKind>,
    pub eat_ticks: u32, // 12t quickeat / 30t meat eat
    pub eat_applied: bool,
    pub short_action: Option<ShortActionKind>,
    pub short_action_ticks: u32,
    pub panflute_ticks: u32, // 1..=52 (F30 pulse, F52 busy clear)
    pub panflute_pulsed: bool,

    // Abstract Armor & Head Slurper (`CX-10` exact durability conservation; `CX-02` slurper preservation)
    pub head_armor: Option<ArmorPiece>,
    pub spare_head: Vec<ArmorPiece>,
    pub body_armor: Option<ArmorPiece>,
    pub spare_body: Vec<ArmorPiece>,
    pub wearing_backpack: bool,
    /// `rev 13`: Electric-insulating HEAD equip (`eyebrellahat`, mutually exclusive with `head_armor` / `slurper_on_head`).
    pub head_insulated: bool,
    /// `rev 13`: Electric-insulating BODY equip (`raincoat`, mutually exclusive with `body_armor` / `wearing_backpack` / `wearing_yellowamulet`).
    pub body_insulated: bool,
    /// `rev 13`: Magiluminescence (`yellowamulet`, mutually exclusive with `body_armor` / `wearing_backpack` / `body_insulated`).
    pub wearing_yellowamulet: bool,
    pub yellowamulet_fuel: f32,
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

    // Consumables, Crafting mats & Loot inventory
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
    pub egg_cnt: u32,
    pub other_meat_cnt: u32, // monstermeat / smallmeat / froglegs / batwing (triggers bunnyman meat aggro!)
    pub carrot_cnt: u32,
    pub misc_loot_cnt: u32,
    pub glow_cnt: u32,
    pub bulb_cnt: u32,
    pub grass_cnt: u32,
    pub twigs_cnt: u32,
    pub flint_cnt: u32,
    pub logs_cnt: u32,
    pub rope_cnt: u32,
    pub pigskin_cnt: u32,
    pub knows_rope: bool,
    pub knows_axe: bool,
    pub knows_footballhat: bool,
    pub knows_armorwood: bool,
    pub knows_armorgrass: bool,
    pub knows_spear: bool,
    pub knows_hambat: bool,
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
    pub armor_breaks: u16,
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
        let head_insulated = kit.head_insulated && kit.head_pct <= 0.0;
        let head_armor = if !head_insulated && kit.head_pct > 0.0 {
            Some(ArmorPiece::new(kit.head_kind, kit.head_pct))
        } else {
            None
        };
        let wearing_yellowamulet = kit.wearing_yellowamulet && !kit.wearing_backpack;
        let yellowamulet_fuel = if wearing_yellowamulet {
            let pct = if kit.yellowamulet_pct > 0.0 {
                kit.yellowamulet_pct.clamp(0.01, 1.0)
            } else {
                1.0
            };
            pct * YELLOWAMULET_FUEL_SECS
        } else {
            0.0
        };
        let body_insulated = kit.body_insulated && !kit.wearing_backpack && !wearing_yellowamulet;
        let body_armor = if kit.wearing_backpack || wearing_yellowamulet || body_insulated || kit.body_pct <= 0.0 {
            None
        } else {
            Some(ArmorPiece::new(kit.body_kind, kit.body_pct))
        };
        let mut spare_head = kit.spare_head_pieces.clone();
        for _ in 0..kit.spare_hats {
            spare_head.push(ArmorPiece::full(ArmorKind::FootballHat));
        }
        let mut spare_body = kit.spare_body_pieces.clone();
        for _ in 0..kit.spare_armorwood {
            spare_body.push(ArmorPiece::full(ArmorKind::ArmorWood));
        }
        let mut spare_weapons = Vec::with_capacity(kit.spare_axes as usize + 2);
        for _ in 0..kit.spare_axes {
            spare_weapons.push((WeaponKind::Axe, AXE_USES));
        }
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
            ruins_bat_uses: kit.ruins_bat_uses.max(0.0),
            nightsword_uses: kit.nightsword_uses.max(0.0),
            has_hambat: kit.has_hambat,
            hambat_freshness: if kit.has_hambat {
                kit.hambat_freshness.clamp(0.01, 1.0)
            } else {
                0.0
            },
            tentaclespike_uses: kit.tentaclespike_uses.max(0.0),
            batbat_uses: kit.batbat_uses.max(0.0),
            spear_uses: kit.spear_uses.max(0.0),
            axe_uses: kit.axe_uses.max(0.0),
            golden_axe_uses: kit.golden_axe_uses.max(0.0),
            pickaxe_uses: kit.pickaxe_uses.max(0.0),
            golden_pickaxe_uses: kit.golden_pickaxe_uses.max(0.0),
            shovel_uses: kit.shovel_uses.max(0.0),
            hammer_uses: kit.hammer_uses.max(0.0),
            has_cane: kit.has_cane,
            spare_weapons,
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
            head_armor,
            spare_head,
            body_armor,
            spare_body,
            wearing_backpack: kit.wearing_backpack && body_armor.is_none(),
            head_insulated,
            body_insulated,
            wearing_yellowamulet,
            yellowamulet_fuel,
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
            egg_cnt: kit.egg_cnt,
            other_meat_cnt: 0,
            carrot_cnt: 0,
            misc_loot_cnt: 0,
            glow_cnt: kit.glow_cnt,
            bulb_cnt: kit.bulb_cnt,
            grass_cnt: kit.grass_cnt,
            twigs_cnt: kit.twigs_cnt,
            flint_cnt: kit.flint_cnt,
            logs_cnt: kit.logs_cnt,
            rope_cnt: kit.rope_cnt,
            pigskin_cnt: kit.pigskin_cnt,
            knows_rope: kit.knows_rope,
            knows_axe: kit.knows_axe,
            knows_footballhat: kit.knows_footballhat,
            knows_armorwood: kit.knows_armorwood,
            knows_armorgrass: kit.knows_armorgrass,
            knows_spear: kit.knows_spear,
            knows_hambat: kit.knows_hambat,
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
            armor_breaks: 0,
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

    // -------------------------------------------------------------------------
    // Abstract Armor, Insulation & Body-Utility Queries & Equipment
    // -------------------------------------------------------------------------

    /// Exact Build `768999` `inventory:IsInsulated()` (`eyebrellahat` in HEAD or `raincoat` in BODY).
    #[inline]
    pub fn is_insulated(&self) -> bool {
        (self.head_insulated && !self.slurper_on_head) || self.body_insulated
    }

    #[inline]
    pub fn has_active_yellowamulet(&self) -> bool {
        self.wearing_yellowamulet && self.yellowamulet_fuel > 0.0
    }

    #[inline]
    pub fn head_slot_empty(&self) -> bool {
        self.head_armor.is_none() && !self.slurper_on_head && !self.head_insulated
    }

    #[inline]
    pub fn body_slot_empty(&self) -> bool {
        self.body_armor.is_none()
            && !self.wearing_backpack
            && !self.wearing_yellowamulet
            && !self.body_insulated
    }

    #[inline]
    pub fn head_durability(&self) -> f32 {
        if self.slurper_on_head {
            0.0
        } else {
            self.head_armor.map_or(0.0, |a| a.durability)
        }
    }

    #[inline]
    pub fn body_durability(&self) -> f32 {
        self.body_armor.map_or(0.0, |a| a.durability)
    }

    #[inline]
    pub fn head_absorb(&self) -> f32 {
        if self.slurper_on_head {
            0.0
        } else {
            self.head_armor.map_or(0.0, |a| if a.durability > 0.0 { a.kind.absorb() } else { 0.0 })
        }
    }

    #[inline]
    pub fn body_absorb(&self) -> f32 {
        self.body_armor.map_or(0.0, |a| if a.durability > 0.0 { a.kind.absorb() } else { 0.0 })
    }

    #[inline]
    pub fn effective_armor_absorb(&self) -> f32 {
        self.head_absorb().max(self.body_absorb())
    }

    #[inline]
    pub fn head_pct(&self) -> f32 {
        if self.slurper_on_head {
            0.0
        } else {
            self.head_armor.map_or(0.0, |a| a.pct())
        }
    }

    #[inline]
    pub fn body_pct(&self) -> f32 {
        self.body_armor.map_or(0.0, |a| a.pct())
    }

    #[inline]
    pub fn spare_head_cnt(&self) -> u32 {
        self.spare_head.len() as u32
    }

    #[inline]
    pub fn best_spare_head_absorb(&self) -> f32 {
        self.spare_head
            .iter()
            .map(|a| a.kind.absorb())
            .fold(0.0f32, f32::max)
    }

    #[inline]
    pub fn spare_body_cnt(&self) -> u32 {
        self.spare_body.len() as u32
    }

    #[inline]
    pub fn best_spare_body_absorb(&self) -> f32 {
        self.spare_body
            .iter()
            .map(|a| a.kind.absorb())
            .fold(0.0f32, f32::max)
    }

    pub fn push_spare_head(&mut self, piece: ArmorPiece) {
        if piece.durability > 0.0 {
            self.spare_head.push(piece);
            self.inv_free_slots = self.inv_free_slots.saturating_sub(1);
        }
    }

    pub fn pop_best_spare_head(&mut self) -> Option<ArmorPiece> {
        let (idx, _) = self
            .spare_head
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.score().total_cmp(&b.1.score()))?;
        let p = self.spare_head.swap_remove(idx);
        self.inv_free_slots = (self.inv_free_slots + 1).min(15);
        Some(p)
    }

    pub fn push_spare_body(&mut self, piece: ArmorPiece) {
        if piece.durability > 0.0 {
            self.spare_body.push(piece);
            self.inv_free_slots = self.inv_free_slots.saturating_sub(1);
        }
    }

    pub fn pop_best_spare_body(&mut self) -> Option<ArmorPiece> {
        let (idx, _) = self
            .spare_body
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.score().total_cmp(&b.1.score()))?;
        let p = self.spare_body.swap_remove(idx);
        self.inv_free_slots = (self.inv_free_slots + 1).min(15);
        Some(p)
    }

    #[inline]
    pub fn can_equip_best_head_armor(&self) -> bool {
        if self.slurper_on_head || self.spare_head.is_empty() {
            return false;
        }
        // Do not recklessly strip `eyebrellahat` electric insulation while body armor is healthy!
        if self.head_insulated && self.body_pct() > 0.0 {
            return false;
        }
        let best = self
            .spare_head
            .iter()
            .max_by(|a, b| a.score().total_cmp(&b.score()))
            .unwrap();
        match self.head_armor {
            None => true,
            Some(cur) => {
                best.kind.absorb() > cur.kind.absorb() + 0.01
                    || (best.kind.absorb() >= cur.kind.absorb() - 0.01
                        && cur.pct() < 0.25
                        && best.pct() > cur.pct() + 0.15)
            }
        }
    }

    #[inline]
    pub fn can_equip_best_body_armor(&self, preserve_backpack: bool) -> bool {
        if self.spare_body.is_empty() {
            return false;
        }
        if preserve_backpack && self.wearing_backpack && self.head_pct() > 0.0 {
            return false;
        }
        // `rev 13`: Do NOT recklessly overwrite worn `YellowAmulet` or `Raincoat` while head armor is intact!
        if (self.wearing_yellowamulet || self.body_insulated) && self.head_pct() > 0.0 {
            return false;
        }
        let best = self
            .spare_body
            .iter()
            .max_by(|a, b| a.score().total_cmp(&b.score()))
            .unwrap();
        match self.body_armor {
            None => true,
            Some(cur) => {
                best.kind.absorb() > cur.kind.absorb() + 0.01
                    || (best.kind.absorb() >= cur.kind.absorb() - 0.01
                        && cur.pct() < 0.25
                        && best.pct() > cur.pct() + 0.15)
            }
        }
    }

    pub fn equip_best_head_armor(&mut self) -> bool {
        if !self.can_equip_best_head_armor() {
            return false;
        }
        self.exit_swing();
        if self.head_insulated {
            self.head_insulated = false;
        }
        if let Some(new_piece) = self.pop_best_spare_head() {
            if let Some(old_piece) = self.head_armor.replace(new_piece) {
                self.push_spare_head(old_piece);
            }
            return true;
        }
        false
    }

    pub fn equip_best_body_armor(&mut self, preserve_backpack: bool, hazards: &mut HazardWorld) -> bool {
        if !self.can_equip_best_body_armor(preserve_backpack) {
            return false;
        }
        self.exit_swing();
        if self.wearing_backpack {
            self.wearing_backpack = false;
            hazards.spawn_voluntary_dropped_gear(self.x, self.z, GearItem::Backpack);
        }
        if self.wearing_yellowamulet {
            self.wearing_yellowamulet = false;
            self.yellowamulet_fuel = 0.0;
        }
        if self.body_insulated {
            self.body_insulated = false;
        }
        if let Some(new_piece) = self.pop_best_spare_body() {
            if let Some(old_piece) = self.body_armor.replace(new_piece) {
                self.push_spare_body(old_piece);
            }
            return true;
        }
        false
    }

    // -------------------------------------------------------------------------
    // Abstract Weapon Queries & Equipment
    // -------------------------------------------------------------------------

    #[inline]
    pub fn hambat_damage(&self) -> f32 {
        if self.has_hambat {
            HAMBAT_BASE_DAMAGE * (HAMBAT_MIN_MULT + (1.0 - HAMBAT_MIN_MULT) * self.hambat_freshness)
        } else {
            0.0
        }
    }

    #[inline]
    pub fn weapon_uses_primary(&self, kind: WeaponKind) -> f32 {
        match kind {
            WeaponKind::RuinsBat => self.ruins_bat_uses,
            WeaponKind::NightSword => self.nightsword_uses,
            WeaponKind::Hambat => if self.has_hambat { 50.0 } else { 0.0 },
            WeaponKind::TentacleSpike => self.tentaclespike_uses,
            WeaponKind::BatBat => self.batbat_uses,
            WeaponKind::Spear => self.spear_uses,
            WeaponKind::Axe => self.axe_uses,
            WeaponKind::GoldenAxe => self.golden_axe_uses,
            WeaponKind::Pickaxe => self.pickaxe_uses,
            WeaponKind::GoldenPickaxe => self.golden_pickaxe_uses,
            WeaponKind::Shovel => self.shovel_uses,
            WeaponKind::Hammer => self.hammer_uses,
            WeaponKind::Cane => if self.has_cane { 50.0 } else { 0.0 },
            WeaponKind::Lantern => if self.has_lantern_carried { self.lantern_fuel } else { 0.0 },
            WeaponKind::Torch => self.active_torch_fuel(),
            WeaponKind::None => 50.0,
        }
    }

    #[inline]
    pub fn eq_weapon_damage(&self) -> f32 {
        match self.hands {
            WeaponKind::RuinsBat if self.ruins_bat_uses > 0.0 => RUINS_BAT_DAMAGE,
            WeaponKind::NightSword if self.nightsword_uses > 0.0 => NIGHTSWORD_DAMAGE,
            WeaponKind::Hambat if self.has_hambat => self.hambat_damage(),
            WeaponKind::TentacleSpike if self.tentaclespike_uses > 0.0 => TENTACLESPIKE_DAMAGE,
            WeaponKind::BatBat if self.batbat_uses > 0.0 => BATBAT_DAMAGE,
            WeaponKind::Spear if self.spear_uses > 0.0 => SPEAR_DAMAGE,
            WeaponKind::Axe if self.axe_uses > 0.0 => AXE_DAMAGE,
            WeaponKind::GoldenAxe if self.golden_axe_uses > 0.0 => AXE_DAMAGE,
            WeaponKind::Pickaxe if self.pickaxe_uses > 0.0 => PICKAXE_DAMAGE,
            WeaponKind::GoldenPickaxe if self.golden_pickaxe_uses > 0.0 => PICKAXE_DAMAGE,
            WeaponKind::Shovel if self.shovel_uses > 0.0 => SHOVEL_DAMAGE,
            WeaponKind::Hammer if self.hammer_uses > 0.0 => HAMMER_DAMAGE,
            WeaponKind::Cane if self.has_cane => CANE_DAMAGE,
            WeaponKind::Torch if !self.torch_fuels.is_empty() => TORCH_DAMAGE,
            _ => UNARMED_DAMAGE,
        }
    }

    #[inline]
    pub fn eq_weapon_pct(&self) -> f32 {
        match self.hands {
            WeaponKind::None | WeaponKind::Cane => 1.0,
            WeaponKind::Hambat => self.hambat_freshness.clamp(0.0, 1.0),
            WeaponKind::Lantern => self.lantern_pct(),
            WeaponKind::Torch => (self.active_torch_fuel() / TORCH_FULL_SECS).clamp(0.0, 1.0),
            w => {
                let m = w.max_uses();
                if m > 0.0 {
                    (self.weapon_uses_primary(w) / m).clamp(0.0, 1.0)
                } else {
                    1.0
                }
            }
        }
    }

    #[inline]
    pub fn eq_weapon_hits_rem(&self) -> f32 {
        match self.hands {
            WeaponKind::None | WeaponKind::Hambat | WeaponKind::Cane => 50.0,
            WeaponKind::Lantern | WeaponKind::Torch => 50.0,
            w => self.weapon_uses_primary(w).max(0.0),
        }
    }

    #[inline]
    pub fn eq_weapon_range(&self) -> f32 {
        WILSON_BASE_ATTACK_RANGE
    }

    /// Returns `(best_kind, damage, hits_rem, spare_idx_opt)` across ALL stowed combat melee weapons
    /// NOT currently held in `self.hands` (plus `spare_weapons` duplicates!).
    pub fn best_stowed_melee(&self) -> Option<(WeaponKind, f32, f32, Option<usize>)> {
        let mut best: Option<(WeaponKind, f32, f32, Option<usize>)> = None;
        let mut consider = |kind: WeaponKind, dmg: f32, hits: f32, sp_idx: Option<usize>| {
            if dmg <= 0.0 || hits <= 0.0 {
                return;
            }
            let better = match best {
                None => true,
                Some((_, bd, bh, _)) => {
                    (dmg > bd + 0.05) || ((dmg - bd).abs() <= 0.05 && hits > bh)
                }
            };
            if better {
                best = Some((kind, dmg, hits, sp_idx));
            }
        };

        let primaries: [(WeaponKind, f32, f32); 12] = [
            (WeaponKind::NightSword, NIGHTSWORD_DAMAGE, self.nightsword_uses),
            (WeaponKind::RuinsBat, RUINS_BAT_DAMAGE, self.ruins_bat_uses),
            (WeaponKind::Hambat, self.hambat_damage(), if self.has_hambat { 50.0 } else { 0.0 }),
            (WeaponKind::TentacleSpike, TENTACLESPIKE_DAMAGE, self.tentaclespike_uses),
            (WeaponKind::BatBat, BATBAT_DAMAGE, self.batbat_uses),
            (WeaponKind::Spear, SPEAR_DAMAGE, self.spear_uses),
            (WeaponKind::GoldenAxe, AXE_DAMAGE, self.golden_axe_uses),
            (WeaponKind::Axe, AXE_DAMAGE, self.axe_uses),
            (WeaponKind::GoldenPickaxe, PICKAXE_DAMAGE, self.golden_pickaxe_uses),
            (WeaponKind::Pickaxe, PICKAXE_DAMAGE, self.pickaxe_uses),
            (WeaponKind::Hammer, HAMMER_DAMAGE, self.hammer_uses),
            (WeaponKind::Shovel, SHOVEL_DAMAGE, self.shovel_uses),
        ];
        for (kind, dmg, hits) in primaries {
            if kind != self.hands && hits > 0.0 {
                consider(kind, dmg, hits, None);
            }
        }
        for (idx, &(kind, uses_or_fresh)) in self.spare_weapons.iter().enumerate() {
            if !kind.is_combat_melee() || uses_or_fresh <= 0.0 {
                continue;
            }
            let (dmg, hits) = if kind == WeaponKind::Hambat {
                let d = HAMBAT_BASE_DAMAGE * (HAMBAT_MIN_MULT + (1.0 - HAMBAT_MIN_MULT) * uses_or_fresh);
                (d, 50.0)
            } else {
                (kind.base_damage(), uses_or_fresh)
            };
            consider(kind, dmg, hits, Some(idx));
        }
        best
    }

    pub fn backup_melee_count(&self) -> u32 {
        let mut cnt = 0u32;
        let check: [(WeaponKind, bool); 12] = [
            (WeaponKind::RuinsBat, self.ruins_bat_uses > 0.0),
            (WeaponKind::NightSword, self.nightsword_uses > 0.0),
            (WeaponKind::Hambat, self.has_hambat),
            (WeaponKind::TentacleSpike, self.tentaclespike_uses > 0.0),
            (WeaponKind::BatBat, self.batbat_uses > 0.0),
            (WeaponKind::Spear, self.spear_uses > 0.0),
            (WeaponKind::Axe, self.axe_uses > 0.0),
            (WeaponKind::GoldenAxe, self.golden_axe_uses > 0.0),
            (WeaponKind::Pickaxe, self.pickaxe_uses > 0.0),
            (WeaponKind::GoldenPickaxe, self.golden_pickaxe_uses > 0.0),
            (WeaponKind::Shovel, self.shovel_uses > 0.0),
            (WeaponKind::Hammer, self.hammer_uses > 0.0),
        ];
        for (k, owned) in check {
            if owned && k != self.hands {
                cnt += 1;
            }
        }
        for &(k, u) in &self.spare_weapons {
            if k.is_combat_melee() && u > 0.0 {
                cnt += 1;
            }
        }
        cnt
    }

    #[inline]
    pub fn has_ruins_bat_owned(&self) -> bool {
        self.ruins_bat_uses > 0.0
            || self
                .spare_weapons
                .iter()
                .any(|&(k, u)| k == WeaponKind::RuinsBat && u > 0.0)
    }

    #[inline]
    pub fn has_speed_item(&self) -> bool {
        self.has_cane || self.has_ruins_bat_owned()
    }

    #[inline]
    pub fn speed_item_mult(&self) -> f32 {
        if self.has_cane {
            CANE_SPEED_MULT
        } else if self.has_ruins_bat_owned() {
            RUINS_BAT_SPEED_MULT
        } else {
            1.0
        }
    }

    /// `rev 9` (`P0-3`): Best owned speed item (`cane 1.25x` > `ruins_bat 1.10x`) strictly faster
    /// than current equipped hands (`walk_speed_mult > current_hands_speed_mult + 0.01`).
    #[inline]
    pub fn best_speed_item(&self) -> Option<(WeaponKind, f32)> {
        let cur_mult = self.hands.speed_mult();
        if self.has_cane && CANE_SPEED_MULT > cur_mult + 0.01 {
            return Some((WeaponKind::Cane, CANE_SPEED_MULT));
        }
        if self.has_ruins_bat_owned() && RUINS_BAT_SPEED_MULT > cur_mult + 0.01 {
            return Some((WeaponKind::RuinsBat, RUINS_BAT_SPEED_MULT));
        }
        None
    }

    #[inline]
    pub fn can_equip_best_weapon(&self) -> bool {
        let Some((_, best_dmg, best_hits, _)) = self.best_stowed_melee() else {
            return false;
        };
        if !self.hands.is_combat_melee() {
            return true;
        }
        let eq_dmg = self.eq_weapon_damage();
        let eq_hits = self.eq_weapon_hits_rem();
        best_dmg > eq_dmg + 0.5 || (best_dmg >= eq_dmg - 0.5 && eq_hits <= 5.0 && best_hits > eq_hits + 5.0)
    }

    #[inline]
    pub fn can_equip_speed_item(&self) -> bool {
        self.best_speed_item().is_some()
    }

    fn set_primary_weapon_uses(&mut self, kind: WeaponKind, uses_or_fresh: f32) {
        match kind {
            WeaponKind::RuinsBat => self.ruins_bat_uses = uses_or_fresh,
            WeaponKind::NightSword => self.nightsword_uses = uses_or_fresh,
            WeaponKind::Hambat => {
                self.has_hambat = uses_or_fresh > 0.0;
                self.hambat_freshness = uses_or_fresh.clamp(0.0, 1.0);
            }
            WeaponKind::TentacleSpike => self.tentaclespike_uses = uses_or_fresh,
            WeaponKind::BatBat => self.batbat_uses = uses_or_fresh,
            WeaponKind::Spear => self.spear_uses = uses_or_fresh,
            WeaponKind::Axe => self.axe_uses = uses_or_fresh,
            WeaponKind::GoldenAxe => self.golden_axe_uses = uses_or_fresh,
            WeaponKind::Pickaxe => self.pickaxe_uses = uses_or_fresh,
            WeaponKind::GoldenPickaxe => self.golden_pickaxe_uses = uses_or_fresh,
            WeaponKind::Shovel => self.shovel_uses = uses_or_fresh,
            WeaponKind::Hammer => self.hammer_uses = uses_or_fresh,
            WeaponKind::Cane => self.has_cane = uses_or_fresh > 0.0,
            _ => {}
        }
    }

    /// Add a newly acquired or crafted weapon to inventory (or auto-equip if `hands == None` when
    /// `auto_equip_if_empty`, matching exact `builder.lua:749-768` even when a duplicate is stowed!).
    pub fn add_weapon(&mut self, kind: WeaponKind, uses_or_fresh: f32, auto_equip_if_empty: bool) {
        if uses_or_fresh <= 0.0 {
            return;
        }
        if kind == WeaponKind::Cane {
            if !self.has_cane {
                self.has_cane = true;
                if auto_equip_if_empty && self.hands == WeaponKind::None {
                    self.hands = WeaponKind::Cane;
                } else {
                    self.inv_free_slots = self.inv_free_slots.saturating_sub(1);
                }
            } else if auto_equip_if_empty && self.hands == WeaponKind::None {
                self.hands = WeaponKind::Cane;
                self.spare_weapons.push((WeaponKind::Cane, 1.0));
            } else {
                self.spare_weapons.push((WeaponKind::Cane, 1.0));
                self.inv_free_slots = self.inv_free_slots.saturating_sub(1);
            }
            return;
        }
        let primary_empty = match kind {
            WeaponKind::Hambat => !self.has_hambat,
            _ => self.weapon_uses_primary(kind) <= 0.0,
        };
        if primary_empty {
            self.set_primary_weapon_uses(kind, uses_or_fresh);
            if auto_equip_if_empty && self.hands == WeaponKind::None {
                self.hands = kind;
            } else {
                self.inv_free_slots = self.inv_free_slots.saturating_sub(1);
            }
        } else if auto_equip_if_empty && self.hands == WeaponKind::None {
            // Empty HANDS auto-equips the newly acquired copy; already-stowed primary stays in inv (`spare_weapons`)!
            let old_primary = if kind == WeaponKind::Hambat {
                self.hambat_freshness
            } else {
                self.weapon_uses_primary(kind)
            };
            self.spare_weapons.push((kind, old_primary));
            self.set_primary_weapon_uses(kind, uses_or_fresh);
            self.hands = kind;
        } else {
            // Already hold/own one of this kind and HANDS is occupied (or !auto_equip): stow new copy!
            self.spare_weapons.push((kind, uses_or_fresh));
            self.inv_free_slots = self.inv_free_slots.saturating_sub(1);
        }
    }

    pub fn equip_best_weapon(&mut self) -> bool {
        let Some((best_kind, _, _, sp_idx_opt)) = self.best_stowed_melee() else {
            return false;
        };
        if !self.can_equip_best_weapon() {
            return false;
        }
        let was_empty = self.hands == WeaponKind::None;
        self.exit_swing();
        if let Some(sp_idx) = sp_idx_opt {
            let (skind, suses) = self.spare_weapons.swap_remove(sp_idx);
            let old_primary = if skind == WeaponKind::Hambat {
                if self.has_hambat { self.hambat_freshness } else { 0.0 }
            } else {
                self.weapon_uses_primary(skind)
            };
            self.set_primary_weapon_uses(skind, suses);
            if old_primary > 0.0 {
                self.spare_weapons.push((skind, old_primary));
            }
            self.hands = skind;
        } else {
            self.hands = best_kind;
        }
        if was_empty {
            self.inv_free_slots = (self.inv_free_slots + 1).min(15);
        }
        true
    }

    pub fn equip_speed_item(&mut self) -> bool {
        let Some((kind, _)) = self.best_speed_item() else {
            return false;
        };
        let was_empty = self.hands == WeaponKind::None;
        self.exit_swing();
        if kind == WeaponKind::RuinsBat && self.ruins_bat_uses <= 0.0 {
            if let Some(pos) = self
                .spare_weapons
                .iter()
                .position(|&(k, u)| k == WeaponKind::RuinsBat && u > 0.0)
            {
                let (_, uses) = self.spare_weapons.swap_remove(pos);
                self.ruins_bat_uses = uses;
            }
        }
        self.hands = kind;
        if was_empty {
            self.inv_free_slots = (self.inv_free_slots + 1).min(15);
        }
        true
    }

    /// Consume 1 hit of weapon durability (if applicable). Returns `true` if weapon broke.
    pub fn consume_weapon_hit(&mut self) -> bool {
        let broke = match self.hands {
            WeaponKind::RuinsBat => {
                self.ruins_bat_uses = (self.ruins_bat_uses - 1.0).max(0.0);
                self.ruins_bat_uses <= 0.0
            }
            WeaponKind::NightSword => {
                self.nightsword_uses = (self.nightsword_uses - 1.0).max(0.0);
                self.nightsword_uses <= 0.0
            }
            WeaponKind::TentacleSpike => {
                self.tentaclespike_uses = (self.tentaclespike_uses - 1.0).max(0.0);
                self.tentaclespike_uses <= 0.0
            }
            WeaponKind::BatBat => {
                self.batbat_uses = (self.batbat_uses - 1.0).max(0.0);
                self.batbat_uses <= 0.0
            }
            WeaponKind::Spear => {
                self.spear_uses = (self.spear_uses - 1.0).max(0.0);
                self.spear_uses <= 0.0
            }
            WeaponKind::Axe => {
                self.axe_uses = (self.axe_uses - 1.0).max(0.0);
                self.axe_uses <= 0.0
            }
            WeaponKind::GoldenAxe => {
                self.golden_axe_uses = (self.golden_axe_uses - 1.0).max(0.0);
                self.golden_axe_uses <= 0.0
            }
            WeaponKind::Pickaxe => {
                self.pickaxe_uses = (self.pickaxe_uses - 1.0).max(0.0);
                self.pickaxe_uses <= 0.0
            }
            WeaponKind::GoldenPickaxe => {
                self.golden_pickaxe_uses = (self.golden_pickaxe_uses - 1.0).max(0.0);
                self.golden_pickaxe_uses <= 0.0
            }
            WeaponKind::Shovel => {
                self.shovel_uses = (self.shovel_uses - 1.0).max(0.0);
                self.shovel_uses <= 0.0
            }
            WeaponKind::Hammer => {
                self.hammer_uses = (self.hammer_uses - 1.0).max(0.0);
                self.hammer_uses <= 0.0
            }
            _ => false,
        };
        if broke {
            let broken_kind = self.hands;
            self.hands = WeaponKind::None;
            // Promote any duplicate of the same kind from `spare_weapons` into primary slot (still stowed!)
            if let Some(pos) = self.spare_weapons.iter().position(|&(k, _)| k == broken_kind) {
                let (_, uses) = self.spare_weapons.swap_remove(pos);
                self.set_primary_weapon_uses(broken_kind, uses);
            }
        }
        broke
    }

    // -------------------------------------------------------------------------
    // Lights, Food, Field Crafting & Speed
    // -------------------------------------------------------------------------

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

    /// True if carrying ANY `FOODTYPE.MEAT` item (Pierogi, Jerky, raw meat, eggs, monstermeat, froglegs, batwing — NOT Ham Bat!).
    #[inline]
    pub fn carrying_meat(&self) -> bool {
        (self.perogies_cnt
            + self.jerky_cnt
            + self.small_jerky_cnt
            + self.raw_meat_or_egg_cnt
            + self.egg_cnt
            + self.other_meat_cnt)
            > 0
    }

    #[inline]
    pub fn can_craft_torch(&self) -> bool {
        self.grass_cnt >= 2 && self.twigs_cnt >= 2
    }

    #[inline]
    pub fn can_craft_head_armor(&self) -> bool {
        self.knows_footballhat
            && self.pigskin_cnt >= 1
            && (self.rope_cnt >= 1 || (self.knows_rope && self.grass_cnt >= 3))
    }

    #[inline]
    pub fn can_craft_armorwood(&self) -> bool {
        self.knows_armorwood
            && self.logs_cnt >= 8
            && (self.rope_cnt >= 2
                || (self.knows_rope && (self.rope_cnt * 3 + self.grass_cnt) >= 6))
    }

    #[inline]
    pub fn can_craft_armorgrass(&self) -> bool {
        self.knows_armorgrass && self.grass_cnt >= 10 && self.twigs_cnt >= 2
    }

    #[inline]
    pub fn can_craft_body_armor(&self) -> bool {
        self.can_craft_armorwood() || self.can_craft_armorgrass()
    }

    /// Field-craftable armor selector (`footballhat > armorwood > armorgrass`),
    /// respecting `preserve_backpack` and worn `YellowAmulet`/`Raincoat` (skips body armor while head armor is intact).
    pub fn select_craft_armor(&self, preserve_backpack: bool) -> Option<CraftKind> {
        if self.can_craft_head_armor() {
            return Some(if self.rope_cnt >= 1 {
                CraftKind::Footballhat
            } else {
                CraftKind::RopeForArmor
            });
        }
        let body_ok = (!preserve_backpack || !self.wearing_backpack || self.head_pct() <= 0.0)
            && (!(self.wearing_yellowamulet || self.body_insulated) || self.head_pct() <= 0.0);
        if body_ok {
            if self.can_craft_armorwood() {
                return Some(if self.rope_cnt >= 2 {
                    CraftKind::Armorwood
                } else {
                    CraftKind::RopeForArmor
                });
            }
            if self.can_craft_armorgrass() {
                return Some(CraftKind::Armorgrass);
            }
        }
        None
    }

    /// Field-craftable weapon selector (`hambat > spear > axe > pickaxe`).
    /// Strictly excludes `ruins_bat` / `nightsword` (station-locked!) and excludes `egg_cnt` from Ham Bat!
    pub fn select_craft_weapon(&self) -> Option<CraftKind> {
        if self.knows_hambat
            && self.pigskin_cnt >= 1
            && self.twigs_cnt >= 2
            && self.raw_meat_or_egg_cnt >= 2
        {
            return Some(CraftKind::Hambat);
        }
        if self.knows_spear
            && self.twigs_cnt >= 2
            && self.flint_cnt >= 1
            && (self.rope_cnt >= 1 || (self.knows_rope && self.grass_cnt >= 3))
        {
            return Some(if self.rope_cnt >= 1 {
                CraftKind::Spear
            } else {
                CraftKind::RopeForWeapon
            });
        }
        if self.knows_axe && self.twigs_cnt >= 1 && self.flint_cnt >= 1 {
            return Some(CraftKind::Axe);
        }
        if self.twigs_cnt >= 2 && self.flint_cnt >= 2 {
            return Some(CraftKind::Pickaxe);
        }
        None
    }

    #[inline]
    pub fn can_craft_weapon(&self) -> bool {
        self.select_craft_weapon().is_some()
    }

    #[inline]
    pub fn best_craft_weapon_damage(&self) -> f32 {
        match self.select_craft_weapon() {
            Some(CraftKind::Hambat) => HAMBAT_BASE_DAMAGE,
            Some(CraftKind::Spear | CraftKind::RopeForWeapon) => SPEAR_DAMAGE,
            Some(CraftKind::Axe) => AXE_DAMAGE,
            Some(CraftKind::Pickaxe) => PICKAXE_DAMAGE,
            _ => 0.0,
        }
    }

    #[inline]
    pub fn move_speed(&self) -> f32 {
        // Build `768999` exact precedence: spiderweb `0.6x` overrides road `1.3x`,
        // multiplied by hand speed (`cane` 1.25x, `ruins_bat` 1.10x) AND body speed
        // (`yellowamulet` 1.20x -> `1.32x` w/ `ruins_bat`, `1.50x` w/ `cane`; `armormarble` 0.70x)!
        let terrain_mult = if self.on_web {
            WILSON_WEB_MULT
        } else if self.on_road {
            WILSON_ROAD_MULT
        } else {
            1.0
        };
        let body_mult = if self.has_active_yellowamulet() {
            YELLOWAMULET_SPEED_MULT
        } else {
            self.body_armor.map_or(1.0, |a| a.kind.speed_mult())
        };
        let equip_mult = self.hands.speed_mult() * body_mult;
        WILSON_RUN_SPEED * terrain_mult * equip_mult
    }

    #[inline]
    pub fn sync_insanity(&mut self) {
        if !self.insane && self.sanity <= SANITY_INSANE_THRESH {
            self.insane = true;
        } else if self.insane && self.sanity >= SANITY_SANE_THRESH {
            self.insane = false;
        }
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
        self.swing_cd = WILSON_ATTACK_PERIOD;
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

    /// Apply raw incoming damage with exact Build `768999` multi-armor `max(head, body)` HP absorption
    /// and proportional durability split (`components/inventory.lua:408-499`).
    pub fn apply_damage(&mut self, raw_dmg: f32, is_electric: bool, bypass_armor: bool) -> f32 {
        self.apply_damage_ext(u64::MAX / 2, raw_dmg, is_electric, bypass_armor, false)
    }

    pub fn apply_damage_ext(
        &mut self,
        cur_tick: u64,
        raw_dmg: f32,
        is_electric: bool,
        bypass_armor: bool,
        stunlock_rarely: bool,
    ) -> f32 {
        self.apply_damage_inner(cur_tick, raw_dmg, is_electric, bypass_armor, stunlock_rarely, true)
    }

    /// `rev 12`: Unavoidable melee thorns retaliation (e.g. `LightningGoatCharged` `lightninggoat.lua:137-151`):
    /// applies exact Build `768999` HP damage, armor wear, and `20t` electrocute stun WITHOUT incrementing
    /// `hits_taken` (so convex hit penalties & `low_hit_bonus` strictly measure avoidable mob attacks!).
    pub fn apply_damage_retaliation(
        &mut self,
        cur_tick: u64,
        raw_dmg: f32,
        is_electric: bool,
    ) -> f32 {
        self.apply_damage_inner(cur_tick, raw_dmg, is_electric, false, false, false)
    }

    fn apply_damage_inner(
        &mut self,
        cur_tick: u64,
        raw_dmg: f32,
        is_electric: bool,
        bypass_armor: bool,
        stunlock_rarely: bool,
        count_as_hit: bool,
    ) -> f32 {
        if self.dead || raw_dmg <= 0.0 {
            return 0.0;
        }
        // Build `768999` (`combat.lua:1204`, `SGwilson.lua:1938`, `commonstates.lua:328`):
        // `inventory:IsInsulated()` (`eyebrellahat`/`raincoat`) removes BOTH electric damage multiplier
        // (`1.5 + wetness`) AND `20t` electrocute stun (falling back to ordinary `6t` flinch!).
        let eff_electric = is_electric && !self.is_insulated();
        let eff_raw = if eff_electric {
            raw_dmg * (1.5 + self.wetness)
        } else {
            raw_dmg
        };
        let (hp_dmg, armor_wear) = if bypass_armor {
            (eff_raw, 0.0)
        } else {
            let a_head = self.head_absorb();
            let a_body = self.body_absorb();
            let a_max = a_head.max(a_body);
            let absorbed = eff_raw * a_max;
            let a_sum = a_head + a_body;
            let mut wear = 0.0f32;
            if a_sum > 0.0 {
                if a_head > 0.0 {
                    let w = absorbed * (a_head / a_sum);
                    if let Some(ref mut ha) = self.head_armor {
                        let actual_w = w.min(ha.durability);
                        ha.durability = (ha.durability - w).max(0.0);
                        if ha.durability <= 0.0 {
                            self.head_armor = None;
                            self.armor_breaks = self.armor_breaks.saturating_add(1);
                        }
                        wear += actual_w;
                    }
                }
                if a_body > 0.0 {
                    let w = absorbed * (a_body / a_sum);
                    if let Some(ref mut ba) = self.body_armor {
                        let actual_w = w.min(ba.durability);
                        ba.durability = (ba.durability - w).max(0.0);
                        if ba.durability <= 0.0 {
                            self.body_armor = None;
                            self.armor_breaks = self.armor_breaks.saturating_add(1);
                        }
                        wear += actual_w;
                    }
                }
            }
            (eff_raw - absorbed, wear)
        };

        self.hp = (self.hp - hp_dmg).max(0.0);
        self.total_dmg_taken += hp_dmg;
        self.total_armor_lost += armor_wear;

        if !bypass_armor {
            if count_as_hit {
                self.hits_taken = self.hits_taken.saturating_add(1);
            }
            let was_frozen = self.frozen_ticks > 0;
            if was_frozen {
                self.frozen_ticks = 0;
                self.flinch_ticks = WILSON_FROZEN_FLINCH_TICKS;
                self.last_stun_tick = cur_tick;
                self.interrupt_actions();
            } else if eff_electric {
                let in_noelec = self.electrocute_ticks > (WILSON_ELECTROCUTE_TICKS - 4)
                    || cur_tick < self.electrocute_immune_until_tick;
                if !in_noelec {
                    self.electrocute_ticks = WILSON_ELECTROCUTE_TICKS;
                    self.electrocute_immune_until_tick = cur_tick.saturating_add(24);
                    self.last_stun_tick = cur_tick;
                    self.interrupt_actions();
                }
            } else {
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
    /// `0.5 s` timeout, and `120 DPS` rolling 1-second cap.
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

    /// Slurper `headslurp` attach: knocks off worn helmet onto ground as `LootKind::DroppedGear`
    /// while preserving its exact `ArmorKind` and durability (`CX-10`)!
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
        self.head_insulated = false;
        if let Some(ha) = self.head_armor.take() {
            hazards.spawn_dropped_gear(
                self.x,
                self.z,
                GearItem::Armor {
                    kind: ha.kind,
                    durability: ha.durability,
                },
            );
        }
        self.slurper_on_head = true;
        self.slurper_mob_id = mob_id;
        self.slurper_hp = slurper_hp;
        self.slurper_atk_ready_tick = atk_ready_tick;
        self.slurper_drain_ticks = SLURPER_HUNGER_DRAIN_INTERVAL_TICKS;
    }

    /// Frog `StealItem`: drops 1 non-equipped main-inventory item onto ground as `LootKind::DroppedGear`.
    pub fn steal_one_item(&mut self, fx: f32, fz: f32, hazards: &mut HazardWorld) -> bool {
        let dx = fx - self.x;
        let dz = fz - self.z;
        let d = dx.hypot(dz).max(1e-4);
        let gx = self.x + (dx / d) * 0.9;
        let gz = self.z + (dz / d) * 0.9;
        if let Some(ha) = self.pop_best_spare_head() {
            hazards.spawn_dropped_gear(
                gx,
                gz,
                GearItem::Armor {
                    kind: ha.kind,
                    durability: ha.durability,
                },
            );
            return true;
        }
        if let Some(ba) = self.pop_best_spare_body() {
            hazards.spawn_dropped_gear(
                gx,
                gz,
                GearItem::Armor {
                    kind: ba.kind,
                    durability: ba.durability,
                },
            );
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
            hazards.spawn_dropped_gear(
                gx,
                gz,
                GearItem::Weapon {
                    kind: WeaponKind::Spear,
                    uses_or_fresh: u,
                },
            );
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

    /// `rev 14`: Marotter (`otter`) `ACTIONS.STEAL` (`SGotter.lua:162-173`, `otterbrain.lua:264-305`):
    /// steals 1 `FOODTYPE.MEAT` / food item from Wilson's inventory and launches it toward the otter
    /// with **0 damage** (`reward_eligible = false` to prevent steal->pickup reward farming!).
    pub fn steal_one_meat_food(&mut self, ox: f32, oz: f32, hazards: &mut HazardWorld) -> bool {
        let dx = ox - self.x;
        let dz = oz - self.z;
        let d = dx.hypot(dz).max(1e-4);
        let gx = self.x + (dx / d) * 0.9;
        let gz = self.z + (dz / d) * 0.9;
        if self.raw_meat_or_egg_cnt > 0 {
            self.raw_meat_or_egg_cnt -= 1;
            if self.raw_meat_or_egg_cnt == 0 {
                self.inv_free_slots = (self.inv_free_slots + 1).min(15);
            }
            hazards.spawn_stolen_food_drop(gx, gz, LootItem::Meat);
            return true;
        }
        if self.other_meat_cnt > 0 {
            self.other_meat_cnt -= 1;
            if self.other_meat_cnt == 0 {
                self.inv_free_slots = (self.inv_free_slots + 1).min(15);
            }
            hazards.spawn_stolen_food_drop(gx, gz, LootItem::SmallMeat);
            return true;
        }
        if self.perogies_cnt > 0 {
            self.perogies_cnt -= 1;
            if self.perogies_cnt == 0 {
                self.inv_free_slots = (self.inv_free_slots + 1).min(15);
            }
            hazards.spawn_stolen_food_drop(gx, gz, LootItem::Gear(GearItem::Perogies));
            return true;
        }
        if self.jerky_cnt > 0 {
            self.jerky_cnt -= 1;
            if self.jerky_cnt == 0 {
                self.inv_free_slots = (self.inv_free_slots + 1).min(15);
            }
            hazards.spawn_stolen_food_drop(gx, gz, LootItem::Meat);
            return true;
        }
        if self.small_jerky_cnt > 0 {
            self.small_jerky_cnt -= 1;
            if self.small_jerky_cnt == 0 {
                self.inv_free_slots = (self.inv_free_slots + 1).min(15);
            }
            hazards.spawn_stolen_food_drop(gx, gz, LootItem::SmallMeat);
            return true;
        }
        if self.egg_cnt > 0 {
            self.egg_cnt -= 1;
            if self.egg_cnt == 0 {
                self.inv_free_slots = (self.inv_free_slots + 1).min(15);
            }
            hazards.spawn_stolen_food_drop(gx, gz, LootItem::SmallMeat);
            return true;
        }
        false
    }

    pub fn can_pickup_gear(&self, item: &GearItem) -> bool {
        match item {
            GearItem::Armor { kind, .. } if kind.is_head() => {
                self.head_slot_empty() || self.inv_free_slots > 0
            }
            GearItem::Armor { .. } => self.body_slot_empty() || self.inv_free_slots > 0,
            GearItem::Backpack => true,
            GearItem::Weapon { .. } => self.hands == WeaponKind::None || self.inv_free_slots > 0,
            GearItem::Trailmix => self.trailmix_cnt > 0 || self.inv_free_slots > 0,
            GearItem::Perogies => self.perogies_cnt > 0 || self.inv_free_slots > 0,
            GearItem::CutGrass => self.grass_cnt > 0 || self.inv_free_slots > 0,
        }
    }

    pub fn can_pickup_loot(&self, g: &GroundLoot) -> bool {
        if !g.alive {
            return false;
        }
        match &g.item {
            LootItem::Gear(gi) => self.can_pickup_gear(gi),
            LootItem::Meat => self.raw_meat_or_egg_cnt > 0 || self.inv_free_slots > 0,
            LootItem::Pigskin => self.pigskin_cnt > 0 || self.inv_free_slots > 0,
            LootItem::CookedMeat
            | LootItem::MonsterMeat
            | LootItem::SmallMeat
            | LootItem::FrogLegs
            | LootItem::BatWing => self.other_meat_cnt > 0 || self.inv_free_slots > 0,
            LootItem::LightBulb => self.bulb_cnt > 0 || self.inv_free_slots > 0,
            LootItem::WormLight => self.glow_cnt > 0 || self.inv_free_slots > 0,
            LootItem::Carrot => self.carrot_cnt > 0 || self.inv_free_slots > 0,
            LootItem::Twigs => self.twigs_cnt > 0 || self.inv_free_slots > 0,
            LootItem::CutGrass => self.grass_cnt > 0 || self.inv_free_slots > 0,
            LootItem::Flint => self.flint_cnt > 0 || self.inv_free_slots > 0,
            LootItem::Logs => self.logs_cnt > 0 || self.inv_free_slots > 0,
            _ => self.misc_loot_cnt > 0 || self.inv_free_slots > 0,
        }
    }

    pub fn pickup_gear_item(&mut self, item: GearItem, hazards: &mut HazardWorld) {
        match item {
            GearItem::Armor { kind, durability } if kind.is_head() => {
                let piece = ArmorPiece { kind, durability };
                if self.head_slot_empty() {
                    self.head_armor = Some(piece);
                } else if self.inv_free_slots > 0 {
                    self.push_spare_head(piece);
                } else {
                    hazards.spawn_voluntary_dropped_gear(self.x, self.z, item);
                }
            }
            GearItem::Armor { kind, durability } => {
                let piece = ArmorPiece { kind, durability };
                if self.body_slot_empty() {
                    self.body_armor = Some(piece);
                } else if self.inv_free_slots > 0 {
                    self.push_spare_body(piece);
                } else {
                    hazards.spawn_voluntary_dropped_gear(self.x, self.z, item);
                }
            }
            GearItem::Backpack => {
                if let Some(prev) = self.body_armor.take() {
                    if self.inv_free_slots > 0 {
                        self.push_spare_body(prev);
                    } else {
                        hazards.spawn_voluntary_dropped_gear(
                            self.x,
                            self.z,
                            GearItem::Armor {
                                kind: prev.kind,
                                durability: prev.durability,
                            },
                        );
                    }
                }
                self.wearing_yellowamulet = false;
                self.yellowamulet_fuel = 0.0;
                self.body_insulated = false;
                self.wearing_backpack = true;
            }
            GearItem::Weapon { kind, uses_or_fresh } => {
                if self.hands == WeaponKind::None || self.inv_free_slots > 0 {
                    self.add_weapon(kind, uses_or_fresh, true);
                } else {
                    hazards.spawn_voluntary_dropped_gear(self.x, self.z, item);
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

    pub fn pickup_loot_item(&mut self, item: LootItem, hazards: &mut HazardWorld) {
        match item {
            LootItem::Gear(gi) => self.pickup_gear_item(gi, hazards),
            LootItem::Meat => {
                if self.raw_meat_or_egg_cnt == 0 {
                    self.inv_free_slots = self.inv_free_slots.saturating_sub(1);
                }
                self.raw_meat_or_egg_cnt += 1;
            }
            LootItem::Pigskin => {
                if self.pigskin_cnt == 0 {
                    self.inv_free_slots = self.inv_free_slots.saturating_sub(1);
                }
                self.pigskin_cnt += 1;
            }
            LootItem::CookedMeat
            | LootItem::MonsterMeat
            | LootItem::SmallMeat
            | LootItem::FrogLegs
            | LootItem::BatWing => {
                if self.other_meat_cnt == 0 {
                    self.inv_free_slots = self.inv_free_slots.saturating_sub(1);
                }
                self.other_meat_cnt += 1;
            }
            LootItem::LightBulb => {
                if self.bulb_cnt == 0 {
                    self.inv_free_slots = self.inv_free_slots.saturating_sub(1);
                }
                self.bulb_cnt += 1;
            }
            LootItem::WormLight => {
                if self.glow_cnt == 0 {
                    self.inv_free_slots = self.inv_free_slots.saturating_sub(1);
                }
                self.glow_cnt += 1;
            }
            LootItem::Carrot => {
                if self.carrot_cnt == 0 {
                    self.inv_free_slots = self.inv_free_slots.saturating_sub(1);
                }
                self.carrot_cnt += 1;
            }
            LootItem::Twigs => {
                if self.twigs_cnt == 0 {
                    self.inv_free_slots = self.inv_free_slots.saturating_sub(1);
                }
                self.twigs_cnt += 1;
            }
            LootItem::CutGrass => {
                if self.grass_cnt == 0 {
                    self.inv_free_slots = self.inv_free_slots.saturating_sub(1);
                }
                self.grass_cnt += 1;
            }
            LootItem::Flint => {
                if self.flint_cnt == 0 {
                    self.inv_free_slots = self.inv_free_slots.saturating_sub(1);
                }
                self.flint_cnt += 1;
            }
            LootItem::Logs => {
                if self.logs_cnt == 0 {
                    self.inv_free_slots = self.inv_free_slots.saturating_sub(1);
                }
                self.logs_cnt += 1;
            }
            _ => {
                if self.misc_loot_cnt == 0 {
                    self.inv_free_slots = self.inv_free_slots.saturating_sub(1);
                }
                self.misc_loot_cnt += 1;
            }
        }
    }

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
        if self.has_active_yellowamulet() {
            r = r.max(YELLOWAMULET_LIGHT_RADIUS);
        }
        if self.glow_rem > 0.0 {
            r = r.max(self.glow_radius());
        }
        r
    }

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
        if self.has_active_yellowamulet()
            && dist(self.x, self.z, tx, tz) <= YELLOWAMULET_LIGHT_RADIUS * 2.0
        {
            return true;
        }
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
    /// Returns `(charlie_hp_dmg, panflute_pulsed_now)`.
    pub fn tick_survival(
        &mut self,
        cur_tick: u64,
        arena: &ArenaState,
        hazards: &mut HazardWorld,
        burning_mob_lights: &[(f32, f32, f32)],
        extra_sanity_drain_ps: f32,
        rng: &mut Rng,
    ) -> (f32, bool) {
        if self.dead {
            return (0.0, false);
        }
        // Ham bat spoilage (`CX-25d` + `rev 10`: expires to rot when freshness <= 0.0,
        // promoting any stowed duplicate Hambat & decaying spare Hambats!)
        if self.has_hambat {
            self.hambat_freshness = (self.hambat_freshness - DT / HAMBAT_SPOIL_SECS).max(0.0);
            if self.hambat_freshness <= 0.0 {
                self.has_hambat = false;
                if self.hands == WeaponKind::Hambat {
                    self.hands = WeaponKind::None;
                } else {
                    self.inv_free_slots = (self.inv_free_slots + 1).min(15);
                }
                if let Some(pos) = self
                    .spare_weapons
                    .iter()
                    .position(|&(k, _)| k == WeaponKind::Hambat)
                {
                    let (_, fresh) = self.spare_weapons.swap_remove(pos);
                    if fresh > 0.0 {
                        self.has_hambat = true;
                        self.hambat_freshness = fresh;
                    }
                }
            }
        }
        let prev_sp_len = self.spare_weapons.len();
        self.spare_weapons.retain_mut(|(k, u)| {
            if *k == WeaponKind::Hambat {
                *u = (*u - DT / HAMBAT_SPOIL_SECS).max(0.0);
                *u > 0.0
            } else {
                true
            }
        });
        let rotted_spares = (prev_sp_len - self.spare_weapons.len()) as u32;
        if rotted_spares > 0 {
            self.inv_free_slots = (self.inv_free_slots + rotted_spares).min(15);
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
                    } else {
                        // Next stowed torch promoted into HANDS frees 1 inventory slot!
                        self.inv_free_slots = (self.inv_free_slots + 1).min(15);
                    }
                }
            } else {
                self.hands = WeaponKind::None;
            }
        }
        if self.glow_rem > 0.0 {
            self.glow_rem = (self.glow_rem - DT).max(0.0);
        }
        // `rev 13`: Magiluminescence (`yellowamulet`) fuel drain (`480s`, `amulet.lua:263,587-588`)
        if self.wearing_yellowamulet {
            self.yellowamulet_fuel = (self.yellowamulet_fuel - DT).max(0.0);
            if self.yellowamulet_fuel <= 0.0 {
                self.wearing_yellowamulet = false;
            }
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

        // Coldness wear-off: P1-8 (`freezable.lua:15-19`) decrements `-1` per `3.0s`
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

        // Timers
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

        // Crafting completion (`30t` — exact `builder.lua:749-768` auto-equip ONLY if target slot empty!)
        if let Some(ck) = self.craft_kind {
            if self.craft_ticks > 0 {
                self.craft_ticks -= 1;
            }
            if self.craft_ticks == 0 {
                self.craft_kind = None;
                let free_if_zero = |cnt: u32, free: &mut u32| {
                    if cnt == 0 {
                        *free = (*free + 1).min(15);
                    }
                };
                match ck {
                    CraftKind::Torch => {
                        if self.grass_cnt >= 2 && self.twigs_cnt >= 2 {
                            self.grass_cnt -= 2;
                            self.twigs_cnt -= 2;
                            free_if_zero(self.grass_cnt, &mut self.inv_free_slots);
                            free_if_zero(self.twigs_cnt, &mut self.inv_free_slots);
                            if self.hands == WeaponKind::None {
                                self.torch_fuels.insert(0, TORCH_FULL_SECS);
                                self.hands = WeaponKind::Torch;
                            } else if self.inv_free_slots > 0 {
                                self.torch_fuels.push(TORCH_FULL_SECS);
                                self.inv_free_slots = self.inv_free_slots.saturating_sub(1);
                            } else {
                                hazards.spawn_ground_torch(
                                    self.x,
                                    self.z,
                                    self.x,
                                    self.z,
                                    TORCH_FULL_SECS,
                                    self.torch_fuel_rate_mult(),
                                    self.torch_light_radius(),
                                );
                            }
                        }
                    }
                    CraftKind::RopeForArmor | CraftKind::RopeForWeapon => {
                        if self.grass_cnt >= 3 {
                            self.grass_cnt -= 3;
                            free_if_zero(self.grass_cnt, &mut self.inv_free_slots);
                            if self.rope_cnt > 0 {
                                self.rope_cnt += 1;
                            } else if self.inv_free_slots > 0 {
                                self.inv_free_slots = self.inv_free_slots.saturating_sub(1);
                                self.rope_cnt += 1;
                            }
                        }
                    }
                    CraftKind::Footballhat => {
                        if self.pigskin_cnt >= 1 && self.rope_cnt >= 1 {
                            self.pigskin_cnt -= 1;
                            self.rope_cnt -= 1;
                            free_if_zero(self.pigskin_cnt, &mut self.inv_free_slots);
                            free_if_zero(self.rope_cnt, &mut self.inv_free_slots);
                            let piece = ArmorPiece::full(ArmorKind::FootballHat);
                            if self.head_slot_empty() {
                                self.head_armor = Some(piece);
                            } else if self.inv_free_slots > 0 {
                                self.push_spare_head(piece);
                            } else {
                                hazards.spawn_voluntary_dropped_gear(
                                    self.x,
                                    self.z,
                                    GearItem::Armor {
                                        kind: piece.kind,
                                        durability: piece.durability,
                                    },
                                );
                            }
                        }
                    }
                    CraftKind::Armorwood => {
                        if self.logs_cnt >= 8 && self.rope_cnt >= 2 {
                            self.logs_cnt -= 8;
                            self.rope_cnt -= 2;
                            free_if_zero(self.logs_cnt, &mut self.inv_free_slots);
                            free_if_zero(self.rope_cnt, &mut self.inv_free_slots);
                            let piece = ArmorPiece::full(ArmorKind::ArmorWood);
                            if self.body_slot_empty() {
                                self.body_armor = Some(piece);
                            } else if self.inv_free_slots > 0 {
                                self.push_spare_body(piece);
                            } else {
                                hazards.spawn_voluntary_dropped_gear(
                                    self.x,
                                    self.z,
                                    GearItem::Armor {
                                        kind: piece.kind,
                                        durability: piece.durability,
                                    },
                                );
                            }
                        }
                    }
                    CraftKind::Armorgrass => {
                        if self.grass_cnt >= 10 && self.twigs_cnt >= 2 {
                            self.grass_cnt -= 10;
                            self.twigs_cnt -= 2;
                            free_if_zero(self.grass_cnt, &mut self.inv_free_slots);
                            free_if_zero(self.twigs_cnt, &mut self.inv_free_slots);
                            let piece = ArmorPiece::full(ArmorKind::ArmorGrass);
                            if self.body_slot_empty() {
                                self.body_armor = Some(piece);
                            } else if self.inv_free_slots > 0 {
                                self.push_spare_body(piece);
                            } else {
                                hazards.spawn_voluntary_dropped_gear(
                                    self.x,
                                    self.z,
                                    GearItem::Armor {
                                        kind: piece.kind,
                                        durability: piece.durability,
                                    },
                                );
                            }
                        }
                    }
                    CraftKind::Hambat => {
                        if self.pigskin_cnt >= 1 && self.twigs_cnt >= 2 && self.raw_meat_or_egg_cnt >= 2 {
                            self.pigskin_cnt -= 1;
                            self.twigs_cnt -= 2;
                            self.raw_meat_or_egg_cnt -= 2;
                            free_if_zero(self.pigskin_cnt, &mut self.inv_free_slots);
                            free_if_zero(self.twigs_cnt, &mut self.inv_free_slots);
                            free_if_zero(self.raw_meat_or_egg_cnt, &mut self.inv_free_slots);
                            if self.hands == WeaponKind::None || self.inv_free_slots > 0 {
                                self.add_weapon(WeaponKind::Hambat, 1.0, true);
                            } else {
                                hazards.spawn_voluntary_dropped_gear(
                                    self.x,
                                    self.z,
                                    GearItem::Weapon {
                                        kind: WeaponKind::Hambat,
                                        uses_or_fresh: 1.0,
                                    },
                                );
                            }
                        }
                    }
                    CraftKind::Spear => {
                        if self.twigs_cnt >= 2 && self.rope_cnt >= 1 && self.flint_cnt >= 1 {
                            self.twigs_cnt -= 2;
                            self.rope_cnt -= 1;
                            self.flint_cnt -= 1;
                            free_if_zero(self.twigs_cnt, &mut self.inv_free_slots);
                            free_if_zero(self.rope_cnt, &mut self.inv_free_slots);
                            free_if_zero(self.flint_cnt, &mut self.inv_free_slots);
                            if self.hands == WeaponKind::None || self.inv_free_slots > 0 {
                                self.add_weapon(WeaponKind::Spear, SPEAR_USES, true);
                            } else {
                                hazards.spawn_voluntary_dropped_gear(
                                    self.x,
                                    self.z,
                                    GearItem::Weapon {
                                        kind: WeaponKind::Spear,
                                        uses_or_fresh: SPEAR_USES,
                                    },
                                );
                            }
                        }
                    }
                    CraftKind::Axe => {
                        if self.twigs_cnt >= 1 && self.flint_cnt >= 1 {
                            self.twigs_cnt -= 1;
                            self.flint_cnt -= 1;
                            free_if_zero(self.twigs_cnt, &mut self.inv_free_slots);
                            free_if_zero(self.flint_cnt, &mut self.inv_free_slots);
                            if self.hands == WeaponKind::None || self.inv_free_slots > 0 {
                                self.add_weapon(WeaponKind::Axe, AXE_USES, true);
                            } else {
                                hazards.spawn_voluntary_dropped_gear(
                                    self.x,
                                    self.z,
                                    GearItem::Weapon {
                                        kind: WeaponKind::Axe,
                                        uses_or_fresh: AXE_USES,
                                    },
                                );
                            }
                        }
                    }
                    CraftKind::Pickaxe => {
                        if self.twigs_cnt >= 2 && self.flint_cnt >= 2 {
                            self.twigs_cnt -= 2;
                            self.flint_cnt -= 2;
                            free_if_zero(self.twigs_cnt, &mut self.inv_free_slots);
                            free_if_zero(self.flint_cnt, &mut self.inv_free_slots);
                            if self.hands == WeaponKind::None || self.inv_free_slots > 0 {
                                self.add_weapon(WeaponKind::Pickaxe, PICKAXE_USES, true);
                            } else {
                                hazards.spawn_voluntary_dropped_gear(
                                    self.x,
                                    self.z,
                                    GearItem::Weapon {
                                        kind: WeaponKind::Pickaxe,
                                        uses_or_fresh: PICKAXE_USES,
                                    },
                                );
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
                            if self.glow_cnt == 0 {
                                self.inv_free_slots = (self.inv_free_slots + 1).min(15);
                            }
                            self.glow_rem = GLOWBERRY_DURATION_SECS;
                            self.hp = (self.hp + 3.0).min(WILSON_MAX_HP);
                            self.hunger = (self.hunger + 12.5).min(WILSON_MAX_HUNGER);
                            self.sanity = (self.sanity - 10.0).max(0.0);
                            self.sync_insanity();
                        }
                    }
                    EatKind::QuickHeal => {
                        if self.trailmix_cnt > 0 {
                            self.trailmix_cnt -= 1;
                            if self.trailmix_cnt == 0 {
                                self.inv_free_slots = (self.inv_free_slots + 1).min(15);
                            }
                            self.hp = (self.hp + 30.0).min(WILSON_MAX_HP);
                            self.hunger = (self.hunger + 12.5).min(WILSON_MAX_HUNGER);
                            self.sanity = (self.sanity + 5.0).min(WILSON_MAX_SANITY);
                            self.sync_insanity();
                        } else if self.muffin_cnt > 0 {
                            self.muffin_cnt -= 1;
                            if self.muffin_cnt == 0 {
                                self.inv_free_slots = (self.inv_free_slots + 1).min(15);
                            }
                            self.hp = (self.hp + 20.0).min(WILSON_MAX_HP);
                            self.hunger = (self.hunger + 37.5).min(WILSON_MAX_HUNGER);
                            self.sanity = (self.sanity + 5.0).min(WILSON_MAX_SANITY);
                            self.sync_insanity();
                        } else if self.blue_cap_cnt > 0 {
                            self.blue_cap_cnt -= 1;
                            if self.blue_cap_cnt == 0 {
                                self.inv_free_slots = (self.inv_free_slots + 1).min(15);
                            }
                            self.hp = (self.hp + 20.0).min(WILSON_MAX_HP);
                            self.hunger = (self.hunger + 12.5).min(WILSON_MAX_HUNGER);
                            self.sanity = (self.sanity - 15.0).max(0.0);
                            self.sync_insanity();
                        } else if self.wings_cnt > 0 {
                            self.wings_cnt -= 1;
                            if self.wings_cnt == 0 {
                                self.inv_free_slots = (self.inv_free_slots + 1).min(15);
                            }
                            self.hp = (self.hp + 8.0).min(WILSON_MAX_HP);
                            self.hunger = (self.hunger + 9.375).min(WILSON_MAX_HUNGER);
                        }
                    }
                    EatKind::MeatHeal => {
                        if self.perogies_cnt > 0 {
                            self.perogies_cnt -= 1;
                            if self.perogies_cnt == 0 {
                                self.inv_free_slots = (self.inv_free_slots + 1).min(15);
                            }
                            self.hp = (self.hp + 40.0).min(WILSON_MAX_HP);
                            self.hunger = (self.hunger + 37.5).min(WILSON_MAX_HUNGER);
                            self.sanity = (self.sanity + 5.0).min(WILSON_MAX_SANITY);
                            self.sync_insanity();
                        } else if self.jerky_cnt > 0 {
                            self.jerky_cnt -= 1;
                            if self.jerky_cnt == 0 {
                                self.inv_free_slots = (self.inv_free_slots + 1).min(15);
                            }
                            self.hp = (self.hp + 20.0).min(WILSON_MAX_HP);
                            self.hunger = (self.hunger + 25.0).min(WILSON_MAX_HUNGER);
                            self.sanity = (self.sanity + 15.0).min(WILSON_MAX_SANITY);
                            self.sync_insanity();
                        } else if self.small_jerky_cnt > 0 {
                            self.small_jerky_cnt -= 1;
                            if self.small_jerky_cnt == 0 {
                                self.inv_free_slots = (self.inv_free_slots + 1).min(15);
                            }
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
                    if self.panflute_uses == 0 {
                        self.inv_free_slots = (self.inv_free_slots + 1).min(15);
                    }
                    panflute_pulsed_now = true;
                }
            }
            if self.panflute_ticks == 0 {
                self.panflute_pulsed = false;
            }
        }

        // Lighting update
        self.update_lighting(arena, hazards, burning_mob_lights);

        // Sanity delta (darkness + mob aura + `nightsword` drain - `armorruins` dapperness!)
        let base_san = if !arena.needs_light {
            0.0
        } else if self.in_light {
            WILSON_LIT_SANITY_DRAIN_PS
        } else {
            WILSON_DARK_SANITY_DRAIN_PS
        };
        let body_san_gain = self.body_armor.map_or(0.0, |a| a.kind.sanity_gain_ps())
            + if self.has_active_yellowamulet() {
                YELLOWAMULET_SANITY_GAIN_PS
            } else {
                0.0
            };
        let equip_san_drain = self.hands.sanity_drain_ps() - body_san_gain;
        let net_san_drain = base_san + extra_sanity_drain_ps + equip_san_drain;
        if net_san_drain.abs() > 1e-6 {
            self.sanity = (self.sanity - net_san_drain * DT).clamp(0.0, WILSON_MAX_SANITY);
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
