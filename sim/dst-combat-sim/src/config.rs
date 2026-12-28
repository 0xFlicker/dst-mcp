//! Frozen `combat_v1` master interface constants, DST Build `768999` 30 Hz combat tables,
//! Wilson kit & survival parameters, and immutable FNV-1a schema/engine fingerprinting.
//!
//! Clean-room Rust implementation audited strictly against `docs/COMBAT_ONTOLOGY.md` and its
//! supporting ontology documents (zero Klei Lua source copied).

pub const ENGINE_NAME: &str = "dst-combat-sim";
pub const ENGINE_VERSION: &str = "0.2.0";
pub const OBS_SCHEMA_VERSION: &str = "combat_v2";
pub const DST_TARGET_BUILD: &str = "768999";
/// Monotonic simulator transition-semantics revision mixed into `ENGINE_FINGERPRINT`.
pub const SIM_SEMANTICS_REV: u32 = 14;

// ---------------------------------------------------------------------------
// Frozen `combat_v2` tensor & action dimensions
// ---------------------------------------------------------------------------
pub const TICK_RATE_HZ: u32 = 30;
pub const POLICY_HZ: u32 = 10;
pub const TICKS_PER_ACTION: u32 = 3;
pub const DT: f32 = 1.0 / 30.0;
pub const ACTION_DT: f32 = (TICKS_PER_ACTION as f32) * DT;

pub const SELF_DIM: usize = 69;
pub const GOAL_DIM: usize = 16;
pub const MAX_MOBS: usize = 16;
pub const MOB_FEAT_DIM: usize = 33;
pub const MAX_HAZARDS: usize = 12;
pub const HAZARD_FEAT_DIM: usize = 16;
pub const MAX_LOOT: usize = 8;
pub const LOOT_FEAT_DIM: usize = 12;
pub const LOOT_KINDS: usize = 4;
pub const NUM_RAYS: usize = 16;
pub const RAY_FEAT_DIM: usize = 4;

pub const OFF_SELF: usize = 0;
pub const OFF_GOAL: usize = OFF_SELF + SELF_DIM; // 69
pub const OFF_MOBS: usize = OFF_GOAL + GOAL_DIM; // 85
pub const OFF_HAZARDS: usize = OFF_MOBS + MAX_MOBS * MOB_FEAT_DIM; // 613
pub const OFF_LOOT: usize = OFF_HAZARDS + MAX_HAZARDS * HAZARD_FEAT_DIM; // 805
pub const OFF_RAYS: usize = OFF_LOOT + MAX_LOOT * LOOT_FEAT_DIM; // 901
pub const OBS_DIM: usize = OFF_RAYS + NUM_RAYS * RAY_FEAT_DIM; // 965
const _: () = assert!(OBS_DIM == 965);

pub const SPECIES_COUNT: usize = 43;
pub const NUM_UNIFIED_ANIMS: usize = 10;
pub const HAZARD_KINDS: usize = 18;
pub const GOAL_MODES: usize = 4;
pub const MOVE_ACTIONS: usize = 17;
pub const UTILITY_VERBS: usize = 20;
pub const POINTER_ATTACK_VERBS: usize = 16;
pub const POINTER_LOOT_VERBS: usize = 8;
pub const ATTACK_SLOT_OFFSET: usize = UTILITY_VERBS; // 20
pub const LOOT_SLOT_OFFSET: usize = ATTACK_SLOT_OFFSET + POINTER_ATTACK_VERBS; // 36
pub const VERB_ACTIONS: usize = UTILITY_VERBS + POINTER_ATTACK_VERBS + POINTER_LOOT_VERBS; // 44
const _: () = assert!(VERB_ACTIONS == 44);

pub const ENTITY_OBS_RANGE: f32 = 32.0;
pub const LOOT_INTERACT_RANGE: f32 = 8.0;
pub const AMBIENT_LIGHT_TOKEN_MAX_DIST: f32 = 18.0;
pub const OBSTACLE_TOKEN_MAX_DIST: f32 = 14.0;
pub const RAY_MAX_DIST: f32 = 20.0;
pub const RAY_LIGHT_DIST: f32 = 8.0;
pub const RAY_ROAD_MIN_DIST: f32 = 1.0;
pub const RAY_ROAD_MAX_DIST: f32 = 6.0;

pub const DEFAULT_MAX_EPISODE_SECS: f32 = 180.0;
pub const DEFAULT_MAX_EPISODE_TICKS: u32 = 180 * TICK_RATE_HZ;

// ---------------------------------------------------------------------------
// Frozen Enums
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum GoalMode {
    EngageTarget = 0,
    ClearHostiles = 1,
    DefendOnly = 2,
    EvadeAndEscape = 3,
}

impl GoalMode {
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::EngageTarget,
            1 => Self::ClearHostiles,
            2 => Self::DefendOnly,
            3 => Self::EvadeAndEscape,
            _ => Self::ClearHostiles,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::EngageTarget => "engage_target",
            Self::ClearHostiles => "clear_hostiles",
            Self::DefendOnly => "defend_only",
            Self::EvadeAndEscape => "evade_and_escape",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum UnifiedAnim {
    Idle = 0,
    Move = 1,
    Windup = 2,
    AttackActive = 3,
    Recovery = 4,
    HitFlinch = 5,
    Sleep = 6,
    ShellHide = 7,
    BurrowOrTeleport = 8,
    Other = 9,
}

impl UnifiedAnim {
    pub fn name(self) -> &'static str {
        match self {
            Self::Idle => "IDLE",
            Self::Move => "MOVE",
            Self::Windup => "WINDUP",
            Self::AttackActive => "ATTACK_ACTIVE",
            Self::Recovery => "RECOVERY",
            Self::HitFlinch => "HIT_FLINCH",
            Self::Sleep => "SLEEP",
            Self::ShellHide => "SHELL_HIDE",
            Self::BurrowOrTeleport => "BURROW_OR_TELEPORT",
            Self::Other => "OTHER",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum HazardKind {
    SpitterSpit = 0,
    MonkeyPoop = 1,
    RuinsNightmareHorn = 2,
    BishopTargetFx = 3,
    BishopBlastFx = 4,
    RookChargeLane = 5,
    HoundfireOrFire = 6,
    FallingDebris = 7,
    NightmareFissure = 8,
    SpiderwebZone = 9,
    DroppedLantern = 10,
    GroundTorch = 11,
    CampfireOrAmbientLight = 12,
    DroppedGear = 13,
    DestructibleObstacle = 14,
    PermanentBarrier = 15,
    WaterOrPond = 16,
    OtherHazard = 17,
}

impl HazardKind {
    #[inline]
    pub fn priority_tier(self) -> u8 {
        match self {
            Self::SpitterSpit
            | Self::MonkeyPoop
            | Self::RuinsNightmareHorn
            | Self::BishopTargetFx
            | Self::BishopBlastFx
            | Self::RookChargeLane
            | Self::FallingDebris => 0,
            Self::HoundfireOrFire | Self::NightmareFissure => 1,
            Self::DroppedLantern | Self::GroundTorch | Self::DroppedGear => 2,
            Self::SpiderwebZone | Self::CampfireOrAmbientLight => 3,
            Self::DestructibleObstacle
            | Self::PermanentBarrier
            | Self::WaterOrPond
            | Self::OtherHazard => 4,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::SpitterSpit => "SPITTER_SPIT",
            Self::MonkeyPoop => "MONKEY_POOP",
            Self::RuinsNightmareHorn => "RUINSNIGHTMARE_HORN",
            Self::BishopTargetFx => "BISHOP_TARGET_FX",
            Self::BishopBlastFx => "BISHOP_BLAST_FX",
            Self::RookChargeLane => "ROOK_CHARGE_LANE",
            Self::HoundfireOrFire => "HOUNDFIRE_OR_FIRE",
            Self::FallingDebris => "FALLING_DEBRIS",
            Self::NightmareFissure => "NIGHTMARE_FISSURE",
            Self::SpiderwebZone => "SPIDERWEB_ZONE",
            Self::DroppedLantern => "DROPPED_LANTERN",
            Self::GroundTorch => "GROUND_TORCH",
            Self::CampfireOrAmbientLight => "CAMPFIRE_OR_AMBIENT_LIGHT",
            Self::DroppedGear => "DROPPED_GEAR",
            Self::DestructibleObstacle => "DESTRUCTIBLE_OBSTACLE",
            Self::PermanentBarrier => "PERMANENT_BARRIER",
            Self::WaterOrPond => "WATER_OR_POND",
            Self::OtherHazard => "OTHER_HAZARD",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SpeciesId {
    Spider = 0,
    SpiderWarrior = 1,
    SpiderHider = 2,
    SpiderSpitter = 3,
    SpiderDropper = 4,
    Tallbird = 5,
    Beefalo = 6,
    Werepig = 7,
    Frankenpig = 8,
    Pigman = 9,
    Hound = 10,
    Firehound = 11,
    Icehound = 12,
    Merm = 13,
    Bee = 14,
    Killerbee = 15,
    Frog = 16,
    Butterfly = 17,
    Mole = 18,
    Bunnyman = 19,
    BunnymanBeardlord = 20,
    Slurtle = 21,
    Snurtle = 22,
    Worm = 23,
    MonkeyNormal = 24,
    MonkeyNightmare = 25,
    Knight = 26,
    KnightNightmare = 27,
    Bishop = 28,
    BishopNightmare = 29,
    Rook = 30,
    RookNightmare = 31,
    CrawlingHorror = 32,
    CrawlingNightmare = 33,
    Terrorbeak = 34,
    Nightmarebeak = 35,
    RuinsNightmare = 36,
    Bat = 37,
    Slurper = 38,
    UnknownOther = 39,
    LightningGoat = 40,
    LightningGoatCharged = 41,
    Otter = 42,
}

impl SpeciesId {
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Spider,
            1 => Self::SpiderWarrior,
            2 => Self::SpiderHider,
            3 => Self::SpiderSpitter,
            4 => Self::SpiderDropper,
            5 => Self::Tallbird,
            6 => Self::Beefalo,
            7 => Self::Werepig,
            8 => Self::Frankenpig,
            9 => Self::Pigman,
            10 => Self::Hound,
            11 => Self::Firehound,
            12 => Self::Icehound,
            13 => Self::Merm,
            14 => Self::Bee,
            15 => Self::Killerbee,
            16 => Self::Frog,
            17 => Self::Butterfly,
            18 => Self::Mole,
            19 => Self::Bunnyman,
            20 => Self::BunnymanBeardlord,
            21 => Self::Slurtle,
            22 => Self::Snurtle,
            23 => Self::Worm,
            24 => Self::MonkeyNormal,
            25 => Self::MonkeyNightmare,
            26 => Self::Knight,
            27 => Self::KnightNightmare,
            28 => Self::Bishop,
            29 => Self::BishopNightmare,
            30 => Self::Rook,
            31 => Self::RookNightmare,
            32 => Self::CrawlingHorror,
            33 => Self::CrawlingNightmare,
            34 => Self::Terrorbeak,
            35 => Self::Nightmarebeak,
            36 => Self::RuinsNightmare,
            37 => Self::Bat,
            38 => Self::Slurper,
            40 => Self::LightningGoat,
            41 => Self::LightningGoatCharged,
            42 => Self::Otter,
            _ => Self::UnknownOther,
        }
    }

    pub fn name(self) -> &'static str {
        SPECIES_SPECS[self as usize].name
    }

    pub fn prefab(self) -> &'static str {
        SPECIES_SPECS[self as usize].prefab
    }

    #[inline]
    pub fn spec(self) -> &'static SpeciesSpec {
        &SPECIES_SPECS[self as usize]
    }

    /// Explicit Build `768999` Pan Flute immunity check (NEVER rely on `HasTag("sleeper")` alone,
    /// because `frankenpig` retains `"sleeper"` with `resistance = math.huge`!).
    #[inline]
    pub const fn is_panflute_immune(self) -> bool {
        matches!(
            self,
            Self::Frankenpig
                | Self::Butterfly
                | Self::Slurtle
                | Self::Snurtle
                | Self::Worm
                | Self::CrawlingHorror
                | Self::CrawlingNightmare
                | Self::Terrorbeak
                | Self::Nightmarebeak
                | Self::RuinsNightmare
        )
    }

    #[inline]
    pub const fn is_spider(self) -> bool {
        matches!(
            self,
            Self::Spider
                | Self::SpiderWarrior
                | Self::SpiderHider
                | Self::SpiderSpitter
                | Self::SpiderDropper
        )
    }

    #[inline]
    pub const fn is_chess(self) -> bool {
        matches!(
            self,
            Self::Knight
                | Self::KnightNightmare
                | Self::Bishop
                | Self::BishopNightmare
                | Self::Rook
                | Self::RookNightmare
        )
    }

    #[inline]
    pub const fn is_shadow(self) -> bool {
        matches!(
            self,
            Self::CrawlingHorror
                | Self::CrawlingNightmare
                | Self::Terrorbeak
                | Self::Nightmarebeak
                | Self::RuinsNightmare
        )
    }

    #[inline]
    pub const fn is_sanity_shadow(self) -> bool {
        matches!(self, Self::CrawlingHorror | Self::Terrorbeak)
    }

    #[inline]
    pub const fn is_fissure_shadow(self) -> bool {
        matches!(
            self,
            Self::CrawlingNightmare | Self::Nightmarebeak | Self::RuinsNightmare
        )
    }

    #[inline]
    pub const fn is_hound(self) -> bool {
        matches!(self, Self::Hound | Self::Firehound | Self::Icehound)
    }

    #[inline]
    pub const fn is_bunnyman(self) -> bool {
        matches!(self, Self::Bunnyman | Self::BunnymanBeardlord)
    }

    #[inline]
    pub const fn is_monkey(self) -> bool {
        matches!(self, Self::MonkeyNormal | Self::MonkeyNightmare)
    }

    #[inline]
    pub const fn is_lightning_goat(self) -> bool {
        matches!(self, Self::LightningGoat | Self::LightningGoatCharged)
    }

    #[inline]
    pub const fn ignores_web_creep(self) -> bool {
        self.is_spider()
            || self.is_shadow()
            || self.is_monkey()
            || matches!(
                self,
                Self::Bee | Self::Killerbee | Self::Bat | Self::Butterfly | Self::Mole | Self::Worm | Self::Slurper
            )
    }

    #[inline]
    pub const fn is_ghost_physics(self) -> bool {
        self.is_shadow() || matches!(self, Self::Bat | Self::Bee | Self::Killerbee | Self::Butterfly)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SpeciesSpec {
    pub id: SpeciesId,
    pub name: &'static str,
    pub prefab: &'static str,
    pub max_hp: f32,
    pub damage: f32,
    pub attack_period: f32,
    pub attack_range: f32,
    pub hit_range: f32,
    /// Full cone in degrees (`360.0` = omnidirectional, `180.0` = front ±90°, `120.0` = front ±60°, `150.0` = front ±75°).
    pub hit_arc_deg: f32,
    pub walk_speed: f32,
    pub run_speed: f32,
    pub phys_radius: f32,
    pub default_hostile: bool,
    pub burnable: bool,
    /// Torch ignite probability (`0.33` for spiders per `TUNING.SPIDER_FLAMMABILITY`, `1.0` for ordinary burnables, `0.0` non-burnable).
    pub flammability: f32,
    /// Burn duration in seconds (`6.0` small, `8.0` medium / slurtle fuse, `10.0` large).
    pub burn_duration_secs: f32,
    /// Passive retarget scan interval in seconds (`1/2/3s` per Build `768999` prefabs).
    pub retarget_period: f32,
    /// `ChaseAndAttack` / `ChaseAndRam` max chase duration in seconds.
    pub max_chase_time: f32,
    /// `ChaseAndAttack` give-up distance in units (`0.0` = no distance cap).
    pub max_chase_dist: f32,
    /// `KeepTarget` home-leash radius from `(home_x, home_z)` (`0.0` = no home leash;
    /// `32.0` Tallbird nest leash `tallbird.lua:60-72`, `40.0` Clockworks `clockwork_common.lua:160-175`).
    pub home_leash_dist: f32,
    /// Whether Spring `1.33x` scales `max_chase_time` / `max_chase_dist` / `home_leash_dist`.
    pub spring_scales_chase: bool,
    /// Sanity aura drain per second (`positive` = drains sanity).
    pub sanity_aura_per_sec: f32,
    /// Sanity restored on kill (`+15` crawlinghorror, `+33` terrorbeak, `0` nightmarecreature!).
    pub kill_sanity_reward: f32,
    /// Passive HP regen per second (`0.0` for most; `2.5` frankenpig; `1.667` bunnyman; `0.694` beefalo; `0.521` merm; `5.0` surface chess OOC).
    pub regen_per_sec: f32,
    /// Out-of-combat regen only (surface clockworks after 6s OOC).
    pub ooc_regen: bool,
    /// Sleep resistance (`u8::MAX` = immune).
    pub sleep_res: u8,
}

const SANITYAURA_SMALL_PS: f32 = 100.0 / 240.0; // -25/min
const SANITYAURA_MED_PS: f32 = 100.0 / 150.0; // -40/min
const SANITYAURA_LARGE_PS: f32 = 100.0 / 60.0; // -100/min

pub const SPECIES_SPECS: [SpeciesSpec; SPECIES_COUNT] = [
    // 0: spider
    SpeciesSpec {
        id: SpeciesId::Spider, name: "spider", prefab: "spider",
        max_hp: 100.0, damage: 20.0, attack_period: 3.0, attack_range: 3.0, hit_range: 3.0,
        hit_arc_deg: 360.0, walk_speed: 3.0, run_speed: 5.0, phys_radius: 0.5,
        default_hostile: true, burnable: true, flammability: 0.33, burn_duration_secs: 8.0,
        retarget_period: 1.0, max_chase_time: 8.0, max_chase_dist: 0.0, home_leash_dist: 0.0, spring_scales_chase: true,
        sanity_aura_per_sec: SANITYAURA_SMALL_PS,
        kill_sanity_reward: 0.0, regen_per_sec: 0.0, ooc_regen: false, sleep_res: 2,
    },
    // 1: spider_warrior
    SpeciesSpec {
        id: SpeciesId::SpiderWarrior, name: "spider_warrior", prefab: "spider_warrior",
        max_hp: 400.0, damage: 20.0, attack_period: 5.0, attack_range: 6.0, hit_range: 3.0,
        hit_arc_deg: 360.0, walk_speed: 4.0, run_speed: 5.0, phys_radius: 0.5,
        default_hostile: true, burnable: true, flammability: 0.33, burn_duration_secs: 8.0,
        retarget_period: 2.0, max_chase_time: 8.0, max_chase_dist: 0.0, home_leash_dist: 0.0, spring_scales_chase: true,
        sanity_aura_per_sec: SANITYAURA_MED_PS,
        kill_sanity_reward: 0.0, regen_per_sec: 0.0, ooc_regen: false, sleep_res: 2,
    },
    // 2: spider_hider
    SpeciesSpec {
        id: SpeciesId::SpiderHider, name: "spider_hider", prefab: "spider_hider",
        max_hp: 225.0, damage: 20.0, attack_period: 3.0, attack_range: 3.0, hit_range: 3.0,
        hit_arc_deg: 360.0, walk_speed: 3.0, run_speed: 5.0, phys_radius: 0.5,
        default_hostile: true, burnable: true, flammability: 0.33, burn_duration_secs: 8.0,
        retarget_period: 1.0, max_chase_time: 8.0, max_chase_dist: 0.0, home_leash_dist: 0.0, spring_scales_chase: true,
        sanity_aura_per_sec: SANITYAURA_MED_PS,
        kill_sanity_reward: 0.0, regen_per_sec: 0.0, ooc_regen: false, sleep_res: 2,
    },
    // 3: spider_spitter
    SpeciesSpec {
        id: SpeciesId::SpiderSpitter, name: "spider_spitter", prefab: "spider_spitter",
        max_hp: 350.0, damage: 20.0, attack_period: 6.0, attack_range: 5.0, hit_range: 3.0,
        hit_arc_deg: 360.0, walk_speed: 4.0, run_speed: 5.0, phys_radius: 0.5,
        default_hostile: true, burnable: true, flammability: 0.33, burn_duration_secs: 8.0,
        retarget_period: 2.0, max_chase_time: 8.0, max_chase_dist: 0.0, home_leash_dist: 0.0, spring_scales_chase: true,
        sanity_aura_per_sec: SANITYAURA_MED_PS,
        kill_sanity_reward: 0.0, regen_per_sec: 0.0, ooc_regen: false, sleep_res: 2,
    },
    // 4: spider_dropper
    SpeciesSpec {
        id: SpeciesId::SpiderDropper, name: "spider_dropper", prefab: "spider_dropper",
        max_hp: 400.0, damage: 20.0, attack_period: 5.0, attack_range: 6.0, hit_range: 3.0,
        hit_arc_deg: 360.0, walk_speed: 4.0, run_speed: 5.0, phys_radius: 0.5,
        default_hostile: true, burnable: true, flammability: 0.33, burn_duration_secs: 8.0,
        retarget_period: 2.0, max_chase_time: 8.0, max_chase_dist: 0.0, home_leash_dist: 0.0, spring_scales_chase: true,
        sanity_aura_per_sec: SANITYAURA_MED_PS,
        kill_sanity_reward: 0.0, regen_per_sec: 0.0, ooc_regen: false, sleep_res: 2,
    },
    // 5: tallbird
    SpeciesSpec {
        id: SpeciesId::Tallbird, name: "tallbird", prefab: "tallbird",
        max_hp: 800.0, damage: 50.0, attack_period: 2.0, attack_range: 3.0, hit_range: 3.0,
        hit_arc_deg: 360.0, walk_speed: 7.0, run_speed: 7.0, phys_radius: 0.5,
        default_hostile: true, burnable: true, flammability: 1.0, burn_duration_secs: 10.0,
        retarget_period: 3.0, max_chase_time: 20.0, max_chase_dist: 0.0, home_leash_dist: 32.0, spring_scales_chase: true,
        sanity_aura_per_sec: 0.0,
        kill_sanity_reward: 0.0, regen_per_sec: 0.0, ooc_regen: false, sleep_res: 3,
    },
    // 6: beefalo
    SpeciesSpec {
        id: SpeciesId::Beefalo, name: "beefalo", prefab: "beefalo",
        max_hp: 1000.0, damage: 34.0, attack_period: 4.0, attack_range: 3.0, hit_range: 3.0,
        hit_arc_deg: 360.0, walk_speed: 1.0, run_speed: 7.0, phys_radius: 0.5,
        default_hostile: false, burnable: true, flammability: 1.0, burn_duration_secs: 10.0,
        retarget_period: 1.0, max_chase_time: 6.0, max_chase_dist: 0.0, home_leash_dist: 0.0, spring_scales_chase: false,
        sanity_aura_per_sec: 0.0,
        kill_sanity_reward: 0.0, regen_per_sec: 1000.0 / (480.0 * 3.0), ooc_regen: false, sleep_res: 3,
    },
    // 7: werepig
    SpeciesSpec {
        id: SpeciesId::Werepig, name: "werepig", prefab: "pigman",
        max_hp: 525.0, damage: 40.0, attack_period: 2.0, attack_range: 3.0, hit_range: 3.0,
        hit_arc_deg: 180.0, walk_speed: 3.0, run_speed: 7.0, phys_radius: 0.5,
        default_hostile: true, burnable: true, flammability: 1.0, burn_duration_secs: 8.0,
        retarget_period: 3.0, max_chase_time: 10.0, max_chase_dist: 30.0, home_leash_dist: 0.0, spring_scales_chase: true,
        sanity_aura_per_sec: SANITYAURA_LARGE_PS,
        kill_sanity_reward: 0.0, regen_per_sec: 0.0, ooc_regen: false, sleep_res: 3,
    },
    // 8: frankenpig (Hallowed Nights)
    SpeciesSpec {
        id: SpeciesId::Frankenpig, name: "frankenpig", prefab: "pigman",
        max_hp: 600.0, damage: 40.0, attack_period: 2.0, attack_range: 2.5, hit_range: 3.0,
        hit_arc_deg: 180.0, walk_speed: 0.8, run_speed: 9.0, phys_radius: 0.5,
        default_hostile: true, burnable: true, flammability: 1.0, burn_duration_secs: 8.0,
        retarget_period: 3.0, max_chase_time: 30.0, max_chase_dist: 30.0, home_leash_dist: 0.0, spring_scales_chase: false,
        sanity_aura_per_sec: SANITYAURA_LARGE_PS,
        kill_sanity_reward: 0.0, regen_per_sec: 2.5, ooc_regen: false, sleep_res: u8::MAX,
    },
    // 9: pigman
    SpeciesSpec {
        id: SpeciesId::Pigman, name: "pigman", prefab: "pigman",
        max_hp: 250.0, damage: 33.0, attack_period: 3.0, attack_range: 3.0, hit_range: 3.0,
        hit_arc_deg: 180.0, walk_speed: 3.0, run_speed: 5.0, phys_radius: 0.5,
        default_hostile: false, burnable: true, flammability: 1.0, burn_duration_secs: 8.0,
        retarget_period: 3.0, max_chase_time: 10.0, max_chase_dist: 30.0, home_leash_dist: 0.0, spring_scales_chase: false,
        sanity_aura_per_sec: 0.0,
        kill_sanity_reward: 0.0, regen_per_sec: 0.0, ooc_regen: false, sleep_res: 2,
    },
    // 10: hound (`hound.lua:553` -40/min sanity aura)
    SpeciesSpec {
        id: SpeciesId::Hound, name: "hound", prefab: "hound",
        max_hp: 150.0, damage: 20.0, attack_period: 2.0, attack_range: 3.0, hit_range: 3.0,
        hit_arc_deg: 360.0, walk_speed: 10.0, run_speed: 10.0, phys_radius: 0.5,
        default_hostile: true, burnable: true, flammability: 1.0, burn_duration_secs: 8.0,
        retarget_period: 3.0, max_chase_time: 100.0, max_chase_dist: 0.0, home_leash_dist: 0.0, spring_scales_chase: false,
        sanity_aura_per_sec: SANITYAURA_MED_PS,
        kill_sanity_reward: 0.0, regen_per_sec: 0.0, ooc_regen: false, sleep_res: 3,
    },
    // 11: firehound (`hound.lua:553` -40/min sanity aura)
    SpeciesSpec {
        id: SpeciesId::Firehound, name: "firehound", prefab: "firehound",
        max_hp: 100.0, damage: 30.0, attack_period: 2.0, attack_range: 3.0, hit_range: 3.0,
        hit_arc_deg: 360.0, walk_speed: 10.0, run_speed: 10.0, phys_radius: 0.5,
        default_hostile: true, burnable: false, flammability: 0.0, burn_duration_secs: 0.0,
        retarget_period: 3.0, max_chase_time: 100.0, max_chase_dist: 0.0, home_leash_dist: 0.0, spring_scales_chase: false,
        sanity_aura_per_sec: SANITYAURA_MED_PS,
        kill_sanity_reward: 0.0, regen_per_sec: 0.0, ooc_regen: false, sleep_res: 3,
    },
    // 12: icehound (`hound.lua:553` -40/min sanity aura)
    SpeciesSpec {
        id: SpeciesId::Icehound, name: "icehound", prefab: "icehound",
        max_hp: 100.0, damage: 30.0, attack_period: 2.0, attack_range: 3.0, hit_range: 3.0,
        hit_arc_deg: 360.0, walk_speed: 10.0, run_speed: 10.0, phys_radius: 0.5,
        default_hostile: true, burnable: true, flammability: 1.0, burn_duration_secs: 8.0,
        retarget_period: 3.0, max_chase_time: 100.0, max_chase_dist: 0.0, home_leash_dist: 0.0, spring_scales_chase: false,
        sanity_aura_per_sec: SANITYAURA_MED_PS,
        kill_sanity_reward: 0.0, regen_per_sec: 0.0, ooc_regen: false, sleep_res: 3,
    },
    // 13: merm
    SpeciesSpec {
        id: SpeciesId::Merm, name: "merm", prefab: "merm",
        max_hp: 500.0, damage: 30.0, attack_period: 3.0, attack_range: 3.0, hit_range: 3.0,
        hit_arc_deg: 180.0, walk_speed: 3.0, run_speed: 8.0, phys_radius: 0.5,
        default_hostile: true, burnable: true, flammability: 1.0, burn_duration_secs: 8.0,
        retarget_period: 1.0, max_chase_time: 10.0, max_chase_dist: 20.0, home_leash_dist: 0.0, spring_scales_chase: true,
        sanity_aura_per_sec: 0.0,
        kill_sanity_reward: 0.0, regen_per_sec: 500.0 / (480.0 * 2.0), ooc_regen: false, sleep_res: 1,
    },
    // 14: bee
    SpeciesSpec {
        id: SpeciesId::Bee, name: "bee", prefab: "bee",
        max_hp: 100.0, damage: 10.0, attack_period: 2.0, attack_range: 0.6, hit_range: 0.6,
        hit_arc_deg: 360.0, walk_speed: 4.0, run_speed: 4.0, phys_radius: 0.5,
        default_hostile: false, burnable: true, flammability: 1.0, burn_duration_secs: 6.0,
        retarget_period: 2.0, max_chase_time: 8.0, max_chase_dist: 15.0, home_leash_dist: 0.0, spring_scales_chase: true,
        sanity_aura_per_sec: 0.0,
        kill_sanity_reward: 0.0, regen_per_sec: 0.0, ooc_regen: false, sleep_res: 1,
    },
    // 15: killerbee
    SpeciesSpec {
        id: SpeciesId::Killerbee, name: "killerbee", prefab: "killerbee",
        max_hp: 100.0, damage: 10.0, attack_period: 2.0, attack_range: 0.6, hit_range: 0.6,
        hit_arc_deg: 360.0, walk_speed: 4.0, run_speed: 4.0, phys_radius: 0.5,
        default_hostile: true, burnable: true, flammability: 1.0, burn_duration_secs: 6.0,
        retarget_period: 2.0, max_chase_time: 10.0, max_chase_dist: 25.0, home_leash_dist: 0.0, spring_scales_chase: true,
        sanity_aura_per_sec: 0.0,
        kill_sanity_reward: 0.0, regen_per_sec: 0.0, ooc_regen: false, sleep_res: 1,
    },
    // 16: frog (CX-16: ordinary frog is NOT burnable per `frog.lua:156-208`)
    SpeciesSpec {
        id: SpeciesId::Frog, name: "frog", prefab: "frog",
        max_hp: 100.0, damage: 10.0, attack_period: 1.0, attack_range: 3.0, hit_range: 3.0,
        hit_arc_deg: 360.0, walk_speed: 4.0, run_speed: 8.0, phys_radius: 0.3,
        default_hostile: true, burnable: false, flammability: 0.0, burn_duration_secs: 0.0,
        retarget_period: 3.0, max_chase_time: 8.0, max_chase_dist: 0.0, home_leash_dist: 0.0, spring_scales_chase: false,
        sanity_aura_per_sec: 0.0,
        kill_sanity_reward: 0.0, regen_per_sec: 0.0, ooc_regen: false, sleep_res: 1,
    },
    // 17: butterfly
    SpeciesSpec {
        id: SpeciesId::Butterfly, name: "butterfly", prefab: "butterfly",
        max_hp: 1.0, damage: 0.0, attack_period: 99.0, attack_range: 0.0, hit_range: 0.0,
        hit_arc_deg: 360.0, walk_speed: 4.0, run_speed: 4.0, phys_radius: 0.5,
        default_hostile: false, burnable: true, flammability: 1.0, burn_duration_secs: 6.0,
        retarget_period: 3.0, max_chase_time: 60.0, max_chase_dist: 0.0, home_leash_dist: 0.0, spring_scales_chase: false,
        sanity_aura_per_sec: 0.0,
        kill_sanity_reward: 0.0, regen_per_sec: 0.0, ooc_regen: false, sleep_res: u8::MAX,
    },
    // 18: mole
    SpeciesSpec {
        id: SpeciesId::Mole, name: "mole", prefab: "mole",
        max_hp: 30.0, damage: 0.0, attack_period: 99.0, attack_range: 0.0, hit_range: 0.0,
        hit_arc_deg: 360.0, walk_speed: 2.75, run_speed: 2.75, phys_radius: 0.5,
        default_hostile: false, burnable: false, flammability: 0.0, burn_duration_secs: 0.0,
        retarget_period: 3.0, max_chase_time: 60.0, max_chase_dist: 0.0, home_leash_dist: 0.0, spring_scales_chase: false,
        sanity_aura_per_sec: 0.0,
        kill_sanity_reward: 0.0, regen_per_sec: 0.0, ooc_regen: false, sleep_res: 1,
    },
    // 19: bunnyman
    SpeciesSpec {
        id: SpeciesId::Bunnyman, name: "bunnyman", prefab: "bunnyman",
        max_hp: 200.0, damage: 40.0, attack_period: 2.0, attack_range: 3.0, hit_range: 3.0,
        hit_arc_deg: 180.0, walk_speed: 3.0, run_speed: 6.0, phys_radius: 0.5,
        default_hostile: false, burnable: true, flammability: 1.0, burn_duration_secs: 8.0,
        retarget_period: 3.0, max_chase_time: 10.0, max_chase_dist: 30.0, home_leash_dist: 0.0, spring_scales_chase: false,
        sanity_aura_per_sec: 0.0,
        kill_sanity_reward: 0.0, regen_per_sec: 200.0 / 120.0, ooc_regen: false, sleep_res: 2,
    },
    // 20: bunnyman_beardlord (identical combat stats to bunnyman + -40/min sanity aura)
    SpeciesSpec {
        id: SpeciesId::BunnymanBeardlord, name: "bunnyman_beardlord", prefab: "bunnyman",
        max_hp: 200.0, damage: 40.0, attack_period: 2.0, attack_range: 3.0, hit_range: 3.0,
        hit_arc_deg: 180.0, walk_speed: 3.0, run_speed: 6.0, phys_radius: 0.5,
        default_hostile: false, burnable: true, flammability: 1.0, burn_duration_secs: 8.0,
        retarget_period: 3.0, max_chase_time: 10.0, max_chase_dist: 30.0, home_leash_dist: 0.0, spring_scales_chase: false,
        sanity_aura_per_sec: SANITYAURA_MED_PS,
        kill_sanity_reward: 0.0, regen_per_sec: 200.0 / 120.0, ooc_regen: false, sleep_res: 2,
    },
    // 21: slurtle
    SpeciesSpec {
        id: SpeciesId::Slurtle, name: "slurtle", prefab: "slurtle",
        max_hp: 1200.0, damage: 25.0, attack_period: 4.0, attack_range: 2.5, hit_range: 2.5,
        hit_arc_deg: 120.0, walk_speed: 3.0, run_speed: 3.0, phys_radius: 0.5,
        default_hostile: false, burnable: true, flammability: 1.0, burn_duration_secs: SLURTLE_EXPLODE_FUSE_SECS,
        retarget_period: 3.0, max_chase_time: 60.0, max_chase_dist: 40.0, home_leash_dist: 0.0, spring_scales_chase: false,
        sanity_aura_per_sec: 0.0,
        kill_sanity_reward: 0.0, regen_per_sec: 0.0, ooc_regen: false, sleep_res: u8::MAX,
    },
    // 22: snurtle (0 unconfigured damage)
    SpeciesSpec {
        id: SpeciesId::Snurtle, name: "snurtle", prefab: "snurtle",
        max_hp: 200.0, damage: 0.0, attack_period: 99.0, attack_range: 2.5, hit_range: 2.5,
        hit_arc_deg: 120.0, walk_speed: 4.0, run_speed: 4.0, phys_radius: 0.5,
        default_hostile: false, burnable: true, flammability: 1.0, burn_duration_secs: SLURTLE_EXPLODE_FUSE_SECS,
        retarget_period: 3.0, max_chase_time: 60.0, max_chase_dist: 40.0, home_leash_dist: 0.0, spring_scales_chase: false,
        sanity_aura_per_sec: 0.0,
        kill_sanity_reward: 0.0, regen_per_sec: 0.0, ooc_regen: false, sleep_res: u8::MAX,
    },
    // 23: worm (CX-16: ordinary worm is NOT burnable per `worm.lua:317-365`)
    SpeciesSpec {
        id: SpeciesId::Worm, name: "worm", prefab: "worm",
        max_hp: 900.0, damage: 75.0, attack_period: 4.0, attack_range: 3.0, hit_range: 3.0,
        hit_arc_deg: 360.0, walk_speed: 4.0, run_speed: 4.0, phys_radius: 0.5,
        default_hostile: true, burnable: false, flammability: 0.0, burn_duration_secs: 0.0,
        retarget_period: 2.0, max_chase_time: 20.0, max_chase_dist: 50.0, home_leash_dist: 0.0, spring_scales_chase: false,
        sanity_aura_per_sec: SANITYAURA_SMALL_PS,
        kill_sanity_reward: 0.0, regen_per_sec: 0.0, ooc_regen: false, sleep_res: u8::MAX,
    },
    // 24: monkey_normal (CX-15: thrower adds 17 weapon range to 3 combat range -> 20.0 + 0.5 Wilson r = 20.5u!)
    SpeciesSpec {
        id: SpeciesId::MonkeyNormal, name: "monkey_normal", prefab: "monkey",
        max_hp: 125.0, damage: 20.0, attack_period: 2.0, attack_range: 20.0, hit_range: 3.0,
        hit_arc_deg: 360.0, walk_speed: 7.0, run_speed: 7.0, phys_radius: 0.25,
        default_hostile: false, burnable: true, flammability: 1.0, burn_duration_secs: 8.0,
        retarget_period: 1.0, max_chase_time: 60.0, max_chase_dist: 0.0, home_leash_dist: 0.0, spring_scales_chase: false,
        sanity_aura_per_sec: 0.0,
        kill_sanity_reward: 0.0, regen_per_sec: 0.0, ooc_regen: false, sleep_res: 1,
    },
    // 25: monkey_nightmare (`nightmaremonkeybrain.lua`: `ChaseAndAttack(60s, 40u)`)
    SpeciesSpec {
        id: SpeciesId::MonkeyNightmare, name: "monkey_nightmare", prefab: "monkey",
        max_hp: 125.0, damage: 20.0, attack_period: 2.0, attack_range: 3.0, hit_range: 3.0,
        hit_arc_deg: 360.0, walk_speed: 7.0, run_speed: 7.0, phys_radius: 0.25,
        default_hostile: true, burnable: true, flammability: 1.0, burn_duration_secs: 8.0,
        retarget_period: 1.0, max_chase_time: 60.0, max_chase_dist: 40.0, home_leash_dist: 0.0, spring_scales_chase: false,
        sanity_aura_per_sec: 0.0,
        kill_sanity_reward: 0.0, regen_per_sec: 0.0, ooc_regen: false, sleep_res: 1,
    },
    // 26: knight (surface, +5/s OOC regen, 40u home leash)
    SpeciesSpec {
        id: SpeciesId::Knight, name: "knight", prefab: "knight",
        max_hp: 900.0, damage: 40.0, attack_period: 2.0, attack_range: 2.5, hit_range: 2.75,
        hit_arc_deg: 360.0, walk_speed: 5.0, run_speed: 5.0, phys_radius: 0.5,
        default_hostile: true, burnable: true, flammability: 1.0, burn_duration_secs: 8.0,
        retarget_period: 3.0, max_chase_time: 10.0, max_chase_dist: 20.0, home_leash_dist: 40.0, spring_scales_chase: false,
        sanity_aura_per_sec: 0.0,
        kill_sanity_reward: 0.0, regen_per_sec: 5.0, ooc_regen: true, sleep_res: 3,
    },
    // 27: knight_nightmare (no regen, 40u home leash)
    SpeciesSpec {
        id: SpeciesId::KnightNightmare, name: "knight_nightmare", prefab: "knight_nightmare",
        max_hp: 900.0, damage: 40.0, attack_period: 2.0, attack_range: 2.5, hit_range: 2.75,
        hit_arc_deg: 360.0, walk_speed: 5.0, run_speed: 5.0, phys_radius: 0.5,
        default_hostile: true, burnable: true, flammability: 1.0, burn_duration_secs: 8.0,
        retarget_period: 3.0, max_chase_time: 10.0, max_chase_dist: 20.0, home_leash_dist: 40.0, spring_scales_chase: false,
        sanity_aura_per_sec: 0.0,
        kill_sanity_reward: 0.0, regen_per_sec: 0.0, ooc_regen: false, sleep_res: 3,
    },
    // 28: bishop (surface, +5/s OOC regen, 40u home leash)
    SpeciesSpec {
        id: SpeciesId::Bishop, name: "bishop", prefab: "bishop",
        max_hp: 900.0, damage: 40.0, attack_period: 4.0, attack_range: 8.0, hit_range: 2.0,
        hit_arc_deg: 360.0, walk_speed: 5.0, run_speed: 5.0, phys_radius: 0.5,
        default_hostile: true, burnable: true, flammability: 1.0, burn_duration_secs: 8.0,
        retarget_period: 3.0, max_chase_time: 60.0, max_chase_dist: 40.0, home_leash_dist: 40.0, spring_scales_chase: false,
        sanity_aura_per_sec: 0.0,
        kill_sanity_reward: 0.0, regen_per_sec: 5.0, ooc_regen: true, sleep_res: 3,
    },
    // 29: bishop_nightmare (no regen, 40u home leash)
    SpeciesSpec {
        id: SpeciesId::BishopNightmare, name: "bishop_nightmare", prefab: "bishop_nightmare",
        max_hp: 900.0, damage: 40.0, attack_period: 4.0, attack_range: 8.0, hit_range: 2.0,
        hit_arc_deg: 360.0, walk_speed: 5.0, run_speed: 5.0, phys_radius: 0.5,
        default_hostile: true, burnable: true, flammability: 1.0, burn_duration_secs: 8.0,
        retarget_period: 3.0, max_chase_time: 60.0, max_chase_dist: 40.0, home_leash_dist: 40.0, spring_scales_chase: false,
        sanity_aura_per_sec: 0.0,
        kill_sanity_reward: 0.0, regen_per_sec: 0.0, ooc_regen: false, sleep_res: 3,
    },
    // 30: rook (surface, +5/s OOC regen, 40u home leash)
    SpeciesSpec {
        id: SpeciesId::Rook, name: "rook", prefab: "rook",
        max_hp: 900.0, damage: 45.0, attack_period: 2.0, attack_range: 12.0, hit_range: 2.0,
        hit_arc_deg: 150.0, walk_speed: 5.0, run_speed: 16.0, phys_radius: 1.5,
        default_hostile: true, burnable: true, flammability: 1.0, burn_duration_secs: 10.0,
        retarget_period: 3.0, max_chase_time: 5.0, max_chase_dist: 25.0, home_leash_dist: 40.0, spring_scales_chase: false,
        sanity_aura_per_sec: 0.0,
        kill_sanity_reward: 0.0, regen_per_sec: 5.0, ooc_regen: true, sleep_res: 3,
    },
    // 31: rook_nightmare (no regen, 40u home leash)
    SpeciesSpec {
        id: SpeciesId::RookNightmare, name: "rook_nightmare", prefab: "rook_nightmare",
        max_hp: 900.0, damage: 45.0, attack_period: 2.0, attack_range: 12.0, hit_range: 2.0,
        hit_arc_deg: 150.0, walk_speed: 5.0, run_speed: 16.0, phys_radius: 1.5,
        default_hostile: true, burnable: true, flammability: 1.0, burn_duration_secs: 10.0,
        retarget_period: 3.0, max_chase_time: 5.0, max_chase_dist: 25.0, home_leash_dist: 40.0, spring_scales_chase: false,
        sanity_aura_per_sec: 0.0,
        kill_sanity_reward: 0.0, regen_per_sec: 0.0, ooc_regen: false, sleep_res: 3,
    },
    // 32: crawlinghorror (+15 sanity on kill)
    SpeciesSpec {
        id: SpeciesId::CrawlingHorror, name: "crawlinghorror", prefab: "crawlinghorror",
        max_hp: 300.0, damage: 20.0, attack_period: 2.5, attack_range: 3.0, hit_range: 3.0,
        hit_arc_deg: 360.0, walk_speed: 3.0, run_speed: 3.0, phys_radius: 1.5,
        default_hostile: true, burnable: false, flammability: 0.0, burn_duration_secs: 0.0,
        retarget_period: 3.0, max_chase_time: 100.0, max_chase_dist: 0.0, home_leash_dist: 0.0, spring_scales_chase: false,
        sanity_aura_per_sec: SANITYAURA_LARGE_PS,
        kill_sanity_reward: 15.0, regen_per_sec: 0.0, ooc_regen: false, sleep_res: u8::MAX,
    },
    // 33: crawlingnightmare (0 sanity on kill!)
    SpeciesSpec {
        id: SpeciesId::CrawlingNightmare, name: "crawlingnightmare", prefab: "crawlingnightmare",
        max_hp: 300.0, damage: 20.0, attack_period: 2.5, attack_range: 3.0, hit_range: 3.0,
        hit_arc_deg: 360.0, walk_speed: 3.0, run_speed: 3.0, phys_radius: 1.5,
        default_hostile: true, burnable: false, flammability: 0.0, burn_duration_secs: 0.0,
        retarget_period: 3.0, max_chase_time: 40.0, max_chase_dist: 0.0, home_leash_dist: 0.0, spring_scales_chase: false,
        sanity_aura_per_sec: SANITYAURA_LARGE_PS,
        kill_sanity_reward: 0.0, regen_per_sec: 0.0, ooc_regen: false, sleep_res: u8::MAX,
    },
    // 34: terrorbeak (+33 sanity on kill)
    SpeciesSpec {
        id: SpeciesId::Terrorbeak, name: "terrorbeak", prefab: "terrorbeak",
        max_hp: 400.0, damage: 50.0, attack_period: 1.5, attack_range: 3.0, hit_range: 3.0,
        hit_arc_deg: 360.0, walk_speed: 7.0, run_speed: 7.0, phys_radius: 1.5,
        default_hostile: true, burnable: false, flammability: 0.0, burn_duration_secs: 0.0,
        retarget_period: 3.0, max_chase_time: 100.0, max_chase_dist: 0.0, home_leash_dist: 0.0, spring_scales_chase: false,
        sanity_aura_per_sec: SANITYAURA_LARGE_PS,
        kill_sanity_reward: 33.0, regen_per_sec: 0.0, ooc_regen: false, sleep_res: u8::MAX,
    },
    // 35: nightmarebeak (0 sanity on kill!)
    SpeciesSpec {
        id: SpeciesId::Nightmarebeak, name: "nightmarebeak", prefab: "nightmarebeak",
        max_hp: 400.0, damage: 50.0, attack_period: 1.5, attack_range: 3.0, hit_range: 3.0,
        hit_arc_deg: 360.0, walk_speed: 7.0, run_speed: 7.0, phys_radius: 1.5,
        default_hostile: true, burnable: false, flammability: 0.0, burn_duration_secs: 0.0,
        retarget_period: 3.0, max_chase_time: 40.0, max_chase_dist: 0.0, home_leash_dist: 0.0, spring_scales_chase: false,
        sanity_aura_per_sec: SANITYAURA_LARGE_PS,
        kill_sanity_reward: 0.0, regen_per_sec: 0.0, ooc_regen: false, sleep_res: u8::MAX,
    },
    // 36: ruinsnightmare (850 HP, 3.5u reach, 2.0 phys_r, 0 sanity on kill!)
    SpeciesSpec {
        id: SpeciesId::RuinsNightmare, name: "ruinsnightmare", prefab: "ruinsnightmare",
        max_hp: 850.0, damage: 50.0, attack_period: 1.5, attack_range: 3.5, hit_range: 3.5,
        hit_arc_deg: 360.0, walk_speed: 5.0, run_speed: 5.0, phys_radius: 2.0,
        default_hostile: true, burnable: false, flammability: 0.0, burn_duration_secs: 0.0,
        retarget_period: 3.0, max_chase_time: 40.0, max_chase_dist: 0.0, home_leash_dist: 0.0, spring_scales_chase: false,
        sanity_aura_per_sec: SANITYAURA_LARGE_PS,
        kill_sanity_reward: 0.0, regen_per_sec: 0.0, ooc_regen: false, sleep_res: u8::MAX,
    },
    // 37: bat
    SpeciesSpec {
        id: SpeciesId::Bat, name: "bat", prefab: "bat",
        max_hp: 50.0, damage: 20.0, attack_period: 1.0, attack_range: 1.5, hit_range: 1.0,
        hit_arc_deg: 180.0, walk_speed: 8.0, run_speed: 8.0, phys_radius: 0.5,
        default_hostile: true, burnable: true, flammability: 1.0, burn_duration_secs: 8.0,
        retarget_period: 3.0, max_chase_time: 60.0, max_chase_dist: 40.0, home_leash_dist: 0.0, spring_scales_chase: false,
        sanity_aura_per_sec: SANITYAURA_SMALL_PS,
        kill_sanity_reward: 0.0, regen_per_sec: 0.0, ooc_regen: false, sleep_res: 3,
    },
    // 38: slurper
    SpeciesSpec {
        id: SpeciesId::Slurper, name: "slurper", prefab: "slurper",
        max_hp: 200.0, damage: 30.0, attack_period: 5.0, attack_range: 8.0, hit_range: 8.0,
        hit_arc_deg: 360.0, walk_speed: 9.0, run_speed: 9.0, phys_radius: 0.5,
        default_hostile: true, burnable: true, flammability: 1.0, burn_duration_secs: 8.0,
        retarget_period: 3.0, max_chase_time: 60.0, max_chase_dist: 100.0, home_leash_dist: 0.0, spring_scales_chase: false,
        sanity_aura_per_sec: SANITYAURA_SMALL_PS,
        kill_sanity_reward: 0.0, regen_per_sec: 0.0, ooc_regen: false, sleep_res: 1,
    },
    // 39: unknown_other
    SpeciesSpec {
        id: SpeciesId::UnknownOther, name: "unknown_other", prefab: "unknown_other",
        max_hp: 150.0, damage: 20.0, attack_period: 2.5, attack_range: 3.0, hit_range: 3.0,
        hit_arc_deg: 360.0, walk_speed: 4.0, run_speed: 4.0, phys_radius: 0.5,
        default_hostile: true, burnable: true, flammability: 1.0, burn_duration_secs: 8.0,
        retarget_period: 1.0, max_chase_time: 60.0, max_chase_dist: 0.0, home_leash_dist: 0.0, spring_scales_chase: false,
        sanity_aura_per_sec: 0.0,
        kill_sanity_reward: 0.0, regen_per_sec: 0.0, ooc_regen: false, sleep_res: 2,
    },
    // 40: lightninggoat (`lightninggoat.lua`, `SGlightninggoat.lua`, `tuning.lua:659-675`)
    SpeciesSpec {
        id: SpeciesId::LightningGoat, name: "lightninggoat", prefab: "lightninggoat",
        max_hp: 700.0, damage: 25.0, attack_period: 2.0, attack_range: 3.0, hit_range: 3.0,
        hit_arc_deg: 360.0, walk_speed: 4.0, run_speed: 8.0, phys_radius: 0.5,
        default_hostile: false, burnable: true, flammability: 1.0, burn_duration_secs: 8.0,
        retarget_period: 1.0, max_chase_time: 6.0, max_chase_dist: 0.0, home_leash_dist: 30.0, spring_scales_chase: false,
        sanity_aura_per_sec: 0.0,
        kill_sanity_reward: 0.0, regen_per_sec: 0.0, ooc_regen: false, sleep_res: 4,
    },
    // 41: lightninggoat_charged (electric attacks + melee retaliation shock + 0.85u pinhole light!)
    SpeciesSpec {
        id: SpeciesId::LightningGoatCharged, name: "lightninggoat_charged", prefab: "lightninggoat",
        max_hp: 700.0, damage: 25.0, attack_period: 2.0, attack_range: 3.0, hit_range: 3.0,
        hit_arc_deg: 360.0, walk_speed: 4.0, run_speed: 8.0, phys_radius: 0.5,
        default_hostile: true, burnable: true, flammability: 1.0, burn_duration_secs: 8.0,
        retarget_period: 1.0, max_chase_time: 6.0, max_chase_dist: 0.0, home_leash_dist: 30.0, spring_scales_chase: false,
        sanity_aura_per_sec: 0.0,
        kill_sanity_reward: 0.0, regen_per_sec: 0.0, ooc_regen: false, sleep_res: 4,
    },
    // 42: otter (Marotter — `otter.lua`, `SGotter.lua`, `otterbrain.lua`, `tuning.lua:8253-8263`)
    SpeciesSpec {
        id: SpeciesId::Otter, name: "otter", prefab: "otter",
        max_hp: 350.0, damage: 35.0, attack_period: 4.0, attack_range: 3.0, hit_range: 3.0,
        hit_arc_deg: 360.0, walk_speed: 3.0, run_speed: 6.0, phys_radius: 0.4,
        default_hostile: true, burnable: true, flammability: 1.0, burn_duration_secs: 8.0,
        retarget_period: 3.0, max_chase_time: 4.0, max_chase_dist: 45.0, home_leash_dist: 0.0, spring_scales_chase: false,
        sanity_aura_per_sec: 0.0,
        kill_sanity_reward: 0.0, regen_per_sec: 0.0, ooc_regen: false, sleep_res: 3,
    },
];

// ---------------------------------------------------------------------------
// Wilson Build `768999` Authoritative Constants
// ---------------------------------------------------------------------------
pub const WILSON_MAX_HP: f32 = 150.0;
pub const WILSON_MAX_HUNGER: f32 = 150.0;
pub const WILSON_MAX_SANITY: f32 = 200.0;
pub const WILSON_RUN_SPEED: f32 = 6.0;
pub const WILSON_ROAD_MULT: f32 = 1.3; // 7.8 u/s
pub const WILSON_WEB_MULT: f32 = 0.6; // 3.6 u/s (overrides road!)
pub const WILSON_PHYSICS_RADIUS: f32 = 0.5;
pub const WILSON_BASE_ATTACK_RANGE: f32 = 2.0; // + target phys_radius
pub const WILSON_HIT_TICK: u32 = 8; // F8 impact (0.267s)
pub const WILSON_ATTACK_PERIOD: f32 = 0.4; // 12t minattackperiod (`tuning.lua:43`, `components/combat.lua:126-140`)
pub const WILSON_ATTACK_PERIOD_TICKS: u32 = 12; // Exact 12t integer deadline (`CX-25`)
pub const WILSON_STUNLOCK_RARELY_TICKS: u32 = 45; // 1.5s `PLAYERSTUNLOCK.RARELY` (`bee`/`killerbee`, `CX-22`)
pub const WILSON_ARMED_SWING_TICKS: u32 = 13; // F13 `chainattack_cb` (0.433s)
pub const WILSON_UNARMED_SWING_TICKS: u32 = 24; // F24 slow punch `chainattack_cb` (0.800s)
pub const WILSON_FLINCH_TICKS: u32 = 6; // F6 hit flinch
pub const WILSON_CHARLIE_FLINCH_TICKS: u32 = 24; // `SGwilson.lua:12868` `hit_darkness` 24f (0.800s)
pub const WILSON_FROZEN_FLINCH_TICKS: u32 = 10;
pub const WILSON_ELECTROCUTE_TICKS: u32 = 20; // `SGwilson.lua:3473` `shock` 16f + 4f = 20f (0.667s)
pub const WILSON_FREEZE_RESIST: f32 = 4.0;
pub const WILSON_COLDNESS_WEAROFF_SECS: f32 = 3.0; // `-1` coldness per 3.0s (`freezable.lua:15-19`)
pub const WILSON_FREEZE_DURATION_TICKS: u32 = 180; // `6.0s` = `3s` FROZEN + `3s` THAWING (`freezable.lua:10-14,305-312`)
pub const WILSON_HUNGER_DRAIN_PER_SEC: f32 = 75.0 / 480.0;
pub const WILSON_STARVE_DPS: f32 = 1.25;
pub const WILSON_LIT_SANITY_DRAIN_PS: f32 = 100.0 / (60.0 * 20.0); // -5/min
pub const WILSON_DARK_SANITY_DRAIN_PS: f32 = 100.0 / (60.0 * 2.0); // -50/min
pub const SANITY_INSANE_THRESH: f32 = 30.0; // 15%
pub const SANITY_SANE_THRESH: f32 = 35.0; // 17.5%

// Weapons (`#252` exact Build `768999` stats; all share 2.0 + target.phys_r melee range)
pub const RUINS_BAT_DAMAGE: f32 = 59.5;
pub const RUINS_BAT_USES: f32 = 200.0;
pub const RUINS_BAT_SPEED_MULT: f32 = 1.10;
pub const NIGHTSWORD_DAMAGE: f32 = 68.0;
pub const NIGHTSWORD_USES: f32 = 100.0;
pub const NIGHTSWORD_SANITY_DRAIN_PS: f32 = 20.0 / 60.0; // -20/min while held
pub const HAMBAT_BASE_DAMAGE: f32 = 59.5;
pub const HAMBAT_MIN_MULT: f32 = 0.5;
pub const HAMBAT_SPOIL_SECS: f32 = 4800.0;
pub const TENTACLESPIKE_DAMAGE: f32 = 51.0;
pub const TENTACLESPIKE_USES: f32 = 100.0;
pub const BATBAT_DAMAGE: f32 = 42.5;
pub const BATBAT_USES: f32 = 75.0;
pub const BATBAT_HEAL_ON_HIT: f32 = 6.8;
pub const BATBAT_SANITY_COST_ON_HIT: f32 = 3.4;
pub const SPEAR_DAMAGE: f32 = 34.0;
pub const SPEAR_USES: f32 = 150.0;
pub const AXE_DAMAGE: f32 = 27.2;
pub const AXE_USES: f32 = 100.0;
pub const GOLDENAXE_USES: f32 = 400.0; // 100 / 0.25 attackwear
pub const PICKAXE_DAMAGE: f32 = 27.2;
pub const PICKAXE_USES: f32 = 33.0;
pub const GOLDENPICKAXE_USES: f32 = 132.0;
pub const SHOVEL_DAMAGE: f32 = 17.0;
pub const SHOVEL_USES: f32 = 25.0;
pub const HAMMER_DAMAGE: f32 = 17.0;
pub const HAMMER_USES: f32 = 75.0;
pub const CANE_DAMAGE: f32 = 17.0;
pub const CANE_SPEED_MULT: f32 = 1.25;
pub const TORCH_DAMAGE: f32 = 17.0;
pub const UNARMED_DAMAGE: f32 = 10.0;

// Armor (`#252` exact Build `768999` stats; `armor_dur_mod = 0.7`)
pub const ARMOR_ABSORB: f32 = 0.80;
pub const ARMOR_DURABILITY: f32 = 315.0; // Both armorwood & footballhat
pub const ARMORGRASS_ABSORB: f32 = 0.60;
pub const ARMORGRASS_DURABILITY: f32 = 157.5;
pub const ARMORMARBLE_ABSORB: f32 = 0.95;
pub const ARMORMARBLE_DURABILITY: f32 = 735.0;
pub const ARMORMARBLE_SPEED_MULT: f32 = 0.70;
pub const SLURTLEHAT_ABSORB: f32 = 0.90;
pub const SLURTLEHAT_DURABILITY: f32 = 525.0;
pub const RUINSHAT_ABSORB: f32 = 0.90;
pub const RUINSHAT_DURABILITY: f32 = 840.0;
pub const ARMORRUINS_ABSORB: f32 = 0.90;
pub const ARMORRUINS_DURABILITY: f32 = 1260.0;
pub const ARMORRUINS_SANITY_GAIN_PS: f32 = 3.3333 / 60.0;

// Utility Body Equips (`rev 13`: Magiluminescence `amulet.lua:411,572-615`, `tuning.lua:207,2223`)
pub const YELLOWAMULET_SPEED_MULT: f32 = 1.20;
pub const YELLOWAMULET_FUEL_SECS: f32 = 480.0; // `TUNING.YELLOWAMULET_FUEL = total_day_time`
pub const YELLOWAMULET_LIGHT_RADIUS: f32 = 2.0; // `yellowamuletlight` `SetRadius(2)`
pub const YELLOWAMULET_SANITY_GAIN_PS: f32 = 100.0 / (300.0 * 10.0); // `DAPPERNESS_SMALL = +2.0/min`

// Lights & Charlie
pub const LANTERN_FULL_SECS: f32 = 468.0;
pub const LANTERN_MIN_RADIUS: f32 = 3.0;
pub const LANTERN_MAX_RADIUS: f32 = 5.0;
pub const LANTERN_BULB_REFUEL_SECS: f32 = 90.0;
pub const LANTERN_GROUND_REFUEL_MIN_SECS: f32 = 0.015 * LANTERN_FULL_SECS; // 7.02s
pub const TORCH_FULL_SECS: f32 = 75.0;
pub const TORCH_SKILL_FUEL_MULT: f32 = 0.50;
pub const TORCH_BASE_RADIUS: f32 = 2.0;
pub const TORCH_SKILL_RADIUS: f32 = 5.0;
pub const TORCH_TOSS_RELEASE_TICKS: u32 = 7;
pub const TORCH_TOSS_TOTAL_TICKS: u32 = 14;
pub const TORCH_TOSS_SPEED: f32 = 15.0;
pub const TORCH_TOSS_GRAVITY: f32 = -35.0;
pub const TORCH_TOSS_MAX_DIST: f32 = 8.0;
pub const GLOWBERRY_DURATION_SECS: f32 = 60.0;
pub const GLOWBERRY_MAX_RADIUS: f32 = 3.0;
pub const GLOWBERRY_PINHOLE_VIS_MIN_R: f32 = 1.95; // Loses CanEntitySeeTarget at ~21.6s
pub const CHARLIE_FIRST_MIN_SECS: f32 = 5.0;
pub const CHARLIE_FIRST_MAX_SECS: f32 = 10.0;
pub const CHARLIE_REPEAT_MIN_SECS: f32 = 5.0;
pub const CHARLIE_REPEAT_MAX_SECS: f32 = 11.0;
pub const CHARLIE_RAW_DAMAGE: f32 = 100.05;
pub const CHARLIE_SANITY_DELTA: f32 = -20.0;

// Actions, Food, Pan Flute, Crafting
pub const SHORT_ACTION_TICKS: u32 = 6; // doshortaction F6
pub const QUICKEAT_TICKS: u32 = 12; // 0.400s
pub const MEAT_EAT_APPLY_TICKS: u32 = 28; // 0.933s
pub const MEAT_EAT_BUSY_TICKS: u32 = 30; // 1.000s
pub const CRAFT_TICKS: u32 = 30; // dolongaction 1.000s
pub const PANFLUTE_MAX_USES: u32 = 10;
pub const PANFLUTE_RANGE: f32 = 15.0;
pub const PANFLUTE_SLEEP_SECS: f32 = 20.0;
pub const PANFLUTE_PULSE_TICKS: u32 = 30; // F30 AoE sleep
pub const PANFLUTE_BUSY_TICKS: u32 = 52; // F52 busy clear
pub const SLEEPER_DEFAULT_TEST_PERIOD: f32 = 4.0; // `sleeper.lua:17` -> 3.5..4.5s wake on ShareTarget
pub const SLEEPER_HOUND_TEST_MIN: f32 = 4.0; // `GetRandomWithVariance(6, 2)` -> 4..8s (+[-0.5,+0.5])
pub const SLEEPER_HOUND_TEST_MAX: f32 = 8.0;
pub const INTERACT_RANGE: f32 = 3.5;

// Special Mob Mechanic Constants (15 Non-Negotiable Rules)
pub const BISHOP_CAST_TICKS: u32 = 30; // atk2_pre 9f + atk2_loop 16f (timeout 30f)
pub const BISHOP_RETICLE_SPAWN_TICK: u32 = 6;
pub const BISHOP_BLAST_TICK: u32 = 31; // atk2_pst F1
pub const BISHOP_BLAST_ACTIVE_TICKS: u32 = 18; // F31..F48 active hitbox!
pub const BISHOP_BLAST_BASE_RADIUS: f32 = 2.0; // + target_r = 2.5u vs Wilson
pub const BISHOP_ELECTRIC_BASE_DMG: f32 = 40.0; // * (1.5 + wetness) -> 60 dry / 100 wet
pub const BISHOP_INSULATED_DAMAGE_MULT: f32 = 0.5; // `tuning.lua:603`, `bishop_charge.lua:186` -> 20.0 raw insulated!
pub const ROOK_RAM_SPEED: f32 = 16.0;
pub const ROOK_PAW_TIMEOUT_TICKS: u32 = 30;
pub const ROOK_LOCK_TICK: u32 = 15;
pub const ROOK_MAX_RUN_CANCELS: u8 = 3;
pub const ROOK_HIT_TICKS: u32 = 11;
pub const ROOK_HIT_BUSY_CLEAR_TICK: u32 = 7;
pub const ROOK_MOB_DAMAGE: f32 = 90.0;
pub const ROOK_PLAYER_DAMAGE: f32 = 45.0;
pub const ROOK_DESTROY_MIN_SPEED: f32 = 6.48;
pub const SPITTER_SPIT_SPEED: f32 = 20.0;
pub const SPITTER_SPIT_HITDIST: f32 = 1.0; // + 0.5 = 1.5u vs Wilson
pub const MONKEY_POOP_SPEED: f32 = 25.0;
pub const MONKEY_POOP_HITDIST: f32 = 1.5; // + 0.5 = 2.0u vs Wilson
pub const MONKEY_POOP_RANGE: f32 = 30.0;
pub const HORN_PINCER_SPAWN_DIST: f32 = 10.0;
pub const HORN_PINCER_HITDIST: f32 = 1.25; // + 0.5 = 1.75u vs Wilson
pub const HORN_PINCER_FWD_OFFSET: f32 = 0.4;
pub const HORN_PINCER_DMG: f32 = 50.0;
pub const FIREHOUND_FIRE_COUNT: usize = 3;
pub const FIREHOUND_FIRE_RADIUS: f32 = 3.0;
pub const FIRE_TIMESTART_SECS: f32 = 1.0; // `health.lua:213`: >1.0s continuous exposure before HP dmg (`CX-09`)
pub const FIRE_TIMEOUT_SECS: f32 = 0.5; // `health.lua:189`: resets after >0.5s away
pub const MAX_FIRE_DPS: f32 = 120.0; // `tuning.lua:2345`: 120 DPS cap
pub const SPRING_FIRE_RANGE_MOD: f32 = 0.67; // `propagator.lua:184,189`: 0.67x fire radius in Spring
pub const ICEHOUND_BLAST_RADIUS: f32 = 4.0;
pub const ICEHOUND_COLDNESS_ADD: f32 = 2.0;
pub const SLURTLE_SHELL_DR: f32 = 0.95; // Hardcoded for BOTH slurtle & snurtle!
pub const SLURTLE_EXPLODE_FUSE_SECS: f32 = 8.0;
pub const SLURTLE_EXPLODE_DMG: f32 = 300.0;
pub const SLURTLE_EXPLODE_RADIUS: f32 = 3.0;
pub const SPIDER_HIDER_SHELL_DR: f32 = 0.75;
pub const BEEFALO_CHASE_TIME: f32 = 6.0;
pub const BEEFALO_SHARE_RANGE: f32 = 30.0;
pub const LIGHTNING_GOAT_TARGET_DIST: f32 = 8.0;
pub const LIGHTNING_GOAT_FLEE_START_DIST: f32 = 8.0;
pub const LIGHTNING_GOAT_FLEE_STOP_DIST: f32 = 12.0;
pub const LIGHTNING_GOAT_CHARGED_LIGHT_RADIUS: f32 = 0.85;
// Marotter (`otter.lua`, `otterbrain.lua`, `SGotter.lua`, `actions.lua:812-829`)
pub const OTTER_KEEPTARGET_DIST: f32 = 20.0;
pub const OTTER_SHARE_RANGE: f32 = 20.0;
pub const OTTER_SHARE_MAX_ALLIES: usize = 1;
pub const OTTER_STEAL_SCAN_DIST: f32 = 10.0;
pub const OTTER_STEAL_TRIGGER_DIST: f32 = 3.0;
pub const OTTER_STEAL_VERIFY_DIST: f32 = 4.0;
pub const OTTER_STEAL_CD_MIN: f32 = 3.0; // 5 ± 2s
pub const OTTER_STEAL_CD_MAX: f32 = 7.0;
pub const BATTLECRY_MIN_SECS: f32 = 5.0; // `combat.lua`: 5.0 + rand(0..3)s
pub const BATTLECRY_MAX_SECS: f32 = 8.0;
pub const BUNNYMAN_MEAT_AGGRO_DIST: f32 = 8.0;
pub const BUNNYMAN_FLEE_HP_FRAC: f32 = 0.333; // `tuning.lua:2383` exact 0.333 (`66.6 HP`, `CX-14`)
pub const SLURPER_HUNGER_DRAIN_INTERVAL_TICKS: u32 = 60; // 2.0s
pub const SLURPER_HUNGER_DRAIN_AMT: f32 = 3.0;

// Lag-Comp-OFF RTT Defaults (`combat_v2`: calibrated to measured live 0.20.5 122-240ms QueryServer + ~50ms RPC)
pub const EVAL_RTT_MEAN_MS: f32 = 200.0;
pub const EVAL_RTT_JITTER_MS: f32 = 40.0;
pub const EVAL_RTT_MIN_MS: f32 = 160.0;
pub const EVAL_RTT_MAX_MS: f32 = 240.0;

pub const TRAIN_RTT_MEAN_MS: f32 = 210.0;
pub const TRAIN_RTT_JITTER_MS: f32 = 70.0;
pub const TRAIN_RTT_MIN_MS: f32 = 140.0;
pub const TRAIN_RTT_MAX_MS: f32 = 290.0;

// ---------------------------------------------------------------------------
// Config Structs
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub struct LatencyConfig {
    pub mean_ms: f32,
    pub jitter_ms: f32,
    pub min_ms: f32,
    pub max_ms: f32,
}

impl Default for LatencyConfig {
    fn default() -> Self {
        Self::eval_default()
    }
}

impl LatencyConfig {
    pub const fn eval_default() -> Self {
        Self {
            mean_ms: EVAL_RTT_MEAN_MS,
            jitter_ms: EVAL_RTT_JITTER_MS,
            min_ms: EVAL_RTT_MIN_MS,
            max_ms: EVAL_RTT_MAX_MS,
        }
    }

    pub const fn train_randomized() -> Self {
        Self {
            mean_ms: TRAIN_RTT_MEAN_MS,
            jitter_ms: TRAIN_RTT_JITTER_MS,
            min_ms: TRAIN_RTT_MIN_MS,
            max_ms: TRAIN_RTT_MAX_MS,
        }
    }

    pub const fn zero() -> Self {
        Self {
            mean_ms: 0.0,
            jitter_ms: 0.0,
            min_ms: 0.0,
            max_ms: 0.0,
        }
    }

    pub const fn fixed_ms(ms: f32) -> Self {
        Self {
            mean_ms: ms,
            jitter_ms: 0.0,
            min_ms: ms,
            max_ms: ms,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SimConfig {
    /// Curriculum stage: `1` = Singles, `2` = Groups/Herds/Escape, `3` = Waves/Ruins/Mixed (30/35/35), `0` = All uniform.
    pub stage: u8,
    /// Optional pinned scenario ID (`None` = sample from curriculum stage/filter).
    pub scenario_id: Option<u32>,
    /// Optional tier/name filter (`"singles"`, `"groups"`, `"herds"`, `"waves"`, `"ruins"`, `"escape"`, or scenario prefix).
    pub scenario_filter: Option<String>,
    /// Optional species filter (`0..39`).
    pub species_filter: Option<u8>,
    /// Optional goal mode override (`0..3`).
    pub goal_mode_override: Option<u8>,
    /// Optional PFSP per-scenario sampling weights `(scenario_id, weight)`.
    pub scenario_weights: Vec<(u32, f32)>,
    /// Optional explicit overrides for goal permissions.
    pub heal_allowed_override: Option<bool>,
    pub allow_panflute_override: Option<bool>,
    pub allow_incombat_craft_override: Option<bool>,
    /// Optional pinned arena index within loaded bank.
    pub arena_index: Option<usize>,
    /// Latency config (Lag Comp OFF RTT queue).
    pub latency: LatencyConfig,
    /// Spring combat mod (`1.0` normal, `1.33` Spring).
    pub spring_combat_mod: f32,
    /// Domain randomization toggle (kit freshness/armor/spawn wakeup/light phase).
    pub randomize: bool,
    /// Enable Wilson torch skill tree (0.5x burn, 5u radius, toss).
    pub torch_skill: bool,
    /// Maximum episode ticks (`0` = scenario default).
    pub max_ticks: u32,
    /// Number of 30 Hz simulation ticks executed per policy action (`3` = 10 Hz default, `2` = 15 Hz native Lua).
    pub ticks_per_step: u32,
    /// Scale factor for dense shaping reward (`1.0` default, `0.0` sparse outcome only).
    pub dense_reward_scale: f32,
    /// `rev 13` optional Glass-Cannon 0-Hit Duelist teacher preset (strictly `false` by default for Val/Locked Test!).
    pub glass_cannon_mode: bool,
    /// Optional extra dense penalty per avoidable hit taken (`0.0` default = OFF).
    pub glass_cannon_hit_penalty: f32,
    /// Optional extra terminal bonus on `Outcome::Won` with `hits_taken == 0` (`0.0` default = OFF).
    pub glass_cannon_zero_hit_bonus: f32,
    /// Optional sudden-death avoidable-hit cap (`0` default = OFF; e.g. `1` or `2` ends episode as `WilsonDied`!).
    pub glass_cannon_max_hits: u16,
    /// Optional penalty for pointless rapid hand-swap thrash without swinging or moving (`0.0` default = OFF).
    pub swap_thrash_penalty: f32,
    /// Optional penalty for crafting duplicate armor/weapon when already well-equipped (`0.0` default = OFF).
    pub craft_waste_penalty: f32,
    /// Auto-reset env inside vectorized pool on terminal transition.
    pub auto_reset: bool,
    /// Record per-step replay frames inside `CombatPool` (auto-enabled when `num_envs == 1 && !auto_reset`).
    pub record_replay: bool,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            stage: 1,
            scenario_id: None,
            scenario_filter: None,
            species_filter: None,
            goal_mode_override: None,
            scenario_weights: Vec::new(),
            heal_allowed_override: None,
            allow_panflute_override: None,
            allow_incombat_craft_override: None,
            arena_index: None,
            latency: LatencyConfig::eval_default(),
            spring_combat_mod: 1.0,
            randomize: false,
            torch_skill: true,
            max_ticks: 0,
            ticks_per_step: TICKS_PER_ACTION,
            dense_reward_scale: 1.0,
            glass_cannon_mode: false,
            glass_cannon_hit_penalty: 0.0,
            glass_cannon_zero_hit_bonus: 0.0,
            glass_cannon_max_hits: 0,
            swap_thrash_penalty: 0.0,
            craft_waste_penalty: 0.0,
            auto_reset: true,
            record_replay: false,
        }
    }
}

impl SimConfig {
    /// Clamped 30 Hz simulation ticks per policy step (`1..=6`; default `3`).
    #[inline]
    pub fn effective_ticks_per_step(&self) -> u32 {
        self.ticks_per_step.clamp(1, 6)
    }

    pub fn training(stage: u8) -> Self {
        Self {
            stage,
            latency: LatencyConfig::train_randomized(),
            randomize: true,
            ..Self::default()
        }
    }

    /// Parse optional JSON config overrides (matching `sim/combat_train/env.py::CombatSimConfig`).
    pub fn apply_json(&mut self, json_str: &str) -> Result<(), String> {
        if json_str.trim().is_empty() {
            return Ok(());
        }
        let val = crate::json::parse(json_str).map_err(|e| e.to_string())?;
        if let Some(st) = val.get_u32("stage") {
            self.stage = (st.min(3)) as u8;
        }
        if let Some(sid) = val.get("scenario_id") {
            if *sid == crate::json::Value::Null {
                self.scenario_id = None;
            } else if let Some(u) = sid.as_u32() {
                self.scenario_id = Some(u);
            }
        }
        if let Some(sf) = val.get("scenario_filter") {
            if *sf == crate::json::Value::Null {
                self.scenario_filter = None;
            } else if let Some(s) = sf.as_str() {
                self.scenario_filter = if s.is_empty() { None } else { Some(s.to_string()) };
            }
        }
        if let Some(spf) = val.get("species_filter") {
            if *spf == crate::json::Value::Null {
                self.species_filter = None;
            } else if let Some(u) = spf.as_u32() {
                if (u as usize) < SPECIES_COUNT {
                    self.species_filter = Some(u as u8);
                }
            }
        }
        if let Some(gmo) = val.get("goal_mode_override") {
            if *gmo == crate::json::Value::Null {
                self.goal_mode_override = None;
            } else if let Some(u) = gmo.as_u32() {
                if (u as usize) < GOAL_MODES {
                    self.goal_mode_override = Some(u as u8);
                }
            }
        }
        if let Some(sw) = val.get("scenario_weights").and_then(|v| v.as_object()) {
            self.scenario_weights.clear();
            for (k, v) in sw {
                if let Some(w) = v.as_f32() {
                    if w > 0.0 {
                        if let Ok(id) = k.parse::<u32>() {
                            self.scenario_weights.push((id, w));
                        } else if let Some(id) = crate::scenarios::scenario_id_by_name(k) {
                            self.scenario_weights.push((id, w));
                        }
                    }
                }
            }
        }
        if let Some(b) = val.get_bool("heal_allowed") {
            self.heal_allowed_override = Some(b);
        }
        if let Some(b) = val.get_bool("allow_panflute") {
            self.allow_panflute_override = Some(b);
        }
        if let Some(b) = val.get_bool("allow_incombat_craft") {
            self.allow_incombat_craft_override = Some(b);
        }
        if let Some(ai) = val.get("arena_index") {
            if *ai == crate::json::Value::Null {
                self.arena_index = None;
            } else if let Some(u) = ai.as_u32() {
                self.arena_index = Some(u as usize);
            }
        }
        if let Some(b) = val.get_bool("randomize") {
            self.randomize = b;
            if b && val.get("rtt_mean_ms").is_none() {
                self.latency = LatencyConfig::train_randomized();
            }
        }
        if let Some(b) = val.get_bool("torch_skill") {
            self.torch_skill = b;
        }
        if let Some(b) = val.get_bool("auto_reset") {
            self.auto_reset = b;
        }
        if let Some(b) = val.get_bool("record_replay") {
            self.record_replay = b;
        }
        if let Some(tps_val) = val.get("ticks_per_step") {
            if *tps_val == crate::json::Value::Null {
                self.ticks_per_step = TICKS_PER_ACTION;
            } else if let Some(tps) = tps_val.as_u32() {
                if !(1..=6).contains(&tps) {
                    return Err(format!("ticks_per_step must be in 1..=6 (got {tps})"));
                }
                self.ticks_per_step = tps;
            } else {
                return Err("ticks_per_step must be an integer in 1..=6".to_string());
            }
        }
        if let Some(ms_val) = val.get("max_steps") {
            if *ms_val == crate::json::Value::Null {
                self.max_ticks = 0;
            } else if let Some(ms) = ms_val.as_u32() {
                self.max_ticks = ms.saturating_mul(self.effective_ticks_per_step());
            }
        }
        if let Some(mt_val) = val.get("max_ticks") {
            if *mt_val == crate::json::Value::Null {
                self.max_ticks = 0;
            } else if let Some(mt) = mt_val.as_u32() {
                self.max_ticks = mt;
            }
        }
        if let Some(s) = val.get_f32("spring_combat_mod") {
            if (0.5..=2.0).contains(&s) {
                self.spring_combat_mod = s;
            }
        }
        if let Some(d) = val.get_f32("dense_reward_scale") {
            if (0.0..=10.0).contains(&d) {
                self.dense_reward_scale = d;
            }
        }
        if let Some(b) = val.get_bool("glass_cannon_mode") {
            self.glass_cannon_mode = b;
            if b {
                if val.get("glass_cannon_hit_penalty").is_none() && self.glass_cannon_hit_penalty <= 0.0 {
                    self.glass_cannon_hit_penalty = 8.0;
                }
                if val.get("glass_cannon_zero_hit_bonus").is_none() && self.glass_cannon_zero_hit_bonus <= 0.0 {
                    self.glass_cannon_zero_hit_bonus = 24.0;
                }
                if val.get("glass_cannon_max_hits").is_none() && self.glass_cannon_max_hits == 0 {
                    self.glass_cannon_max_hits = 2;
                }
            } else {
                if val.get("glass_cannon_hit_penalty").is_none() {
                    self.glass_cannon_hit_penalty = 0.0;
                }
                if val.get("glass_cannon_zero_hit_bonus").is_none() {
                    self.glass_cannon_zero_hit_bonus = 0.0;
                }
                if val.get("glass_cannon_max_hits").is_none() {
                    self.glass_cannon_max_hits = 0;
                }
            }
        }
        if let Some(v) = val.get_f32("glass_cannon_hit_penalty") {
            self.glass_cannon_hit_penalty = v.clamp(0.0, 50.0);
        }
        if let Some(v) = val.get_f32("glass_cannon_zero_hit_bonus") {
            self.glass_cannon_zero_hit_bonus = v.clamp(0.0, 100.0);
        }
        if let Some(u) = val.get_u32("glass_cannon_max_hits") {
            self.glass_cannon_max_hits = u.min(100) as u16;
        }
        if let Some(v) = val.get_f32("swap_thrash_penalty") {
            self.swap_thrash_penalty = v.clamp(0.0, 10.0);
        }
        if let Some(v) = val.get_f32("craft_waste_penalty") {
            self.craft_waste_penalty = v.clamp(0.0, 10.0);
        }
        if let Some(v) = val.get_f32("rtt_mean_ms") {
            self.latency.mean_ms = v.clamp(0.0, 2000.0);
        }
        if let Some(v) = val.get_f32("rtt_jitter_ms") {
            self.latency.jitter_ms = v.clamp(0.0, 1000.0);
        }
        if let Some(v) = val.get_f32("rtt_min_ms") {
            self.latency.min_ms = v.clamp(0.0, 2000.0);
        }
        if let Some(v) = val.get_f32("rtt_max_ms") {
            self.latency.max_ms = v.clamp(0.0, 2000.0);
        }
        if self.latency.min_ms > self.latency.max_ms {
            self.latency.max_ms = self.latency.min_ms;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Deterministic FNV-1a 64-bit Schema & Engine Fingerprints (Truth Gate #7)
// ---------------------------------------------------------------------------

pub const OBS_SCHEMA_SPEC: &str = concat!(
    "combat_v2:965:species=43:anims=10:hazards=18:loot_kinds=4:goals=4:move=17:verb=44:",
    "self[69]=hp,hun,san,vx,vz,fcos,fsin,spd_m,mv,busy,atk,sw_el,flinch,craft,",
    "road,web,lit,lval,glow,need_lit,dark_s,fire_dmg,wet,elec_frz,meat,chill,",
    "hands_role4,eq_dmg,eq_pct,eq_hits,eq_rng,eq_ign,eq_san,",
    "inv_dmg,inv_hits,wpn_delta,bk_wpn,has_spd,spd_bon,",
    "hd_abs,hd_pct,bd_abs,bd_pct,eff_dr,sp_hd,sp_hd_abs,sp_bd,sp_bd_abs,",
    "slurp_hd,bp,has_lan,lan_pct,tor_cnt,toss_sk,pf_u,qheal,sheal,glow_c,bulb_c,",
    "c_tor,c_hd,c_bd,c_wpn,free_sl,c_wpn_dmg,is_insul;",
    "goal[16]=mode4,fdx,fdz,has_flee,has_tgt,allow_pf,allow_cr,pres_bp,heal_ok,budget,loot_urg,loot_want,loot_rem;",
    "mobs[16x33]=valid,sp43,rx,rz,dist,vx,vz,fcos,fsin,fdot,rad,goal_t,tgt_p,hostile,can_atk,can_see,anim10,st_el,atk_tag,burn,sleep,var_sp,in_melee,secs_last_atk;",
    "hazards[12x16]=valid,kind18,rx,rz,dist,vx,vz,rad,dmg,light,inter,active,age,see,destr,res;",
    "loot[8x12]=valid,kind4,rx,rz,dist,urg,want,can_pick,contested,edible,fire_dng,age;",
    "rays[16x4]=ground_obs_clr,web_clr,light_cov,road_ahead;"
);

const fn fnv1a_bytes(mut h: u64, bytes: &[u8]) -> u64 {
    let mut i = 0;
    while i < bytes.len() {
        h ^= bytes[i] as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
        i += 1;
    }
    h
}

const fn fnv1a_u64(mut h: u64, v: u64) -> u64 {
    h ^= v;
    h.wrapping_mul(0x0100_0000_01b3)
}

pub const fn compute_obs_schema_hash() -> u64 {
    let h = fnv1a_bytes(0xcbf2_9ce4_8422_2325, OBS_SCHEMA_SPEC.as_bytes());
    let h = fnv1a_u64(h, OBS_DIM as u64);
    let h = fnv1a_u64(h, SPECIES_COUNT as u64);
    let h = fnv1a_u64(h, NUM_UNIFIED_ANIMS as u64);
    let h = fnv1a_u64(h, HAZARD_KINDS as u64);
    let h = fnv1a_u64(h, MAX_LOOT as u64);
    let h = fnv1a_u64(h, LOOT_FEAT_DIM as u64);
    let h = fnv1a_u64(h, LOOT_KINDS as u64);
    let h = fnv1a_u64(h, GOAL_MODES as u64);
    let h = fnv1a_u64(h, MOVE_ACTIONS as u64);
    fnv1a_u64(h, VERB_ACTIONS as u64)
}

pub const fn compute_engine_fingerprint() -> u64 {
    let mut h = compute_obs_schema_hash();
    h = fnv1a_bytes(h, ENGINE_NAME.as_bytes());
    h = fnv1a_bytes(h, DST_TARGET_BUILD.as_bytes());
    h = fnv1a_u64(h, SIM_SEMANTICS_REV as u64);
    h = fnv1a_u64(h, TICK_RATE_HZ as u64);
    h = fnv1a_u64(h, TICKS_PER_ACTION as u64);
    h = fnv1a_u64(h, WILSON_RUN_SPEED.to_bits() as u64);
    h = fnv1a_u64(h, WILSON_ROAD_MULT.to_bits() as u64);
    h = fnv1a_u64(h, WILSON_WEB_MULT.to_bits() as u64);
    h = fnv1a_u64(h, WILSON_HIT_TICK as u64);
    h = fnv1a_u64(h, WILSON_ATTACK_PERIOD.to_bits() as u64);
    h = fnv1a_u64(h, WILSON_ARMED_SWING_TICKS as u64);
    h = fnv1a_u64(h, WILSON_UNARMED_SWING_TICKS as u64);
    h = fnv1a_u64(h, WILSON_ELECTROCUTE_TICKS as u64);
    h = fnv1a_u64(h, WILSON_FREEZE_DURATION_TICKS as u64);
    h = fnv1a_u64(h, WILSON_CHARLIE_FLINCH_TICKS as u64);
    h = fnv1a_u64(h, ARMOR_ABSORB.to_bits() as u64);
    h = fnv1a_u64(h, ARMOR_DURABILITY.to_bits() as u64);
    h = fnv1a_u64(h, PANFLUTE_RANGE.to_bits() as u64);
    h = fnv1a_u64(h, PANFLUTE_SLEEP_SECS.to_bits() as u64);
    h = fnv1a_u64(h, BISHOP_BLAST_ACTIVE_TICKS as u64);
    h = fnv1a_u64(h, ROOK_RAM_SPEED.to_bits() as u64);
    h = fnv1a_u64(h, ROOK_MAX_RUN_CANCELS as u64);
    h = fnv1a_u64(h, SLURTLE_SHELL_DR.to_bits() as u64);
    h = fnv1a_u64(h, SPIDER_HIDER_SHELL_DR.to_bits() as u64);
    h = fnv1a_u64(h, BEEFALO_CHASE_TIME.to_bits() as u64);
    let mut i = 0;
    while i < SPECIES_COUNT {
        let sp = &SPECIES_SPECS[i];
        h = fnv1a_u64(h, sp.max_hp.to_bits() as u64);
        h = fnv1a_u64(h, sp.damage.to_bits() as u64);
        h = fnv1a_u64(h, sp.attack_period.to_bits() as u64);
        h = fnv1a_u64(h, sp.attack_range.to_bits() as u64);
        h = fnv1a_u64(h, sp.hit_range.to_bits() as u64);
        h = fnv1a_u64(h, sp.walk_speed.to_bits() as u64);
        h = fnv1a_u64(h, sp.run_speed.to_bits() as u64);
        h = fnv1a_u64(h, sp.phys_radius.to_bits() as u64);
        h = fnv1a_u64(h, sp.burnable as u64);
        h = fnv1a_u64(h, sp.flammability.to_bits() as u64);
        h = fnv1a_u64(h, sp.burn_duration_secs.to_bits() as u64);
        h = fnv1a_u64(h, sp.retarget_period.to_bits() as u64);
        h = fnv1a_u64(h, sp.max_chase_time.to_bits() as u64);
        h = fnv1a_u64(h, sp.max_chase_dist.to_bits() as u64);
        h = fnv1a_u64(h, sp.home_leash_dist.to_bits() as u64);
        h = fnv1a_u64(h, sp.sleep_res as u64);
        i += 1;
    }
    h = fnv1a_u64(h, WILSON_STUNLOCK_RARELY_TICKS as u64);
    h = fnv1a_u64(h, FIRE_TIMESTART_SECS.to_bits() as u64);
    h = fnv1a_u64(h, SPRING_FIRE_RANGE_MOD.to_bits() as u64);
    h = fnv1a_u64(h, BISHOP_INSULATED_DAMAGE_MULT.to_bits() as u64);
    h = fnv1a_u64(h, YELLOWAMULET_SPEED_MULT.to_bits() as u64);
    h = fnv1a_u64(h, YELLOWAMULET_FUEL_SECS.to_bits() as u64);
    h = fnv1a_u64(h, YELLOWAMULET_LIGHT_RADIUS.to_bits() as u64);
    h = fnv1a_u64(h, YELLOWAMULET_SANITY_GAIN_PS.to_bits() as u64);
    h = fnv1a_u64(h, OTTER_KEEPTARGET_DIST.to_bits() as u64);
    h = fnv1a_u64(h, OTTER_SHARE_RANGE.to_bits() as u64);
    h = fnv1a_u64(h, OTTER_STEAL_VERIFY_DIST.to_bits() as u64);
    h
}

pub const OBS_SCHEMA_HASH: u64 = compute_obs_schema_hash();
pub const ENGINE_FINGERPRINT: u64 = compute_engine_fingerprint();

#[inline]
pub fn obs_schema_hash() -> u64 {
    OBS_SCHEMA_HASH
}

#[inline]
pub fn engine_fingerprint() -> u64 {
    ENGINE_FINGERPRINT
}
