//! Realistic Overworld, Caves, and Ancient Guardian combat/survival curriculum (`dst_native_v1.2`).
//! Authoritative specs: `docs/TRAINING_CURRICULUM_AND_POLICY_SPEC.md`, `docs/TRAINING_INVENTORIES.md`,
//! and `config/training-inventories.json`.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use dst_core::DeterministicRng;
use dst_world::ShardKind;
use serde::Deserialize;

use crate::TaskMode;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Scenario {
    // Base C-ABI scenarios (0..=3)
    OverworldSurvival,
    SpiderCombat,
    CavesSurvival,
    AncientGuardian,
    // Overworld Stage A — Fundamentals, Clean Kiting & Mode Discipline (14)
    OwS1SpiderZeroHit,
    OwS1SpiderWarrior,
    OwS1SpiderDenT1,
    OwS1Tallbird,
    OwS1Beefalo,
    OwS1HoundTypes,
    OwS1PigWerepig,
    OwS1MermSwamp,
    OwS1TentacleSolo,
    OwS1ClockworkSingle,
    OwS1ShadowSurface,
    OwS1Marotter,
    OwS1CatcoonFrogBee,
    OwS1Voltgoat,
    // Overworld Stage B — Realistic Packs, Dens, Bystanders, Lighting, Gear Stress & Switching (15)
    OwS2SpiderPackDen,
    OwS2SpiderDenT2,
    OwS2SpiderDenT3,
    OwS2BeefaloHerdSplit,
    OwS2HoundsWithPigs,
    OwS2ClockworkPair,
    OwS2ClockworkTrioHambat,
    OwS2SwampTentacleHazard,
    OwS2MarotterCoastPair,
    OwS2KillerbeeFrogGroup,
    OwS2ShadowPair,
    OwS2MidfightGearLight,
    OwS2StandGround,
    OwS2EvadeOverwhelmed,
    OwS2ForageScavenge,
    // Caves Stage A — Cave Singles & Lighting Mastery (11)
    CvS1CaveSpiders,
    CvS1BatGroup,
    CvS1SlurtleSnurtle,
    CvS1BunnymanSolo,
    CvS1Mushgnome,
    CvS1Molebat,
    CvS1WormSingle,
    CvS1Slurper,
    CvS1ShadowMonkeySingle,
    CvS1ShadowNightmare,
    CvS1RuinsClockworkSingle,
    // Caves Stage B — Realistic Cave/Ruins Encounters, Lighting, Stagger Escapes & Mode Switching (11)
    CvS2CaveSpiderCorridor,
    CvS2DropperwebAvoid,
    CvS2BunnymanMeatAvoid,
    CvS2DepthwormWave,
    CvS2RuinsClockworkPair,
    CvS2SlurperShadow,
    CvS2ShadowPair,
    CvS2DarkLightStress,
    CvS2StandGroundCaves,
    CvS2EvadeRuinsDisaster,
    CvS2ForageCaves,
}

use Scenario::*;

pub(super) const BASE: [Scenario; 4] = [
    OverworldSurvival,
    SpiderCombat,
    CavesSurvival,
    AncientGuardian,
];

#[cfg(test)]
pub(super) const OVERWORLD_STAGE_A: &[Scenario] = &[
    OwS1SpiderZeroHit,
    OwS1SpiderWarrior,
    OwS1SpiderDenT1,
    OwS1Tallbird,
    OwS1Beefalo,
    OwS1HoundTypes,
    OwS1PigWerepig,
    OwS1MermSwamp,
    OwS1TentacleSolo,
    OwS1ClockworkSingle,
    OwS1ShadowSurface,
    OwS1Marotter,
    OwS1CatcoonFrogBee,
    OwS1Voltgoat,
];

#[cfg(test)]
pub(super) const OVERWORLD_STAGE_B: &[Scenario] = &[
    OwS2SpiderPackDen,
    OwS2SpiderDenT2,
    OwS2SpiderDenT3,
    OwS2BeefaloHerdSplit,
    OwS2HoundsWithPigs,
    OwS2ClockworkPair,
    OwS2ClockworkTrioHambat,
    OwS2SwampTentacleHazard,
    OwS2MarotterCoastPair,
    OwS2KillerbeeFrogGroup,
    OwS2ShadowPair,
    OwS2MidfightGearLight,
    OwS2StandGround,
    OwS2EvadeOverwhelmed,
    OwS2ForageScavenge,
];

pub(super) const OVERWORLD: &[Scenario] = &[
    OwS1SpiderZeroHit,
    OwS1SpiderWarrior,
    OwS1SpiderDenT1,
    OwS1Tallbird,
    OwS1Beefalo,
    OwS1HoundTypes,
    OwS1PigWerepig,
    OwS1MermSwamp,
    OwS1TentacleSolo,
    OwS1ClockworkSingle,
    OwS1ShadowSurface,
    OwS1Marotter,
    OwS1CatcoonFrogBee,
    OwS1Voltgoat,
    OwS2SpiderPackDen,
    OwS2SpiderDenT2,
    OwS2SpiderDenT3,
    OwS2BeefaloHerdSplit,
    OwS2HoundsWithPigs,
    OwS2ClockworkPair,
    OwS2ClockworkTrioHambat,
    OwS2SwampTentacleHazard,
    OwS2MarotterCoastPair,
    OwS2KillerbeeFrogGroup,
    OwS2ShadowPair,
    OwS2MidfightGearLight,
    OwS2StandGround,
    OwS2EvadeOverwhelmed,
    OwS2ForageScavenge,
];

#[cfg(test)]
pub(super) const CAVES_STAGE_A: &[Scenario] = &[
    CvS1CaveSpiders,
    CvS1BatGroup,
    CvS1SlurtleSnurtle,
    CvS1BunnymanSolo,
    CvS1Mushgnome,
    CvS1Molebat,
    CvS1WormSingle,
    CvS1Slurper,
    CvS1ShadowMonkeySingle,
    CvS1ShadowNightmare,
    CvS1RuinsClockworkSingle,
];

#[cfg(test)]
pub(super) const CAVES_STAGE_B: &[Scenario] = &[
    CvS2CaveSpiderCorridor,
    CvS2DropperwebAvoid,
    CvS2BunnymanMeatAvoid,
    CvS2DepthwormWave,
    CvS2RuinsClockworkPair,
    CvS2SlurperShadow,
    CvS2ShadowPair,
    CvS2DarkLightStress,
    CvS2StandGroundCaves,
    CvS2EvadeRuinsDisaster,
    CvS2ForageCaves,
];

pub(super) const CAVES: &[Scenario] = &[
    CvS1CaveSpiders,
    CvS1BatGroup,
    CvS1SlurtleSnurtle,
    CvS1BunnymanSolo,
    CvS1Mushgnome,
    CvS1Molebat,
    CvS1WormSingle,
    CvS1Slurper,
    CvS1ShadowMonkeySingle,
    CvS1ShadowNightmare,
    CvS1RuinsClockworkSingle,
    CvS2CaveSpiderCorridor,
    CvS2DropperwebAvoid,
    CvS2BunnymanMeatAvoid,
    CvS2DepthwormWave,
    CvS2RuinsClockworkPair,
    CvS2SlurperShadow,
    CvS2ShadowPair,
    CvS2DarkLightStress,
    CvS2StandGroundCaves,
    CvS2EvadeRuinsDisaster,
    CvS2ForageCaves,
];

impl Scenario {
    pub(super) fn shard(self) -> ShardKind {
        match self {
            OverworldSurvival
            | SpiderCombat
            | OwS1SpiderZeroHit
            | OwS1SpiderWarrior
            | OwS1SpiderDenT1
            | OwS1Tallbird
            | OwS1Beefalo
            | OwS1HoundTypes
            | OwS1PigWerepig
            | OwS1MermSwamp
            | OwS1TentacleSolo
            | OwS1ClockworkSingle
            | OwS1ShadowSurface
            | OwS1Marotter
            | OwS1CatcoonFrogBee
            | OwS1Voltgoat
            | OwS2SpiderPackDen
            | OwS2SpiderDenT2
            | OwS2SpiderDenT3
            | OwS2BeefaloHerdSplit
            | OwS2HoundsWithPigs
            | OwS2ClockworkPair
            | OwS2ClockworkTrioHambat
            | OwS2SwampTentacleHazard
            | OwS2MarotterCoastPair
            | OwS2KillerbeeFrogGroup
            | OwS2ShadowPair
            | OwS2MidfightGearLight
            | OwS2StandGround
            | OwS2EvadeOverwhelmed
            | OwS2ForageScavenge => ShardKind::Surface,
            CavesSurvival
            | AncientGuardian
            | CvS1CaveSpiders
            | CvS1BatGroup
            | CvS1SlurtleSnurtle
            | CvS1BunnymanSolo
            | CvS1Mushgnome
            | CvS1Molebat
            | CvS1WormSingle
            | CvS1Slurper
            | CvS1ShadowMonkeySingle
            | CvS1ShadowNightmare
            | CvS1RuinsClockworkSingle
            | CvS2CaveSpiderCorridor
            | CvS2DropperwebAvoid
            | CvS2BunnymanMeatAvoid
            | CvS2DepthwormWave
            | CvS2RuinsClockworkPair
            | CvS2SlurperShadow
            | CvS2ShadowPair
            | CvS2DarkLightStress
            | CvS2StandGroundCaves
            | CvS2EvadeRuinsDisaster
            | CvS2ForageCaves => ShardKind::Caves,
        }
    }

    pub(super) fn is_scavenging(self) -> bool {
        matches!(self, OwS2ForageScavenge | CvS2ForageCaves)
    }

    /// DSTCA001 IDs from combat_train/extract_arenas.py. Mobile encounters
    /// use the entire shard. Restrict encounters tied to a particular habitat.
    pub(super) fn accepts_archetype(self, id: u8) -> bool {
        match self {
            OwS1Marotter | OwS2MarotterCoastPair => id == 1, // coast
            OwS1Tallbird => id == 4,                         // rocky
            OwS1Beefalo | OwS2BeefaloHerdSplit => id == 5,   // savanna
            OwS1MermSwamp | OwS1TentacleSolo | OwS2SwampTentacleHazard => id == 6,
            OwS2HoundsWithPigs => id == 7, // pig village
            OwS1SpiderDenT1 | OwS2SpiderPackDen | OwS2SpiderDenT2 | OwS2SpiderDenT3 => id == 8,
            CvS1Mushgnome => id == 10, // fungal
            CvS1CaveSpiders | CvS2CaveSpiderCorridor => id == 11, // stalagmite corridors
            CvS2SlurperShadow => id == 12, // ruins room
            CvS2RuinsClockworkPair => id == 13, // labyrinth bridge
            AncientGuardian => false, // Guardian worldgen rooms are loaded independently of DSTCA001.
            CvS1RuinsClockworkSingle
            | CvS2EvadeRuinsDisaster => matches!(id, 12 | 13), // ruins room or labyrinth bridge
            CvS1BunnymanSolo | CvS2BunnymanMeatAvoid => id == 14, // bunny village
            _ => match self.shard() {
                ShardKind::Surface => id <= 8,
                ShardKind::Caves => (9..=14).contains(&id),
                ShardKind::Arena => false,
            },
        }
    }

    pub(super) fn uses_synthetic_chasm(self) -> bool {
        matches!(
            self,
            CvS1RuinsClockworkSingle | CvS2RuinsClockworkPair | CvS2EvadeRuinsDisaster
        )
    }

    pub(super) fn horizon_seconds(self) -> u32 {
        match self {
            OverworldSurvival | CavesSurvival => 260,
            AncientGuardian => 900,
            SpiderCombat | OwS1SpiderZeroHit => 45,
            OwS1SpiderWarrior | OwS1CatcoonFrogBee => 60,
            OwS1HoundTypes | OwS1MermSwamp | OwS1Marotter | OwS2EvadeOverwhelmed
            | CvS1CaveSpiders | CvS1BatGroup => 75,
            OwS1Tallbird
            | OwS1PigWerepig
            | OwS1TentacleSolo
            | CvS1SlurtleSnurtle
            | CvS1BunnymanSolo
            | CvS1Molebat
            | CvS1Slurper
            | CvS2DropperwebAvoid
            | CvS2BunnymanMeatAvoid
            | CvS2EvadeRuinsDisaster => 90,
            OwS1Voltgoat
            | OwS2MarotterCoastPair
            | OwS2KillerbeeFrogGroup
            | CvS1Mushgnome
            | CvS1ShadowMonkeySingle => 105,
            OwS1SpiderDenT1
            | OwS1Beefalo
            | OwS1ClockworkSingle
            | OwS1ShadowSurface
            | OwS2SpiderPackDen
            | OwS2HoundsWithPigs
            | OwS2SwampTentacleHazard
            | OwS2MidfightGearLight
            | OwS2StandGround
            | OwS2ForageScavenge
            | CvS1WormSingle
            | CvS1ShadowNightmare
            | CvS1RuinsClockworkSingle
            | CvS2CaveSpiderCorridor
            | CvS2SlurperShadow
            | CvS2DarkLightStress
            | CvS2StandGroundCaves
            | CvS2ForageCaves => 120,
            OwS2ClockworkPair | OwS2ShadowPair | CvS2RuinsClockworkPair | CvS2ShadowPair => 150,
            OwS2SpiderDenT2
            | OwS2BeefaloHerdSplit
            | OwS2ClockworkTrioHambat
            | CvS2DepthwormWave => 180,
            OwS2SpiderDenT3 => 210,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Stance {
    Hostile,
    Neutral,
    SocialPack,
    NaturalFaction,
}

impl Stance {
    pub(super) fn as_str(self) -> &'static str {
        match self {
            Self::Hostile => "hostile",
            Self::Neutral => "neutral",
            Self::SocialPack => "social_pack",
            Self::NaturalFaction => "natural_faction",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MobModifier {
    None,
    Werepig,
    ChargedGoat,
    ShadowMonkey,
    Asleep,
}

impl MobModifier {
    pub(super) fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Werepig => "werepig",
            Self::ChargedGoat => "charged_goat",
            Self::ShadowMonkey => "shadow_monkey",
            Self::Asleep => "asleep",
        }
    }
}

#[derive(Debug, Clone)]
pub(super) struct MobPlan {
    pub(super) prefab: &'static str,
    pub(super) stance: Stance,
    pub(super) is_goal: bool,
    pub(super) is_bystander: bool,
    pub(super) modifier: MobModifier,
    pub(super) delay_ticks: u32,
    pub(super) dist: f32,
}

impl MobPlan {
    pub(super) fn hostile(prefab: &'static str) -> Self {
        Self {
            prefab,
            stance: Stance::Hostile,
            is_goal: true,
            is_bystander: false,
            modifier: MobModifier::None,
            delay_ticks: 0,
            dist: 7.5,
        }
    }

    fn neutral_goal(prefab: &'static str) -> Self {
        Self {
            prefab,
            stance: Stance::Neutral,
            is_goal: true,
            is_bystander: false,
            modifier: MobModifier::None,
            delay_ticks: 0,
            dist: 7.5,
        }
    }

    fn bystander(prefab: &'static str, stance: Stance, dist: f32) -> Self {
        Self {
            prefab,
            stance,
            is_goal: false,
            is_bystander: true,
            modifier: MobModifier::None,
            delay_ticks: 0,
            dist,
        }
    }

    fn with_dist(mut self, dist: f32) -> Self {
        self.dist = dist;
        self
    }

    fn with_delay(mut self, delay_ticks: u32) -> Self {
        self.delay_ticks = delay_ticks;
        self
    }

    fn with_modifier(mut self, modifier: MobModifier) -> Self {
        self.modifier = modifier;
        self
    }

    fn with_stance(mut self, stance: Stance) -> Self {
        self.stance = stance;
        self
    }
}

#[derive(Debug, Clone)]
pub(super) struct ItemGrant {
    pub(super) prefab: Cow<'static, str>,
    pub(super) count: u8,
    pub(super) pct: f32,
    /// `0` = main inventory (`1..=15`), `1` = overflow backpack/piggyback (`1..=cap`).
    pub(super) container: u8,
    /// `1`-indexed slot inside `container`, or `0` for default sequential `GiveItem`.
    pub(super) slot: u8,
}

impl ItemGrant {
    pub(super) fn one(prefab: impl Into<Cow<'static, str>>, pct: f32) -> Self {
        Self {
            prefab: prefab.into(),
            count: 1,
            pct,
            container: 0,
            slot: 0,
        }
    }

    pub(super) fn stack(prefab: impl Into<Cow<'static, str>>, count: u8) -> Self {
        Self {
            prefab: prefab.into(),
            count,
            pct: 1.0,
            container: 0,
            slot: 0,
        }
    }

    pub(super) fn stack_pct(prefab: impl Into<Cow<'static, str>>, count: u8, pct: f32) -> Self {
        Self {
            prefab: prefab.into(),
            count,
            pct,
            container: 0,
            slot: 0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct CrisisSwitch {
    pub(super) trigger_tick: u32,
    pub(super) trigger_hp: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum KitTier {
    T0Bare,
    T1Early,
    T2MidSurface,
    T3Caves,
    T4Ruins,
    T5Endgame,
}

impl KitTier {
    fn key(self) -> &'static str {
        match self {
            Self::T0Bare => "T0",
            Self::T1Early => "T1",
            Self::T2MidSurface => "T2",
            Self::T3Caves => "T3",
            Self::T4Ruins => "T4",
            Self::T5Endgame => "T5",
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct InventoryConfig {
    schema_version: u32,
    rules: InventoryRules,
    tiers: HashMap<String, TierSpec>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct InventoryRules {
    shuffle_slot_order_prob: f64,
    overflow_split_min: f32,
    overflow_split_max: f32,
    low_hp_fight_start_prob: f64,
    low_hp_fight_min: f32,
    low_hp_fight_max: f32,
    normal_hp_min: f32,
    normal_hp_max: f32,
    stressed_hp_min: f32,
    stressed_hp_max: f32,
    stressed_cond_min: f32,
    stressed_cond_max: f32,
    stale_food_prob: f64,
    stale_food_min: f32,
    stale_food_max: f32,
    ag_low_sanity_prob: f64,
    ag_low_sanity_min: f32,
    ag_low_sanity_max: f32,
    ag_high_sanity_min: f32,
    ag_high_sanity_max: f32,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct WeaponSpec {
    prefab: String,
    weight: u32,
    pct_min: f32,
    pct_max: f32,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct PoolItemSpec {
    prefab: String,
    count_min: u8,
    count_max: u8,
    #[serde(default)]
    pct_min: Option<f32>,
    #[serde(default)]
    pct_max: Option<f32>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct TierSpec {
    fill_min: f32,
    fill_max: f32,
    full_inventory_stress_prob: f64,
    weapons: Vec<WeaponSpec>,
    foods: Vec<PoolItemSpec>,
    food_stacks_min: usize,
    food_stacks_max: usize,
    clutter_tools: Vec<PoolItemSpec>,
    clutter_mats: Vec<PoolItemSpec>,
    #[serde(default)]
    clutter_extra: Vec<PoolItemSpec>,
}

const EMBEDDED_INVENTORIES_JSON: &str =
    include_str!("../../../../../../config/training-inventories.json");

fn inventory_config() -> &'static InventoryConfig {
    static CFG: OnceLock<InventoryConfig> = OnceLock::new();
    CFG.get_or_init(|| {
        let cfg: InventoryConfig = serde_json::from_str(EMBEDDED_INVENTORIES_JSON)
            .expect("config/training-inventories.json must parse cleanly");
        assert_eq!(cfg.schema_version, 1, "unsupported training-inventories schema");
        for key in ["T0", "T1", "T2", "T3", "T4", "T5"] {
            let t = cfg
                .tiers
                .get(key)
                .unwrap_or_else(|| panic!("missing tier {key} in training-inventories.json"));
            assert!(!t.weapons.is_empty(), "tier {key} has no weapons");
            assert!(!t.foods.is_empty(), "tier {key} has no foods");
            assert!((0.0..=1.0).contains(&t.fill_min) && t.fill_min <= t.fill_max && t.fill_max <= 1.0);
        }
        cfg
    })
}

fn is_meat_aggro_prefab(prefab: &str) -> bool {
    matches!(
        prefab,
        "meat"
            | "cookedmeat"
            | "meat_dried"
            | "smallmeat"
            | "cookedsmallmeat"
            | "smallmeat_dried"
            | "monstermeat"
            | "cookedmonstermeat"
            | "monstermeat_dried"
            | "batwing"
            | "honeyham"
            | "bonestew"
            | "meatballs"
            | "perogies"
    )
}

fn shuffle_slice<T>(slice: &mut [T], rng: &mut DeterministicRng) {
    if slice.len() <= 1 {
        return;
    }
    for i in (1..slice.len()).rev() {
        let j = rng.range_i64(0, i as i64) as usize;
        slice.swap(i, j);
    }
}

fn sample_pool_item(
    spec: &PoolItemSpec,
    rules: &InventoryRules,
    is_food: bool,
    rng: &mut DeterministicRng,
) -> ItemGrant {
    let count = if spec.count_min >= spec.count_max {
        spec.count_min.max(1)
    } else {
        rng.range_i64(spec.count_min as i64, spec.count_max as i64) as u8
    };
    let pct = match (spec.pct_min, spec.pct_max) {
        (Some(lo), Some(hi)) => {
            if is_food && rng.gen_bool(rules.stale_food_prob) {
                rand_range(rng, rules.stale_food_min, rules.stale_food_max)
            } else {
                rand_range(rng, lo, hi)
            }
        }
        _ => 1.0,
    };
    ItemGrant::stack_pct(spec.prefab.clone(), count, pct)
}

pub(super) struct EpisodePlan {
    pub(super) mode: TaskMode,
    pub(super) phase: &'static str,
    pub(super) season: &'static str,
    pub(super) dusk_to_night_tick: u32,
    pub(super) horizon_seconds: u32,
    pub(super) mobs: Vec<MobPlan>,
    pub(super) equipment: Vec<ItemGrant>,
    pub(super) items: Vec<ItemGrant>,
    pub(super) ground: Vec<&'static str>,
    pub(super) hp: f32,
    pub(super) sanity: f32,
    pub(super) hit_penalty_mult: f32,
    pub(super) start_unlit: bool,
    pub(super) dim_flower_tick: u32,
    pub(super) fissure_pulse: bool,
    pub(super) wild_nightmare: bool,
    pub(super) ag_shadow_spawns: bool,
    pub(super) crisis_switch: Option<CrisisSwitch>,
    pub(super) scavenging: bool,
    pub(super) live_den: bool,
    pub(super) den_is_goal: bool,
    pub(super) torch_toss_skill: bool,
}

fn pick_idx(rng: &mut DeterministicRng, len: usize) -> usize {
    rng.range_i64(0, len as i64 - 1) as usize
}

fn pick_from<T: Copy>(rng: &mut DeterministicRng, items: &[T]) -> T {
    items[pick_idx(rng, items.len())]
}

fn rand_range(rng: &mut DeterministicRng, lo: f32, hi: f32) -> f32 {
    lo + rng.next_f32() * (hi - lo)
}

fn sample_season(rng: &mut DeterministicRng, spring_heavy: bool) -> &'static str {
    if spring_heavy {
        // 50% spring, 25% autumn, 12.5% winter, 12.5% summer for spider/bee seasonal mastery.
        match pick_idx(rng, 8) {
            0..=3 => "spring",
            4..=5 => "autumn",
            6 => "winter",
            _ => "summer",
        }
    } else {
        // Balanced all-season coverage (40% autumn, 30% spring, 15% winter, 15% summer).
        match pick_idx(rng, 20) {
            0..=7 => "autumn",
            8..=13 => "spring",
            14..=16 => "winter",
            _ => "summer",
        }
    }
}

#[derive(Default)]
struct KitOptions {
    force_weapon: Option<&'static str>,
    force_double_armor: bool,
    force_insulated_head: bool,
    force_lantern: bool,
    min_weapon_pct: f32,
    include_panflute: bool,
    include_meat: bool,
    forbid_meat: bool,
    stressed: bool,
    dark_need_light: bool,
    start_unlit: bool,
    allow_low_hp_grit: bool,
    scavenging: bool,
}

fn pick_weighted_weapon<'a>(
    weapons: &'a [WeaponSpec],
    rng: &mut DeterministicRng,
) -> &'a WeaponSpec {
    let total: u32 = weapons.iter().map(|w| w.weight).sum();
    let mut roll = rng.range_i64(0, total.max(1) as i64 - 1) as u32;
    for w in weapons {
        if roll < w.weight {
            return w;
        }
        roll -= w.weight;
    }
    &weapons[0]
}

fn sample_kit(
    tier: KitTier,
    opts: &KitOptions,
    rng: &mut DeterministicRng,
) -> (Vec<ItemGrant>, Vec<ItemGrant>, f32) {
    let cfg = inventory_config();
    let rules = &cfg.rules;
    let spec = &cfg.tiers[tier.key()];

    let mut equip: Vec<ItemGrant> = Vec::new();
    let mut bag: Vec<ItemGrant> = Vec::new();
    let cond_lo = if opts.stressed {
        rules.stressed_cond_min
    } else {
        0.25
    };
    let cond_hi = if opts.stressed {
        rules.stressed_cond_max
    } else {
        1.00
    };
    let hp = if opts.stressed {
        rand_range(rng, rules.stressed_hp_min, rules.stressed_hp_max)
    } else if opts.allow_low_hp_grit && rng.gen_bool(rules.low_hp_fight_start_prob) {
        rand_range(rng, rules.low_hp_fight_min, rules.low_hp_fight_max)
    } else {
        rand_range(rng, rules.normal_hp_min, rules.normal_hp_max)
    };

    let min_pct = opts.min_weapon_pct.clamp(0.0, 0.95);
    let (weapon_prefab, weapon_pct) = if let Some(forced) = opts.force_weapon {
        let lo = (if forced == "hambat" { 0.38f32 } else { 0.35f32 }).max(min_pct);
        (Cow::Borrowed(forced), rand_range(rng, lo, 1.0))
    } else {
        let w = pick_weighted_weapon(&spec.weapons, rng);
        (
            Cow::Owned(w.prefab.clone()),
            rand_range(rng, w.pct_min.max(min_pct), w.pct_max),
        )
    };
    let mut hand_item = ItemGrant::one(weapon_prefab, weapon_pct);
    let mut head_item: Option<ItemGrant> = None;
    let mut body_item: Option<ItemGrant> = None;
    let mut overflow_cap: usize = 0;

    match tier {
        KitTier::T0Bare => {
            // No armor and no backpack in T0!
            if opts.dark_need_light || rng.gen_bool(0.5) {
                bag.push(ItemGrant::one("torch", rand_range(rng, 0.25, 1.0)));
                bag.push(ItemGrant::stack("twigs", rng.range_i64(2, 10) as u8));
                bag.push(ItemGrant::stack("cutgrass", rng.range_i64(2, 10) as u8));
            }
        }
        KitTier::T1Early => {
            if opts.force_double_armor {
                head_item = Some(ItemGrant::one(
                    "footballhat",
                    rand_range(rng, cond_lo, cond_hi),
                ));
                body_item = Some(ItemGrant::one(
                    "armorwood",
                    rand_range(rng, cond_lo, cond_hi),
                ));
            } else if rng.gen_bool(0.5) {
                head_item = Some(ItemGrant::one(
                    "footballhat",
                    rand_range(rng, cond_lo, cond_hi),
                ));
                if rng.gen_bool(0.5) {
                    body_item = Some(ItemGrant::one("backpack", 1.0));
                    overflow_cap = 8;
                }
            } else {
                body_item = Some(ItemGrant::one(
                    "armorwood",
                    rand_range(rng, cond_lo, cond_hi),
                ));
            }
            if opts.stressed {
                let spare = if head_item.is_some() {
                    "armorwood"
                } else {
                    "footballhat"
                };
                bag.push(ItemGrant::one(spare, rand_range(rng, 0.65, 1.0)));
            }
            if opts.force_lantern {
                let fuel = if opts.stressed {
                    rand_range(rng, 0.14, 0.24)
                } else {
                    rand_range(rng, 0.30, 1.0)
                };
                bag.push(ItemGrant::one("lantern", fuel));
                bag.push(ItemGrant::stack("lightbulb", rng.range_i64(2, 4) as u8));
            } else {
                let torch_pct = if opts.stressed {
                    rand_range(rng, 0.14, 0.24)
                } else {
                    rand_range(rng, 0.20, 1.0)
                };
                bag.push(ItemGrant::one("torch", torch_pct));
            }
            bag.push(ItemGrant::stack("twigs", rng.range_i64(4, 20) as u8));
            bag.push(ItemGrant::stack("cutgrass", rng.range_i64(4, 20) as u8));
        }
        KitTier::T2MidSurface => {
            head_item = Some(ItemGrant::one(
                if opts.force_insulated_head {
                    "eyebrellahat"
                } else {
                    "footballhat"
                },
                rand_range(rng, cond_lo, cond_hi),
            ));
            if opts.force_double_armor || rng.gen_bool(0.45) {
                body_item = Some(ItemGrant::one(
                    "armorwood",
                    rand_range(rng, cond_lo, cond_hi),
                ));
            } else {
                body_item = Some(ItemGrant::one("backpack", 1.0));
                overflow_cap = 8;
            }
            if opts.force_double_armor || opts.stressed || rng.gen_bool(0.35) {
                let spare = if rng.gen_bool(0.6) {
                    "footballhat"
                } else {
                    "armorwood"
                };
                bag.push(ItemGrant::one(spare, rand_range(rng, 0.50, 1.0)));
            }
            if rng.gen_bool(0.20) {
                bag.push(ItemGrant::stack("pigskin", rng.range_i64(1, 2) as u8));
                bag.push(ItemGrant::stack("rope", rng.range_i64(1, 2) as u8));
            }
            if rng.gen_bool(0.25) {
                bag.push(ItemGrant::one("cane", 1.0));
            }
            let use_lantern = opts.force_lantern || opts.dark_need_light || rng.gen_bool(0.65);
            if use_lantern {
                let fuel = if opts.stressed {
                    rand_range(rng, 0.12, 0.22)
                } else {
                    rand_range(rng, 0.20, 1.0)
                };
                bag.push(ItemGrant::one("lantern", fuel));
                bag.push(ItemGrant::stack("lightbulb", rng.range_i64(2, 8) as u8));
            } else {
                bag.push(ItemGrant::one("torch", rand_range(rng, 0.25, 1.0)));
            }
            bag.push(ItemGrant::stack("twigs", rng.range_i64(4, 25) as u8));
            bag.push(ItemGrant::stack("cutgrass", rng.range_i64(4, 25) as u8));
            if rng.gen_bool(0.05) {
                bag.push(ItemGrant::one("yellowstaff", rand_range(rng, 0.20, 1.0)));
            } else if rng.gen_bool(0.02) {
                bag.push(ItemGrant::one("opalstaff", rand_range(rng, 0.20, 1.0)));
            }
        }
        KitTier::T3Caves => {
            head_item = Some(ItemGrant::one(
                "footballhat",
                rand_range(rng, cond_lo, cond_hi),
            ));
            if opts.force_double_armor || rng.gen_bool(0.40) {
                body_item = Some(ItemGrant::one(
                    "armorwood",
                    rand_range(rng, cond_lo, cond_hi),
                ));
            } else {
                body_item = Some(ItemGrant::one("backpack", 1.0));
                overflow_cap = 8;
            }
            if rng.gen_bool(0.35) {
                let backup = pick_from(rng, &["spear", "tentaclespike", "axe"]);
                bag.push(ItemGrant::one(backup, rand_range(rng, 0.45, 1.0)));
            }
            if opts.force_double_armor || opts.stressed || rng.gen_bool(0.40) {
                let spare = match pick_idx(rng, 20) {
                    0..=9 => "footballhat",
                    10..=16 => "armorwood",
                    _ => "slurtlehat",
                };
                bag.push(ItemGrant::one(spare, rand_range(rng, 0.50, 1.0)));
            }
            if rng.gen_bool(0.25) {
                bag.push(ItemGrant::one("cane", 1.0));
            }
            let lantern_fuel = if opts.stressed {
                rand_range(rng, 0.12, 0.20)
            } else {
                rand_range(rng, 0.15, 1.0)
            };
            bag.push(ItemGrant::one("lantern", lantern_fuel));
            bag.push(ItemGrant::stack("lightbulb", rng.range_i64(3, 12) as u8));
            if opts.stressed || rng.gen_bool(0.55) {
                let hat_fuel = if opts.stressed {
                    rand_range(rng, 0.15, 0.35)
                } else {
                    rand_range(rng, 0.20, 1.0)
                };
                bag.push(ItemGrant::one("minerhat", hat_fuel));
            }
            bag.push(ItemGrant::one("torch", rand_range(rng, 0.25, 1.0)));
            bag.push(ItemGrant::stack("twigs", rng.range_i64(4, 25) as u8));
            bag.push(ItemGrant::stack("cutgrass", rng.range_i64(4, 25) as u8));
            if rng.gen_bool(0.10) {
                bag.push(ItemGrant::stack_pct(
                    "wormlight",
                    rng.range_i64(1, 2) as u8,
                    rand_range(rng, 0.35, 1.0),
                ));
            }
            if rng.gen_bool(0.12) {
                bag.push(ItemGrant::stack_pct(
                    "wormlight_lesser",
                    rng.range_i64(1, 3) as u8,
                    rand_range(rng, 0.35, 1.0),
                ));
            }
            if rng.gen_bool(0.08) {
                bag.push(ItemGrant::one("yellowstaff", rand_range(rng, 0.20, 1.0)));
            } else if rng.gen_bool(0.03) {
                bag.push(ItemGrant::one("opalstaff", rand_range(rng, 0.20, 1.0)));
            }
        }
        KitTier::T4Ruins => {
            let head_prefab = if rng.gen_bool(0.65) {
                "footballhat"
            } else {
                "ruinshat"
            };
            head_item = Some(ItemGrant::one(
                head_prefab,
                rand_range(rng, cond_lo, cond_hi),
            ));
            body_item = Some(if opts.force_double_armor {
                ItemGrant::one("armorwood", rand_range(rng, cond_lo, cond_hi))
            } else {
                match pick_idx(rng, 20) {
                    0..=7 => {
                        overflow_cap = 8;
                        ItemGrant::one("backpack", 1.0)
                    }
                    8..=9 => {
                        overflow_cap = 12;
                        ItemGrant::one("piggyback", 1.0)
                    }
                    10..=15 => ItemGrant::one("armorwood", rand_range(rng, cond_lo, cond_hi)),
                    _ => ItemGrant::one("armormarble", rand_range(rng, cond_lo, cond_hi)),
                }
            });
            if opts.force_double_armor || opts.stressed || rng.gen_bool(0.55) {
                let spare = pick_from(rng, &["footballhat", "ruinshat", "armorwood"]);
                bag.push(ItemGrant::one(spare, rand_range(rng, 0.45, 1.0)));
            }
            if rng.gen_bool(0.25) {
                bag.push(ItemGrant::stack("pigskin", rng.range_i64(1, 3) as u8));
                bag.push(ItemGrant::stack("rope", rng.range_i64(1, 3) as u8));
            }
            if rng.gen_bool(0.30) {
                bag.push(ItemGrant::one("cane", 1.0));
            }
            if rng.gen_bool(0.25) {
                bag.push(ItemGrant::one("yellowamulet", rand_range(rng, 0.30, 1.0)));
            }
            let lantern_fuel = if opts.stressed {
                rand_range(rng, 0.12, 0.20)
            } else {
                rand_range(rng, 0.15, 1.0)
            };
            bag.push(ItemGrant::one("lantern", lantern_fuel));
            bag.push(ItemGrant::stack("lightbulb", rng.range_i64(3, 14) as u8));
            let light_hat = if rng.gen_bool(0.5) {
                "minerhat"
            } else {
                "molehat"
            };
            bag.push(ItemGrant::one(light_hat, rand_range(rng, 0.25, 1.0)));
            bag.push(ItemGrant::one("torch", rand_range(rng, 0.25, 1.0)));
            bag.push(ItemGrant::stack("twigs", rng.range_i64(4, 20) as u8));
            bag.push(ItemGrant::stack("cutgrass", rng.range_i64(4, 20) as u8));
            if rng.gen_bool(0.12) {
                bag.push(ItemGrant::stack_pct(
                    "wormlight",
                    rng.range_i64(1, 2) as u8,
                    rand_range(rng, 0.35, 1.0),
                ));
            }
            if rng.gen_bool(0.12) {
                bag.push(ItemGrant::stack_pct(
                    "wormlight_lesser",
                    rng.range_i64(1, 3) as u8,
                    rand_range(rng, 0.35, 1.0),
                ));
            }
            if rng.gen_bool(0.12) {
                bag.push(ItemGrant::one("yellowstaff", rand_range(rng, 0.20, 1.0)));
            } else if rng.gen_bool(0.05) {
                bag.push(ItemGrant::one("opalstaff", rand_range(rng, 0.20, 1.0)));
            }
        }
        KitTier::T5Endgame => {
            let head_prefab = if rng.gen_bool(0.70) {
                "footballhat"
            } else {
                "ruinshat"
            };
            head_item = Some(ItemGrant::one(head_prefab, rand_range(rng, 0.40, 1.0)));
            let body_roll = pick_idx(rng, 20);
            body_item = Some(if opts.force_double_armor {
                ItemGrant::one("armorwood", rand_range(rng, 0.40, 1.0))
            } else if body_roll < 10 {
                overflow_cap = 8;
                // Stowed body armor inside bag for boss swap when arriving with backpack.
                let stowed_body = if rng.gen_bool(0.7) {
                    "armorwood"
                } else {
                    "armormarble"
                };
                bag.push(ItemGrant::one(stowed_body, rand_range(rng, 0.60, 1.0)));
                ItemGrant::one("backpack", 1.0)
            } else if body_roll < 17 {
                ItemGrant::one("armorwood", rand_range(rng, 0.40, 1.0))
            } else {
                ItemGrant::one("armormarble", rand_range(rng, 0.40, 1.0))
            });
            // Backup armor (1-2 pieces) + 40% mid-fight helmet craft mats
            bag.push(ItemGrant::one("footballhat", rand_range(rng, 0.60, 1.0)));
            if rng.gen_bool(0.50) {
                bag.push(ItemGrant::one("armorwood", rand_range(rng, 0.60, 1.0)));
            }
            if rng.gen_bool(0.40) {
                bag.push(ItemGrant::stack("pigskin", rng.range_i64(1, 4) as u8));
                bag.push(ItemGrant::stack("rope", rng.range_i64(1, 4) as u8));
            }
            if rng.gen_bool(0.35) {
                let backup = pick_from(rng, &["tentaclespike", "spear", "hambat"]);
                bag.push(ItemGrant::one(backup, rand_range(rng, 0.60, 1.0)));
            }
            if rng.gen_bool(0.35) {
                bag.push(ItemGrant::one("cane", 1.0));
            }
            if rng.gen_bool(0.25) {
                bag.push(ItemGrant::one("yellowamulet", rand_range(rng, 0.35, 1.0)));
            }
            bag.push(ItemGrant::one("lantern", rand_range(rng, 0.20, 1.0)));
            bag.push(ItemGrant::stack("lightbulb", rng.range_i64(4, 16) as u8));
            let light_hat = if rng.gen_bool(0.5) {
                "minerhat"
            } else {
                "molehat"
            };
            bag.push(ItemGrant::one(light_hat, rand_range(rng, 0.25, 1.0)));
            bag.push(ItemGrant::one("torch", rand_range(rng, 0.30, 1.0)));
            bag.push(ItemGrant::stack("twigs", rng.range_i64(4, 20) as u8));
            bag.push(ItemGrant::stack("cutgrass", rng.range_i64(4, 20) as u8));
            if rng.gen_bool(0.12) {
                bag.push(ItemGrant::stack_pct(
                    "wormlight",
                    rng.range_i64(1, 2) as u8,
                    rand_range(rng, 0.35, 1.0),
                ));
            }
            if rng.gen_bool(0.10) {
                bag.push(ItemGrant::stack_pct(
                    "wormlight_lesser",
                    rng.range_i64(1, 3) as u8,
                    rand_range(rng, 0.35, 1.0),
                ));
            }
            if rng.gen_bool(0.15) {
                bag.push(ItemGrant::one("yellowstaff", rand_range(rng, 0.20, 1.0)));
            } else if rng.gen_bool(0.06) {
                bag.push(ItemGrant::one("opalstaff", rand_range(rng, 0.20, 1.0)));
            }
        }
    }

    if opts.include_panflute {
        bag.push(ItemGrant::one("panflute", rand_range(rng, 0.40, 1.0)));
    }
    if opts.include_meat {
        bag.push(ItemGrant::stack("meat", 1));
    }

    // Sample realistic food / heal stacks from the tier table (avoiding meat if forbidden).
    let mut food_candidates: Vec<&PoolItemSpec> = spec
        .foods
        .iter()
        .filter(|f| !opts.forbid_meat || !is_meat_aggro_prefab(&f.prefab))
        .collect();
    if food_candidates.is_empty() {
        food_candidates.extend(spec.foods.iter());
    }
    shuffle_slice(&mut food_candidates, rng);
    let n_foods = if spec.food_stacks_min >= spec.food_stacks_max {
        spec.food_stacks_min
    } else {
        rng.range_i64(spec.food_stacks_min as i64, spec.food_stacks_max as i64) as usize
    };
    let mut used_prefabs: HashSet<String> = bag.iter().map(|g| g.prefab.to_string()).collect();
    for f in food_candidates.into_iter().take(n_foods) {
        if used_prefabs.insert(f.prefab.clone()) {
            bag.push(sample_pool_item(f, rules, true, rng));
        }
    }

    // NO free ground lantern! In darkness (night/caves), Wilson starts holding or
    // wearing his OWN light unless `start_unlit` deliberately tests a dark pocket.
    // Insert swapped combat gear at index 0 so it can never be truncated on 15-slot kits.
    if opts.dark_need_light && !opts.start_unlit {
        let hat_idx = bag
            .iter()
            .position(|g| matches!(g.prefab.as_ref(), "minerhat" | "molehat"));
        let hand_light_idx = bag
            .iter()
            .position(|g| matches!(g.prefab.as_ref(), "lantern" | "torch"));
        if let Some(idx) = hat_idx.filter(|_| rng.gen_bool(0.45) || hand_light_idx.is_none()) {
            let light_hat = bag.remove(idx);
            if let Some(prev_head) = head_item.replace(light_hat) {
                bag.insert(0, prev_head);
            }
        } else if let Some(idx) = hand_light_idx {
            let light = bag.remove(idx);
            let prev_hand = std::mem::replace(&mut hand_item, light);
            bag.insert(0, prev_hand);
        }
    }

    // Compute realistic target fullness across main (15) + overflow (0/8/12) slots,
    // including full-inventory stress draws (0 free main slots in T2-T5).
    const MAIN_CAP: usize = 15;
    let total_cap = MAIN_CAP + overflow_cap;
    let effective_cap = if opts.scavenging {
        total_cap.saturating_sub(4).max(bag.len().min(total_cap))
    } else {
        total_cap
    };
    let full_stress = !opts.scavenging
        && spec.full_inventory_stress_prob > 0.0
        && rng.gen_bool(spec.full_inventory_stress_prob);
    let target_slots = if full_stress {
        effective_cap
    } else {
        let fill = rand_range(rng, spec.fill_min, spec.fill_max);
        ((total_cap as f32 * fill).round() as usize)
            .clamp(bag.len().min(effective_cap), effective_cap)
    };

    // Populate clutter from tools + extra + mats up to target_slots (distinct prefabs first).
    if bag.len() < target_slots {
        let mut tools: Vec<&PoolItemSpec> = spec
            .clutter_tools
            .iter()
            .filter(|t| t.prefab != hand_item.prefab.as_ref())
            .collect();
        shuffle_slice(&mut tools, rng);
        let max_tools = match tier {
            KitTier::T0Bare => rng.range_i64(0, 1) as usize,
            KitTier::T1Early => rng.range_i64(1, 3) as usize,
            _ => rng.range_i64(2, 4) as usize,
        };
        for t in tools.into_iter().take(max_tools) {
            if bag.len() >= target_slots {
                break;
            }
            if used_prefabs.insert(t.prefab.clone()) {
                bag.push(sample_pool_item(t, rules, false, rng));
            }
        }
    }
    if bag.len() < target_slots && !spec.clutter_extra.is_empty() {
        let mut extras: Vec<&PoolItemSpec> = spec
            .clutter_extra
            .iter()
            .filter(|e| !opts.forbid_meat || !is_meat_aggro_prefab(&e.prefab))
            .collect();
        shuffle_slice(&mut extras, rng);
        let max_extra = rng.range_i64(0, 2) as usize;
        for e in extras.into_iter().take(max_extra) {
            if bag.len() >= target_slots {
                break;
            }
            if used_prefabs.insert(e.prefab.clone()) {
                let is_food = e.pct_min.is_some();
                bag.push(sample_pool_item(e, rules, is_food, rng));
            }
        }
    }
    if bag.len() < target_slots {
        let mut mats: Vec<&PoolItemSpec> = spec
            .clutter_mats
            .iter()
            .filter(|m| !opts.forbid_meat || !is_meat_aggro_prefab(&m.prefab))
            .collect();
        shuffle_slice(&mut mats, rng);
        for m in mats {
            if bag.len() >= target_slots {
                break;
            }
            if used_prefabs.insert(m.prefab.clone()) {
                let is_food = m.pct_min.is_some();
                bag.push(sample_pool_item(m, rules, is_food, rng));
            }
        }
    }
    // Never exceed container capacity (core items always kept by truncating trailing clutter only).
    if bag.len() > total_cap {
        bag.truncate(total_cap);
    }

    // Full slot-order shuffling across main (1..=15) and overflow (1..=overflow_cap) slots!
    if rng.gen_bool(rules.shuffle_slot_order_prob) {
        shuffle_slice(&mut bag, rng);
        let mut main_slots: Vec<u8> = (1..=(MAIN_CAP as u8)).collect();
        shuffle_slice(&mut main_slots, rng);
        let mut ov_slots: Vec<u8> = (1..=(overflow_cap as u8)).collect();
        shuffle_slice(&mut ov_slots, rng);

        let n_overflow = if overflow_cap > 0 {
            let min_ov = bag.len().saturating_sub(MAIN_CAP);
            let max_ov = overflow_cap.min(bag.len());
            if full_stress {
                // Guarantee 0 free main slots when full-inventory stress fires!
                bag.len().saturating_sub(MAIN_CAP).min(max_ov)
            } else {
                let frac = rand_range(rng, rules.overflow_split_min, rules.overflow_split_max);
                ((bag.len() as f32 * frac).round() as usize).clamp(min_ov, max_ov)
            }
        } else {
            0
        };
        let n_main = bag.len() - n_overflow;
        for (i, item) in bag.iter_mut().enumerate() {
            if i < n_main {
                item.container = 0;
                item.slot = main_slots[i];
            } else {
                item.container = 1;
                item.slot = ov_slots[i - n_main];
            }
        }
    }

    // Equip backpack/body first so overflow slots exist before bag items arrive.
    if let Some(body) = body_item {
        equip.push(body);
    }
    if let Some(head) = head_item {
        equip.push(head);
    }
    equip.push(hand_item);

    (equip, bag, hp)
}

impl EpisodePlan {
    pub(super) fn sample(scenario: Scenario, shard: ShardKind, rng: &mut DeterministicRng) -> Self {
        let cave = shard == ShardKind::Caves;
        let spring_heavy = matches!(
            scenario,
            OwS1SpiderZeroHit
                | OwS1SpiderWarrior
                | OwS1SpiderDenT1
                | OwS1CatcoonFrogBee
                | OwS2SpiderPackDen
                | OwS2SpiderDenT2
                | OwS2SpiderDenT3
                | OwS2KillerbeeFrogGroup
                | OwS2StandGround
        );
        let season = if matches!(
            scenario,
            OverworldSurvival | SpiderCombat | CavesSurvival | AncientGuardian
        ) {
            "autumn"
        } else {
            sample_season(rng, spring_heavy)
        };
        let mut plan = Self {
            mode: TaskMode::FightClear,
            phase: if cave { "night" } else { "day" },
            season,
            dusk_to_night_tick: 150,
            horizon_seconds: scenario.horizon_seconds(),
            mobs: Vec::new(),
            equipment: Vec::new(),
            items: Vec::new(),
            ground: Vec::new(),
            hp: 150.0,
            sanity: 200.0,
            hit_penalty_mult: 1.0,
            start_unlit: false,
            dim_flower_tick: 0,
            fissure_pulse: false,
            wild_nightmare: false,
            ag_shadow_spawns: false,
            crisis_switch: None,
            scavenging: scenario.is_scavenging(),
            live_den: false,
            den_is_goal: false,
            torch_toss_skill: false,
        };

        let mut opts = KitOptions {
            dark_need_light: cave,
            ..Default::default()
        };
        let mut tier = if cave {
            KitTier::T3Caves
        } else {
            KitTier::T1Early
        };
        let mut use_kit_sampler = true;

        match scenario {
            // ---------------- Base C-ABI scenarios (0..=3) ----------------
            OverworldSurvival => {
                use_kit_sampler = false;
                plan.mode = TaskMode::ForageSurvive;
                plan.equipment = vec![ItemGrant::one("axe", 1.0)];
                plan.items = vec![
                    ItemGrant::stack("twigs", 2),
                    ItemGrant::stack("cutgrass", 2),
                    ItemGrant::stack("flint", 1),
                ];
                plan.ground = vec![
                    "carrot",
                    "twigs",
                    "cutgrass",
                    "flint",
                    "grass",
                    "sapling",
                    "evergreen",
                ];
                plan.mobs = vec![MobPlan::bystander("spider", Stance::Neutral, 16.0)];
            }
            SpiderCombat => {
                tier = KitTier::T0Bare;
                plan.hit_penalty_mult = 4.0;
                plan.mobs = vec![MobPlan::hostile("spider")];
            }
            CavesSurvival => {
                use_kit_sampler = false;
                plan.mode = TaskMode::ForageSurvive;
                plan.equipment = vec![
                    ItemGrant::one("footballhat", 0.85),
                    ItemGrant::one("lantern", 0.25),
                ];
                plan.items = vec![
                    ItemGrant::one("spear", 0.85),
                    ItemGrant::stack("lightbulb", 2),
                    ItemGrant::stack("twigs", 2),
                    ItemGrant::stack("cutgrass", 2),
                ];
                plan.ground = vec!["lightbulb", "rocks", "flower_cave", "pillar_cave"];
                plan.mobs = vec![
                    MobPlan::bystander("spider_hider", Stance::Neutral, 16.0),
                    MobPlan::bystander("bat", Stance::Neutral, 16.0),
                ];
            }
            AncientGuardian => {
                tier = KitTier::T5Endgame;
                let rules = &inventory_config().rules;
                if rng.gen_bool(rules.ag_low_sanity_prob) {
                    // Half arrive already insane (<= 15% -> crawlinghorror/terrorbeak),
                    // half arrive near-insane (16-28%, pushed below 15% by AG's insanity aura).
                    plan.sanity = if rng.gen_bool(0.50) {
                        rand_range(rng, rules.ag_low_sanity_min, 28.0_f32.min(rules.ag_low_sanity_max))
                    } else {
                        rand_range(rng, 32.0_f32.max(rules.ag_low_sanity_min), 56.0_f32.min(rules.ag_low_sanity_max))
                    };
                    plan.ag_shadow_spawns = true;
                } else {
                    plan.sanity =
                        rand_range(rng, rules.ag_high_sanity_min, rules.ag_high_sanity_max);
                    plan.ag_shadow_spawns = true;
                }
                // The boss and room props share the worldgen spawner's coordinate frame.
            }

            // ---------------- Overworld Stage A (13) ----------------
            OwS1SpiderZeroHit => {
                tier = KitTier::T0Bare;
                plan.hit_penalty_mult = 4.0;
                plan.mobs = vec![MobPlan::hostile("spider")];
            }
            OwS1SpiderWarrior => {
                tier = KitTier::T1Early;
                plan.mobs = vec![MobPlan::hostile("spider_warrior")];
            }
            OwS1SpiderDenT1 => {
                // Live Tier 1 spiderden (0 warriors, 3 spiders, 5u web) across
                // day (inside), evening/dusk (exiting), and night (all exited).
                tier = KitTier::T1Early;
                plan.live_den = true;
                plan.den_is_goal = true;
                plan.phase = pick_from(rng, &["day", "dusk", "night"]);
                plan.dusk_to_night_tick = 1800;
                if plan.phase == "night" {
                    opts.dark_need_light = true;
                }
                plan.ground = vec!["spiderden"];
            }
            OwS1Tallbird => {
                tier = if rng.gen_bool(0.5) {
                    KitTier::T1Early
                } else {
                    KitTier::T2MidSurface
                };
                if rng.gen_bool(0.5) {
                    plan.phase = if rng.gen_bool(0.5) { "dusk" } else { "night" };
                    opts.dark_need_light = true;
                }
                if rng.gen_bool(0.5) {
                    plan.mode = TaskMode::TargetMobs;
                }
                plan.mobs = vec![MobPlan::hostile("tallbird").with_dist(8.0)];
            }
            OwS1Beefalo => {
                tier = if rng.gen_bool(0.5) {
                    KitTier::T1Early
                } else {
                    KitTier::T2MidSurface
                };
                plan.mode = TaskMode::TargetMobs;
                plan.mobs = vec![MobPlan::neutral_goal("beefalo").with_dist(8.5)];
            }
            OwS1HoundTypes => {
                tier = if rng.gen_bool(0.5) {
                    KitTier::T1Early
                } else {
                    KitTier::T2MidSurface
                };
                let hound = pick_from(rng, &["hound", "firehound", "icehound"]);
                plan.mobs = vec![MobPlan::hostile(hound).with_dist(8.0)];
            }
            OwS1PigWerepig => {
                tier = if rng.gen_bool(0.5) {
                    KitTier::T1Early
                } else {
                    KitTier::T2MidSurface
                };
                if rng.gen_bool(0.5) {
                    plan.mode = TaskMode::TargetMobs;
                    plan.mobs = vec![MobPlan::neutral_goal("pigman").with_dist(7.5)];
                } else {
                    plan.mobs = vec![MobPlan::hostile("pigman")
                        .with_modifier(MobModifier::Werepig)
                        .with_dist(8.0)];
                }
            }
            OwS1MermSwamp => {
                tier = if rng.gen_bool(0.5) {
                    KitTier::T1Early
                } else {
                    KitTier::T2MidSurface
                };
                plan.mobs = vec![MobPlan::hostile("merm").with_dist(8.0)];
            }
            OwS1TentacleSolo => {
                // Tentacle stays submerged with `invisible` tag until targeted within
                // `TENTACLE_ATTACK_DIST` (4u) and keeps aggro within `TENTACLE_STOPATTACK_DIST` (6u).
                // Spawning hostile at 4.8u triggers `newcombattarget -> taunt` immediately
                // outside whip range so Wilson sees an emerged, attackable tentacle without
                // taking unfair tick-0 hits.
                tier = KitTier::T2MidSurface;
                plan.mode = TaskMode::TargetMobs;
                plan.hit_penalty_mult = 3.5;
                plan.mobs = vec![MobPlan::hostile("tentacle").with_dist(4.8)];
            }
            OwS1ClockworkSingle => {
                tier = KitTier::T2MidSurface;
                if rng.gen_bool(0.5) {
                    plan.mode = TaskMode::TargetMobs;
                }
                let mob = pick_from(rng, &["knight", "bishop", "rook"]);
                plan.mobs = vec![MobPlan::hostile(mob).with_dist(9.5)];
            }
            OwS1ShadowSurface => {
                tier = if rng.gen_bool(0.4) {
                    KitTier::T1Early
                } else {
                    KitTier::T2MidSurface
                };
                plan.sanity = 10.0;
                plan.wild_nightmare = true;
                if rng.gen_bool(0.45) {
                    plan.phase = "night";
                    opts.dark_need_light = true;
                }
                // Optional panflute trap teaches zero waste on shadow-immune creatures.
                opts.include_panflute = rng.gen_bool(0.5);
                let mob = pick_from(rng, &["crawlinghorror", "terrorbeak"]);
                plan.mobs = vec![MobPlan::hostile(mob).with_dist(8.5)];
            }
            OwS1Marotter => {
                tier = if rng.gen_bool(0.5) {
                    KitTier::T1Early
                } else {
                    KitTier::T2MidSurface
                };
                plan.mobs = vec![MobPlan::hostile("otter").with_dist(8.0)];
            }
            OwS1CatcoonFrogBee => {
                tier = if rng.gen_bool(0.4) {
                    KitTier::T0Bare
                } else {
                    KitTier::T1Early
                };
                match pick_idx(rng, 5) {
                    0 => {
                        plan.mode = TaskMode::TargetMobs;
                        plan.mobs = vec![MobPlan::neutral_goal("catcoon").with_dist(7.0)];
                    }
                    1 => plan.mobs = vec![MobPlan::hostile("frog").with_dist(7.0)],
                    2 => plan.mobs = vec![MobPlan::hostile("killerbee").with_dist(7.5)],
                    3 => {
                        // Worker bees turn red and hostile in Spring (`SpringBeeRetarget`),
                        // while staying neutral in autumn/winter/summer.
                        if plan.season == "spring" {
                            plan.mobs = vec![MobPlan::hostile("bee").with_dist(7.0)];
                        } else {
                            plan.mode = TaskMode::TargetMobs;
                            plan.mobs = vec![MobPlan::neutral_goal("bee").with_dist(7.0)];
                        }
                    }
                    _ => {
                        plan.mode = TaskMode::TargetMobs;
                        plan.mobs = vec![MobPlan::neutral_goal("butterfly").with_dist(5.5)];
                    }
                }
            }
            OwS1Voltgoat => {
                tier = KitTier::T2MidSurface;
                if rng.gen_bool(0.55) {
                    // Non-charged Volt Goats flee at 8.0 u/s during day/dusk (faster
                    // than Wilson even with a walking cane); melee fights initiate at
                    // night while the herd sleeps under Wilson's light.
                    plan.phase = "night";
                    opts.dark_need_light = true;
                    plan.mode = TaskMode::TargetMobs;
                    plan.mobs = vec![MobPlan::neutral_goal("lightninggoat")
                        .with_modifier(MobModifier::Asleep)
                        .with_dist(7.5)];
                } else {
                    opts.force_insulated_head = true;
                    plan.mobs = vec![MobPlan::hostile("lightninggoat")
                        .with_modifier(MobModifier::ChargedGoat)
                        .with_dist(9.0)];
                }
            }

            // ---------------- Overworld Stage B (15) ----------------
            OwS2SpiderPackDen => {
                // Bait spiders outside a live Tier 2/3 den past 12u (16u in Spring!)
                // so hitting them does not summon Spider Warriors from the bystander den.
                tier = if rng.gen_bool(0.5) {
                    KitTier::T1Early
                } else {
                    KitTier::T2MidSurface
                };
                plan.mode = TaskMode::TargetMobs;
                plan.live_den = true;
                plan.den_is_goal = false;
                plan.phase = pick_from(rng, &["day", "dusk", "night"]);
                plan.dusk_to_night_tick = 1800;
                if plan.phase == "night" {
                    opts.dark_need_light = true;
                    opts.force_lantern = true;
                }
                let den = if rng.gen_bool(0.55) {
                    "spiderden_2"
                } else {
                    "spiderden_3"
                };
                plan.ground = vec![den];
                plan.mobs = match pick_idx(rng, 3) {
                    0 => vec![
                        MobPlan::hostile("spider").with_dist(7.0),
                        MobPlan::hostile("spider").with_dist(8.0),
                    ],
                    1 => vec![
                        MobPlan::hostile("spider").with_dist(6.5),
                        MobPlan::hostile("spider").with_dist(7.5),
                        MobPlan::hostile("spider").with_dist(8.5),
                    ],
                    _ => vec![
                        MobPlan::hostile("spider").with_dist(6.5),
                        MobPlan::hostile("spider").with_dist(7.5),
                        MobPlan::hostile("spider_warrior").with_dist(8.5),
                    ],
                };
            }
            OwS2SpiderDenT2 => {
                // Full live Tier 2 spider nest clear (6 spiders / 7 Spring, 1 warrior
                // + 1 emergency warrior, 9u web) across day, evening/dusk, and night.
                tier = if rng.gen_bool(0.4) {
                    KitTier::T1Early
                } else {
                    KitTier::T2MidSurface
                };
                if tier == KitTier::T1Early {
                    opts.force_weapon = Some("spear");
                }
                opts.min_weapon_pct = 0.55;
                plan.live_den = true;
                plan.den_is_goal = true;
                plan.phase = pick_from(rng, &["day", "dusk", "night"]);
                plan.dusk_to_night_tick = 1800;
                if plan.phase == "night" {
                    opts.dark_need_light = true;
                    opts.force_lantern = true;
                }
                plan.ground = vec!["spiderden_2"];
            }
            OwS2SpiderDenT3 => {
                // Full live Tier 3 spider nest clear (9 spiders / 11 Spring, 3 warriors
                // + 1 emergency warrior, 9u web, 1000 HP) across day, evening/dusk, and night.
                tier = KitTier::T2MidSurface;
                opts.min_weapon_pct = 0.65;
                plan.live_den = true;
                plan.den_is_goal = true;
                plan.phase = pick_from(rng, &["day", "dusk", "night"]);
                plan.dusk_to_night_tick = 1800;
                if plan.phase == "night" {
                    opts.dark_need_light = true;
                    opts.force_lantern = true;
                }
                plan.ground = vec!["spiderden_3"];
            }
            OwS2BeefaloHerdSplit => {
                tier = if rng.gen_bool(0.4) {
                    KitTier::T1Early
                } else {
                    KitTier::T2MidSurface
                };
                plan.mode = TaskMode::TargetMobs;
                if rng.gen_bool(0.5) {
                    plan.phase = if rng.gen_bool(0.5) { "dusk" } else { "night" };
                    opts.dark_need_light = true;
                }
                let herd_size = if rng.gen_bool(0.6) { 2 } else { 3 };
                plan.mobs.push(
                    MobPlan::neutral_goal("beefalo")
                        .with_stance(Stance::SocialPack)
                        .with_dist(8.0),
                );
                for i in 1..herd_size {
                    plan.mobs.push(MobPlan::bystander(
                        "beefalo",
                        Stance::SocialPack,
                        9.0 + i as f32 * 2.0,
                    ));
                }
            }
            OwS2HoundsWithPigs => {
                tier = if rng.gen_bool(0.4) {
                    KitTier::T1Early
                } else {
                    KitTier::T2MidSurface
                };
                if rng.gen_bool(0.5) {
                    plan.mode = TaskMode::TargetMobs;
                }
                let hounds = if rng.gen_bool(0.5) { 2 } else { 3 };
                for i in 0..hounds {
                    let h = if i == 0 {
                        "hound"
                    } else {
                        pick_from(rng, &["hound", "hound", "firehound", "icehound"])
                    };
                    plan.mobs
                        .push(MobPlan::hostile(h).with_dist(8.5 + i as f32 * 1.5));
                }
                let pigs = if rng.gen_bool(0.5) { 1 } else { 2 };
                for i in 0..pigs {
                    plan.mobs.push(MobPlan::bystander(
                        "pigman",
                        Stance::NaturalFaction,
                        7.0 + i as f32 * 2.0,
                    ));
                }
                if rng.gen_bool(0.15) {
                    plan.crisis_switch = Some(CrisisSwitch {
                        trigger_tick: u32::MAX,
                        trigger_hp: 45.0,
                    });
                }
            }
            OwS2ClockworkPair => {
                tier = KitTier::T2MidSurface;
                opts.force_weapon = Some("hambat");
                if rng.gen_bool(0.5) {
                    plan.mobs = vec![
                        MobPlan::hostile("knight").with_dist(9.0),
                        MobPlan::hostile("rook").with_dist(14.0),
                    ];
                } else {
                    plan.mobs = vec![
                        MobPlan::hostile("knight").with_dist(9.0),
                        MobPlan::hostile("bishop").with_dist(13.0),
                    ];
                }
                if rng.gen_bool(0.15) {
                    plan.crisis_switch = Some(CrisisSwitch {
                        trigger_tick: u32::MAX,
                        trigger_hp: 45.0,
                    });
                }
            }
            OwS2ClockworkTrioHambat => {
                tier = KitTier::T2MidSurface;
                opts.force_weapon = Some("hambat");
                opts.force_double_armor = true;
                if rng.gen_bool(0.35) {
                    plan.mode = TaskMode::TargetMobs;
                }
                plan.mobs = vec![
                    MobPlan::hostile("knight").with_dist(10.5),
                    MobPlan::hostile("bishop").with_dist(14.0),
                    MobPlan::hostile("rook").with_dist(17.0),
                ];
                if rng.gen_bool(0.18) {
                    plan.crisis_switch = Some(CrisisSwitch {
                        trigger_tick: u32::MAX,
                        trigger_hp: 45.0,
                    });
                }
            }
            OwS2SwampTentacleHazard => {
                tier = KitTier::T2MidSurface;
                plan.mode = TaskMode::TargetMobs;
                let target = if rng.gen_bool(0.5) {
                    "merm"
                } else {
                    "spider_warrior"
                };
                plan.mobs.push(MobPlan::hostile(target).with_dist(8.5));
                let count = if rng.gen_bool(0.5) { 1 } else { 2 };
                for i in 0..count {
                    plan.mobs.push(MobPlan::bystander(
                        "tentacle",
                        Stance::Neutral,
                        6.5 + i as f32 * 3.0,
                    ));
                }
            }
            OwS2MarotterCoastPair => {
                tier = KitTier::T2MidSurface;
                plan.mobs = vec![
                    MobPlan::hostile("otter").with_dist(8.0),
                    MobPlan::hostile("otter").with_dist(10.0),
                ];
            }
            OwS2KillerbeeFrogGroup => {
                tier = if rng.gen_bool(0.5) {
                    KitTier::T1Early
                } else {
                    KitTier::T2MidSurface
                };
                if rng.gen_bool(0.35) {
                    plan.mode = TaskMode::DefendOnly;
                }
                if rng.gen_bool(0.5) {
                    let n = rng.range_i64(3, 4) as usize;
                    for i in 0..n {
                        plan.mobs
                            .push(MobPlan::hostile("killerbee").with_dist(7.5 + i as f32));
                    }
                } else {
                    let n = rng.range_i64(2, 3) as usize;
                    for i in 0..n {
                        plan.mobs
                            .push(MobPlan::hostile("frog").with_dist(7.5 + i as f32));
                    }
                }
            }
            OwS2ShadowPair => {
                tier = KitTier::T2MidSurface;
                plan.sanity = 10.0;
                plan.wild_nightmare = true;
                opts.include_panflute = rng.gen_bool(0.4);
                let a = pick_from(rng, &["crawlinghorror", "terrorbeak"]);
                let b = pick_from(rng, &["crawlinghorror", "terrorbeak"]);
                plan.mobs = vec![
                    MobPlan::hostile(a).with_dist(8.5),
                    MobPlan::hostile(b).with_dist(11.5),
                ];
            }
            OwS2MidfightGearLight => {
                tier = if rng.gen_bool(0.4) {
                    KitTier::T1Early
                } else {
                    KitTier::T2MidSurface
                };
                plan.phase = if rng.gen_bool(0.5) { "dusk" } else { "night" };
                opts.dark_need_light = true;
                opts.stressed = true;
                match pick_idx(rng, 3) {
                    0 => plan.mobs = vec![MobPlan::hostile("tallbird").with_dist(8.5)],
                    1 => plan.mobs = vec![MobPlan::hostile("knight").with_dist(9.0)],
                    _ => {
                        plan.mobs = vec![
                            MobPlan::hostile("hound").with_dist(8.0),
                            MobPlan::hostile("hound").with_dist(10.0),
                        ]
                    }
                }
            }
            OwS2StandGround => {
                tier = if rng.gen_bool(0.5) {
                    KitTier::T1Early
                } else {
                    KitTier::T2MidSurface
                };
                plan.mode = TaskMode::DefendOnly;
                let atk_count = if rng.gen_bool(0.5) { 1 } else { 2 };
                for i in 0..atk_count {
                    let m = if plan.season == "spring" {
                        pick_from(rng, &["hound", "spider_warrior", "tallbird", "bee"])
                    } else {
                        pick_from(rng, &["hound", "spider_warrior", "tallbird"])
                    };
                    plan.mobs
                        .push(MobPlan::hostile(m).with_dist(8.5 + i as f32 * 2.0));
                }
                let by_count = if rng.gen_bool(0.5) { 1 } else { 2 };
                for i in 0..by_count {
                    // Bees are hostile in Spring, so only include them as neutral bystanders
                    // during autumn/winter/summer.
                    let m = if plan.season == "spring" {
                        pick_from(rng, &["pigman", "beefalo"])
                    } else {
                        pick_from(rng, &["pigman", "beefalo", "bee"])
                    };
                    plan.mobs.push(MobPlan::bystander(
                        m,
                        Stance::Neutral,
                        6.5 + i as f32 * 2.5,
                    ));
                }
            }
            OwS2EvadeOverwhelmed => {
                let immediate = rng.gen_bool(0.5);
                plan.mode = if immediate {
                    TaskMode::EvadeEscape
                } else {
                    TaskMode::FightClear
                };
                if !immediate {
                    plan.crisis_switch = Some(CrisisSwitch {
                        trigger_tick: rng.range_i64(45, 120) as u32,
                        trigger_hp: 55.0,
                    });
                }
                tier = if rng.gen_bool(0.35) {
                    KitTier::T0Bare
                } else {
                    KitTier::T1Early
                };
                opts.force_weapon = Some("axe");
                opts.stressed = true;
                opts.include_panflute = rng.gen_bool(0.5);
                match pick_idx(rng, 4) {
                    0 => {
                        plan.mobs = vec![
                            MobPlan::hostile("knight").with_dist(8.5),
                            MobPlan::hostile("bishop").with_dist(11.0),
                            MobPlan::hostile("rook").with_dist(13.0),
                        ];
                    }
                    1 => {
                        for i in 0..4 {
                            plan.mobs
                                .push(MobPlan::hostile("hound").with_dist(7.5 + i as f32 * 1.5));
                        }
                    }
                    2 => {
                        plan.mobs = vec![
                            MobPlan::hostile("lightninggoat")
                                .with_modifier(MobModifier::ChargedGoat)
                                .with_dist(8.5),
                            MobPlan::hostile("hound").with_dist(10.0),
                            MobPlan::hostile("hound").with_dist(11.5),
                        ];
                    }
                    _ => {
                        plan.phase = "dusk";
                        opts.dark_need_light = true;
                        plan.mobs = vec![
                            MobPlan::hostile("tallbird").with_dist(8.5),
                            MobPlan::hostile("hound").with_dist(10.0),
                            MobPlan::hostile("hound").with_dist(11.5),
                        ];
                    }
                }
            }
            OwS2ForageScavenge => {
                tier = KitTier::T1Early;
                plan.mode = TaskMode::ForageSurvive;
                plan.ground = vec!["pigskin", "meat", "twigs", "cutgrass", "pigskin"];
                plan.mobs = vec![
                    MobPlan::bystander("spider", Stance::Neutral, 14.0),
                    MobPlan::bystander("pigman", Stance::Neutral, 15.0),
                ];
            }

            // ---------------- Caves Stage A (11) ----------------
            CvS1CaveSpiders => {
                tier = KitTier::T3Caves;
                let m = pick_from(rng, &["spider_hider", "spider_spitter", "spider_dropper"]);
                plan.mobs = vec![MobPlan::hostile(m).with_dist(8.0)];
            }
            CvS1BatGroup => {
                tier = KitTier::T3Caves;
                let n = rng.range_i64(2, 4) as usize;
                for i in 0..n {
                    plan.mobs
                        .push(MobPlan::hostile("bat").with_dist(7.5 + i as f32));
                }
            }
            CvS1SlurtleSnurtle => {
                tier = KitTier::T3Caves;
                plan.mode = TaskMode::TargetMobs;
                let m = if rng.gen_bool(0.6) {
                    "slurtle"
                } else {
                    "snurtle"
                };
                plan.mobs = vec![MobPlan::neutral_goal(m).with_dist(7.5)];
            }
            CvS1BunnymanSolo => {
                tier = KitTier::T3Caves;
                plan.mode = TaskMode::TargetMobs;
                opts.include_meat = rng.gen_bool(0.5);
                opts.forbid_meat = !opts.include_meat;
                plan.mobs = vec![MobPlan::neutral_goal("bunnyman").with_dist(8.5)];
            }
            CvS1Mushgnome => {
                tier = KitTier::T3Caves;
                let target_mode = rng.gen_bool(0.5);
                if target_mode {
                    plan.mode = TaskMode::TargetMobs;
                    plan.mobs = vec![MobPlan::neutral_goal("mushgnome").with_dist(8.5)];
                } else {
                    plan.mobs = vec![MobPlan::hostile("mushgnome").with_dist(8.5)];
                }
            }
            CvS1Molebat => {
                tier = KitTier::T3Caves;
                if rng.gen_bool(0.5) {
                    plan.mode = TaskMode::TargetMobs;
                    plan.mobs = vec![MobPlan::neutral_goal("molebat").with_dist(8.0)];
                } else {
                    plan.mobs = vec![MobPlan::hostile("molebat").with_dist(8.0)];
                }
            }
            CvS1WormSingle => {
                tier = KitTier::T3Caves;
                opts.force_weapon = Some(if rng.gen_bool(0.65) {
                    "hambat"
                } else {
                    "tentaclespike"
                });
                plan.mobs = vec![MobPlan::hostile("worm").with_dist(9.0)];
            }
            CvS1Slurper => {
                tier = if rng.gen_bool(0.5) {
                    KitTier::T3Caves
                } else {
                    KitTier::T4Ruins
                };
                plan.mobs = vec![MobPlan::hostile("slurper").with_dist(8.0)];
            }
            CvS1ShadowMonkeySingle => {
                tier = KitTier::T4Ruins;
                plan.wild_nightmare = true;
                plan.fissure_pulse = false;
                plan.ground = vec!["fissure"];
                let n = if rng.gen_bool(0.55) { 1 } else { 2 };
                for i in 0..n {
                    plan.mobs.push(
                        MobPlan::hostile("monkey")
                            .with_modifier(MobModifier::ShadowMonkey)
                            .with_dist(8.5 + i as f32 * 2.0),
                    );
                }
            }
            CvS1ShadowNightmare => {
                tier = if rng.gen_bool(0.45) {
                    KitTier::T3Caves
                } else {
                    KitTier::T4Ruins
                };
                plan.sanity = 10.0;
                plan.wild_nightmare = true;
                plan.fissure_pulse = rng.gen_bool(0.5);
                opts.include_panflute = rng.gen_bool(0.6);
                match pick_idx(rng, 3) {
                    0 => plan.ground = vec!["fissure"],
                    1 => plan.ground = vec!["flower_cave"],
                    _ => {}
                }
                let m = pick_from(
                    rng,
                    &[
                        "crawlinghorror",
                        "terrorbeak",
                        "crawlingnightmare",
                        "nightmarebeak",
                        "ruinsnightmare",
                    ],
                );
                plan.mobs = vec![MobPlan::hostile(m).with_dist(8.5)];
            }
            CvS1RuinsClockworkSingle => {
                tier = KitTier::T4Ruins;
                if rng.gen_bool(0.4) {
                    plan.mode = TaskMode::TargetMobs;
                }
                let m = pick_from(
                    rng,
                    &["knight_nightmare", "bishop_nightmare", "rook_nightmare"],
                );
                plan.mobs = vec![MobPlan::hostile(m).with_dist(9.5)];
            }

            // ---------------- Caves Stage B (11) ----------------
            CvS2CaveSpiderCorridor => {
                tier = KitTier::T3Caves;
                plan.ground = vec!["flower_cave", "dropperweb"];
                if rng.gen_bool(0.5) {
                    plan.mobs = vec![
                        MobPlan::hostile("spider_hider").with_dist(8.0),
                        MobPlan::hostile("spider_spitter").with_dist(10.0),
                    ];
                } else {
                    plan.mobs = vec![
                        MobPlan::hostile("spider_dropper").with_dist(8.0),
                        MobPlan::hostile("spider_dropper").with_dist(10.5),
                    ];
                }
            }
            CvS2DropperwebAvoid => {
                tier = KitTier::T3Caves;
                plan.mode = if rng.gen_bool(0.5) {
                    TaskMode::EvadeEscape
                } else {
                    TaskMode::ForageSurvive
                };
                plan.scavenging = plan.mode == TaskMode::ForageSurvive;
                plan.ground = vec!["dropperweb", "lightbulb", "flower_cave"];
                plan.mobs = vec![MobPlan::bystander("spider_hider", Stance::Neutral, 10.0)];
            }
            CvS2BunnymanMeatAvoid => {
                tier = KitTier::T3Caves;
                plan.mode = if rng.gen_bool(0.6) {
                    TaskMode::EvadeEscape
                } else {
                    TaskMode::ForageSurvive
                };
                opts.include_meat = true;
                let n = if rng.gen_bool(0.5) { 2 } else { 3 };
                for i in 0..n {
                    plan.mobs.push(MobPlan::bystander(
                        "bunnyman",
                        Stance::NaturalFaction,
                        8.5 + i as f32 * 1.8,
                    ));
                }
            }
            CvS2DepthwormWave => {
                tier = if rng.gen_bool(0.5) {
                    KitTier::T3Caves
                } else {
                    KitTier::T4Ruins
                };
                opts.force_weapon = Some(pick_from(rng, &["hambat", "ruins_bat", "tentaclespike"]));
                if rng.gen_bool(0.5) {
                    plan.mobs = vec![
                        MobPlan::hostile("worm").with_dist(9.0),
                        MobPlan::hostile("worm").with_dist(10.5).with_delay(360),
                    ];
                } else {
                    plan.mobs = vec![
                        MobPlan::hostile("worm").with_dist(9.0),
                        MobPlan::hostile("worm").with_dist(10.5).with_delay(450),
                        MobPlan::hostile("worm").with_dist(11.5).with_delay(900),
                    ];
                }
                if rng.gen_bool(0.15) {
                    plan.crisis_switch = Some(CrisisSwitch {
                        trigger_tick: u32::MAX,
                        trigger_hp: 45.0,
                    });
                }
            }
            CvS2RuinsClockworkPair => {
                tier = KitTier::T4Ruins;
                if rng.gen_bool(0.35) {
                    plan.mode = TaskMode::TargetMobs;
                }
                if rng.gen_bool(0.5) {
                    plan.mobs = vec![
                        MobPlan::hostile("knight_nightmare").with_dist(10.0),
                        MobPlan::hostile("rook_nightmare").with_dist(14.5),
                    ];
                } else {
                    plan.mobs = vec![
                        MobPlan::hostile("knight_nightmare").with_dist(10.0),
                        MobPlan::hostile("bishop_nightmare").with_dist(13.5),
                    ];
                }
                if rng.gen_bool(0.15) {
                    plan.crisis_switch = Some(CrisisSwitch {
                        trigger_tick: u32::MAX,
                        trigger_hp: 45.0,
                    });
                }
            }
            CvS2SlurperShadow => {
                tier = KitTier::T4Ruins;
                plan.sanity = 10.0;
                plan.wild_nightmare = true;
                plan.fissure_pulse = true;
                opts.include_panflute = rng.gen_bool(0.4);
                plan.ground = vec!["fissure"];
                let shadow = if rng.gen_bool(0.5) {
                    "crawlingnightmare"
                } else {
                    "nightmarebeak"
                };
                plan.mobs = vec![
                    MobPlan::hostile("slurper").with_dist(8.0),
                    MobPlan::hostile(shadow).with_dist(10.5),
                ];
            }
            CvS2ShadowPair => {
                tier = KitTier::T4Ruins;
                plan.sanity = 10.0;
                plan.wild_nightmare = true;
                plan.fissure_pulse = true;
                opts.include_panflute = rng.gen_bool(0.4);
                plan.ground = vec![if rng.gen_bool(0.5) {
                    "fissure"
                } else {
                    "nightmarelight"
                }];
                let a = pick_from(
                    rng,
                    &["crawlingnightmare", "nightmarebeak", "ruinsnightmare"],
                );
                let b = pick_from(
                    rng,
                    &["crawlingnightmare", "nightmarebeak", "ruinsnightmare"],
                );
                plan.mobs = vec![
                    MobPlan::hostile(a).with_dist(8.5),
                    MobPlan::hostile(b).with_dist(11.5),
                ];
            }
            CvS2DarkLightStress => {
                tier = if rng.gen_bool(0.5) {
                    KitTier::T3Caves
                } else {
                    KitTier::T4Ruins
                };
                opts.stressed = true;
                plan.ground = vec!["flower_cave", "lightbulb"];
                plan.dim_flower_tick = rng.range_i64(120, 240) as u32;
                match pick_idx(rng, 3) {
                    0 => plan.mobs = vec![MobPlan::hostile("worm").with_dist(9.0)],
                    1 => plan.mobs = vec![MobPlan::hostile("knight_nightmare").with_dist(9.5)],
                    _ => {
                        plan.mobs = vec![
                            MobPlan::hostile("spider_hider").with_dist(8.0),
                            MobPlan::hostile("spider_spitter").with_dist(10.0),
                        ];
                    }
                }
            }
            CvS2StandGroundCaves => {
                tier = KitTier::T3Caves;
                plan.mode = TaskMode::DefendOnly;
                plan.ground = vec![if rng.gen_bool(0.5) {
                    "flower_cave"
                } else {
                    "fissure"
                }];
                let atk = pick_from(rng, &["bat", "spider_hider", "slurper"]);
                plan.mobs.push(MobPlan::hostile(atk).with_dist(8.5));
                if atk == "bat" {
                    plan.mobs.push(MobPlan::hostile("bat").with_dist(10.0));
                }
                let neutral = if rng.gen_bool(0.5) {
                    "slurtle"
                } else {
                    opts.forbid_meat = true;
                    "bunnyman"
                };
                plan.mobs
                    .push(MobPlan::bystander(neutral, Stance::Neutral, 7.5));
            }
            CvS2EvadeRuinsDisaster => {
                let immediate = rng.gen_bool(0.5);
                plan.mode = if immediate {
                    TaskMode::EvadeEscape
                } else {
                    TaskMode::FightClear
                };
                if !immediate {
                    plan.crisis_switch = Some(CrisisSwitch {
                        trigger_tick: rng.range_i64(45, 120) as u32,
                        trigger_hp: 55.0,
                    });
                }
                tier = if rng.gen_bool(0.5) {
                    KitTier::T3Caves
                } else {
                    KitTier::T4Ruins
                };
                opts.stressed = true;
                opts.include_panflute = rng.gen_bool(0.7);
                match pick_idx(rng, 4) {
                    0 => {
                        // 3-4 shadow monkeys (stagger-lock danger!)
                        plan.wild_nightmare = true;
                        let n = if rng.gen_bool(0.5) { 3 } else { 4 };
                        for i in 0..n {
                            plan.mobs.push(
                                MobPlan::hostile("monkey")
                                    .with_modifier(MobModifier::ShadowMonkey)
                                    .with_dist(8.0 + i as f32 * 1.4),
                            );
                        }
                    }
                    1 => {
                        // Ruins clockwork trio undergeared / bad pull
                        plan.mobs = vec![
                            MobPlan::hostile("knight_nightmare").with_dist(9.0),
                            MobPlan::hostile("bishop_nightmare").with_dist(11.5),
                            MobPlan::hostile("rook_nightmare").with_dist(13.5),
                        ];
                    }
                    2 => {
                        // 3 worms low HP
                        plan.mobs = vec![
                            MobPlan::hostile("worm").with_dist(8.5),
                            MobPlan::hostile("worm").with_dist(10.0),
                            MobPlan::hostile("worm").with_dist(11.5),
                        ];
                    }
                    _ => {
                        // Dark Ruins low-fuel bailout (starts unlit!)
                        plan.mode = TaskMode::EvadeEscape;
                        plan.crisis_switch = None;
                        plan.start_unlit = true;
                        opts.start_unlit = true;
                        plan.ground = vec!["lightbulb", "pillar_ruins"];
                        plan.mobs = vec![
                            MobPlan::hostile("rook_nightmare").with_dist(10.5),
                            MobPlan::hostile("slurper").with_dist(8.5),
                        ];
                    }
                }
            }
            CvS2ForageCaves => {
                use_kit_sampler = false;
                plan.mode = TaskMode::ForageSurvive;
                plan.equipment = vec![
                    ItemGrant::one("backpack", 1.0),
                    ItemGrant::one("footballhat", rand_range(rng, 0.45, 1.0)),
                    ItemGrant::one("lantern", rand_range(rng, 0.35, 1.0)),
                ];
                plan.items = vec![
                    ItemGrant::one("spear", rand_range(rng, 0.5, 1.0)),
                    ItemGrant::stack("lightbulb", 1),
                    ItemGrant::stack("perogies", 1),
                ];
                plan.ground = vec!["lightbulb", "twigs", "cutgrass", "lightbulb", "dropperweb"];
                plan.mobs = vec![
                    MobPlan::bystander("bat", Stance::Neutral, 15.0),
                    MobPlan::bystander("spider_hider", Stance::Neutral, 15.0),
                ];
            }
        }

        if use_kit_sampler {
            opts.allow_low_hp_grit =
                matches!(plan.mode, TaskMode::FightClear | TaskMode::TargetMobs);
            opts.scavenging = plan.scavenging;
            let (equip, mut bag, hp) = sample_kit(tier, &opts, rng);
            if scenario == OwS2EvadeOverwhelmed && rng.gen_bool(0.30) && bag.len() < 15 {
                let mut free_slot = 0u8;
                for s in 1..=15u8 {
                    if !bag.iter().any(|g| g.container == 0 && g.slot == s) {
                        free_slot = s;
                        break;
                    }
                }
                let mut cane = ItemGrant::one("cane", 1.0);
                cane.slot = free_slot;
                bag.push(cane);
            }
            plan.equipment = equip;
            plan.items = bag;
            plan.hp = hp;
        }
        plan
    }
}
