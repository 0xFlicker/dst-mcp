//! Strict zero-cheat client-observable view (`ZeroCheatView`) and canonical **DST Native RL v1**
//! (`dst_native_v1` **v1.0 Final**) flat tensor encoder.
//!
//! # Anti-Cheat Contract
//! Every feature in `dst_native_v1` is strictly observable by an ordinary Don't Starve Together
//! Steam client with **Lag Compensation OFF**:
//! - Only the local survivor's own vitals, status flags, `has_nightvision` (e.g. `molehat`),
//!   `TaskConditioning`, 32 inventory slots (`hands`/`head`/`body` + 15 main + 14 overflow),
//!   and dynamic recipe buildability (`builder`).
//! - Only strictly client-visible replicated entities within [`DEFAULT_ENTITY_OBS_RANGE`] (`48.0u`)
//!   that pass [`ZeroCheatView::can_see_point_with_nv`] (darkness/light-radius + nightvision gated),
//!   ranked by 2-tier engine-native priority (`Tier 0` threats/lights/hazards/loot/fuel/cookers
//!   before `Tier 1` background resources/structures) so 40+ ferns never evict a threat or lantern.
//! - **ZERO** hidden mob HP, combat cooldowns, unreplicated ground `fuel_pct`, internal StateGraph
//!   timers, Brain targets, or unrevealed map tiles / unwitnessed POIs.
//! - **ZERO** hardcoded food/item/mob whitelists — every inventory & entity property is derived
//!   from DST engine components and public network tags.

use std::collections::{BTreeSet, HashMap, HashSet};

use dst_core::{klei_hash, Guid, Vec3, PLAYER_REVEAL_RADIUS};
use dst_world::{GroundCreep, LightWorld, MapExplorer, RoadManager, WorldMap};
use serde::{Deserialize, Serialize};

use crate::error::RlError;

/// Canonical schema version for DST Native RL v1.2 (`TargetMobs` + `is_designated_target` + `has_torch_toss`).
pub const NATIVE_V1_SCHEMA_VERSION: &str = "dst_native_v1.2";

/// 9-way discrete movement: `0 = STOP`, `1..=8 = E, NE, N, NW, W, SW, S, SE`.
pub const NATIVE_V1_MOVE_ACTIONS: usize = 9;
/// 9 native high-level verbs (`NativeVerb::None..=NativeVerb::Craft`, splitting instant
/// `InvEquip=3` from buffered `InvUse=4`).
pub const NATIVE_V1_VERB_ACTIONS: usize = 9;

/// Local survivor + world environment + 5-mode task conditioning + `has_torch_toss` + 20u `clr8`/`light8`/`web8`.
pub const NATIVE_V1_SELF_DIM: usize = 75;
/// Total inventory slots (`0=hands, 1=head, 2=body, 3..18=main 1..=15, 18..32=overflow 1..=14`).
pub const NATIVE_V1_MAX_INV_SLOTS: usize = 32;
/// Features per inventory slot.
pub const NATIVE_V1_INV_FEAT_DIM: usize = 32;
/// Priority-sorted client-visible replicated world entities.
pub const NATIVE_V1_MAX_ENT_SLOTS: usize = 32;
/// Features per world entity slot (`0..32` native features + `32 = is_designated_target`).
pub const NATIVE_V1_ENT_FEAT_DIM: usize = 33;
/// Dynamic recipe slots (`AllRecipes` / `builder`, buildable-first).
pub const NATIVE_V1_MAX_REC_SLOTS: usize = 24;
/// Features per recipe slot.
pub const NATIVE_V1_REC_FEAT_DIM: usize = 8;

/// Flat `f32` observation length: `75 + 32*32 + 32*33 + 24*8 = 2347`.
pub const NATIVE_V1_FLAT_OBS_DIM: usize = NATIVE_V1_SELF_DIM
    + NATIVE_V1_MAX_INV_SLOTS * NATIVE_V1_INV_FEAT_DIM
    + NATIVE_V1_MAX_ENT_SLOTS * NATIVE_V1_ENT_FEAT_DIM
    + NATIVE_V1_MAX_REC_SLOTS * NATIVE_V1_REC_FEAT_DIM;

/// Flat `u32` `klei_hash` ID length: `32 (inv) + 32 (ent prefab) + 32 (ent anim) + 24 (rec) = 120`.
pub const NATIVE_V1_FLAT_ID_DIM: usize = NATIVE_V1_MAX_INV_SLOTS
    + NATIVE_V1_MAX_ENT_SLOTS
    + NATIVE_V1_MAX_ENT_SLOTS
    + NATIVE_V1_MAX_REC_SLOTS;

/// Flat `u8` action mask length: `9 + 9 + 32 + 32 + 32 + 32 + 32 + 1024 + 1024 + 24 = 2250`.
pub const NATIVE_V1_FLAT_MASK_DIM: usize = NATIVE_V1_MOVE_ACTIONS
    + NATIVE_V1_VERB_ACTIONS
    + NATIVE_V1_MAX_ENT_SLOTS
    + NATIVE_V1_MAX_ENT_SLOTS
    + NATIVE_V1_MAX_INV_SLOTS
    + NATIVE_V1_MAX_INV_SLOTS
    + NATIVE_V1_MAX_INV_SLOTS
    + (NATIVE_V1_MAX_INV_SLOTS * NATIVE_V1_MAX_INV_SLOTS)
    + (NATIVE_V1_MAX_INV_SLOTS * NATIVE_V1_MAX_ENT_SLOTS)
    + NATIVE_V1_MAX_REC_SLOTS;

// Canonical flat observation offsets (`f32`).
pub const NATIVE_V1_OBS_SELF_OFFSET: usize = 0;
pub const NATIVE_V1_OBS_INV_OFFSET: usize = NATIVE_V1_SELF_DIM;
pub const NATIVE_V1_OBS_ENT_OFFSET: usize =
    NATIVE_V1_OBS_INV_OFFSET + NATIVE_V1_MAX_INV_SLOTS * NATIVE_V1_INV_FEAT_DIM;
pub const NATIVE_V1_OBS_REC_OFFSET: usize =
    NATIVE_V1_OBS_ENT_OFFSET + NATIVE_V1_MAX_ENT_SLOTS * NATIVE_V1_ENT_FEAT_DIM;

// Canonical flat ID offsets (`u32`).
pub const NATIVE_V1_ID_INV_PREFAB_OFFSET: usize = 0;
pub const NATIVE_V1_ID_ENT_PREFAB_OFFSET: usize = NATIVE_V1_MAX_INV_SLOTS;
pub const NATIVE_V1_ID_ENT_ANIM_OFFSET: usize =
    NATIVE_V1_ID_ENT_PREFAB_OFFSET + NATIVE_V1_MAX_ENT_SLOTS;
pub const NATIVE_V1_ID_REC_NAME_OFFSET: usize =
    NATIVE_V1_ID_ENT_ANIM_OFFSET + NATIVE_V1_MAX_ENT_SLOTS;

// Canonical flat mask offsets (`u8`, strictly 0/1).
pub const NATIVE_V1_MASK_MOVE_OFFSET: usize = 0;
pub const NATIVE_V1_MASK_VERB_OFFSET: usize = NATIVE_V1_MOVE_ACTIONS;
pub const NATIVE_V1_MASK_WORLD_PRIMARY_OFFSET: usize =
    NATIVE_V1_MASK_VERB_OFFSET + NATIVE_V1_VERB_ACTIONS;
pub const NATIVE_V1_MASK_WORLD_SECONDARY_OFFSET: usize =
    NATIVE_V1_MASK_WORLD_PRIMARY_OFFSET + NATIVE_V1_MAX_ENT_SLOTS;
pub const NATIVE_V1_MASK_INV_EQUIP_OFFSET: usize =
    NATIVE_V1_MASK_WORLD_SECONDARY_OFFSET + NATIVE_V1_MAX_ENT_SLOTS;
pub const NATIVE_V1_MASK_INV_USE_OFFSET: usize =
    NATIVE_V1_MASK_INV_EQUIP_OFFSET + NATIVE_V1_MAX_INV_SLOTS;
pub const NATIVE_V1_MASK_INV_DROP_OFFSET: usize =
    NATIVE_V1_MASK_INV_USE_OFFSET + NATIVE_V1_MAX_INV_SLOTS;
pub const NATIVE_V1_MASK_INV_APPLY_INV_OFFSET: usize =
    NATIVE_V1_MASK_INV_DROP_OFFSET + NATIVE_V1_MAX_INV_SLOTS;
pub const NATIVE_V1_MASK_INV_APPLY_WORLD_OFFSET: usize =
    NATIVE_V1_MASK_INV_APPLY_INV_OFFSET + NATIVE_V1_MAX_INV_SLOTS * NATIVE_V1_MAX_INV_SLOTS;
pub const NATIVE_V1_MASK_CRAFT_OFFSET: usize =
    NATIVE_V1_MASK_INV_APPLY_WORLD_OFFSET + NATIVE_V1_MAX_INV_SLOTS * NATIVE_V1_MAX_ENT_SLOTS;

/// Client-visible entity observation horizon (world units, exact 3D Euclidean sphere matching
/// Build `768999` `TheSim:FindEntities(px, py, pz, 34.0, ...)` `F-024`).
pub const DEFAULT_ENTITY_OBS_RANGE: f32 = 34.0;
/// Range probed by directional 8-ray sensors (`clr8`, `light8`, `web8`, world units).
pub const NATIVE_V1_RAY_RANGE: f32 = 20.0;
/// Alias for [`NATIVE_V1_RAY_RANGE`] (`20.0u`).
pub const CLEARANCE_MAX_DIST: f32 = NATIVE_V1_RAY_RANGE;
/// Strict Build `768999` `tuning.lua:105` `DARK_CUTOFF = 0` visibility luminance threshold
/// (`light > 0.0`, `F-004`, `F-023`).
pub const NATIVE_V1_LIGHT_CUTOFF: f32 = 0.0;
/// Build `768999` `tuning.lua:3341` `SANDSTORM_VISION_RANGE_SQ = 25` (`5.0u` radius) used by
/// `simutil.lua:549` when in a sandstorm/moonstorm/miasma cloud without goggles (`F-004`).
pub const SANDSTORM_VISION_RANGE_SQ: f32 = 25.0;

// Compile-time assertions locking the exact `dst_native_v1.2` tensor dimensions.
const _: () = {
    assert!(NATIVE_V1_VERB_ACTIONS == 9);
    assert!(NATIVE_V1_SELF_DIM == 75);
    assert!(NATIVE_V1_ENT_FEAT_DIM == 33);
    assert!(NATIVE_V1_FLAT_OBS_DIM == 2347);
    assert!(NATIVE_V1_FLAT_ID_DIM == 120);
    assert!(NATIVE_V1_FLAT_MASK_DIM == 2250);
    assert!(NATIVE_V1_OBS_INV_OFFSET == 75);
    assert!(NATIVE_V1_OBS_ENT_OFFSET == 1099);
    assert!(NATIVE_V1_OBS_REC_OFFSET == 2155);
    assert!(NATIVE_V1_MASK_VERB_OFFSET == 9);
    assert!(NATIVE_V1_MASK_WORLD_PRIMARY_OFFSET == 18);
    assert!(NATIVE_V1_MASK_WORLD_SECONDARY_OFFSET == 50);
    assert!(NATIVE_V1_MASK_INV_EQUIP_OFFSET == 82);
    assert!(NATIVE_V1_MASK_INV_USE_OFFSET == 114);
    assert!(NATIVE_V1_MASK_INV_DROP_OFFSET == 146);
    assert!(NATIVE_V1_MASK_INV_APPLY_INV_OFFSET == 178);
    assert!(NATIVE_V1_MASK_INV_APPLY_WORLD_OFFSET == 1202);
    assert!(NATIVE_V1_MASK_CRAFT_OFFSET == 2226);
};

/// High-level policy task/mode conditioning fed via `self_obs[41..50]`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TaskMode {
    FightClear = 0,
    DefendOnly = 1,
    EvadeEscape = 2,
    #[default]
    ForageSurvive = 3,
    TargetMobs = 4,
}

impl TaskMode {
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::FightClear),
            1 => Some(Self::DefendOnly),
            2 => Some(Self::EvadeEscape),
            3 => Some(Self::ForageSurvive),
            4 => Some(Self::TargetMobs),
            _ => None,
        }
    }
}

/// Optional planner task mode and world-space `(x, z)` waypoint conditioning (`self_obs[41..50]`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TaskConditioning {
    pub mode: TaskMode,
    pub waypoint: Option<[f32; 2]>,
}

/// Normalized DST `FUELTYPE` enum.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FuelTypeKind {
    #[default]
    None = 0,
    Burnable = 1,
    Cave = 2,
    Nightmare = 3,
    Other = 4,
}

impl FuelTypeKind {
    #[inline]
    pub const fn norm(self) -> f32 {
        match self {
            Self::None => 0.0,
            Self::Burnable => 0.25,
            Self::Cave => 0.50,
            Self::Nightmare => 0.75,
            Self::Other => 1.0,
        }
    }

    pub fn from_dst_name(name: &str) -> Self {
        match name.trim().to_ascii_uppercase().as_str() {
            "" | "NONE" => Self::None,
            "BURNABLE" | "CHEMICAL" => Self::Burnable,
            "CAVE" => Self::Cave,
            "NIGHTMARE" => Self::Nightmare,
            _ => Self::Other,
        }
    }
}

/// Normalized DST `FOODTYPE` enum.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FoodTypeKind {
    #[default]
    None = 0,
    Veggie = 1,
    Meat = 2,
    Goodies = 3,
    Other = 4,
}

impl FoodTypeKind {
    pub fn from_dst_name(name: &str) -> Self {
        match name.trim().to_ascii_uppercase().as_str() {
            "" | "NONE" => Self::None,
            "VEGGIE" | "SEEDS" => Self::Veggie,
            "MEAT" | "HORRIBLE" => Self::Meat,
            "GOODIES" => Self::Goodies,
            _ => Self::Other,
        }
    }
}

/// Normalized DST `EQUIPSLOTS` enum.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EquipSlotKind {
    #[default]
    None = 0,
    Hands = 1,
    Head = 2,
    Body = 3,
    Other = 4,
}

impl EquipSlotKind {
    #[inline]
    pub const fn norm(self) -> f32 {
        match self {
            Self::None => 0.0,
            Self::Hands => 0.25,
            Self::Head => 0.50,
            Self::Body => 0.75,
            Self::Other => 1.0,
        }
    }

    pub fn from_dst_name(name: &str) -> Self {
        match name.trim().to_ascii_lowercase().as_str() {
            "" | "none" => Self::None,
            "hands" => Self::Hands,
            "head" => Self::Head,
            "body" => Self::Body,
            _ => Self::Other,
        }
    }

    /// Maps an `EquipSlotKind` to the fixed inventory equipped slot index (`0=Hands, 1=Head, 2=Body`).
    #[inline]
    pub const fn equipped_slot_index(self) -> Option<usize> {
        match self {
            Self::Hands => Some(0),
            Self::Head => Some(1),
            Self::Body => Some(2),
            Self::None | Self::Other => None,
        }
    }
}

/// Normalized coarse category of an entity's `WORLD_PRIMARY` action.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PrimaryActionKind {
    #[default]
    None = 0,
    Attack = 1,
    Pickup = 2,
    PickOrHarvest = 3,
    Work = 4,
    Other = 5,
}

impl PrimaryActionKind {
    #[inline]
    pub const fn norm(self) -> f32 {
        match self {
            Self::None => 0.0,
            Self::Attack => 0.2,
            Self::Pickup => 0.4,
            Self::PickOrHarvest => 0.6,
            Self::Work => 0.8,
            Self::Other => 1.0,
        }
    }
}

/// Structural role of one of the 32 fixed inventory slots.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum InvSlotKind {
    Hands = 0,
    Head = 1,
    Body = 2,
    #[default]
    Main = 3,
    Overflow = 4,
}

/// Exact Build `768999` `MATERIALS` values (`scripts/constants.lua:1939-1959`) shared between
/// extraction (`sim_bridge.rs`) and strict mask validation (`zero_cheat.rs`, `F-058`).
pub const DST_REPAIR_MATERIALS: &[&str] = &[
    "wood",
    "stone",
    "hay",
    "thulecite",
    "gem",
    "gears",
    "moonrock",
    "ice",
    "carrot",
    "sculpture",
    "fossil",
    "moon_altar",
    "kelp",
    "shell",
    "nightmare",
    "dreadstone",
    "salt",
    "vitae",
];

/// Exact Build `768999` repair modes (`scripts/componentactions.lua:1699-1702`, `F-058`).
pub const DST_REPAIR_MODES: &[&str] = &["work", "health", "freshen", "finiteuses"];

/// Returns `true` iff `tag` belongs to the canonical Build `768999` 4-mode × 18-material
/// `<mode>_<material>` repair domain (`F-058`: splits on the FIRST `'_'` so underscore
/// materials like `"moon_altar"` validate cleanly while fabricated `"bogus_wood"` or
/// `"work_unobtanium"` are rejected!).
#[inline]
pub fn is_canonical_repair_tag(tag: &str) -> bool {
    let Some((mode, mat)) = tag.split_once('_') else {
        return false;
    };
    DST_REPAIR_MODES.contains(&mode) && DST_REPAIR_MATERIALS.contains(&mat)
}

/// Engine-derived properties of one occupied inventory slot (`0..32`).
///
/// Zero hardcoded food/item whitelists: every field is read directly from DST item components
/// (`edible`, `healer`, `equippable`, `weapon`, `armor`, `tool`, `fueled`, `fuel`, `light`,
/// `stackable`, `finiteuses`/`perishable`, and `HasTag("nightvision")`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ClientInvSlot {
    pub guid: Guid,
    pub slot_kind: InvSlotKind,
    pub prefab: String,
    pub prefab_hash: u32,
    pub count: u32,
    pub max_stack: u32,
    pub pct: f32,
    pub is_edible: bool,
    pub food_type: FoodTypeKind,
    pub is_meat_aggro: bool,
    pub is_fast_eat: bool,
    pub eat_hp: f32,
    pub eat_hunger: f32,
    pub eat_sanity: f32,
    pub healer_hp: f32,
    pub is_equippable: bool,
    pub equip_slot: EquipSlotKind,
    pub weapon_dmg: f32,
    pub weapon_range: f32,
    pub armor_absorb: f32,
    pub speed_mult: f32,
    /// Bitmask of tool actions: bit0=`CHOP`, bit1=`MINE`, bit2=`DIG`, bit3=`HAMMER`, bit4=`NET`.
    pub tool_mask: u8,
    pub light_active: bool,
    pub light_radius: f32,
    pub fuel_type: FuelTypeKind,
    pub fuel_value: f32,
    pub accepts_fuel_type: FuelTypeKind,
    /// Exact DST `FUELTYPE` string tag carried by this item (`<V>_fuel`, e.g. `"BURNABLE"`,
    /// `"CHEMICAL"`, `"CAVE"`, `"NIGHTMARE"`, `"WORMLIGHT"`) for lossless `ADDFUEL` matching (`F-018`).
    pub fuel_tag: Option<String>,
    /// All exact DST `FUELTYPE` tags accepted by this item (`<V>_fueled`, including secondary
    /// fuel types) for lossless `ADDFUEL` matching (`F-018`).
    pub accepts_fuel_tags: Vec<String>,
    /// `true` iff DST `inst:GetIsWet()` is true (selects `ADDWETFUEL` over `ADDFUEL`, `F-018`).
    pub is_wet_fuel: bool,
    /// `true` iff item carries `"cannotdrop"` tag (`inv_drop_mask = 0`, `F-008`).
    pub cannot_drop: bool,
    /// `true` iff equipped item returns `equippable:ShouldPreventUnequipping() == true` (`F-008`).
    pub prevent_unequipping: bool,
    /// `true` iff stowed item fails `equippable:IsRestricted(ThePlayer)` (`restrictedtag`, `F-008`).
    pub equip_restricted: bool,
    /// `true` if item carries DST's `"nightvision"` tag (e.g. `molehat`, `inv_obs` idx `31`).
    pub has_nightvision: bool,
    /// `true` if item has DST `components.repairer` (`INV_APPLY_INV`/`INV_APPLY_WORLD` `REPAIR`, `F-016`).
    #[serde(default)]
    pub can_repair: bool,
    /// Exact Build `768999` replicated source repair tags (`work_<m>`, `health_<m>`, `freshen_<m>`,
    /// `finiteuses_<m>`, per `components/repairer.lua:11-21` & `componentactions.lua:1697-1707`, `F-016`).
    #[serde(default)]
    pub repair_source_tags: Vec<String>,
    /// `true` if item has DST `components.repairable` (`INV_APPLY_INV` `REPAIR` destination, `F-016`).
    #[serde(default)]
    pub is_repairable: bool,
    /// Exact compatible source repair tags accepted by this target (`<mode>_<material>`, derived
    /// strictly from replicated `repairable_<m>` + mode tags per `componentactions.lua:1697-1707`, `F-016`).
    #[serde(default)]
    pub repair_target_tags: Vec<String>,
    /// `true` if item has DST `components.sewing` (`INV_APPLY_INV`/`INV_APPLY_WORLD` `SEW`, `F-016`).
    #[serde(default)]
    pub can_sew: bool,
    /// `true` if item carries `"needssewing"` tag (`INV_APPLY_INV` `SEW` destination, `F-016`).
    #[serde(default)]
    pub is_sewable: bool,
    /// `true` if item has DST `components.cookable` (`INV_APPLY_WORLD` `COOK`, `F-016`).
    #[serde(default)]
    pub can_cook_item: bool,
    /// `true` if item has DST `components.deployable` (`INV_APPLY_WORLD` `DEPLOY`, `F-016`).
    #[serde(default)]
    pub can_deploy: bool,
    /// `true` if item carries `"torch"`, `"special_action_toss"`, `complexprojectile`, and is not `"fueldepleted"`.
    #[serde(default)]
    pub can_toss_torch: bool,
    /// Client-resolved passable landing `(x, z)` for `INV_USE(0)` `TOSS` (`RightClick` RPC).
    #[serde(default)]
    pub toss_target: Option<[f32; 2]>,
    /// Instant equipment action for `INV_EQUIP` (`"EQUIP"` or `"UNEQUIP"`).
    pub equip_action: Option<String>,
    /// Buffered inventory action for `INV_USE` (`"EAT"`, `"HEAL"`, `"PLAY"`, `"READ"`,
    /// `"CASTSPELL"`, `"TURNON"`, `"TURNOFF"`, `"TOSS"`).
    pub use_action: Option<String>,
}

impl ClientInvSlot {
    /// Returns the exact Build 768999 fuel action (`"ADDFUEL"` or `"ADDWETFUEL"`) when this item's
    /// exact `fuel_tag` matches one of `target_accepts_tags` (`F-018`). Never uses lossy
    /// `FuelTypeKind` categories when exact tags are present.
    pub fn fuel_action_for_tags(&self, target_accepts_tags: &[String]) -> Option<&'static str> {
        let ftag = self.fuel_tag.as_deref()?.trim();
        if ftag.is_empty() {
            return None;
        }
        if target_accepts_tags
            .iter()
            .any(|t| t.trim().eq_ignore_ascii_case(ftag))
        {
            Some(if self.is_wet_fuel {
                "ADDWETFUEL"
            } else {
                "ADDFUEL"
            })
        } else {
            None
        }
    }

    /// Returns `true` iff this item can legally repair a target advertising `target_repair_tags`
    /// under Build `768999` `componentactions.lua:1697-1707` — requiring BOTH canonical
    /// 4-mode × 18-material `<mode>_<material>` tag membership (`is_canonical_repair_tag`, `F-058`)
    /// AND exact intersection (`F-016`).
    pub fn can_repair_target_tags(&self, target_repair_tags: &[String]) -> bool {
        self.can_repair
            && self
                .repair_source_tags
                .iter()
                .any(|src_t| is_canonical_repair_tag(src_t) && target_repair_tags.contains(src_t))
    }
}

/// Strictly client-observable replicated world entity (`0..32`, 2-tier priority sorted).
///
/// **Anti-Cheat:** Contains ZERO hidden mob HP, combat cooldowns, unreplicated ground `fuel_pct`,
/// StateGraph timers, or Brain state. `is_aggroed` comes strictly from replicated
/// `replica.combat:GetTarget() == ThePlayer` (`combat._target` net_entity), and
/// `accepts_fuel_type` comes strictly from replicated `<FUELTYPE>_fueled` tags.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ClientEntitySnap {
    pub guid: Guid,
    pub prefab: String,
    pub prefab_hash: u32,
    pub anim: String,
    pub anim_hash: u32,
    pub anim_frame: u32,
    pub x: f32,
    pub z: f32,
    pub vx: f32,
    pub vz: f32,
    pub rot_deg: f32,
    pub phys_radius: f32,
    pub moving: bool,
    pub attacking: bool,
    pub is_dead_or_corpse: bool,
    pub is_hostile: bool,
    /// Client-replicated `replica.combat:GetTarget() == ThePlayer` (`ent_obs` idx `14`).
    pub is_aggroed: bool,
    pub has_combat: bool,
    pub is_monster: bool,
    pub is_epic: bool,
    pub is_character_or_player: bool,
    pub is_inventoryitem: bool,
    pub is_pickable: bool,
    pub is_workable: bool,
    pub is_structure: bool,
    pub is_container: bool,
    pub is_cooker_or_fire: bool,
    /// Normalized `<FUELTYPE>_fueled` tag classification strictly for `ent_obs[25]` (ZERO ground `fuel_pct`!).
    pub accepts_fuel_type: FuelTypeKind,
    /// Exact replicated `<FUELTYPE>_fueled` tags on this entity (including secondary fuel types)
    /// for lossless `INV_APPLY_WORLD` `ADDFUEL`/`ADDWETFUEL` legality (`F-018`).
    pub accepts_fuel_tags: Vec<String>,
    /// Exact compatible source repair tags (`<mode>_<material>`) accepted by this world entity
    /// under Build `768999` `componentactions.lua:1697-1707` (`F-016`).
    #[serde(default)]
    pub repair_target_tags: Vec<String>,
    /// `true` iff this world entity carries `"needssewing"` (`INV_APPLY_WORLD` `SEW`, `F-016`).
    #[serde(default)]
    pub is_sewable: bool,
    pub light_radius: f32,
    /// Client-observable hazard/web/AoE radius (`5.0u` tier-1 web/den, `9.0u` tier-2/3 den,
    /// hazard AoE when known, else `phys_radius`; `ent_obs` idx `27`).
    pub effect_radius: f32,
    pub is_obstacle: bool,
    pub is_hazard_or_web: bool,
    /// Native DST `ACTIONS.*` identifier for `WORLD_PRIMARY` (`LeftClick`).
    pub primary_action: Option<String>,
    pub primary_kind: PrimaryActionKind,
    /// Native DST `ACTIONS.*` identifier for `WORLD_SECONDARY` (`RightClick`; `None` if identical
    /// to `primary_action`).
    pub secondary_action: Option<String>,
    /// `true` iff the external planner designated this entity as a `TargetMobs` kill target (`ent_obs` idx `32`).
    #[serde(default)]
    pub is_designated_target: bool,
}

/// Dynamic recipe entry from `AllRecipes` + `ThePlayer.components.builder` (`0..24`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ClientRecipeSnap {
    pub name: String,
    pub name_hash: u32,
    pub can_build: bool,
    pub knows_recipe: bool,
    pub num_ingredients: u8,
    pub is_light_or_fire: bool,
    pub is_tool_or_weapon: bool,
    pub is_armor: bool,
    pub is_structure_or_survival: bool,
}

/// Strictly client-observable local survivor state.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ClientPlayerSnap {
    pub guid: Guid,
    pub x: f32,
    pub z: f32,
    pub vx: f32,
    pub vz: f32,
    pub rot_deg: f32,
    pub hp: f32,
    pub hp_max: f32,
    pub hunger: f32,
    pub hunger_max: f32,
    pub sanity: f32,
    pub sanity_max: f32,
    pub wet_pct: f32,
    pub temperature: f32,
    pub alive: bool,
    pub is_ghost: bool,
    pub moving: bool,
    pub busy: bool,
    pub attacking: bool,
    pub electrocuted: bool,
    pub frozen: bool,
    pub on_web: bool,
    pub on_road: bool,
    pub fire_dmg: bool,
    pub has_active_item: bool,
    pub free_main_slots: u8,
    pub free_overflow_slots: u8,
    pub has_overflow_container: bool,
    pub in_light: bool,
    pub light_val: f32,
    pub vis_radius: f32,
    pub darkness_ticks: u32,
    /// `true` when survivor or equipped head gear carries `"nightvision"` (`molehat`, `self_obs` idx `29`).
    pub has_nightvision: bool,
    /// `true` when survivor is blinded by squid ink (`components.inkable.inked`, `simutil.lua:544`, `F-004`).
    pub inked: bool,
    /// `true` when survivor is inside sandstorm/moonstorm/miasma without storm-vision goggles
    /// (`simutil.lua:547-549`, restricts vision to `dist_sq < SANDSTORM_VISION_RANGE_SQ = 25.0`, `F-004`).
    pub in_storm_without_vision: bool,
    /// `true` when survivor is mounted (`replica.rider:IsRiding()`, `componentactions.lua:1690,1719`, `F-060`).
    #[serde(default)]
    pub is_riding: bool,
    /// `true` when survivor is carrying a heavy body item (`replica.inventory:IsHeavyLifting()`, `componentactions.lua:1694`, `F-060`).
    #[serde(default)]
    pub is_heavy_lifting: bool,
    /// `true` when Wilson's Torch Toss skill (`wilson_torch_7`) is active (`self_obs[50]`).
    #[serde(default)]
    pub has_torch_toss: bool,
    /// Planner task mode & optional `(x, z)` waypoint (`self_obs[41..49]`).
    pub task: TaskConditioning,
}

impl Default for ClientPlayerSnap {
    fn default() -> Self {
        Self {
            guid: Guid(0),
            x: 0.0,
            z: 0.0,
            vx: 0.0,
            vz: 0.0,
            rot_deg: 0.0,
            hp: 150.0,
            hp_max: 150.0,
            hunger: 150.0,
            hunger_max: 150.0,
            sanity: 200.0,
            sanity_max: 200.0,
            wet_pct: 0.0,
            temperature: 25.0,
            alive: true,
            is_ghost: false,
            moving: false,
            busy: false,
            attacking: false,
            electrocuted: false,
            frozen: false,
            on_web: false,
            on_road: false,
            fire_dmg: false,
            has_active_item: false,
            free_main_slots: 15,
            free_overflow_slots: 0,
            has_overflow_container: false,
            in_light: true,
            light_val: 1.0,
            vis_radius: 20.0,
            darkness_ticks: 0,
            has_nightvision: false,
            inked: false,
            in_storm_without_vision: false,
            is_riding: false,
            is_heavy_lifting: false,
            has_torch_toss: false,
            task: TaskConditioning::default(),
        }
    }
}

/// Replicated world clock, season, weather, shard, and 20u directional 8-ray sensors.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ClientWorldEnv {
    pub is_day: bool,
    pub is_dusk: bool,
    pub is_night: bool,
    pub time_in_phase: f32,
    pub cycles: u32,
    pub is_caves: bool,
    /// `0=autumn, 1=winter, 2=spring, 3=summer`.
    pub season_index: u8,
    pub is_raining: bool,
    /// 8-ray solid/terrain clearance distances (`0°, 45°, ..., 315°`) in world units (`0..=20.0u`).
    pub clr8: [f32; 8],
    /// 8-ray distance-weighted lit fraction along `1..=20u` (`w_s = 1/(1+0.1*s)`), strictly `[0, 1]`.
    pub light8: [f32; 8],
    /// 8-ray normalized clearance `0..20u / 20.0` to `GroundCreep` or visible `is_hazard_or_web`
    /// `effect_radius`, strictly `[0, 1]`.
    pub web8: [f32; 8],
}

impl Default for ClientWorldEnv {
    fn default() -> Self {
        Self {
            is_day: true,
            is_dusk: false,
            is_night: false,
            time_in_phase: 0.0,
            cycles: 0,
            is_caves: false,
            season_index: 0,
            is_raining: false,
            clr8: [NATIVE_V1_RAY_RANGE; 8],
            light8: [1.0; 8],
            web8: [1.0; 8],
        }
    }
}

/// Client-observable revealed minimap tile (`MapExplorer::is_tile_seeable == true` ONLY).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClientRevealedTile {
    pub tx: u16,
    pub ty: u16,
    pub tile: u16,
    pub passable: bool,
    pub road: bool,
}

/// Client-observable witnessed POI strictly inside a revealed minimap tile.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClientWitnessedPoi {
    pub tx: u16,
    pub ty: u16,
    pub prefab: String,
}

/// Solid obstacle capsule `(x, z, radius)` used strictly for local 8-ray clearance.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LocalObstacle {
    pub x: f32,
    pub z: f32,
    pub radius: f32,
}

/// Legal action masks and native `ACTIONS.*` dispatch tables for `dst_native_v1` (v1.0 Final, 9 verbs).
#[derive(Clone, Debug)]
pub struct NativeActionMasks {
    pub move_mask: [u8; NATIVE_V1_MOVE_ACTIONS],
    pub verb_mask: [u8; NATIVE_V1_VERB_ACTIONS],
    pub world_primary_mask: [u8; NATIVE_V1_MAX_ENT_SLOTS],
    pub world_secondary_mask: [u8; NATIVE_V1_MAX_ENT_SLOTS],
    pub inv_equip_mask: [u8; NATIVE_V1_MAX_INV_SLOTS],
    pub inv_equip_actions: [Option<String>; NATIVE_V1_MAX_INV_SLOTS],
    pub inv_use_mask: [u8; NATIVE_V1_MAX_INV_SLOTS],
    pub inv_use_actions: [Option<String>; NATIVE_V1_MAX_INV_SLOTS],
    pub inv_drop_mask: [u8; NATIVE_V1_MAX_INV_SLOTS],
    /// Flattened `32 × 32` row-major mask indexed by `src_inv * 32 + dst_inv`.
    pub inv_apply_inv_mask: [u8; NATIVE_V1_MAX_INV_SLOTS * NATIVE_V1_MAX_INV_SLOTS],
    /// Flattened `32 × 32` row-major mask indexed by `src_inv * 32 + dst_ent`.
    pub inv_apply_world_mask: [u8; NATIVE_V1_MAX_INV_SLOTS * NATIVE_V1_MAX_ENT_SLOTS],
    pub craft_mask: [u8; NATIVE_V1_MAX_REC_SLOTS],
    /// Native DST `ACTIONS.*` identifier for each legal `(src_inv, dst_inv)` pair.
    pub inv_apply_inv_actions: HashMap<(u8, u8), String>,
    /// Native DST `ACTIONS.*` identifier for each legal `(src_inv, dst_ent)` pair.
    pub inv_apply_world_actions: HashMap<(u8, u8), String>,
}

impl Default for NativeActionMasks {
    fn default() -> Self {
        let mut verb_mask = [0u8; NATIVE_V1_VERB_ACTIONS];
        verb_mask[0] = 1; // NativeVerb::None is always legal.
        Self {
            move_mask: [1u8; NATIVE_V1_MOVE_ACTIONS],
            verb_mask,
            world_primary_mask: [0u8; NATIVE_V1_MAX_ENT_SLOTS],
            world_secondary_mask: [0u8; NATIVE_V1_MAX_ENT_SLOTS],
            inv_equip_mask: [0u8; NATIVE_V1_MAX_INV_SLOTS],
            inv_equip_actions: std::array::from_fn(|_| None),
            inv_use_mask: [0u8; NATIVE_V1_MAX_INV_SLOTS],
            inv_use_actions: std::array::from_fn(|_| None),
            inv_drop_mask: [0u8; NATIVE_V1_MAX_INV_SLOTS],
            inv_apply_inv_mask: [0u8; NATIVE_V1_MAX_INV_SLOTS * NATIVE_V1_MAX_INV_SLOTS],
            inv_apply_world_mask: [0u8; NATIVE_V1_MAX_INV_SLOTS * NATIVE_V1_MAX_ENT_SLOTS],
            craft_mask: [0u8; NATIVE_V1_MAX_REC_SLOTS],
            inv_apply_inv_actions: HashMap::new(),
            inv_apply_world_actions: HashMap::new(),
        }
    }
}

impl NativeActionMasks {
    /// Enforces the canonical Build 768999 player-state action mask contract (`F-008`):
    /// - Dead (`!alive && !is_ghost`): only `move_mask[0]=1` (`STOP`) and `verb_mask[0]=1` (`NONE`);
    ///   all other move/verb/slot bits cleared to `0`.
    /// - Ghost (`is_ghost`): movement allowed unless `frozen || electrocuted`; all verbs `1..=8`
    ///   and slot/pair masks cleared to `0`.
    /// - `frozen || electrocuted`: only `move_mask[0]=1` (`STOP`); all verbs `1..=8` cleared to `0`.
    /// - `busy`: movement allowed unless dead/frozen/electrocuted; all verbs `1..=8` and slot/pair
    ///   masks cleared to `0`.
    pub fn apply_player_state_gates(&mut self, player: &ClientPlayerSnap) {
        let can_move = (player.alive || player.is_ghost) && !player.frozen && !player.electrocuted;
        if can_move {
            self.move_mask = [1u8; NATIVE_V1_MOVE_ACTIONS];
        } else {
            self.move_mask = [0u8; NATIVE_V1_MOVE_ACTIONS];
            self.move_mask[0] = 1;
        }

        let can_act =
            player.alive && !player.is_ghost && !player.busy && !player.frozen && !player.electrocuted;
        if !can_act {
            self.world_primary_mask = [0u8; NATIVE_V1_MAX_ENT_SLOTS];
            self.world_secondary_mask = [0u8; NATIVE_V1_MAX_ENT_SLOTS];
            self.inv_equip_mask = [0u8; NATIVE_V1_MAX_INV_SLOTS];
            self.inv_equip_actions = std::array::from_fn(|_| None);
            self.inv_use_mask = [0u8; NATIVE_V1_MAX_INV_SLOTS];
            self.inv_use_actions = std::array::from_fn(|_| None);
            self.inv_drop_mask = [0u8; NATIVE_V1_MAX_INV_SLOTS];
            self.inv_apply_inv_mask = [0u8; NATIVE_V1_MAX_INV_SLOTS * NATIVE_V1_MAX_INV_SLOTS];
            self.inv_apply_inv_actions.clear();
            self.inv_apply_world_mask = [0u8; NATIVE_V1_MAX_INV_SLOTS * NATIVE_V1_MAX_ENT_SLOTS];
            self.inv_apply_world_actions.clear();
            self.craft_mask = [0u8; NATIVE_V1_MAX_REC_SLOTS];
        }
    }

    /// Recomputes `verb_mask[0..9]` directly from the per-slot masks and guarantees `move_mask[0] = 1`
    /// and `verb_mask[0] = 1` with every byte strictly normalized to `0` or `1`.
    pub fn recompute_verb_mask(&mut self) {
        for m in &mut self.move_mask {
            *m = u8::from(*m != 0);
        }
        self.move_mask[0] = 1;

        for m in &mut self.world_primary_mask {
            *m = u8::from(*m != 0);
        }
        for m in &mut self.world_secondary_mask {
            *m = u8::from(*m != 0);
        }
        for m in &mut self.inv_equip_mask {
            *m = u8::from(*m != 0);
        }
        for m in &mut self.inv_use_mask {
            *m = u8::from(*m != 0);
        }
        for m in &mut self.inv_drop_mask {
            *m = u8::from(*m != 0);
        }
        for m in &mut self.inv_apply_inv_mask {
            *m = u8::from(*m != 0);
        }
        for m in &mut self.inv_apply_world_mask {
            *m = u8::from(*m != 0);
        }
        for m in &mut self.craft_mask {
            *m = u8::from(*m != 0);
        }

        self.verb_mask = [
            1,
            u8::from(self.world_primary_mask.iter().any(|&v| v != 0)),
            u8::from(self.world_secondary_mask.iter().any(|&v| v != 0)),
            u8::from(self.inv_equip_mask.iter().any(|&v| v != 0)),
            u8::from(self.inv_use_mask.iter().any(|&v| v != 0)),
            u8::from(self.inv_drop_mask.iter().any(|&v| v != 0)),
            u8::from(self.inv_apply_inv_mask.iter().any(|&v| v != 0)),
            u8::from(self.inv_apply_world_mask.iter().any(|&v| v != 0)),
            u8::from(self.craft_mask.iter().any(|&v| v != 0)),
        ];
    }
}

/// Complete client-equivalent observation frame with zero hidden server state.
#[derive(Clone, Debug)]
pub struct ZeroCheatView {
    pub tick: u64,
    pub player: ClientPlayerSnap,
    pub env: ClientWorldEnv,
    /// Fixed-layout 32 inventory slots (`0=hands, 1=head, 2=body, 3..18=main 1..=15, 18..32=overflow 1..=14`).
    pub inv: Vec<Option<ClientInvSlot>>,
    /// 2-tier priority-sorted up to 32 strictly client-visible replicated entities.
    pub entities: Vec<ClientEntitySnap>,
    /// Up to 24 dynamic recipes from `AllRecipes`/`builder` (buildable-first).
    pub recipes: Vec<ClientRecipeSnap>,
    pub masks: NativeActionMasks,
    pub revealed_tiles: Vec<ClientRevealedTile>,
    pub witnessed_pois: Vec<ClientWitnessedPoi>,
    pub local_obstacles: Vec<LocalObstacle>,
}

impl Default for ZeroCheatView {
    fn default() -> Self {
        Self {
            tick: 0,
            player: ClientPlayerSnap::default(),
            env: ClientWorldEnv::default(),
            inv: vec![None; NATIVE_V1_MAX_INV_SLOTS],
            entities: Vec::new(),
            recipes: Vec::new(),
            masks: NativeActionMasks::default(),
            revealed_tiles: Vec::new(),
            witnessed_pois: Vec::new(),
            local_obstacles: Vec::new(),
        }
    }
}

/// Owned encoded `dst_native_v1` flat buffers ready for neural policies or `SimPool` C-ABI.
#[derive(Clone, Debug, PartialEq)]
pub struct NativeV1Encoded {
    pub obs: Vec<f32>,
    pub ids: Vec<u32>,
    pub masks: Vec<u8>,
}

/// Candidate selection metadata for [`ZeroCheatView::select_entity_slots`] (strictly client-replicated
/// selection tags — NEVER actor tensor features!).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EntitySelectMeta {
    /// Client-replicated `"charge_barrier"` tag (e.g. `pillar_ruins`, `ruins_cavein_obstacle`).
    pub is_charge_barrier: bool,
    /// Client-replicated `"_inventoryitem"` tag (true even for non-pickupable airborne falling debris).
    pub has_inventoryitem_tag: bool,
}

#[inline]
fn sanitize_f32(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

#[inline]
fn bool_f32(b: bool) -> f32 {
    if b { 1.0 } else { 0.0 }
}

impl ZeroCheatView {
    /// Engine-native 2-tier entity priority classifier (ZERO prefab whitelists!).
    ///
    /// - **Tier 0**: combat actors, hostiles, aggroed threats, monsters, epics, active lights,
    ///   hazards/webs, pickupable items, fuel-accepting entities, and cookers/fires.
    /// - **Tier 1**: all remaining client-visible entities (ferns, trees, rocks, saplings, etc.).
    #[inline]
    pub fn entity_priority_tier(ent: &ClientEntitySnap) -> u8 {
        if ent.is_designated_target
            || ent.has_combat
            || ent.is_hostile
            || ent.is_aggroed
            || ent.is_monster
            || ent.is_epic
            || ent.light_radius > 0.0
            || ent.is_hazard_or_web
            || ent.is_inventoryitem
            || ent.accepts_fuel_type != FuelTypeKind::None
            || !ent.accepts_fuel_tags.is_empty()
            || ent.is_cooker_or_fire
        {
            0
        } else {
            1
        }
    }

    /// Deterministic overflow-correction entity slot selector (`<= 32` slots, ZERO prefab whitelists).
    ///
    /// Expects `sorted_candidates` to already be ordered by each backend's exact
    /// `(tier, dist_key, guid)` comparator, and `inspect(cand)` to return `(snap, EntitySelectMeta)`
    /// containing strictly client-replicated candidate selection metadata (never actor tensor
    /// features).
    ///
    /// - If `sorted_candidates.len() <= 32`, returns `0..len` (bit-identical to legacy).
    /// - If no eligible outsider at index `>= 32` needs rescue (or no legal victim exists in `0..32`),
    ///   returns `0..32` untouched (bit-identical to legacy).
    /// - Otherwise applies the strict monotonic precedence hierarchy:
    ///   1. **Protected baseline precedence:** `is_non_barrier_protected` entities in `0..32`
    ///      (live designated targets, live epics, live combatants/hostiles/aggroed/monsters,
    ///      active hazards/webs, active lights) are NEVER evicted.
    ///   2. **Higher-priority rescue (`out_designated`, then `out_epic`):** Evicts baseline victims
    ///      in strict order:
    ///      - Pass 1: duplicate landed non-hazardous non-light pickupables (grouped by `prefab_hash`,
    ///        retaining each prefab's nearest representative and evicting duplicates farthest-first).
    ///      - Pass 2a: farthest remaining unique landed non-hazardous non-light pickupables.
    ///      - Pass 2b: farthest unprotected Tier-1 decorative filler (excluding `_inventoryitem`-tagged
    ///        airborne debris, walls/obstacles/structures/containers/lights/mobs/barriers).
    ///      - Excess rebalanceable baseline `charge_barrier`s ONLY while total selected barriers
    ///        exceed `CB_TOTAL_BUDGET` (`8`), popping from whichever barrier category currently exceeds
    ///        its target/reservation (or farthest overall if both exceed, falling back to the farthest
    ///        rebalanceable barrier if the over-target category contains only protected barriers) so
    ///        total barriers drop toward `8` rather than starving a live designated target or live epic.
    ///   3. **Active hazards (`out_hazard_only`):** Pass 1 duplicate landed pickups only (never evicts
    ///      unique pickups, Tier-1 filler, or baseline barriers).
    ///   4. **`charge_barrier` 4+4 rescue & rebalancing:**
    ///      - **Net expansion ceiling (`CB_TOTAL_BUDGET = 8`):** Evicting Pass 1/Pass 2 pickups or
    ///        fillers to add net new `charge_barrier` slots happens ONLY while `cur_est + cur_trans < 8`
    ///        (`4` established `phys_radius >= 1.5` + `4` transient `phys_radius < 1.5`, unused capacity
    ///        transferable between them up to `8` total).
    ///      - **Legacy baseline preservation (`>= 8` baseline barriers):** Baseline `charge_barrier`
    ///        entities above `8` are NEVER evicted merely to admit ordinary non-rescue outsiders
    ///        (e.g., ferns). When baseline already has `>= 8` barriers and is imbalanced across
    ///        established vs transient, deficit barrier outsiders swap 1-for-1 against farthest
    ///        rebalanceable barriers in the overrepresented category (without ever dropping the
    ///        overrepresented category below its target `trans_target`/`est_target`, and never
    ///        increasing total barriers above `max(8, initial_barriers_after_higher_priority_rescues)`).
    /// - Returns chosen candidate indices sorted strictly ascending so `(tier, dist_key, guid)` order
    ///   and per-entity auxiliary metadata stay 1:1 aligned.
    pub fn select_entity_slots<T>(
        sorted_candidates: &[T],
        mut inspect: impl FnMut(&T) -> (&ClientEntitySnap, EntitySelectMeta),
    ) -> Vec<usize> {
        const MAX_SLOTS: usize = NATIVE_V1_MAX_ENT_SLOTS;
        const CB_TOTAL_BUDGET: usize = 8;
        const CB_ESTABLISHED_RESERVE: usize = 4;
        const CB_TRANSIENT_RESERVE: usize = 4;
        const CB_ESTABLISHED_MIN_RADIUS: f32 = 1.5;

        let n = sorted_candidates.len();
        if n <= MAX_SLOTS {
            return (0..n).collect();
        }

        let is_live_designated =
            |s: &ClientEntitySnap| s.is_designated_target && !s.is_dead_or_corpse;
        let is_live_epic = |s: &ClientEntitySnap| s.is_epic && !s.is_dead_or_corpse;
        let is_non_barrier_protected = |s: &ClientEntitySnap| {
            is_live_designated(s)
                || is_live_epic(s)
                || (!s.is_dead_or_corpse
                    && (s.has_combat || s.is_hostile || s.is_aggroed || s.is_monster))
                || s.is_hazard_or_web
                || s.light_radius > 0.0
        };
        let is_protected = |s: &ClientEntitySnap, m: EntitySelectMeta| {
            is_non_barrier_protected(s) || m.is_charge_barrier
        };
        let is_rebalanceable_barrier = |s: &ClientEntitySnap, m: EntitySelectMeta| {
            m.is_charge_barrier && !is_non_barrier_protected(s)
        };
        let is_evictable_pickup = |s: &ClientEntitySnap, m: EntitySelectMeta| {
            s.is_inventoryitem
                && !s.is_hazard_or_web
                && s.light_radius <= 0.0
                && !s.is_designated_target
                && !s.has_combat
                && !m.is_charge_barrier
                && !is_protected(s, m)
        };
        let is_tier1_filler = |s: &ClientEntitySnap, m: EntitySelectMeta| {
            Self::entity_priority_tier(s) == 1
                && !is_protected(s, m)
                && !m.has_inventoryitem_tag
                && !s.is_inventoryitem
                && !s.is_obstacle
                && !s.is_structure
                && !s.is_container
                && !s.has_combat
                && !s.is_hostile
                && !s.is_monster
                && !s.is_epic
                && !s.is_character_or_player
        };
        let compute_barrier_targets =
            |cur_est: usize, cur_trans: usize, rem_est: usize, rem_trans: usize| {
                let total_est = cur_est + rem_est;
                let total_trans = cur_trans + rem_trans;
                let base_est = total_est.min(CB_ESTABLISHED_RESERVE);
                let base_trans = total_trans.min(CB_TRANSIENT_RESERVE);
                let rem = CB_TOTAL_BUDGET.saturating_sub(base_est + base_trans);
                let est_extra = (total_est - base_est).min(rem);
                let trans_extra = (total_trans - base_trans).min(rem - est_extra);
                (
                    base_est + est_extra,
                    base_trans + trans_extra,
                    base_est,
                    base_trans,
                )
            };

        let meta: Vec<(&ClientEntitySnap, EntitySelectMeta)> =
            sorted_candidates.iter().map(&mut inspect).collect();

        let mut cur_est = 0usize;
        let mut cur_trans = 0usize;
        let mut base_est_rebal_asc: Vec<usize> = Vec::new();
        let mut base_trans_rebal_asc: Vec<usize> = Vec::new();
        for (idx, &(snap, m)) in meta[..MAX_SLOTS].iter().enumerate() {
            if m.is_charge_barrier {
                if snap.phys_radius >= CB_ESTABLISHED_MIN_RADIUS {
                    cur_est += 1;
                    if is_rebalanceable_barrier(snap, m) {
                        base_est_rebal_asc.push(idx);
                    }
                } else {
                    cur_trans += 1;
                    if is_rebalanceable_barrier(snap, m) {
                        base_trans_rebal_asc.push(idx);
                    }
                }
            }
        }

        let mut out_designated: Vec<usize> = Vec::new();
        let mut out_epic: Vec<usize> = Vec::new();
        let mut out_hazard_only: Vec<usize> = Vec::new();
        let mut out_cb_est: Vec<usize> = Vec::new();
        let mut out_cb_trans: Vec<usize> = Vec::new();

        for (idx, &(snap, m)) in meta.iter().enumerate().skip(MAX_SLOTS) {
            if is_live_designated(snap) {
                out_designated.push(idx);
            } else if is_live_epic(snap) {
                out_epic.push(idx);
            } else if m.is_charge_barrier {
                if snap.phys_radius >= CB_ESTABLISHED_MIN_RADIUS {
                    out_cb_est.push(idx);
                } else {
                    out_cb_trans.push(idx);
                }
            } else if snap.is_hazard_or_web {
                out_hazard_only.push(idx);
            }
        }

        let (init_est_target, init_trans_target, init_base_est, init_base_trans) =
            compute_barrier_targets(cur_est, cur_trans, out_cb_est.len(), out_cb_trans.len());
        let needs_est = cur_est < init_est_target && !out_cb_est.is_empty();
        let needs_trans = cur_trans < init_trans_target && !out_cb_trans.is_empty();
        if out_designated.is_empty()
            && out_epic.is_empty()
            && out_hazard_only.is_empty()
            && !needs_est
            && !needs_trans
        {
            return (0..MAX_SLOTS).collect();
        }

        // Gather legal baseline victims from `0..32` in ascending index order so `.pop()` evicts
        // farthest-first (highest index first).
        let mut seen_prefabs: HashSet<u32> = HashSet::with_capacity(MAX_SLOTS);
        let mut pass1_dup_asc: Vec<usize> = Vec::new();
        let mut pass2_pickup_asc: Vec<usize> = Vec::new();
        let mut pass2_filler_asc: Vec<usize> = Vec::new();

        for (idx, &(snap, m)) in meta[..MAX_SLOTS].iter().enumerate() {
            if is_evictable_pickup(snap, m) {
                if seen_prefabs.insert(snap.prefab_hash) {
                    pass2_pickup_asc.push(idx);
                } else {
                    pass1_dup_asc.push(idx);
                }
            } else if is_tier1_filler(snap, m) {
                pass2_filler_asc.push(idx);
            }
        }

        let has_rebal_victim =
            (needs_est && cur_trans > init_base_trans && !base_trans_rebal_asc.is_empty())
                || (needs_trans && cur_est > init_base_est && !base_est_rebal_asc.is_empty());
        let has_excess_barrier_victim = (!out_designated.is_empty() || !out_epic.is_empty())
            && cur_est + cur_trans > CB_TOTAL_BUDGET
            && (!base_est_rebal_asc.is_empty() || !base_trans_rebal_asc.is_empty());
        if pass1_dup_asc.is_empty()
            && pass2_pickup_asc.is_empty()
            && pass2_filler_asc.is_empty()
            && !has_rebal_victim
            && !has_excess_barrier_victim
        {
            return (0..MAX_SLOTS).collect();
        }

        let pop_excess_barrier = |cur_est: &mut usize,
                                  cur_trans: &mut usize,
                                  base_est_rebal_asc: &mut Vec<usize>,
                                  base_trans_rebal_asc: &mut Vec<usize>|
         -> Option<usize> {
            if *cur_est + *cur_trans <= CB_TOTAL_BUDGET {
                return None;
            }
            let (est_t, trans_t, _, _) =
                compute_barrier_targets(*cur_est, *cur_trans, out_cb_est.len(), out_cb_trans.len());
            let est_over = *cur_est > est_t && !base_est_rebal_asc.is_empty();
            let trans_over = *cur_trans > trans_t && !base_trans_rebal_asc.is_empty();
            let pop_est = match (est_over, trans_over) {
                (true, true) => {
                    base_est_rebal_asc.last().copied() >= base_trans_rebal_asc.last().copied()
                }
                (true, false) => true,
                (false, true) => false,
                (false, false) => match (base_est_rebal_asc.last(), base_trans_rebal_asc.last()) {
                    (Some(&e), Some(&t)) => e >= t,
                    (Some(_), None) => true,
                    (None, Some(_)) => false,
                    (None, None) => return None,
                },
            };
            if pop_est {
                let v = base_est_rebal_asc.pop()?;
                *cur_est -= 1;
                Some(v)
            } else {
                let v = base_trans_rebal_asc.pop()?;
                *cur_trans -= 1;
                Some(v)
            }
        };

        let mut evicted = [false; MAX_SLOTS];
        let mut chosen_outsiders: Vec<usize> = Vec::new();

        // 1. Live designated targets (Pass 1 -> Pass 2 pickup -> Pass 2 filler -> excess >8 barrier).
        for idx in out_designated {
            let Some(v) = pass1_dup_asc
                .pop()
                .or_else(|| pass2_pickup_asc.pop())
                .or_else(|| pass2_filler_asc.pop())
                .or_else(|| {
                    pop_excess_barrier(
                        &mut cur_est,
                        &mut cur_trans,
                        &mut base_est_rebal_asc,
                        &mut base_trans_rebal_asc,
                    )
                })
            else {
                break;
            };
            debug_assert!(!evicted[v]);
            evicted[v] = true;
            chosen_outsiders.push(idx);
            let (snap, m) = meta[idx];
            if m.is_charge_barrier {
                if snap.phys_radius >= CB_ESTABLISHED_MIN_RADIUS {
                    cur_est += 1;
                } else {
                    cur_trans += 1;
                }
            }
        }

        // 2. Live epics (Pass 1 -> Pass 2 pickup -> Pass 2 filler -> excess >8 barrier).
        for idx in out_epic {
            let Some(v) = pass1_dup_asc
                .pop()
                .or_else(|| pass2_pickup_asc.pop())
                .or_else(|| pass2_filler_asc.pop())
                .or_else(|| {
                    pop_excess_barrier(
                        &mut cur_est,
                        &mut cur_trans,
                        &mut base_est_rebal_asc,
                        &mut base_trans_rebal_asc,
                    )
                })
            else {
                break;
            };
            debug_assert!(!evicted[v]);
            evicted[v] = true;
            chosen_outsiders.push(idx);
            let (snap, m) = meta[idx];
            if m.is_charge_barrier {
                if snap.phys_radius >= CB_ESTABLISHED_MIN_RADIUS {
                    cur_est += 1;
                } else {
                    cur_trans += 1;
                }
            }
        }

        // 3. Active hazards (Pass 1 duplicate landed pickups only — never evicts unique items/filler).
        for idx in out_hazard_only {
            let Some(v) = pass1_dup_asc.pop() else {
                break;
            };
            debug_assert!(!evicted[v]);
            evicted[v] = true;
            chosen_outsiders.push(idx);
        }

        // 4. Native `charge_barrier` 4+4 reservation & rebalancing (up to 8 total: 4 established +
        //    4 transient, unused capacity transferable between them up to 8 total; imbalanced
        //    baseline prefixes swap farthest overrepresented barriers without ever dropping
        //    either category below its target).
        let (est_target, trans_target, base_est, base_trans) =
            compute_barrier_targets(cur_est, cur_trans, out_cb_est.len(), out_cb_trans.len());
        let mut ei = 0usize;
        let mut ti = 0usize;
        loop {
            let need_est_res = cur_est < base_est && ei < out_cb_est.len();
            let need_trans_res = cur_trans < base_trans && ti < out_cb_trans.len();
            let pick_est = match (need_est_res, need_trans_res) {
                (true, true) => {
                    cur_est < cur_trans
                        || (cur_est == cur_trans && out_cb_est[ei] < out_cb_trans[ti])
                }
                (true, false) => true,
                (false, true) => false,
                (false, false) => {
                    let need_est_extra = cur_est < est_target && ei < out_cb_est.len();
                    let need_trans_extra = cur_trans < trans_target && ti < out_cb_trans.len();
                    match (need_est_extra, need_trans_extra) {
                        (true, true) => out_cb_est[ei] < out_cb_trans[ti],
                        (true, false) => true,
                        (false, true) => false,
                        (false, false) => break,
                    }
                }
            };

            let idx = if pick_est {
                let id = out_cb_est[ei];
                ei += 1;
                id
            } else {
                let id = out_cb_trans[ti];
                ti += 1;
                id
            };

            let mut rescued = false;
            if cur_est + cur_trans < CB_TOTAL_BUDGET {
                if let Some(v) = pass1_dup_asc
                    .pop()
                    .or_else(|| pass2_pickup_asc.pop())
                    .or_else(|| pass2_filler_asc.pop())
                {
                    debug_assert!(!evicted[v]);
                    evicted[v] = true;
                    chosen_outsiders.push(idx);
                    if pick_est {
                        cur_est += 1;
                    } else {
                        cur_trans += 1;
                    }
                    rescued = true;
                }
            }
            if !rescued {
                let swapped = if pick_est {
                    let floor = if cur_est + cur_trans >= CB_TOTAL_BUDGET {
                        trans_target
                    } else {
                        base_trans
                    };
                    if cur_trans > floor {
                        base_trans_rebal_asc.pop().map(|v| (v, true))
                    } else {
                        None
                    }
                } else {
                    let floor = if cur_est + cur_trans >= CB_TOTAL_BUDGET {
                        est_target
                    } else {
                        base_est
                    };
                    if cur_est > floor {
                        base_est_rebal_asc.pop().map(|v| (v, false))
                    } else {
                        None
                    }
                };
                if let Some((v, evicted_trans)) = swapped {
                    debug_assert!(!evicted[v]);
                    evicted[v] = true;
                    chosen_outsiders.push(idx);
                    if evicted_trans {
                        cur_trans -= 1;
                        cur_est += 1;
                    } else {
                        cur_est -= 1;
                        cur_trans += 1;
                    }
                } else if pick_est {
                    ei = out_cb_est.len();
                } else {
                    ti = out_cb_trans.len();
                }
            }
        }

        if chosen_outsiders.is_empty() {
            return (0..MAX_SLOTS).collect();
        }

        let mut selected: Vec<usize> = Vec::with_capacity(MAX_SLOTS);
        for (idx, &was_evicted) in evicted.iter().enumerate() {
            if !was_evicted {
                selected.push(idx);
            }
        }
        selected.extend(chosen_outsiders);
        selected.sort_unstable();
        debug_assert_eq!(selected.len(), MAX_SLOTS);
        selected
    }

    /// Computes strict client-equivalent `CanEntitySeePoint` visibility (`F-004`, `F-024`) without
    /// nightvision, ink blindness, or storm restriction.
    ///
    /// Visible iff within [`DEFAULT_ENTITY_OBS_RANGE`] (`34.0u` 3D Euclidean) AND
    /// `lights.get_light_at_point(target_pos) > NATIVE_V1_LIGHT_CUTOFF` (`0.0`, Build `768999`
    /// `TUNING.DARK_CUTOFF = 0`).
    /// **Zero dark proximity exception:** entities at `<= 2.0u` in pitch darkness are NOT visible.
    pub fn can_see_point(lights: &LightWorld, player_pos: Vec3, target_pos: Vec3) -> bool {
        Self::can_see_point_with_vision(lights, player_pos, target_pos, false, false, false)
    }

    /// Computes strict client-equivalent `CanEntitySeePoint` visibility (`F-004`, `F-024`) with
    /// `has_nightvision` (`playervision:HasNightVision()`).
    pub fn can_see_point_with_nv(
        lights: &LightWorld,
        player_pos: Vec3,
        target_pos: Vec3,
        has_nightvision: bool,
    ) -> bool {
        Self::can_see_point_with_vision(
            lights,
            player_pos,
            target_pos,
            has_nightvision,
            false,
            false,
        )
    }

    /// Exact `f64` 3D squared Euclidean distance promoting coordinates to `f64` BEFORE subtraction
    /// (`F-024`: eliminates `f32` rounding divergence at the `34.0u` sphere boundary).
    #[inline]
    pub fn dist_sq_3d_f64(ax: f32, ay: f32, az: f32, bx: f32, by: f32, bz: f32) -> f64 {
        let dx = f64::from(bx) - f64::from(ax);
        let dy = f64::from(by) - f64::from(ay);
        let dz = f64::from(bz) - f64::from(az);
        dx * dx + dy * dy + dz * dz
    }

    /// Exact `f64` horizontal XZ squared Euclidean distance promoting coordinates to `f64` BEFORE
    /// subtraction — matching Build `768999` `EntityScript:GetDistanceSqToPoint`
    /// (`entityscript.lua:1443-1449`, `F-054`).
    #[inline]
    pub fn dist_sq_xz_f64(ax: f32, az: f32, bx: f32, bz: f32) -> f64 {
        let dx = f64::from(bx) - f64::from(ax);
        let dz = f64::from(bz) - f64::from(az);
        dx * dx + dz * dz
    }

    /// Full Build `768999` `simutil.lua:541-549` (`CanEntitySeePoint`) visibility predicate (`F-004`, `F-024`, `F-054`):
    /// - Returns `false` if `inked` (`components.inkable.inked`).
    /// - Outer candidate sphere: [`Self::dist_sq_3d_f64`] `<= DEFAULT_ENTITY_OBS_RANGE^2`
    ///   (`34.0u` 3D Euclidean sphere in `f64`, matching `TheSim:FindEntities`).
    /// - Storm gate (`in_storm_without_vision`): [`Self::dist_sq_xz_f64`] `< SANDSTORM_VISION_RANGE_SQ`
    ///   (`dx^2 + dz^2 < 25.0` in `f64`, matching Build `768999` `GetDistanceSqToPoint`!).
    /// - Otherwise visible iff `has_nightvision` (`playervision:HasNightVision()` — ghosts do NOT
    ///   get dark sight without nightvision!) OR `lights.get_light_at_point(target_pos) > 0.0`.
    pub fn can_see_point_with_vision(
        lights: &LightWorld,
        player_pos: Vec3,
        target_pos: Vec3,
        has_nightvision: bool,
        inked: bool,
        in_storm_without_vision: bool,
    ) -> bool {
        if inked {
            return false;
        }
        let max_r = f64::from(DEFAULT_ENTITY_OBS_RANGE);
        let d2_3d = Self::dist_sq_3d_f64(
            player_pos.x,
            player_pos.y,
            player_pos.z,
            target_pos.x,
            target_pos.y,
            target_pos.z,
        );
        if !d2_3d.is_finite() || d2_3d > max_r * max_r {
            return false;
        }
        if in_storm_without_vision {
            let d2_xz =
                Self::dist_sq_xz_f64(player_pos.x, player_pos.z, target_pos.x, target_pos.z);
            if !d2_xz.is_finite() || d2_xz >= f64::from(SANDSTORM_VISION_RANGE_SQ) {
                return false;
            }
        }
        if has_nightvision {
            return true;
        }
        lights.get_light_at_point(target_pos) > NATIVE_V1_LIGHT_CUTOFF
    }

    /// Convenience wrapper invoking [`Self::can_see_point_with_vision`] directly from `player`
    /// (`F-004`: strictly `player.has_nightvision`, never unconditional `is_ghost`!).
    pub fn can_see_point_for_player(
        lights: &LightWorld,
        player: &ClientPlayerSnap,
        target_pos: Vec3,
    ) -> bool {
        Self::can_see_point_with_vision(
            lights,
            Vec3::new(player.x, 0.0, player.z),
            target_pos,
            player.has_nightvision,
            player.inked,
            player.in_storm_without_vision,
        )
    }

    /// Shared client-observable vision radius (`self_obs[27]`, `F-050`) across bridge, pool & spec:
    /// - `0.0` when `inked`.
    /// - Base radius: `DEFAULT_ENTITY_OBS_RANGE` (`34.0`) if `has_nightvision`, else
    ///   `(light_val.clamp(0.0, 2.0) * 10.0).max(4.0)` if `in_light`, else `0.0`.
    /// - Capped to `SANDSTORM_VISION_RANGE_SQ.sqrt()` (`5.0u`) when `in_storm_without_vision`.
    pub fn compute_vis_radius(
        inked: bool,
        in_storm_without_vision: bool,
        has_nightvision: bool,
        in_light: bool,
        light_val: f32,
    ) -> f32 {
        if inked {
            return 0.0;
        }
        let base = if has_nightvision {
            DEFAULT_ENTITY_OBS_RANGE
        } else if in_light {
            (sanitize_f32(light_val).clamp(0.0, 2.0) * 10.0).max(4.0)
        } else {
            0.0
        };
        if in_storm_without_vision {
            base.min(SANDSTORM_VISION_RANGE_SQ.sqrt())
        } else {
            base
        }
    }

    /// Convenience wrapper computing [`Self::compute_vis_radius`] from `player`.
    pub fn compute_vis_radius_for_player(player: &ClientPlayerSnap) -> f32 {
        Self::compute_vis_radius(
            player.inked,
            player.in_storm_without_vision,
            player.has_nightvision,
            player.in_light,
            player.light_val,
        )
    }

    /// Computes exact 8-ray solid/terrain clearance distances (`0°, 45°, ..., 315°`, 40 half-unit
    /// samples at `0.5, 1.0, ..., 20.0u`) against `WorldMap::is_passable_at_point` and visible
    /// [`LocalObstacle`] capsules with effective hit radius `max(o.radius, 0.5)` (`F-023`).
    /// Ray `k` aligns with `move_dir = k + 1` (`E..SE`).
    pub fn compute_clr8(
        map: &WorldMap,
        px: f32,
        pz: f32,
        obstacles: &[LocalObstacle],
    ) -> [f32; 8] {
        let mut out = [NATIVE_V1_RAY_RANGE; 8];
        let step_ang = std::f32::consts::FRAC_PI_4;
        for (i, slot) in out.iter_mut().enumerate() {
            let ang = (i as f32) * step_ang;
            let ux = ang.cos();
            let uz = ang.sin();
            let mut dist = NATIVE_V1_RAY_RANGE;
            for step in 1..=40 {
                let d = (step as f32) * 0.5;
                let sx = px + ux * d;
                let sz = pz + uz * d;
                if !map.is_passable_at_point(sx, 0.0, sz, false) {
                    dist = (d - 0.5).max(0.0);
                    break;
                }
                let mut blocked = false;
                for o in obstacles {
                    let r = o.radius.max(0.5);
                    let dx = sx - o.x;
                    let dz = sz - o.z;
                    if dx * dx + dz * dz < r * r {
                        blocked = true;
                        break;
                    }
                }
                if blocked {
                    dist = (d - 0.5).max(0.0);
                    break;
                }
            }
            *slot = dist;
        }
        out
    }

    /// Computes 8-ray distance-weighted lit fraction along 20 one-unit samples `s = 1..=20u`
    /// (`w_s = 1 / (1 + 0.1*s)`, `is_lit = !inked && (has_nightvision || light > 0.0)`, `F-004`, `F-023`)
    /// strictly from client-observable `LightWorld` + `has_nightvision`, returning values in `[0, 1]`.
    pub fn compute_light8(
        lights: &LightWorld,
        px: f32,
        pz: f32,
        has_nightvision: bool,
    ) -> [f32; 8] {
        Self::compute_light8_with_vision(lights, px, pz, has_nightvision, false)
    }

    /// Unified `light8` predicate shared across bridge, pool, and spec (`F-004`, `F-023`):
    /// `is_lit(pt) = !inked && (has_nightvision || light_at_point(pt) > 0.0)`.
    pub fn compute_light8_with_vision(
        lights: &LightWorld,
        px: f32,
        pz: f32,
        has_nightvision: bool,
        inked: bool,
    ) -> [f32; 8] {
        if inked {
            return [0.0; 8];
        }
        if has_nightvision {
            return [1.0; 8];
        }
        let mut out = [0.0f32; 8];
        let step_ang = std::f32::consts::FRAC_PI_4;
        for (i, slot) in out.iter_mut().enumerate() {
            let ang = (i as f32) * step_ang;
            let ux = ang.cos();
            let uz = ang.sin();
            let mut lit_w = 0.0f32;
            let mut total_w = 0.0f32;
            for s in 1..=20 {
                let d = s as f32;
                let w = 1.0 / (1.0 + 0.1 * d);
                total_w += w;
                if lights.get_light_at_point(Vec3::new(px + ux * d, 0.0, pz + uz * d))
                    > NATIVE_V1_LIGHT_CUTOFF
                {
                    lit_w += w;
                }
            }
            *slot = if total_w > 0.0 {
                (lit_w / total_w).clamp(0.0, 1.0)
            } else {
                0.0
            };
        }
        out
    }

    /// Convenience wrapper computing [`Self::compute_light8_with_vision`] from `player`
    /// (`F-004`: strictly `player.has_nightvision`, never unconditional `is_ghost`!).
    pub fn compute_light8_for_player(lights: &LightWorld, player: &ClientPlayerSnap) -> [f32; 8] {
        Self::compute_light8_with_vision(
            lights,
            player.x,
            player.z,
            player.has_nightvision,
            player.inked,
        )
    }

    /// Computes 8-ray normalized clearance (`0..=20u / 20.0`, strictly `[0, 1]`, 40 half-unit
    /// samples `0.5..=20.0u`, `F-023`) until `GroundCreep` OR any visible `is_hazard_or_web`
    /// circle `(x, z, effect_radius)`. Returns `[0.0; 8]` immediately if `(px, pz)` is already on
    /// creep or inside a visible hazard (`s = 0`).
    pub fn compute_web8(
        map: &WorldMap,
        creep: &GroundCreep,
        px: f32,
        pz: f32,
        hazard_circles: &[(f32, f32, f32)],
    ) -> [f32; 8] {
        let point_hits = |sx: f32, sz: f32| -> bool {
            if creep.on_creep(map, sx, sz) {
                return true;
            }
            for &(hx, hz, hr) in hazard_circles {
                if hr > 0.0 {
                    let dx = sx - hx;
                    let dz = sz - hz;
                    if dx * dx + dz * dz <= hr * hr {
                        return true;
                    }
                }
            }
            false
        };
        if point_hits(px, pz) {
            return [0.0; 8];
        }
        let mut out = [1.0f32; 8];
        let step_ang = std::f32::consts::FRAC_PI_4;
        for (i, slot) in out.iter_mut().enumerate() {
            let ang = (i as f32) * step_ang;
            let ux = ang.cos();
            let uz = ang.sin();
            let mut dist = NATIVE_V1_RAY_RANGE;
            for step in 1..=40 {
                let d = (step as f32) * 0.5;
                if point_hits(px + ux * d, pz + uz * d) {
                    dist = (d - 0.5).max(0.0);
                    break;
                }
            }
            *slot = (dist / NATIVE_V1_RAY_RANGE).clamp(0.0, 1.0);
        }
        out
    }

    /// Extracts strictly fog-gated revealed tiles and witnessed POIs from `MapExplorer`.
    ///
    /// Guarantees **zero fog leakage**: any tile with `is_tile_seeable == false` is omitted, and
    /// any POI standing on an unrevealed tile is silently dropped.
    pub fn collect_fog_gated_map_state(
        map: &WorldMap,
        roads: &RoadManager,
        explorer: &MapExplorer,
        all_world_pois: &[(Vec3, &str)],
    ) -> (Vec<ClientRevealedTile>, Vec<ClientWitnessedPoi>) {
        let mut revealed = Vec::with_capacity(explorer.get_seeable_tile_count() as usize);
        for ty in 0..map.height as i32 {
            for tx in 0..map.width as i32 {
                if !explorer.is_tile_seeable(tx, ty) {
                    continue;
                }
                let tile = map.get_tile(tx, ty);
                let c = map.tile_center(tx, ty);
                let passable = map.tile_groups.is_land_tile(tile);
                let road = roads.is_on_road(map, c.x, c.z);
                revealed.push(ClientRevealedTile {
                    tx: tx as u16,
                    ty: ty as u16,
                    tile,
                    passable,
                    road,
                });
            }
        }

        let mut witnessed = Vec::new();
        for &(pos, prefab) in all_world_pois {
            let Some((tx, ty)) = map.point_to_tile_xy_checked(pos.x, pos.z) else {
                continue;
            };
            if explorer.is_tile_seeable(tx as i32, ty as i32) {
                witnessed.push(ClientWitnessedPoi {
                    tx: tx as u16,
                    ty: ty as u16,
                    prefab: prefab.to_string(),
                });
            }
        }
        (revealed, witnessed)
    }

    /// Strictly client-witnessed map state projection (`F-004`): gates tiles by
    /// `MapExplorer::is_tile_seeable` AND gates every POI by:
    /// 1. `MapExplorer::is_tile_seeable(tx, ty)` (revealed minimap tile),
    /// 2. horizontal distance `<= vision_range.min(PLAYER_REVEAL_RADIUS)` from `player_pos`, AND
    /// 3. [`Self::can_see_point`] (light-gated visibility).
    pub fn collect_witnessed_map_state(
        map: &WorldMap,
        roads: &RoadManager,
        explorer: &MapExplorer,
        lights: &LightWorld,
        player_pos: Vec3,
        vision_range: f32,
        all_world_pois: &[(Vec3, &str)],
    ) -> (Vec<ClientRevealedTile>, Vec<ClientWitnessedPoi>) {
        let (revealed, _) = Self::collect_fog_gated_map_state(map, roads, explorer, &[]);
        let max_r = vision_range.clamp(0.0, PLAYER_REVEAL_RADIUS);
        let max_r2 = max_r * max_r;
        let mut seen: BTreeSet<(u16, u16, String)> = BTreeSet::new();
        for &(pos, prefab) in all_world_pois {
            if prefab.is_empty() {
                continue;
            }
            let dx = pos.x - player_pos.x;
            let dz = pos.z - player_pos.z;
            if dx * dx + dz * dz > max_r2 {
                continue;
            }
            if !Self::can_see_point(lights, player_pos, pos) {
                continue;
            }
            let Some((tx, ty)) = map.point_to_tile_xy_checked(pos.x, pos.z) else {
                continue;
            };
            if explorer.is_tile_seeable(tx as i32, ty as i32) {
                seen.insert((tx as u16, ty as u16, prefab.to_string()));
            }
        }
        let witnessed = seen
            .into_iter()
            .map(|(tx, ty, prefab)| ClientWitnessedPoi { tx, ty, prefab })
            .collect();
        (revealed, witnessed)
    }

    /// Applies client-local pending inventory/craft RPC gating (`F-007`, mirroring Build `768999`
    /// `builder_replica.lua:440-452`) AFTER observation-delay delivery (`ObsDelayRing`) so an
    /// in-flight client inventory/craft RPC immediately suppresses `rec.can_build`, `craft_mask`,
    /// and `verb_mask[Craft]` even when delivering a pre-send delayed snapshot!
    pub fn apply_client_pending_inventory_gate(&mut self, has_pending_inv_rpc: bool) {
        if !has_pending_inv_rpc {
            return;
        }
        for rec in &mut self.recipes {
            rec.can_build = false;
        }
        self.masks.craft_mask = [0u8; NATIVE_V1_MAX_REC_SLOTS];
        self.masks.verb_mask[8] = 0; // NativeVerb::Craft == 8
    }

    /// Reference implementation of `docs/RL_NATIVE_V1_SPEC.md` §6.2 #3 client-side bank-scoped
    /// animation resolution (`F-048`): parses an optional `anim:` debug-string candidate, verifies
    /// BOTH bank membership AND `is_current_anim(candidate)` (preventing truncated-token false hits
    /// on clips containing spaces/colons/backslashes), and falls back to probing `bank_clips` via
    /// `is_current_anim` whenever the debug string is unavailable OR the candidate fails validation.
    pub fn resolve_client_anim_name_in_bank<'a>(
        debug_str: Option<&str>,
        bank_clips: &'a [&'a str],
        is_current_anim: impl Fn(&str) -> bool,
    ) -> Option<&'a str> {
        if let Some(dbg) = debug_str {
            if let Some(pos) = dbg.find("anim:") {
                let rest = dbg[pos + 5..].trim_start();
                let token_end = rest
                    .find(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.')))
                    .unwrap_or(rest.len());
                let cand = &rest[..token_end];
                if !cand.is_empty() {
                    if let Some(&matched) = bank_clips.iter().find(|&&c| c == cand) {
                        if is_current_anim(matched) {
                            return Some(matched);
                        }
                    }
                }
            }
        }
        bank_clips.iter().copied().find(|&clip| is_current_anim(clip))
    }

    /// Encodes this [`ZeroCheatView`] into fresh owned `dst_native_v1` flat buffers.
    pub fn encode_native_v1(&self) -> NativeV1Encoded {
        encode_native_v1(self)
    }

    /// Encodes this [`ZeroCheatView`] directly into caller-provided `dst_native_v1` flat buffers.
    pub fn encode_native_v1_into(
        &self,
        obs_out: &mut [f32],
        ids_out: &mut [u32],
        masks_out: &mut [u8],
    ) -> Result<(), RlError> {
        encode_native_v1_into(self, obs_out, ids_out, masks_out)
    }
}

pub(crate) fn is_valid_world_action(act: &str) -> bool {
    !act.is_empty()
        && act
            .bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
        && !matches!(
            act,
            "EQUIP"
                | "UNEQUIP"
                | "ADDFUEL"
                | "ADDWETFUEL"
                | "EAT"
                | "HEAL"
                | "PLAY"
                | "READ"
                | "COMBINESTACK"
                | "WALKTO"
                | "LOOKAT"
        )
}

fn check_mask_bits_01(slice: &[u8], name: &str) -> Result<(), RlError> {
    for (idx, &b) in slice.iter().enumerate() {
        if b > 1 {
            return Err(RlError::InvalidArg(format!(
                "mask {name}[{idx}] must be strictly 0 or 1, got {b}"
            )));
        }
    }
    Ok(())
}

/// Strictly validates all [`NativeActionMasks`] invariants (`F-008`, `F-016`) shared by both
/// [`encode_native_v1_into`] and [`crate::latency::translate_native_action`]:
/// 1. Every mask byte across all 10 mask arrays is strictly `0` or `1`.
/// 2. `move_mask[0] == 1` (`STOP`) and `verb_mask[0] == 1` (`NONE`).
/// 3. Player-state legality gates (`F-008`):
///    - Dead (`!alive && !is_ghost`) or `frozen || electrocuted`: `move_mask[1..9]` MUST be `0`.
///    - Dead, ghost, `busy`, `frozen`, or `electrocuted`: `verb_mask[1..9]` and all submasks MUST be `0`.
/// 4. Every enabled slot/pair has a valid backing entity/item/recipe, non-empty trimmed action
///    string, `secondary != primary`, `src != dst`, and honors `cannot_drop`/`prevent_unequipping`.
/// 5. Every verb `v in 1..=8` agrees 100% with its submask (`verb_mask[v] == any(submask_v)`).
pub fn validate_native_masks(view: &ZeroCheatView) -> Result<(), RlError> {
    let p = &view.player;
    let m = &view.masks;

    check_mask_bits_01(&m.move_mask, "move_mask")?;
    check_mask_bits_01(&m.verb_mask, "verb_mask")?;
    check_mask_bits_01(&m.world_primary_mask, "world_primary_mask")?;
    check_mask_bits_01(&m.world_secondary_mask, "world_secondary_mask")?;
    check_mask_bits_01(&m.inv_equip_mask, "inv_equip_mask")?;
    check_mask_bits_01(&m.inv_use_mask, "inv_use_mask")?;
    check_mask_bits_01(&m.inv_drop_mask, "inv_drop_mask")?;
    check_mask_bits_01(&m.inv_apply_inv_mask, "inv_apply_inv_mask")?;
    check_mask_bits_01(&m.inv_apply_world_mask, "inv_apply_world_mask")?;
    check_mask_bits_01(&m.craft_mask, "craft_mask")?;

    if m.move_mask[0] != 1 {
        return Err(RlError::InvalidArg(
            "move_mask[0] (STOP) must always be 1".to_owned(),
        ));
    }
    if m.verb_mask[0] != 1 {
        return Err(RlError::InvalidArg(
            "verb_mask[0] (NONE) must always be 1".to_owned(),
        ));
    }

    let can_move = (p.alive || p.is_ghost) && !p.frozen && !p.electrocuted;
    if !can_move && m.move_mask[1..].iter().any(|&v| v != 0) {
        return Err(RlError::InvalidArg(
            "move_mask[1..9] must be 0 when player is dead, frozen, or electrocuted".to_owned(),
        ));
    }

    let can_act = p.alive && !p.is_ghost && !p.busy && !p.frozen && !p.electrocuted;
    if !can_act && m.verb_mask[1..].iter().any(|&v| v != 0) {
        return Err(RlError::InvalidArg(
            "verb_mask[1..9] must be 0 when player is dead, ghost, busy, frozen, or electrocuted"
                .to_owned(),
        ));
    }

    let ent_count = view.entities.len().min(NATIVE_V1_MAX_ENT_SLOTS);
    let mut any_world_primary = false;
    let mut any_world_secondary = false;
    for j in 0..NATIVE_V1_MAX_ENT_SLOTS {
        if m.world_primary_mask[j] == 1 {
            if j >= ent_count {
                return Err(RlError::InvalidArg(format!(
                    "world_primary_mask[{j}] enabled for missing entity slot"
                )));
            }
            let act = view.entities[j]
                .primary_action
                .as_deref()
                .ok_or_else(|| {
                    RlError::InvalidArg(format!(
                        "world_primary_mask[{j}] enabled with missing primary_action"
                    ))
                })?;
            if !is_valid_world_action(act) {
                return Err(RlError::InvalidArg(format!(
                    "world_primary_mask[{j}] has invalid or non-world primary_action {act:?}"
                )));
            }
            if act == "ATTACK" && view.entities[j].is_dead_or_corpse {
                return Err(RlError::InvalidArg(format!(
                    "world_primary_mask[{j}] ATTACK cannot target dead/corpse entity"
                )));
            }
            any_world_primary = true;
        }
        if m.world_secondary_mask[j] == 1 {
            if j >= ent_count {
                return Err(RlError::InvalidArg(format!(
                    "world_secondary_mask[{j}] enabled for missing entity slot"
                )));
            }
            let ent = &view.entities[j];
            let act = ent.secondary_action.as_deref().ok_or_else(|| {
                RlError::InvalidArg(format!(
                    "world_secondary_mask[{j}] enabled with missing secondary_action"
                ))
            })?;
            if !is_valid_world_action(act) || ent.secondary_action == ent.primary_action {
                return Err(RlError::InvalidArg(format!(
                    "world_secondary_mask[{j}] has invalid, non-world, or duplicate secondary_action {act:?}"
                )));
            }
            if act == "ATTACK" && ent.is_dead_or_corpse {
                return Err(RlError::InvalidArg(format!(
                    "world_secondary_mask[{j}] ATTACK cannot target dead/corpse entity"
                )));
            }
            any_world_secondary = true;
        }
    }

    let mut inv_occupied = [false; NATIVE_V1_MAX_INV_SLOTS];
    let mut any_inv_equip = false;
    let mut any_inv_use = false;
    let mut any_inv_drop = false;
    for (i, occ) in inv_occupied.iter_mut().enumerate() {
        let slot_opt = view.inv.get(i).and_then(|o| o.as_ref());
        *occ = slot_opt.is_some();
        if m.inv_equip_mask[i] == 1 {
            let slot = slot_opt.ok_or_else(|| {
                RlError::InvalidArg(format!("inv_equip_mask[{i}] enabled for empty slot"))
            })?;
            // F-016: Validate EXACT dispatched string (NEVER trim whitespace!).
            let act = m.inv_equip_actions[i]
                .as_deref()
                .or(slot.equip_action.as_deref())
                .ok_or_else(|| {
                    RlError::InvalidArg(format!(
                        "inv_equip_mask[{i}] enabled with missing equip_action"
                    ))
                })?;
            if i < 3 {
                if act != "UNEQUIP" {
                    return Err(RlError::InvalidArg(format!(
                        "inv_equip_mask[{i}] on equipped slot must bind exact \"UNEQUIP\", got {act:?}"
                    )));
                }
                if slot.prevent_unequipping {
                    return Err(RlError::InvalidArg(format!(
                        "inv_equip_mask[{i}] enabled on equipped item with prevent_unequipping"
                    )));
                }
            } else {
                if act != "EQUIP" {
                    return Err(RlError::InvalidArg(format!(
                        "inv_equip_mask[{i}] on stowed slot must bind exact \"EQUIP\", got {act:?}"
                    )));
                }
                if !slot.is_equippable || slot.equip_restricted {
                    return Err(RlError::InvalidArg(format!(
                        "inv_equip_mask[{i}] enabled on non-equippable or restricted item"
                    )));
                }
                if let Some(dst_eq) = slot.equip_slot.equipped_slot_index() {
                    if view
                        .inv
                        .get(dst_eq)
                        .and_then(|o| o.as_ref())
                        .is_some_and(|cur| cur.prevent_unequipping)
                    {
                        return Err(RlError::InvalidArg(format!(
                            "inv_equip_mask[{i}] would replace locked equipped slot {dst_eq}"
                        )));
                    }
                }
            }
            any_inv_equip = true;
        }
        if m.inv_use_mask[i] == 1 {
            let slot = slot_opt.ok_or_else(|| {
                RlError::InvalidArg(format!("inv_use_mask[{i}] enabled for empty slot"))
            })?;
            let act = m.inv_use_actions[i]
                .as_deref()
                .or(slot.use_action.as_deref())
                .ok_or_else(|| {
                    RlError::InvalidArg(format!(
                        "inv_use_mask[{i}] enabled with missing use_action"
                    ))
                })?;
            // F-016 (R4): Resolved self-use action MUST agree with `slot.use_action` (rejecting
            // contradictory overrides like `PLAY` on an `EAT` carrot!) AND satisfy backing predicates.
            if slot.use_action.as_deref() != Some(act) {
                return Err(RlError::InvalidArg(format!(
                    "inv_use_mask[{i}] resolved action {act:?} contradicts slot.use_action {:?}",
                    slot.use_action
                )));
            }
            if !matches!(
                act,
                "EAT" | "HEAL" | "PLAY" | "READ" | "CASTSPELL" | "TURNON" | "TURNOFF" | "TOSS"
            ) {
                return Err(RlError::InvalidArg(format!(
                    "inv_use_mask[{i}] carries unsupported or cross-verb action {act:?}"
                )));
            }
            if act == "TOSS"
                && (i != 0
                    || !view.player.has_torch_toss
                    || view.player.has_active_item
                    || slot.slot_kind != InvSlotKind::Hands
                    || !slot.is_equippable
                    || slot.equip_slot != EquipSlotKind::Hands
                    || slot.prevent_unequipping
                    || slot.equip_restricted
                    || !slot.can_toss_torch
                    || !slot.pct.is_finite()
                    || slot.pct <= 0.0
                    || !slot
                        .toss_target
                        .is_some_and(|[x, z]| x.is_finite() && z.is_finite()))
            {
                return Err(RlError::InvalidArg(format!(
                    "inv_use_mask[{i}] TOSS requires empty cursor and equipped hands tossable torch with fuel, skill, and finite target"
                )));
            }
            if act == "EAT" && !slot.is_edible {
                return Err(RlError::InvalidArg(format!(
                    "inv_use_mask[{i}] EAT requires slot.is_edible == true"
                )));
            }
            if act == "HEAL" && (!slot.healer_hp.is_finite() || slot.healer_hp <= 0.0) {
                return Err(RlError::InvalidArg(format!(
                    "inv_use_mask[{i}] HEAL requires slot.healer_hp > 0.0"
                )));
            }
            if matches!(act, "TURNON" | "TURNOFF") && slot.is_equippable && i >= 3 {
                return Err(RlError::InvalidArg(format!(
                    "inv_use_mask[{i}] {act} requires equippable machine to be equipped (slot 0..3)"
                )));
            }
            any_inv_use = true;
        }
        if m.inv_drop_mask[i] == 1 {
            let slot = slot_opt.ok_or_else(|| {
                RlError::InvalidArg(format!("inv_drop_mask[{i}] enabled for empty slot"))
            })?;
            if slot.cannot_drop || (i < 3 && slot.prevent_unequipping) {
                return Err(RlError::InvalidArg(format!(
                    "inv_drop_mask[{i}] enabled on protected item (cannot_drop or prevent_unequipping)"
                )));
            }
            any_inv_drop = true;
        }
    }

    let mut any_inv_apply_inv = false;
    for (src, &src_occ) in inv_occupied.iter().enumerate() {
        for (dst, &dst_occ) in inv_occupied.iter().enumerate() {
            let flat_idx = src * NATIVE_V1_MAX_INV_SLOTS + dst;
            if m.inv_apply_inv_mask[flat_idx] == 1 {
                if src == dst || !src_occ || !dst_occ {
                    return Err(RlError::InvalidArg(format!(
                        "inv_apply_inv_mask[{src},{dst}] enabled for diagonal or empty slot"
                    )));
                }
                let act = m
                    .inv_apply_inv_actions
                    .get(&(src as u8, dst as u8))
                    .map(String::as_str)
                    .ok_or_else(|| {
                        RlError::InvalidArg(format!(
                            "inv_apply_inv_mask[{src},{dst}] enabled with missing action"
                        ))
                    })?;
                // F-016 & F-056 (R5): Explicit permitted INV_APPLY_INV set + exact Build 768999
                // capability/material-tag predicates + strict finite normalized `(0.0..1.0)` check!
                if !matches!(act, "ADDFUEL" | "ADDWETFUEL" | "REPAIR" | "SEW") {
                    return Err(RlError::InvalidArg(format!(
                        "inv_apply_inv_mask[{src},{dst}] carries unsupported action {act:?}"
                    )));
                }
                let src_slot = view.inv[src].as_ref().unwrap();
                let dst_slot = view.inv[dst].as_ref().unwrap();
                if !(0.0..1.0).contains(&dst_slot.pct) {
                    return Err(RlError::InvalidArg(format!(
                        "inv_apply_inv_mask[{src},{dst}] {act} requires finite 0.0 <= dst.pct < 1.0, got {}",
                        dst_slot.pct
                    )));
                }
                match act {
                    "ADDFUEL" | "ADDWETFUEL" => {
                        if src_slot.fuel_action_for_tags(&dst_slot.accepts_fuel_tags) != Some(act) {
                            return Err(RlError::InvalidArg(format!(
                                "inv_apply_inv_mask[{src},{dst}] {act} does not match replicated fuel tags (src={:?}, wet={}, dst={:?})",
                                src_slot.fuel_tag, src_slot.is_wet_fuel, dst_slot.accepts_fuel_tags
                            )));
                        }
                    }
                    "REPAIR" => {
                        if !p.is_riding && p.is_heavy_lifting {
                            return Err(RlError::InvalidArg(format!(
                                "inv_apply_inv_mask[{src},{dst}] REPAIR is forbidden while unmounted and heavy lifting"
                            )));
                        }
                        if !dst_slot.is_repairable
                            || !src_slot.can_repair_target_tags(&dst_slot.repair_target_tags)
                        {
                            return Err(RlError::InvalidArg(format!(
                                "inv_apply_inv_mask[{src},{dst}] REPAIR requires canonical compatible material/mode tags (src_can={}, src={:?}, dst_rep={}, dst={:?})",
                                src_slot.can_repair, src_slot.repair_source_tags, dst_slot.is_repairable, dst_slot.repair_target_tags
                            )));
                        }
                    }
                    "SEW" => {
                        if !src_slot.can_sew || !dst_slot.is_sewable {
                            return Err(RlError::InvalidArg(format!(
                                "inv_apply_inv_mask[{src},{dst}] SEW requires src.can_sew && dst.is_sewable"
                            )));
                        }
                    }
                    _ => unreachable!(),
                }
                any_inv_apply_inv = true;
            }
        }
    }

    let mut any_inv_apply_world = false;
    for (src, &src_occ) in inv_occupied.iter().enumerate() {
        for ent_idx in 0..NATIVE_V1_MAX_ENT_SLOTS {
            let flat_idx = src * NATIVE_V1_MAX_ENT_SLOTS + ent_idx;
            if m.inv_apply_world_mask[flat_idx] == 1 {
                if !src_occ || ent_idx >= ent_count {
                    return Err(RlError::InvalidArg(format!(
                        "inv_apply_world_mask[{src},{ent_idx}] enabled for empty slot or missing entity"
                    )));
                }
                let act = m
                    .inv_apply_world_actions
                    .get(&(src as u8, ent_idx as u8))
                    .map(String::as_str)
                    .ok_or_else(|| {
                        RlError::InvalidArg(format!(
                            "inv_apply_world_mask[{src},{ent_idx}] enabled with missing action"
                        ))
                    })?;
                // F-016 (R4): Explicit permitted INV_APPLY_WORLD set + capability predicates!
                if !matches!(
                    act,
                    "ADDFUEL"
                        | "ADDWETFUEL"
                        | "COOK"
                        | "GIVE"
                        | "STORE"
                        | "DEPLOY"
                        | "REPAIR"
                        | "SEW"
                ) {
                    return Err(RlError::InvalidArg(format!(
                        "inv_apply_world_mask[{src},{ent_idx}] carries unsupported action {act:?}"
                    )));
                }
                let src_slot = view.inv[src].as_ref().unwrap();
                let ent = &view.entities[ent_idx];
                match act {
                    "ADDFUEL" | "ADDWETFUEL" => {
                        if src_slot.fuel_action_for_tags(&ent.accepts_fuel_tags) != Some(act) {
                            return Err(RlError::InvalidArg(format!(
                                "inv_apply_world_mask[{src},{ent_idx}] {act} does not match replicated fuel tags (src={:?}, wet={}, ent={:?})",
                                src_slot.fuel_tag, src_slot.is_wet_fuel, ent.accepts_fuel_tags
                            )));
                        }
                    }
                    "COOK" => {
                        if !src_slot.can_cook_item || !ent.is_cooker_or_fire {
                            return Err(RlError::InvalidArg(format!(
                                "inv_apply_world_mask[{src},{ent_idx}] COOK requires src.can_cook_item && ent.is_cooker_or_fire"
                            )));
                        }
                    }
                    "STORE" => {
                        let is_stowed = src >= 3
                            && !matches!(
                                src_slot.slot_kind,
                                InvSlotKind::Hands | InvSlotKind::Head | InvSlotKind::Body
                            );
                        if !is_stowed || !ent.is_container {
                            return Err(RlError::InvalidArg(format!(
                                "inv_apply_world_mask[{src},{ent_idx}] STORE requires stowed source (slot >= 3) && ent.is_container"
                            )));
                        }
                    }
                    "DEPLOY" => {
                        let is_stowed = src >= 3
                            && !matches!(
                                src_slot.slot_kind,
                                InvSlotKind::Hands | InvSlotKind::Head | InvSlotKind::Body
                            );
                        if !is_stowed || !src_slot.can_deploy {
                            return Err(RlError::InvalidArg(format!(
                                "inv_apply_world_mask[{src},{ent_idx}] DEPLOY requires stowed source (slot >= 3) && src.can_deploy"
                            )));
                        }
                    }
                    "REPAIR" => {
                        if p.is_riding {
                            return Err(RlError::InvalidArg(format!(
                                "inv_apply_world_mask[{src},{ent_idx}] REPAIR on world target is forbidden while riding"
                            )));
                        }
                        if p.is_heavy_lifting {
                            return Err(RlError::InvalidArg(format!(
                                "inv_apply_world_mask[{src},{ent_idx}] REPAIR is forbidden while heavy lifting"
                            )));
                        }
                        if !src_slot.can_repair_target_tags(&ent.repair_target_tags) {
                            return Err(RlError::InvalidArg(format!(
                                "inv_apply_world_mask[{src},{ent_idx}] REPAIR requires canonical compatible material/mode tags (src_can={}, src={:?}, ent={:?})",
                                src_slot.can_repair, src_slot.repair_source_tags, ent.repair_target_tags
                            )));
                        }
                    }
                    "SEW" => {
                        if p.is_riding {
                            return Err(RlError::InvalidArg(format!(
                                "inv_apply_world_mask[{src},{ent_idx}] SEW on world target is forbidden while riding"
                            )));
                        }
                        if !src_slot.can_sew || !ent.is_sewable {
                            return Err(RlError::InvalidArg(format!(
                                "inv_apply_world_mask[{src},{ent_idx}] SEW requires src.can_sew && ent.is_sewable"
                            )));
                        }
                    }
                    "GIVE" => {}
                    _ => unreachable!(),
                }
                any_inv_apply_world = true;
            }
        }
    }

    let rec_count = view.recipes.len().min(NATIVE_V1_MAX_REC_SLOTS);
    let mut any_craft = false;
    for r in 0..NATIVE_V1_MAX_REC_SLOTS {
        if m.craft_mask[r] == 1 {
            if r >= rec_count
                || !view.recipes[r].can_build
                || view.recipes[r].name.is_empty()
                || view.recipes[r].name != view.recipes[r].name.trim()
            {
                return Err(RlError::InvalidArg(format!(
                    "craft_mask[{r}] enabled for missing, unbuildable, or invalid-name recipe"
                )));
            }
            any_craft = true;
        }
    }

    let expected_verbs = [
        1u8,
        u8::from(any_world_primary),
        u8::from(any_world_secondary),
        u8::from(any_inv_equip),
        u8::from(any_inv_use),
        u8::from(any_inv_drop),
        u8::from(any_inv_apply_inv),
        u8::from(any_inv_apply_world),
        u8::from(any_craft),
    ];
    for v in 1..NATIVE_V1_VERB_ACTIONS {
        if m.verb_mask[v] != expected_verbs[v] {
            return Err(RlError::InvalidArg(format!(
                "verb_mask[{v}]={} disagrees with submask occupancy {}",
                m.verb_mask[v], expected_verbs[v]
            )));
        }
    }
    Ok(())
}

/// Encodes `view` into freshly allocated `dst_native_v1` flat tensors (`obs[2313]`, `ids[120]`, `masks[2250]`).
pub fn encode_native_v1(view: &ZeroCheatView) -> NativeV1Encoded {
    let mut obs = vec![0.0f32; NATIVE_V1_FLAT_OBS_DIM];
    let mut ids = vec![0u32; NATIVE_V1_FLAT_ID_DIM];
    let mut masks = vec![0u8; NATIVE_V1_FLAT_MASK_DIM];
    encode_native_v1_into(view, &mut obs, &mut ids, &mut masks)
        .expect("freshly allocated dst_native_v1 buffers with valid masks");
    NativeV1Encoded { obs, ids, masks }
}

/// Encodes `view` into pre-allocated `dst_native_v1` flat buffers, enforcing exact buffer sizes,
/// strict finiteness on every `f32`, strict `0`/`1` mask values, player-state gates, non-empty
/// action bindings, and 100% verb-vs-slot mask agreement (`F-008`, `F-016`).
pub fn encode_native_v1_into(
    view: &ZeroCheatView,
    obs_out: &mut [f32],
    ids_out: &mut [u32],
    masks_out: &mut [u8],
) -> Result<(), RlError> {
    if obs_out.len() != NATIVE_V1_FLAT_OBS_DIM {
        return Err(RlError::InvalidArg(format!(
            "dst_native_v1 obs buffer length {} != expected {NATIVE_V1_FLAT_OBS_DIM}",
            obs_out.len()
        )));
    }
    if ids_out.len() != NATIVE_V1_FLAT_ID_DIM {
        return Err(RlError::InvalidArg(format!(
            "dst_native_v1 ids buffer length {} != expected {NATIVE_V1_FLAT_ID_DIM}",
            ids_out.len()
        )));
    }
    if masks_out.len() != NATIVE_V1_FLAT_MASK_DIM {
        return Err(RlError::InvalidArg(format!(
            "dst_native_v1 masks buffer length {} != expected {NATIVE_V1_FLAT_MASK_DIM}",
            masks_out.len()
        )));
    }

    // Fail fast BEFORE writing any output buffer if masks are malformed (`F-016`).
    validate_native_masks(view)?;

    obs_out.fill(0.0);
    ids_out.fill(0);
    masks_out.fill(0);

    // -------------------------------------------------------------------------
    // 1. Copy strictly validated `0`/`1` flat masks (`[0..2250]`)
    // -------------------------------------------------------------------------
    let p = &view.player;
    let e = &view.env;
    let m = &view.masks;
    let ent_count = view.entities.len().min(NATIVE_V1_MAX_ENT_SLOTS);
    let rec_count = view.recipes.len().min(NATIVE_V1_MAX_REC_SLOTS);

    masks_out[NATIVE_V1_MASK_MOVE_OFFSET..NATIVE_V1_MASK_MOVE_OFFSET + NATIVE_V1_MOVE_ACTIONS]
        .copy_from_slice(&m.move_mask);
    masks_out[NATIVE_V1_MASK_VERB_OFFSET..NATIVE_V1_MASK_VERB_OFFSET + NATIVE_V1_VERB_ACTIONS]
        .copy_from_slice(&m.verb_mask);
    masks_out[NATIVE_V1_MASK_WORLD_PRIMARY_OFFSET
        ..NATIVE_V1_MASK_WORLD_PRIMARY_OFFSET + NATIVE_V1_MAX_ENT_SLOTS]
        .copy_from_slice(&m.world_primary_mask);
    masks_out[NATIVE_V1_MASK_WORLD_SECONDARY_OFFSET
        ..NATIVE_V1_MASK_WORLD_SECONDARY_OFFSET + NATIVE_V1_MAX_ENT_SLOTS]
        .copy_from_slice(&m.world_secondary_mask);
    masks_out[NATIVE_V1_MASK_INV_EQUIP_OFFSET
        ..NATIVE_V1_MASK_INV_EQUIP_OFFSET + NATIVE_V1_MAX_INV_SLOTS]
        .copy_from_slice(&m.inv_equip_mask);
    masks_out
        [NATIVE_V1_MASK_INV_USE_OFFSET..NATIVE_V1_MASK_INV_USE_OFFSET + NATIVE_V1_MAX_INV_SLOTS]
        .copy_from_slice(&m.inv_use_mask);
    masks_out
        [NATIVE_V1_MASK_INV_DROP_OFFSET..NATIVE_V1_MASK_INV_DROP_OFFSET + NATIVE_V1_MAX_INV_SLOTS]
        .copy_from_slice(&m.inv_drop_mask);
    masks_out[NATIVE_V1_MASK_INV_APPLY_INV_OFFSET
        ..NATIVE_V1_MASK_INV_APPLY_INV_OFFSET
            + NATIVE_V1_MAX_INV_SLOTS * NATIVE_V1_MAX_INV_SLOTS]
        .copy_from_slice(&m.inv_apply_inv_mask);
    masks_out[NATIVE_V1_MASK_INV_APPLY_WORLD_OFFSET
        ..NATIVE_V1_MASK_INV_APPLY_WORLD_OFFSET
            + NATIVE_V1_MAX_INV_SLOTS * NATIVE_V1_MAX_ENT_SLOTS]
        .copy_from_slice(&m.inv_apply_world_mask);
    masks_out[NATIVE_V1_MASK_CRAFT_OFFSET..NATIVE_V1_MASK_CRAFT_OFFSET + NATIVE_V1_MAX_REC_SLOTS]
        .copy_from_slice(&m.craft_mask);

    // -------------------------------------------------------------------------
    // 2. `self_obs[0..73]`
    // -------------------------------------------------------------------------
    let px = sanitize_f32(p.x);
    let pz = sanitize_f32(p.z);
    let rot_rad = sanitize_f32(p.rot_deg).to_radians();
    let vx = sanitize_f32(p.vx);
    let vz = sanitize_f32(p.vz);
    let hp_max = sanitize_f32(p.hp_max);
    let hp_pct = if hp_max > 0.0 {
        (sanitize_f32(p.hp) / hp_max).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let hunger_max = sanitize_f32(p.hunger_max);
    let hunger_pct = if hunger_max > 0.0 {
        (sanitize_f32(p.hunger) / hunger_max).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let sanity_max = sanitize_f32(p.sanity_max);
    let sanity_pct = if sanity_max > 0.0 {
        (sanitize_f32(p.sanity) / sanity_max).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let (wp_active, wp_dx_norm, wp_dz_norm, wp_dist_norm) = match p.task.waypoint {
        Some([wx, wz]) if wx.is_finite() && wz.is_finite() => {
            let dx = wx - px;
            let dz = wz - pz;
            let dist = dx.hypot(dz);
            (
                1.0,
                (dx / 32.0).clamp(-2.0, 2.0),
                (dz / 32.0).clamp(-2.0, 2.0),
                (dist / 32.0).clamp(0.0, 2.0),
            )
        }
        _ => (0.0, 0.0, 0.0, 0.0),
    };

    let s = &mut obs_out[NATIVE_V1_OBS_SELF_OFFSET..NATIVE_V1_OBS_SELF_OFFSET + NATIVE_V1_SELF_DIM];
    s[0] = vx / 10.0;
    s[1] = vz / 10.0;
    s[2] = rot_rad.cos();
    s[3] = rot_rad.sin();
    s[4] = vx.hypot(vz) / 10.0;
    s[5] = hp_pct;
    s[6] = hp_max / 300.0;
    s[7] = hunger_pct;
    s[8] = sanity_pct;
    s[9] = sanitize_f32(p.wet_pct).clamp(0.0, 1.0);
    s[10] = (sanitize_f32(p.temperature) - 25.0) / 50.0;
    s[11] = bool_f32(p.alive);
    s[12] = bool_f32(p.is_ghost);
    s[13] = bool_f32(p.moving);
    s[14] = bool_f32(p.busy);
    s[15] = bool_f32(p.attacking);
    s[16] = bool_f32(p.electrocuted);
    s[17] = bool_f32(p.frozen);
    s[18] = bool_f32(p.on_web);
    s[19] = bool_f32(p.on_road);
    s[20] = bool_f32(p.fire_dmg);
    s[21] = bool_f32(p.has_active_item);
    s[22] = (f32::from(p.free_main_slots) / 15.0).clamp(0.0, 1.0);
    s[23] = (f32::from(p.free_overflow_slots) / 14.0).clamp(0.0, 1.0);
    s[24] = bool_f32(p.has_overflow_container);
    s[25] = bool_f32(p.in_light);
    s[26] = sanitize_f32(p.light_val).clamp(0.0, 2.0) / 2.0;
    s[27] = sanitize_f32(p.vis_radius) / 20.0;
    s[28] = (p.darkness_ticks.min(30) as f32) / 30.0;
    s[29] = bool_f32(p.has_nightvision);
    s[30] = bool_f32(e.is_day);
    s[31] = bool_f32(e.is_dusk);
    s[32] = bool_f32(e.is_night);
    s[33] = sanitize_f32(e.time_in_phase).clamp(0.0, 1.0);
    s[34] = ((e.cycles as f32) / 100.0).min(2.0);
    s[35] = bool_f32(e.is_caves);
    s[36] = bool_f32(e.season_index == 0);
    s[37] = bool_f32(e.season_index == 1);
    s[38] = bool_f32(e.season_index == 2);
    s[39] = bool_f32(e.season_index == 3);
    s[40] = bool_f32(e.is_raining);
    s[41] = bool_f32(p.task.mode == TaskMode::FightClear);
    s[42] = bool_f32(p.task.mode == TaskMode::DefendOnly);
    s[43] = bool_f32(p.task.mode == TaskMode::EvadeEscape);
    s[44] = bool_f32(p.task.mode == TaskMode::ForageSurvive);
    s[45] = bool_f32(p.task.mode == TaskMode::TargetMobs);
    s[46] = wp_active;
    s[47] = wp_dx_norm;
    s[48] = wp_dz_norm;
    s[49] = wp_dist_norm;
    s[50] = bool_f32(p.has_torch_toss);
    for k in 0..8 {
        s[51 + k] = sanitize_f32(e.clr8[k]).clamp(0.0, NATIVE_V1_RAY_RANGE) / NATIVE_V1_RAY_RANGE;
        s[59 + k] = sanitize_f32(e.light8[k]).clamp(0.0, 1.0);
        s[67 + k] = sanitize_f32(e.web8[k]).clamp(0.0, 1.0);
    }

    // -------------------------------------------------------------------------
    // 3. `inv_obs[32, 32]` (`obs[73..1097]`, `ids[0..32]`)
    // -------------------------------------------------------------------------
    for i in 0..NATIVE_V1_MAX_INV_SLOTS {
        let Some(slot) = view.inv.get(i).and_then(|o| o.as_ref()) else {
            continue;
        };
        let hash = if slot.prefab_hash != 0 {
            slot.prefab_hash
        } else if !slot.prefab.is_empty() {
            klei_hash(&slot.prefab)
        } else {
            0
        };
        ids_out[NATIVE_V1_ID_INV_PREFAB_OFFSET + i] = hash;

        let stack_norm = if slot.max_stack > 0 {
            ((slot.count as f32) / (slot.max_stack as f32)).clamp(0.0, 1.0)
        } else if slot.count > 0 {
            1.0
        } else {
            0.0
        };

        let base = NATIVE_V1_OBS_INV_OFFSET + i * NATIVE_V1_INV_FEAT_DIM;
        let row = &mut obs_out[base..base + NATIVE_V1_INV_FEAT_DIM];
        row[0] = 1.0;
        row[1] = bool_f32(slot.slot_kind == InvSlotKind::Hands);
        row[2] = bool_f32(slot.slot_kind == InvSlotKind::Head);
        row[3] = bool_f32(slot.slot_kind == InvSlotKind::Body);
        row[4] = bool_f32(slot.slot_kind == InvSlotKind::Main);
        row[5] = bool_f32(slot.slot_kind == InvSlotKind::Overflow);
        row[6] = stack_norm;
        row[7] = sanitize_f32(slot.pct).clamp(0.0, 1.0);
        row[8] = bool_f32(slot.is_edible);
        row[9] = bool_f32(slot.food_type == FoodTypeKind::Veggie);
        row[10] = bool_f32(slot.food_type == FoodTypeKind::Meat);
        row[11] = bool_f32(slot.food_type == FoodTypeKind::Goodies);
        row[12] = bool_f32(slot.food_type == FoodTypeKind::Other);
        row[13] = bool_f32(slot.is_meat_aggro);
        row[14] = bool_f32(slot.is_fast_eat);
        row[15] = (sanitize_f32(slot.eat_hp) / 50.0).clamp(-2.0, 2.0);
        row[16] = (sanitize_f32(slot.eat_hunger) / 100.0).clamp(-1.0, 2.0);
        row[17] = (sanitize_f32(slot.eat_sanity) / 50.0).clamp(-2.0, 2.0);
        row[18] = (sanitize_f32(slot.healer_hp) / 50.0).clamp(0.0, 2.0);
        row[19] = bool_f32(slot.is_equippable);
        row[20] = slot.equip_slot.norm();
        row[21] = (sanitize_f32(slot.weapon_dmg) / 100.0).clamp(0.0, 2.0);
        row[22] = (sanitize_f32(slot.weapon_range) / 10.0).clamp(0.0, 2.0);
        row[23] = sanitize_f32(slot.armor_absorb).clamp(0.0, 1.0);
        row[24] = (sanitize_f32(slot.speed_mult) - 1.0).clamp(-1.0, 1.0);
        row[25] = (f32::from(slot.tool_mask & 0x1F) / 31.0).clamp(0.0, 1.0);
        row[26] = bool_f32(slot.light_active);
        row[27] = (sanitize_f32(slot.light_radius) / 10.0).clamp(0.0, 2.0);
        row[28] = slot.fuel_type.norm();
        row[29] = (sanitize_f32(slot.fuel_value) / 180.0).clamp(0.0, 2.0);
        row[30] = slot.accepts_fuel_type.norm();
        row[31] = bool_f32(slot.has_nightvision);
    }

    // -------------------------------------------------------------------------
    // 4. `ent_obs[32, 32]` (`obs[1097..2121]`, `ids[32..64]` & `ids[64..96]`)
    // -------------------------------------------------------------------------
    for j in 0..ent_count {
        let ent = &view.entities[j];
        let p_hash = if ent.prefab_hash != 0 {
            ent.prefab_hash
        } else if !ent.prefab.is_empty() {
            klei_hash(&ent.prefab)
        } else {
            0
        };
        let a_hash = if ent.anim_hash != 0 {
            ent.anim_hash
        } else if !ent.anim.is_empty() {
            klei_hash(&ent.anim)
        } else {
            0
        };
        ids_out[NATIVE_V1_ID_ENT_PREFAB_OFFSET + j] = p_hash;
        ids_out[NATIVE_V1_ID_ENT_ANIM_OFFSET + j] = a_hash;

        let dx = sanitize_f32(ent.x) - px;
        let dz = sanitize_f32(ent.z) - pz;
        let dist = dx.hypot(dz);
        let erot = sanitize_f32(ent.rot_deg).to_radians();

        let base = NATIVE_V1_OBS_ENT_OFFSET + j * NATIVE_V1_ENT_FEAT_DIM;
        let row = &mut obs_out[base..base + NATIVE_V1_ENT_FEAT_DIM];
        row[0] = 1.0;
        row[1] = (dx / 32.0).clamp(-2.0, 2.0);
        row[2] = (dz / 32.0).clamp(-2.0, 2.0);
        row[3] = (dist / 32.0).clamp(0.0, 2.0);
        row[4] = (sanitize_f32(ent.vx) / 10.0).clamp(-2.0, 2.0);
        row[5] = (sanitize_f32(ent.vz) / 10.0).clamp(-2.0, 2.0);
        row[6] = erot.cos();
        row[7] = erot.sin();
        row[8] = (sanitize_f32(ent.phys_radius) / 4.0).clamp(0.0, 2.0);
        row[9] = ((ent.anim_frame as f32) / 30.0).clamp(0.0, 2.0);
        row[10] = bool_f32(ent.moving);
        row[11] = bool_f32(ent.attacking);
        row[12] = bool_f32(ent.is_dead_or_corpse);
        row[13] = bool_f32(ent.is_hostile);
        row[14] = bool_f32(ent.is_aggroed);
        row[15] = bool_f32(ent.has_combat);
        row[16] = bool_f32(ent.is_monster);
        row[17] = bool_f32(ent.is_epic);
        row[18] = bool_f32(ent.is_character_or_player);
        row[19] = bool_f32(ent.is_inventoryitem);
        row[20] = bool_f32(ent.is_pickable);
        row[21] = bool_f32(ent.is_workable);
        row[22] = bool_f32(ent.is_structure);
        row[23] = bool_f32(ent.is_container);
        row[24] = bool_f32(ent.is_cooker_or_fire);
        row[25] = ent.accepts_fuel_type.norm();
        row[26] = (sanitize_f32(ent.light_radius) / 10.0).clamp(0.0, 2.0);
        row[27] = (sanitize_f32(ent.effect_radius) / 10.0).clamp(0.0, 2.0);
        row[28] = bool_f32(ent.is_obstacle);
        row[29] = bool_f32(ent.is_hazard_or_web);
        row[30] = bool_f32(
            masks_out[NATIVE_V1_MASK_WORLD_PRIMARY_OFFSET + j] != 0
                || masks_out[NATIVE_V1_MASK_WORLD_SECONDARY_OFFSET + j] != 0,
        );
        row[31] = ent.primary_kind.norm();
        row[32] = bool_f32(ent.is_designated_target);
    }

    // -------------------------------------------------------------------------
    // 5. `rec_obs[24, 8]` (`obs[2121..2313]`, `ids[96..120]`)
    // -------------------------------------------------------------------------
    for r in 0..rec_count {
        let rec = &view.recipes[r];
        let r_hash = if rec.name_hash != 0 {
            rec.name_hash
        } else if !rec.name.is_empty() {
            klei_hash(&rec.name)
        } else {
            0
        };
        ids_out[NATIVE_V1_ID_REC_NAME_OFFSET + r] = r_hash;

        let base = NATIVE_V1_OBS_REC_OFFSET + r * NATIVE_V1_REC_FEAT_DIM;
        let row = &mut obs_out[base..base + NATIVE_V1_REC_FEAT_DIM];
        row[0] = 1.0;
        row[1] = bool_f32(rec.can_build);
        row[2] = bool_f32(rec.knows_recipe);
        row[3] = (f32::from(rec.num_ingredients) / 4.0).clamp(0.0, 2.0);
        row[4] = bool_f32(rec.is_light_or_fire);
        row[5] = bool_f32(rec.is_tool_or_weapon);
        row[6] = bool_f32(rec.is_armor);
        row[7] = bool_f32(rec.is_structure_or_survival);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use dst_world::{world_tiles, LightEmitter};

    #[test]
    fn f004_f023_f024_visibility_and_ray_geometry_strict_without_dark_proximity_exception() {
        let mut lights = LightWorld::new();
        lights.set_ambient_colour(0.0, 0.0, 0.0);
        let p = Vec3::ZERO;
        // 1.0u away in pitch darkness WITHOUT nightvision MUST NOT be visible (`F-004`).
        assert!(!ZeroCheatView::can_see_point(&lights, p, Vec3::new(1.0, 0.0, 0.0)));
        assert!(!ZeroCheatView::can_see_point_with_nv(
            &lights,
            p,
            Vec3::new(1.0, 0.0, 0.0),
            false
        ));
        // With nightvision: visible <= 34.0u 3D sphere, NOT visible at (34, 1, 0) or (35, 0, 0) (`F-024`).
        assert!(ZeroCheatView::can_see_point_with_nv(
            &lights,
            p,
            Vec3::new(34.0, 0.0, 0.0),
            true
        ));
        assert!(!ZeroCheatView::can_see_point_with_nv(
            &lights,
            p,
            Vec3::new(34.0, 1.0, 0.0),
            true
        ));
        assert!(!ZeroCheatView::can_see_point_with_nv(
            &lights,
            p,
            Vec3::new(35.0, 0.0, 0.0),
            true
        ));
        // F-024 (R4): Exact f64 promotion BEFORE subtraction accepts nonzero-origin boundary
        // player=(0,0,-20) vs target=(0.008f32,0,13.999999f32) (`f64 d2 = 1155.999999 <= 1156.0`,
        // even though f32 rounds to `1156.000122 > 1156.0`!).
        let nonzero_player = ClientPlayerSnap {
            x: 0.0,
            z: -20.0,
            has_nightvision: true,
            ..ClientPlayerSnap::default()
        };
        let boundary_tgt = Vec3::new(0.008_f32, 0.0, 13.999_999_f32);
        assert!(
            ZeroCheatView::dist_sq_3d_f64(0.0, 0.0, -20.0, boundary_tgt.x, 0.0, boundary_tgt.z)
                <= 1156.0
        );
        assert!(
            ZeroCheatView::can_see_point_for_player(&lights, &nonzero_player, boundary_tgt),
            "F-024 (R4): shared f64 3D distance must accept nonzero-origin sphere boundary candidate"
        );
        // F-004 (R3): Ghost WITHOUT nightvision does NOT get dark sight!
        let ghost_dark = ClientPlayerSnap {
            is_ghost: true,
            has_nightvision: false,
            in_light: false,
            light_val: 0.0,
            ..ClientPlayerSnap::default()
        };
        assert!(!ZeroCheatView::can_see_point_for_player(
            &lights,
            &ghost_dark,
            Vec3::new(1.0, 0.0, 0.0)
        ));
        assert_eq!(
            ZeroCheatView::compute_light8_for_player(&lights, &ghost_dark),
            [0.0; 8]
        );
        // F-050: Shared vis_radius helper handles inked -> 0.0, storm -> <= 5.0, nightvision -> 34.0.
        assert_eq!(
            ZeroCheatView::compute_vis_radius(true, false, true, true, 1.0),
            0.0
        );
        assert_eq!(
            ZeroCheatView::compute_vis_radius(false, true, true, true, 1.0),
            5.0
        );
        assert_eq!(
            ZeroCheatView::compute_vis_radius(false, false, true, false, 0.0),
            DEFAULT_ENTITY_OBS_RANGE
        );
        // Add dim light (0.02 > DARK_CUTOFF=0.0) -> now visible without nightvision (`F-004`).
        lights.set_ambient_colour(0.02, 0.02, 0.02);
        assert!(ZeroCheatView::can_see_point(&lights, p, Vec3::new(1.0, 0.0, 0.0)));
        // Inked blinds everything even when illuminated (`F-004`).
        assert!(!ZeroCheatView::can_see_point_with_vision(
            &lights,
            p,
            Vec3::new(1.0, 0.0, 0.0),
            true,
            true,
            false
        ));
        assert_eq!(
            ZeroCheatView::compute_light8_with_vision(&lights, 0.0, 0.0, true, true),
            [0.0; 8]
        );
        // Sandstorm without goggles restricts visibility to horizontal XZ `dx^2 + dz^2 < 25.0`
        // (`tuning.lua:3341`, `simutil.lua:549 -> entityscript.lua:1443-1449`, `F-054`).
        // An elevated lit target at (4, 3, 0) has XZ^2 = 16 < 25 (visible!) despite 3D^2 = 25!
        assert!(ZeroCheatView::can_see_point_with_vision(
            &lights,
            p,
            Vec3::new(4.9, 0.0, 0.0),
            false,
            false,
            true
        ));
        assert!(
            ZeroCheatView::can_see_point_with_vision(
                &lights,
                p,
                Vec3::new(4.0, 3.0, 0.0),
                false,
                false,
                true
            ),
            "F-054: elevated lit target at (4, 3, 0) has XZ^2=16 < 25 and MUST stay visible in storm"
        );
        assert!(!ZeroCheatView::can_see_point_with_vision(
            &lights,
            p,
            Vec3::new(5.0, 0.0, 0.0),
            false,
            false,
            true
        ));
        lights.set_ambient_colour(0.0, 0.0, 0.0);
        // Add light illuminating 1.0u -> now visible without nightvision.
        lights.upsert_emitter(LightEmitter {
            guid: Guid(1),
            enabled: true,
            pos: Vec3::ZERO,
            radius: 4.0,
            intensity: 0.8,
            falloff: 0.5,
            colour: [1.0, 1.0, 1.0],
            disable_on_scene_removal: true,
        });
        assert!(ZeroCheatView::can_see_point(&lights, p, Vec3::new(1.0, 0.0, 0.0)));

        // `web8` returns 0.0 immediately across all 8 rays when standing inside a hazard (`s = 0`).
        let map = WorldMap::new(32, 32, world_tiles::GRASS);
        let creep = GroundCreep::new(32, 32);
        assert_eq!(
            ZeroCheatView::compute_web8(&map, &creep, 0.0, 0.0, &[(0.0, 0.0, 5.0)]),
            [0.0; 8]
        );
    }

    #[test]
    fn f008_f016_f018_strict_mask_validator_and_exact_fuel_tag_matching() {
        let mut view = ZeroCheatView::default();
        view.inv[0] = Some(ClientInvSlot {
            guid: Guid(10),
            slot_kind: InvSlotKind::Hands,
            prefab: "lantern".to_owned(),
            fuel_type: FuelTypeKind::None,
            accepts_fuel_type: FuelTypeKind::Cave,
            accepts_fuel_tags: vec!["CAVE".to_owned()],
            equip_action: Some("UNEQUIP".to_owned()),
            ..ClientInvSlot::default()
        });
        view.inv[3] = Some(ClientInvSlot {
            guid: Guid(11),
            slot_kind: InvSlotKind::Main,
            prefab: "nitre".to_owned(),
            fuel_type: FuelTypeKind::Burnable, // lossy category matches BURNABLE...
            fuel_tag: Some("CHEMICAL".to_owned()), // ...but exact tag is CHEMICAL!
            is_wet_fuel: true,
            ..ClientInvSlot::default()
        });
        // F-018: CHEMICAL must NOT match BURNABLE, MUST match CHEMICAL with ADDWETFUEL when wet.
        assert_eq!(
            view.inv[3]
                .as_ref()
                .unwrap()
                .fuel_action_for_tags(&["BURNABLE".to_owned()]),
            None
        );
        assert_eq!(
            view.inv[3]
                .as_ref()
                .unwrap()
                .fuel_action_for_tags(&["BURNABLE".to_owned(), "CHEMICAL".to_owned()]),
            Some("ADDWETFUEL")
        );

        // F-016: Non-0/1 mask byte rejected.
        view.masks.move_mask[1] = 2;
        assert!(validate_native_masks(&view).is_err());
        view.masks.move_mask[1] = 1;

        // F-016: verb_mask[3] = 0 with inv_equip_mask[0] = 1 disagrees -> rejected!
        view.masks.inv_equip_mask[0] = 1;
        view.masks.verb_mask[3] = 0;
        assert!(validate_native_masks(&view).is_err());

        // F-016: cross-verb overrides (`INV_EQUIP` -> `EAT`, `INV_USE` -> `UNEQUIP`) rejected!
        view.masks.inv_equip_mask[0] = 1;
        view.masks.inv_equip_actions[0] = Some("EAT".to_owned());
        view.masks.verb_mask[3] = 1;
        assert!(validate_native_masks(&view).is_err());
        view.masks.inv_equip_actions[0] = None;
        view.masks.inv_equip_mask[0] = 0;
        view.masks.verb_mask[3] = 0;

        // F-016 (R3): Unsupported INV_USE (`FEED`/`ACTIVATE`), padded whitespace (`" UNEQUIP "`),
        // stowed equippable machine `TURNON`, and arbitrary pair verbs (`EQUIP`/`COMBINESTACK`)
        // MUST all be rejected!
        view.masks.inv_use_mask[0] = 1;
        for bad_use in ["UNEQUIP", "FEED", "ACTIVATE", "USEITEM", " EAT "] {
            view.masks.inv_use_actions[0] = Some(bad_use.to_owned());
            view.masks.verb_mask[4] = 1;
            assert!(
                validate_native_masks(&view).is_err(),
                "F-016 (R3): INV_USE action {bad_use:?} must be rejected"
            );
        }
        view.masks.inv_use_actions[0] = None;
        view.masks.inv_use_mask[0] = 0;
        view.masks.verb_mask[4] = 0;

        // Stowed equippable lantern cannot bind TURNON on INV_USE.
        view.inv[5] = Some(ClientInvSlot {
            guid: Guid(15),
            slot_kind: InvSlotKind::Main,
            prefab: "lantern".to_owned(),
            is_equippable: true,
            equip_slot: EquipSlotKind::Hands,
            use_action: Some("TURNON".to_owned()),
            ..ClientInvSlot::default()
        });
        view.masks.inv_use_mask[5] = 1;
        view.masks.verb_mask[4] = 1;
        assert!(validate_native_masks(&view).is_err());
        view.masks.inv_use_mask[5] = 0;
        view.masks.verb_mask[4] = 0;
        view.inv[5] = None;

        // F-016 (R3): Backing predicates on INV_USE (`EAT` requires `is_edible`, `HEAL` requires `healer_hp > 0`),
        // plus INV_APPLY_WORLD malformed/non-cooker/non-container/padded actions MUST be rejected!
        view.masks.inv_use_mask[0] = 1;
        for bad_backing in ["EAT", "HEAL"] {
            view.masks.inv_use_actions[0] = Some(bad_backing.to_owned());
            view.masks.verb_mask[4] = 1;
            assert!(
                validate_native_masks(&view).is_err(),
                "F-016 (R3): INV_USE {bad_backing} on non-edible/non-healer slot must fail"
            );
        }
        view.masks.inv_use_actions[0] = None;
        view.masks.inv_use_mask[0] = 0;
        view.masks.verb_mask[4] = 0;

        view.entities.push(ClientEntitySnap {
            guid: Guid(99),
            prefab: "rock".to_owned(),
            primary_action: Some("MINE".to_owned()),
            ..ClientEntitySnap::default()
        });
        for bad_w in ["EQUIP", "COMBINESTACK", " COOK ", "COOK", "STORE"] {
            view.masks.inv_apply_world_mask[3 * NATIVE_V1_MAX_ENT_SLOTS] = 1;
            view.masks
                .inv_apply_world_actions
                .insert((3, 0), bad_w.to_owned());
            view.masks.verb_mask[7] = 1;
            assert!(
                validate_native_masks(&view).is_err(),
                "F-016 (R3): INV_APPLY_WORLD {bad_w:?} on plain rock must fail"
            );
        }
        view.masks.inv_apply_world_mask[3 * NATIVE_V1_MAX_ENT_SLOTS] = 0;
        view.masks.inv_apply_world_actions.clear();
        view.masks.verb_mask[7] = 0;
        view.entities.clear();

        // F-016 (R4): Contradictory `inv_use_actions[i]` (`PLAY` overriding an `EAT` carrot),
        // arbitrary `REPAIR`/`SEW` on non-repairer/non-sewer pairs, and `STORE` from equipped
        // slot `0` MUST all be rejected!
        view.inv[6] = Some(ClientInvSlot {
            guid: Guid(16),
            slot_kind: InvSlotKind::Main,
            prefab: "carrot".to_owned(),
            is_edible: true,
            use_action: Some("EAT".to_owned()),
            ..ClientInvSlot::default()
        });
        view.masks.inv_use_mask[6] = 1;
        view.masks.inv_use_actions[6] = Some("PLAY".to_owned());
        view.masks.verb_mask[4] = 1;
        assert!(
            validate_native_masks(&view).is_err(),
            "F-016 (R4): contradictory INV_USE PLAY overriding EAT carrot must fail"
        );
        view.masks.inv_use_actions[6] = Some("EAT".to_owned());
        assert!(
            validate_native_masks(&view).is_ok(),
            "F-016 (R4): matching EAT on edible carrot must pass"
        );
        view.masks.inv_use_actions[6] = None;
        view.masks.inv_use_mask[6] = 0;
        view.masks.verb_mask[4] = 0;
        view.inv[6] = None;

        // Arbitrary REPAIR/SEW on non-capable items (nitre -> half-empty lantern) MUST fail!
        view.inv[0].as_mut().unwrap().pct = 0.5;
        for bad_cap in ["REPAIR", "SEW"] {
            view.masks.inv_apply_inv_mask[3 * NATIVE_V1_MAX_INV_SLOTS] = 1;
            view.masks
                .inv_apply_inv_actions
                .insert((3, 0), bad_cap.to_owned());
            view.masks.verb_mask[6] = 1;
            assert!(
                validate_native_masks(&view).is_err(),
                "F-016 (R4): INV_APPLY_INV {bad_cap} without backing capability must fail"
            );
        }
        view.masks.inv_apply_inv_mask[3 * NATIVE_V1_MAX_INV_SLOTS] = 0;
        view.masks.inv_apply_inv_actions.clear();
        view.masks.verb_mask[6] = 0;

        // Equipped slot 0 STORE into a chest entity MUST fail (only stowed src >= 3 allowed)!
        // Non-cookable nitre COOK on a campfire MUST fail!
        view.entities.push(ClientEntitySnap {
            guid: Guid(98),
            prefab: "treasurechest".to_owned(),
            is_container: true,
            ..ClientEntitySnap::default()
        });
        view.entities.push(ClientEntitySnap {
            guid: Guid(99),
            prefab: "campfire".to_owned(),
            is_cooker_or_fire: true,
            ..ClientEntitySnap::default()
        });
        view.masks.inv_apply_world_mask[0] = 1; // src=0 (Hands), ent=0 (chest)
        view.masks
            .inv_apply_world_actions
            .insert((0, 0), "STORE".to_owned());
        view.masks.verb_mask[7] = 1;
        assert!(
            validate_native_masks(&view).is_err(),
            "F-016 (R4): STORE from equipped Hands slot 0 must fail"
        );
        view.masks.inv_apply_world_mask[0] = 0;
        view.masks.inv_apply_world_actions.clear();
        // Stowed slot 3 STORE into chest passes!
        view.masks.inv_apply_world_mask[3 * NATIVE_V1_MAX_ENT_SLOTS] = 1;
        view.masks
            .inv_apply_world_actions
            .insert((3, 0), "STORE".to_owned());
        assert!(validate_native_masks(&view).is_ok());
        view.masks.inv_apply_world_mask[3 * NATIVE_V1_MAX_ENT_SLOTS] = 0;
        view.masks.inv_apply_world_actions.clear();
        // Non-cookable nitre COOK on campfire fails!
        view.masks.inv_apply_world_mask[3 * NATIVE_V1_MAX_ENT_SLOTS + 1] = 1;
        view.masks
            .inv_apply_world_actions
            .insert((3, 1), "COOK".to_owned());
        assert!(
            validate_native_masks(&view).is_err(),
            "F-016 (R4): COOK with non-cookable item must fail"
        );
        view.masks.inv_apply_world_mask[3 * NATIVE_V1_MAX_ENT_SLOTS + 1] = 0;
        view.masks.inv_apply_world_actions.clear();
        view.masks.verb_mask[7] = 0;
        view.entities.clear();

        // F-016, F-056 & F-057 (R5): Isolated single-predicate source/destination capability
        // checks, Build 768999 material+mode repair tag matching, strict `(0.0..1.0)` finite pct
        // checks (`NaN`, `±inf`, negative, `0.9995`, `1.0`), stowed/equipped DEPLOY, and world
        // REPAIR/SEW positive + single-mutation negative controls!
        {
            // 1. `INV_APPLY_INV` `REPAIR`: positive ice->icehat, then isolate each predicate.
            let mut rv = ZeroCheatView::default();
            rv.inv[3] = Some(ClientInvSlot {
                guid: Guid(30),
                slot_kind: InvSlotKind::Main,
                prefab: "ice".to_owned(),
                can_repair: true,
                repair_source_tags: vec!["freshen_ice".to_owned()],
                ..ClientInvSlot::default()
            });
            rv.inv[1] = Some(ClientInvSlot {
                guid: Guid(31),
                slot_kind: InvSlotKind::Head,
                prefab: "icehat".to_owned(),
                pct: 0.5,
                is_repairable: true,
                repair_target_tags: vec!["freshen_ice".to_owned()],
                ..ClientInvSlot::default()
            });
            rv.masks.inv_apply_inv_mask[3 * NATIVE_V1_MAX_INV_SLOTS + 1] = 1;
            rv.masks
                .inv_apply_inv_actions
                .insert((3, 1), "REPAIR".to_owned());
            rv.masks.recompute_verb_mask();
            assert!(validate_native_masks(&rv).is_ok(), "F-057: valid ice->icehat REPAIR must pass");

            // F-056: strict `(0.0..1.0)` condition range on REPAIR (0.0 & 0.9995 pass; NaN/±inf/neg/1.0 fail!)
            for ok_pct in [0.0f32, 0.9995f32] {
                let mut v = rv.clone();
                v.inv[1].as_mut().unwrap().pct = ok_pct;
                assert!(validate_native_masks(&v).is_ok(), "F-056: pct={ok_pct} must pass");
            }
            for bad_pct in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.01f32, 1.0f32] {
                let mut v = rv.clone();
                v.inv[1].as_mut().unwrap().pct = bad_pct;
                assert!(
                    validate_native_masks(&v).is_err(),
                    "F-056: REPAIR dst.pct={bad_pct} must fail"
                );
            }
            // Isolate source `can_repair == false` only.
            let mut m = rv.clone();
            m.inv[3].as_mut().unwrap().can_repair = false;
            assert!(validate_native_masks(&m).is_err(), "F-057: src.can_repair=false alone must fail");
            // Isolate incompatible material (`health_wood` log vs `freshen_ice` icehat).
            let mut m = rv.clone();
            m.inv[3].as_mut().unwrap().repair_source_tags = vec!["health_wood".to_owned()];
            assert!(validate_native_masks(&m).is_err(), "F-016: WOOD log on ICE icehat must fail");
            // Isolate destination `is_repairable == false` only.
            let mut m = rv.clone();
            m.inv[1].as_mut().unwrap().is_repairable = false;
            assert!(validate_native_masks(&m).is_err(), "F-057: dst.is_repairable=false alone must fail");
            // Isolate destination empty `repair_target_tags` only.
            let mut m = rv.clone();
            m.inv[1].as_mut().unwrap().repair_target_tags.clear();
            assert!(validate_native_masks(&m).is_err(), "F-057: empty dst.repair_target_tags alone must fail");

            // 2. `INV_APPLY_INV` `SEW`: positive + isolated source, dest, and F-056 pct checks.
            let mut sv = ZeroCheatView::default();
            sv.inv[3] = Some(ClientInvSlot {
                guid: Guid(32),
                slot_kind: InvSlotKind::Main,
                prefab: "sewing_kit".to_owned(),
                can_sew: true,
                ..ClientInvSlot::default()
            });
            sv.inv[1] = Some(ClientInvSlot {
                guid: Guid(33),
                slot_kind: InvSlotKind::Head,
                prefab: "winterhat".to_owned(),
                pct: 0.9995,
                is_sewable: true,
                ..ClientInvSlot::default()
            });
            sv.masks.inv_apply_inv_mask[3 * NATIVE_V1_MAX_INV_SLOTS + 1] = 1;
            sv.masks
                .inv_apply_inv_actions
                .insert((3, 1), "SEW".to_owned());
            sv.masks.recompute_verb_mask();
            assert!(validate_native_masks(&sv).is_ok(), "F-057: valid sewing_kit->winterhat SEW must pass");
            let mut m = sv.clone();
            m.inv[3].as_mut().unwrap().can_sew = false;
            assert!(validate_native_masks(&m).is_err(), "F-057: src.can_sew=false alone must fail");
            let mut m = sv.clone();
            m.inv[1].as_mut().unwrap().is_sewable = false;
            assert!(validate_native_masks(&m).is_err(), "F-057: dst.is_sewable=false alone must fail");
            for bad_pct in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.05f32, 1.0f32] {
                let mut m = sv.clone();
                m.inv[1].as_mut().unwrap().pct = bad_pct;
                assert!(validate_native_masks(&m).is_err(), "F-056: SEW dst.pct={bad_pct} must fail");
            }

            // 3. `INV_APPLY_INV` `ADDFUEL`: F-056 `NaN`, `±inf`, negative, `0.9995`, `1.0`.
            let mut fv = ZeroCheatView::default();
            fv.inv[3] = Some(ClientInvSlot {
                guid: Guid(34),
                slot_kind: InvSlotKind::Main,
                prefab: "lightbulb".to_owned(),
                fuel_tag: Some("CAVE".to_owned()),
                ..ClientInvSlot::default()
            });
            fv.inv[0] = Some(ClientInvSlot {
                guid: Guid(35),
                slot_kind: InvSlotKind::Hands,
                prefab: "lantern".to_owned(),
                pct: 0.9995,
                accepts_fuel_tags: vec!["CAVE".to_owned()],
                ..ClientInvSlot::default()
            });
            fv.masks.inv_apply_inv_mask[3 * NATIVE_V1_MAX_INV_SLOTS] = 1;
            fv.masks
                .inv_apply_inv_actions
                .insert((3, 0), "ADDFUEL".to_owned());
            fv.masks.recompute_verb_mask();
            assert!(validate_native_masks(&fv).is_ok(), "F-056: ADDFUEL pct=0.9995 must pass");
            for bad_pct in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.01f32, 1.0f32] {
                let mut m = fv.clone();
                m.inv[0].as_mut().unwrap().pct = bad_pct;
                assert!(validate_native_masks(&m).is_err(), "F-056: ADDFUEL dst.pct={bad_pct} must fail");
            }

            // 4. `INV_APPLY_WORLD` isolated DEPLOY, COOK, STORE, REPAIR, SEW controls (`F-057`).
            let mut wv = ZeroCheatView::default();
            wv.inv[0] = Some(ClientInvSlot {
                guid: Guid(40),
                slot_kind: InvSlotKind::Hands,
                prefab: "equipped_deploy".to_owned(),
                can_deploy: true,
                ..ClientInvSlot::default()
            });
            wv.inv[3] = Some(ClientInvSlot {
                guid: Guid(41),
                slot_kind: InvSlotKind::Main,
                prefab: "stowed_item".to_owned(),
                can_deploy: true,
                can_cook_item: true,
                can_repair: true,
                repair_source_tags: vec!["work_wood".to_owned()],
                can_sew: true,
                ..ClientInvSlot::default()
            });
            wv.entities.push(ClientEntitySnap {
                guid: Guid(42),
                prefab: "target_struct".to_owned(),
                is_cooker_or_fire: true,
                is_container: true,
                repair_target_tags: vec!["work_wood".to_owned()],
                is_sewable: true,
                ..ClientEntitySnap::default()
            });
            // DEPLOY: stowed passes; equipped fails; stowed without can_deploy fails!
            let mut dv = wv.clone();
            dv.masks.inv_apply_world_mask[3 * NATIVE_V1_MAX_ENT_SLOTS] = 1;
            dv.masks.inv_apply_world_actions.insert((3, 0), "DEPLOY".to_owned());
            dv.masks.recompute_verb_mask();
            assert!(validate_native_masks(&dv).is_ok(), "F-057: stowed DEPLOY must pass");
            let mut m = dv.clone();
            m.inv[3].as_mut().unwrap().can_deploy = false;
            assert!(validate_native_masks(&m).is_err(), "F-057: DEPLOY with can_deploy=false must fail");
            let mut edv = wv.clone();
            edv.masks.inv_apply_world_mask[0] = 1;
            edv.masks.inv_apply_world_actions.insert((0, 0), "DEPLOY".to_owned());
            edv.masks.recompute_verb_mask();
            assert!(validate_native_masks(&edv).is_err(), "F-057: equipped DEPLOY must fail");

            // COOK: positive passes; src.can_cook_item=false fails; ent.is_cooker_or_fire=false fails!
            let mut cv = wv.clone();
            cv.masks.inv_apply_world_mask[3 * NATIVE_V1_MAX_ENT_SLOTS] = 1;
            cv.masks.inv_apply_world_actions.insert((3, 0), "COOK".to_owned());
            cv.masks.recompute_verb_mask();
            assert!(validate_native_masks(&cv).is_ok(), "F-057: valid world COOK must pass");
            let mut m = cv.clone();
            m.inv[3].as_mut().unwrap().can_cook_item = false;
            assert!(validate_native_masks(&m).is_err(), "F-057: COOK with can_cook_item=false alone must fail");
            let mut m = cv.clone();
            m.entities[0].is_cooker_or_fire = false;
            assert!(validate_native_masks(&m).is_err(), "F-057: COOK with is_cooker_or_fire=false alone must fail");

            // F-058 & F-064 (R6): Canonical 4-mode x 18-material repair domain (including
            // underscore material `work_moon_altar`), matching-fabricated-tag rejection
            // (`bogus_wood`, `work_unobtanium`), AND same-material different-mode rejection
            // (`work_wood` vs `work_wood` PASS, `health_wood` vs `work_wood` FAIL) for BOTH held & world!
            assert!(is_canonical_repair_tag("work_moon_altar"));
            assert!(is_canonical_repair_tag("freshen_ice"));
            assert!(!is_canonical_repair_tag("bogus_wood"));
            assert!(!is_canonical_repair_tag("work_unobtanium"));
            assert!(!is_canonical_repair_tag("wood"));

            // Underscore material `work_moon_altar` passes in both held and world!
            let mut m = rv.clone();
            m.inv[3].as_mut().unwrap().repair_source_tags = vec!["work_moon_altar".to_owned()];
            m.inv[1].as_mut().unwrap().repair_target_tags = vec!["work_moon_altar".to_owned()];
            assert!(validate_native_masks(&m).is_ok(), "F-058: valid underscore material work_moon_altar must pass");
            // Matching fabricated tags rejected on held REPAIR!
            for fabricated in ["bogus_wood", "work_unobtanium"] {
                let mut f = rv.clone();
                f.inv[3].as_mut().unwrap().repair_source_tags = vec![fabricated.to_owned()];
                f.inv[1].as_mut().unwrap().repair_target_tags = vec![fabricated.to_owned()];
                assert!(
                    validate_native_masks(&f).is_err(),
                    "F-058: matching fabricated held repair tag {fabricated:?} must fail"
                );
            }
            // Same-material, same-mode (`work_wood` vs `work_wood`) PASSES; same-material,
            // different-mode (`health_wood` vs `work_wood`) FAILS on held REPAIR (`F-064`)!
            let mut mode_ok = rv.clone();
            mode_ok.inv[3].as_mut().unwrap().repair_source_tags = vec!["work_wood".to_owned()];
            mode_ok.inv[1].as_mut().unwrap().repair_target_tags = vec!["work_wood".to_owned()];
            assert!(validate_native_masks(&mode_ok).is_ok(), "F-064: held work_wood vs work_wood must pass");
            let mut mode_bad = mode_ok.clone();
            mode_bad.inv[3].as_mut().unwrap().repair_source_tags = vec!["health_wood".to_owned()];
            assert!(validate_native_masks(&mode_bad).is_err(), "F-064: held health_wood vs work_wood must fail");

            // F-060 (R6): Mounted (`is_riding=true`) STILL permits held REPAIR & SEW on owned items,
            // whereas unmounted `is_heavy_lifting=true` FORBIDS held REPAIR (and mounted + heavy allows it per componentactions.lua:1690-1696)!
            let mut mounted_held_rep = rv.clone();
            mounted_held_rep.player.is_riding = true;
            assert!(validate_native_masks(&mounted_held_rep).is_ok(), "F-060: mounted held REPAIR must pass");
            let mut heavy_held_rep = rv.clone();
            heavy_held_rep.player.is_riding = false;
            heavy_held_rep.player.is_heavy_lifting = true;
            assert!(validate_native_masks(&heavy_held_rep).is_err(), "F-060: unmounted heavy-lifting held REPAIR must fail");

            // World REPAIR: positive passes; disable src.can_repair / mismatch material / empty ent tags!
            let mut wrv = wv.clone();
            wrv.masks.inv_apply_world_mask[3 * NATIVE_V1_MAX_ENT_SLOTS] = 1;
            wrv.masks.inv_apply_world_actions.insert((3, 0), "REPAIR".to_owned());
            wrv.masks.recompute_verb_mask();
            assert!(validate_native_masks(&wrv).is_ok(), "F-057/F-064: valid world work_wood vs work_wood REPAIR must pass");
            // F-064: same-material different-mode (`health_wood` vs `work_wood`) fails on world REPAIR!
            let mut m = wrv.clone();
            m.inv[3].as_mut().unwrap().repair_source_tags = vec!["health_wood".to_owned()];
            assert!(validate_native_masks(&m).is_err(), "F-064: world health_wood vs work_wood must fail");
            // F-058: underscore material passes & matching fabricated tags fail on world REPAIR!
            let mut m = wrv.clone();
            m.inv[3].as_mut().unwrap().repair_source_tags = vec!["work_moon_altar".to_owned()];
            m.entities[0].repair_target_tags = vec!["work_moon_altar".to_owned()];
            assert!(validate_native_masks(&m).is_ok(), "F-058: world work_moon_altar must pass");
            for fabricated in ["bogus_wood", "work_unobtanium"] {
                let mut f = wrv.clone();
                f.inv[3].as_mut().unwrap().repair_source_tags = vec![fabricated.to_owned()];
                f.entities[0].repair_target_tags = vec![fabricated.to_owned()];
                assert!(
                    validate_native_masks(&f).is_err(),
                    "F-058: matching fabricated world repair tag {fabricated:?} must fail"
                );
            }
            // F-060: mounted OR heavy-lifting forbids world REPAIR!
            let mut m = wrv.clone();
            m.player.is_riding = true;
            assert!(validate_native_masks(&m).is_err(), "F-060: mounted world REPAIR must fail");
            let mut m = wrv.clone();
            m.player.is_heavy_lifting = true;
            assert!(validate_native_masks(&m).is_err(), "F-060: heavy-lifting world REPAIR must fail");
            let mut m = wrv.clone();
            m.inv[3].as_mut().unwrap().can_repair = false;
            assert!(validate_native_masks(&m).is_err(), "F-057: world REPAIR src.can_repair=false alone must fail");
            let mut m = wrv.clone();
            m.inv[3].as_mut().unwrap().repair_source_tags = vec!["freshen_ice".to_owned()];
            assert!(validate_native_masks(&m).is_err(), "F-016: world REPAIR mismatched material must fail");
            let mut m = wrv.clone();
            m.entities[0].repair_target_tags.clear();
            assert!(validate_native_masks(&m).is_err(), "F-057: world REPAIR empty ent.repair_target_tags alone must fail");

            // World SEW: positive passes; mounted (`is_riding`) forbids world SEW (while held SEW passes!);
            // disable src.can_sew alone fails; disable ent.is_sewable alone fails!
            let mut mounted_held_sew = sv.clone();
            mounted_held_sew.player.is_riding = true;
            assert!(validate_native_masks(&mounted_held_sew).is_ok(), "F-060: mounted held SEW must pass");
            let mut wsv = wv.clone();
            wsv.masks.inv_apply_world_mask[3 * NATIVE_V1_MAX_ENT_SLOTS] = 1;
            wsv.masks.inv_apply_world_actions.insert((3, 0), "SEW".to_owned());
            wsv.masks.recompute_verb_mask();
            assert!(validate_native_masks(&wsv).is_ok(), "F-057: valid world SEW must pass");
            let mut m = wsv.clone();
            m.player.is_riding = true;
            assert!(validate_native_masks(&m).is_err(), "F-060: mounted world SEW must fail");
            let mut m = wsv.clone();
            m.inv[3].as_mut().unwrap().can_sew = false;
            assert!(validate_native_masks(&m).is_err(), "F-057: world SEW src.can_sew=false alone must fail");
            let mut m = wsv.clone();
            m.entities[0].is_sewable = false;
            assert!(validate_native_masks(&m).is_err(), "F-057: world SEW ent.is_sewable=false alone must fail");

            // F-007: `apply_client_pending_inventory_gate(true)` zeroes rec.can_build, craft_mask & verb_mask[8].
            let mut pv = ZeroCheatView::default();
            pv.recipes.push(ClientRecipeSnap {
                name: "torch".to_owned(),
                name_hash: klei_hash("torch"),
                can_build: true,
                knows_recipe: true,
                ..ClientRecipeSnap::default()
            });
            pv.masks.craft_mask[0] = 1;
            pv.masks.recompute_verb_mask();
            assert!(validate_native_masks(&pv).is_ok());
            assert_eq!(pv.masks.verb_mask[8], 1);
            pv.apply_client_pending_inventory_gate(true);
            assert!(!pv.recipes[0].can_build);
            assert_eq!(pv.masks.craft_mask[0], 0);
            assert_eq!(pv.masks.verb_mask[8], 0);
            assert!(validate_native_masks(&pv).is_ok());

            // F-048 (R5): Client bank-scoped anim lookup handles interior space/colon/backslash
            // clips under unavailable debug string, truncated debug token, and prefix collision!
            let bank_clips = ["atk", "atk: phase 2", "atk\\slash 1", "idle"];
            let cur = "atk: phase 2";
            assert_eq!(
                ZeroCheatView::resolve_client_anim_name_in_bank(None, &bank_clips, |c| c == cur),
                Some("atk: phase 2")
            );
            assert_eq!(
                ZeroCheatView::resolve_client_anim_name_in_bank(
                    Some("AnimState: bank: test anim: atk: phase 2 frame: 4"),
                    &bank_clips,
                    |c| c == cur
                ),
                Some("atk: phase 2")
            );
            let slash = "atk\\slash 1";
            assert_eq!(
                ZeroCheatView::resolve_client_anim_name_in_bank(
                    Some("anim: atk\\slash 1 frame: 2"),
                    &bank_clips,
                    |c| c == slash
                ),
                Some("atk\\slash 1")
            );
            assert_eq!(
                ZeroCheatView::resolve_client_anim_name_in_bank(
                    Some("anim: unknown_clip"),
                    &bank_clips,
                    |_| false
                ),
                None
            );
        }

        // Arbitrary/forbidden INV_APPLY_INV action (`EQUIP`, `COMBINESTACK`, `" REPAIR "`) rejected!
        for bad_pair in ["EQUIP", "COMBINESTACK", " REPAIR "] {
            view.masks.inv_apply_inv_mask[3 * NATIVE_V1_MAX_INV_SLOTS] = 1;
            view.masks
                .inv_apply_inv_actions
                .insert((3, 0), bad_pair.to_owned());
            view.masks.verb_mask[6] = 1;
            assert!(
                validate_native_masks(&view).is_err(),
                "F-016 (R3): INV_APPLY_INV action {bad_pair:?} must be rejected"
            );
        }
        view.masks.inv_apply_inv_mask[3 * NATIVE_V1_MAX_INV_SLOTS] = 0;
        view.masks.inv_apply_inv_actions.clear();
        view.masks.verb_mask[6] = 0;

        // Leading/trailing whitespace on INV_EQUIP (`" UNEQUIP "`) rejected!
        view.masks.inv_equip_mask[0] = 1;
        view.masks.inv_equip_actions[0] = Some(" UNEQUIP ".to_owned());
        view.masks.verb_mask[3] = 1;
        assert!(validate_native_masks(&view).is_err());
        view.masks.inv_equip_actions[0] = None;
        view.masks.inv_equip_mask[0] = 0;
        view.masks.verb_mask[3] = 0;

        // F-016: mismatched or full-target ADDFUEL pair rejected!
        view.inv[0].as_mut().unwrap().pct = 1.0;
        view.masks.inv_apply_inv_mask[3 * NATIVE_V1_MAX_INV_SLOTS] = 1;
        view.masks
            .inv_apply_inv_actions
            .insert((3, 0), "ADDFUEL".to_owned());
        view.masks.verb_mask[6] = 1;
        assert!(validate_native_masks(&view).is_err());
        view.masks.inv_apply_inv_mask[3 * NATIVE_V1_MAX_INV_SLOTS] = 0;
        view.masks.inv_apply_inv_actions.clear();
        view.masks.verb_mask[6] = 0;

        // F-016: empty action string rejected even when verb_mask agrees!
        view.masks.inv_equip_mask[0] = 1;
        view.inv[0].as_mut().unwrap().equip_action = Some("   ".to_owned());
        view.masks.verb_mask[3] = 1;
        assert!(validate_native_masks(&view).is_err());
        view.inv[0].as_mut().unwrap().equip_action = Some("UNEQUIP".to_owned());
        assert!(validate_native_masks(&view).is_ok());

        // F-008: stowed EQUIP targeting a locked equipped slot is rejected!
        view.inv[0].as_mut().unwrap().prevent_unequipping = true;
        view.masks.inv_equip_mask[0] = 0;
        view.inv[4] = Some(ClientInvSlot {
            guid: Guid(12),
            slot_kind: InvSlotKind::Main,
            prefab: "axe".to_owned(),
            is_equippable: true,
            equip_slot: EquipSlotKind::Hands,
            equip_action: Some("EQUIP".to_owned()),
            ..ClientInvSlot::default()
        });
        view.masks.inv_equip_mask[4] = 1;
        view.masks.verb_mask[3] = 1;
        assert!(validate_native_masks(&view).is_err());
        view.inv[0].as_mut().unwrap().prevent_unequipping = false;
        assert!(validate_native_masks(&view).is_ok());
        view.masks.inv_equip_mask[4] = 0;
        view.masks.inv_equip_mask[0] = 1;

        // F-008: busy player with verb enabled fails validation, cleared by apply_player_state_gates.
        view.player.busy = true;
        assert!(validate_native_masks(&view).is_err());
        view.masks.apply_player_state_gates(&view.player);
        view.masks.recompute_verb_mask();
        assert!(validate_native_masks(&view).is_ok());

        // F-008: dead player only gets STOP & NONE.
        view.player.busy = false;
        view.player.alive = false;
        view.masks.apply_player_state_gates(&view.player);
        view.masks.recompute_verb_mask();
        assert_eq!(view.masks.move_mask, [1, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(view.masks.verb_mask, [1, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert!(validate_native_masks(&view).is_ok());
    }

    #[test]
    fn target_mobs_mode_and_designated_target_encoding() {
        let mut view = ZeroCheatView::default();
        view.player.task = TaskConditioning {
            mode: TaskMode::TargetMobs,
            waypoint: Some([16.0, -8.0]),
        };
        let mut passive = ClientEntitySnap {
            guid: Guid(500),
            prefab: "butterfly".to_owned(),
            ..ClientEntitySnap::default()
        };
        assert_eq!(ZeroCheatView::entity_priority_tier(&passive), 1);
        passive.is_designated_target = true;
        assert_eq!(ZeroCheatView::entity_priority_tier(&passive), 0);
        let bystander = ClientEntitySnap {
            guid: Guid(501),
            prefab: "pigman".to_owned(),
            has_combat: true,
            is_designated_target: false,
            ..ClientEntitySnap::default()
        };
        view.entities.push(passive);
        view.entities.push(bystander);
        let enc = encode_native_v1(&view);
        assert_eq!(enc.obs.len(), 2347);
        assert_eq!(enc.obs[41..46], [0.0, 0.0, 0.0, 0.0, 1.0]);
        assert_eq!(enc.obs[46], 1.0);
        assert!((enc.obs[47] - 0.5).abs() < 1e-6);
        assert!((enc.obs[48] - (-0.25)).abs() < 1e-6);
        let e0 = &enc.obs[NATIVE_V1_OBS_ENT_OFFSET..NATIVE_V1_OBS_ENT_OFFSET + NATIVE_V1_ENT_FEAT_DIM];
        let e1 = &enc.obs[NATIVE_V1_OBS_ENT_OFFSET + NATIVE_V1_ENT_FEAT_DIM
            ..NATIVE_V1_OBS_ENT_OFFSET + 2 * NATIVE_V1_ENT_FEAT_DIM];
        assert_eq!(e0[32], 1.0);
        assert_eq!(e1[32], 0.0);
    }

    #[test]
    fn f006_toss_mask_validation_requires_eligible_torch_and_target() {
        let mut base = ZeroCheatView::default();
        base.player.has_torch_toss = true;
        base.inv[0] = Some(ClientInvSlot {
            guid: Guid(600),
            slot_kind: InvSlotKind::Hands,
            prefab: "torch".to_owned(),
            pct: 0.75,
            is_equippable: true,
            equip_slot: EquipSlotKind::Hands,
            can_toss_torch: true,
            toss_target: Some([1.5, 0.0]),
            use_action: Some("TOSS".to_owned()),
            ..ClientInvSlot::default()
        });
        base.masks.inv_use_mask[0] = 1;
        base.masks.inv_use_actions[0] = Some("TOSS".to_owned());
        base.masks.recompute_verb_mask();
        assert!(
            validate_native_masks(&base).is_ok(),
            "valid equipped tossable torch with target must pass"
        );

        // 1. Missing skill (`has_torch_toss = false`) or occupied active cursor must fail.
        let mut m = base.clone();
        m.player.has_torch_toss = false;
        assert!(validate_native_masks(&m).is_err());

        let mut m = base.clone();
        m.player.has_active_item = true;
        assert!(validate_native_masks(&m).is_err());

        // Contradictory `slot_kind` at index 0 (`Main` while `equip_slot == Hands`) must fail (`F-012`).
        let mut m = base.clone();
        m.inv[0].as_mut().unwrap().slot_kind = InvSlotKind::Main;
        assert!(validate_native_masks(&m).is_err());

        // 2. Depleted or non-finite torch fuel must fail.
        for bad_pct in [0.0f32, -0.1, f32::NAN, f32::INFINITY] {
            let mut m = base.clone();
            m.inv[0].as_mut().unwrap().pct = bad_pct;
            assert!(
                validate_native_masks(&m).is_err(),
                "TOSS with pct={bad_pct} must fail"
            );
        }

        // 3. Restricted or unequip-locked item must fail.
        let mut m = base.clone();
        m.inv[0].as_mut().unwrap().equip_restricted = true;
        assert!(validate_native_masks(&m).is_err());

        let mut m = base.clone();
        m.inv[0].as_mut().unwrap().prevent_unequipping = true;
        assert!(validate_native_masks(&m).is_err());

        // 4. Non-torch (`can_toss_torch = false`) must fail.
        let mut m = base.clone();
        m.inv[0].as_mut().unwrap().can_toss_torch = false;
        assert!(validate_native_masks(&m).is_err());

        // 5. Non-equippable or non-Hands equip slot must fail.
        let mut m = base.clone();
        m.inv[0].as_mut().unwrap().is_equippable = false;
        assert!(validate_native_masks(&m).is_err());

        let mut m = base.clone();
        m.inv[0].as_mut().unwrap().equip_slot = EquipSlotKind::Head;
        assert!(validate_native_masks(&m).is_err());

        // 6. Missing or non-finite `toss_target` must fail.
        let mut m = base.clone();
        m.inv[0].as_mut().unwrap().toss_target = None;
        assert!(validate_native_masks(&m).is_err());

        let mut m = base.clone();
        m.inv[0].as_mut().unwrap().toss_target = Some([f32::NAN, 0.0]);
        assert!(validate_native_masks(&m).is_err());

        // 7. Stowed slot (index 3) advertising TOSS must fail.
        let mut stowed = ZeroCheatView::default();
        stowed.player.has_torch_toss = true;
        stowed.inv[3] = base.inv[0].clone().map(|mut s| {
            s.slot_kind = InvSlotKind::Main;
            s
        });
        stowed.masks.inv_use_mask[3] = 1;
        stowed.masks.inv_use_actions[3] = Some("TOSS".to_owned());
        stowed.masks.recompute_verb_mask();
        assert!(validate_native_masks(&stowed).is_err());
    }

    fn mk_landed_pickup(
        guid: u32,
        prefab: &str,
        x: f32,
    ) -> (u8, u64, Guid, ClientEntitySnap, EntitySelectMeta) {
        let snap = ClientEntitySnap {
            guid: Guid(guid),
            prefab: prefab.to_owned(),
            prefab_hash: klei_hash(prefab),
            x,
            z: 0.0,
            phys_radius: 0.25,
            is_inventoryitem: true,
            ..ClientEntitySnap::default()
        };
        let tier = ZeroCheatView::entity_priority_tier(&snap);
        (
            tier,
            f64::from(x).to_bits(),
            Guid(guid),
            snap,
            EntitySelectMeta {
                is_charge_barrier: false,
                has_inventoryitem_tag: true,
            },
        )
    }

    fn mk_barrier(
        guid: u32,
        prefab: &str,
        x: f32,
        phys_radius: f32,
    ) -> (u8, u64, Guid, ClientEntitySnap, EntitySelectMeta) {
        let snap = ClientEntitySnap {
            guid: Guid(guid),
            prefab: prefab.to_owned(),
            prefab_hash: klei_hash(prefab),
            x,
            z: 0.0,
            phys_radius,
            is_obstacle: true,
            ..ClientEntitySnap::default()
        };
        let tier = ZeroCheatView::entity_priority_tier(&snap);
        (
            tier,
            f64::from(x).to_bits(),
            Guid(guid),
            snap,
            EntitySelectMeta {
                is_charge_barrier: true,
                has_inventoryitem_tag: false,
            },
        )
    }

    fn mk_boss(guid: u32, x: f32) -> (u8, u64, Guid, ClientEntitySnap, EntitySelectMeta) {
        let snap = ClientEntitySnap {
            guid: Guid(guid),
            prefab: "minotaur".to_owned(),
            prefab_hash: klei_hash("minotaur"),
            x,
            z: 0.0,
            phys_radius: 1.75,
            has_combat: true,
            is_hostile: true,
            is_aggroed: true,
            is_monster: true,
            is_epic: true,
            ..ClientEntitySnap::default()
        };
        let tier = ZeroCheatView::entity_priority_tier(&snap);
        (
            tier,
            f64::from(x).to_bits(),
            Guid(guid),
            snap,
            EntitySelectMeta::default(),
        )
    }

    fn sort_cands(cands: &mut [(u8, u64, Guid, ClientEntitySnap, EntitySelectMeta)]) {
        cands.sort_unstable_by_key(|(tier, d, g, _, _)| (*tier, *d, g.0));
    }

    #[test]
    fn overflow_selector_legacy_equality_when_le_32_or_no_outsiders() {
        let mut small: Vec<_> = (0..20)
            .map(|i| mk_landed_pickup(100 + i, "rocks", 1.0 + i as f32))
            .collect();
        sort_cands(&mut small);
        assert_eq!(
            ZeroCheatView::select_entity_slots(&small, |c| (&c.3, c.4)),
            (0..20).collect::<Vec<_>>()
        );

        // > 32 landed rocks with NO high-priority outsiders -> bit-identical 0..32!
        let mut rocks_only: Vec<_> = (0..45)
            .map(|i| mk_landed_pickup(100 + i, "rocks", 1.0 + i as f32))
            .collect();
        sort_cands(&mut rocks_only);
        assert_eq!(
            ZeroCheatView::select_entity_slots(&rocks_only, |c| (&c.3, c.4)),
            (0..32).collect::<Vec<_>>()
        );

        // Dead epic & dead designated target outsiders do NOT trigger eviction -> 0..32!
        let mut dead_boss = mk_boss(900, 33.5);
        dead_boss.3.is_dead_or_corpse = true;
        dead_boss.3.is_designated_target = true;
        rocks_only.push(dead_boss);
        sort_cands(&mut rocks_only);
        assert_eq!(
            ZeroCheatView::select_entity_slots(&rocks_only, |c| (&c.3, c.4)),
            (0..32).collect::<Vec<_>>()
        );
    }

    #[test]
    fn overflow_selector_32_landed_rocks_plus_eligible_boss() {
        let mut cands: Vec<_> = (0..32)
            .map(|i| mk_landed_pickup(100 + i, "rocks", 1.0 + i as f32))
            .collect();
        cands.push(mk_boss(999, 33.0));
        sort_cands(&mut cands);
        let chosen = ZeroCheatView::select_entity_slots(&cands, |c| (&c.3, c.4));
        assert_eq!(chosen.len(), 32);
        // Farthest duplicate rock (idx 31) evicted; boss (idx 32) appended in ascending order.
        let mut expected: Vec<usize> = (0..31).collect();
        expected.push(32);
        assert_eq!(chosen, expected);
        assert_eq!(cands[chosen[31]].2, Guid(999));
    }

    #[test]
    fn overflow_selector_32_rocks_boss_4_pillars_8_obstacles_ascending_order() {
        let mut cands: Vec<_> = (0..32)
            .map(|i| mk_landed_pickup(100 + i, "rocks", 1.0 + i as f32))
            .collect();
        cands.push(mk_boss(999, 33.0));
        // 4 established pillars (radius 2.35 >= 1.5) at distances 10, 14, 18, 22
        for (k, d) in [10.0, 14.0, 18.0, 22.0].into_iter().enumerate() {
            cands.push(mk_barrier(200 + k as u32, "pillar_ruins", d, 2.35));
        }
        // 8 transient obstacles (radius 1.0 < 1.5) interleaved at 5, 6, 7, 8, 9, 11, 12, 13
        for (k, d) in [5.0, 6.0, 7.0, 8.0, 9.0, 11.0, 12.0, 13.0]
            .into_iter()
            .enumerate()
        {
            cands.push(mk_barrier(300 + k as u32, "ruins_cavein_obstacle", d, 1.0));
        }
        sort_cands(&mut cands);
        let chosen = ZeroCheatView::select_entity_slots(&cands, |c| (&c.3, c.4));
        assert_eq!(chosen.len(), 32);
        assert!(chosen.windows(2).all(|w| w[0] < w[1]), "must stay strictly ascending");

        let selected: Vec<_> = chosen.iter().map(|&i| &cands[i]).collect();
        assert!(selected.iter().any(|c| c.2 == Guid(999)), "boss retained");
        let pillars: Vec<u32> = selected
            .iter()
            .filter(|c| c.3.prefab == "pillar_ruins")
            .map(|c| c.2 .0)
            .collect();
        let obs: Vec<u32> = selected
            .iter()
            .filter(|c| c.3.prefab == "ruins_cavein_obstacle")
            .map(|c| c.2 .0)
            .collect();
        assert_eq!(pillars, vec![200, 201, 202, 203], "all 4 pillars retained in ascending order");
        assert_eq!(obs, vec![300, 301, 302, 303], "4 closest obstacles retained in ascending order");
        // Verify Tier-1 barriers appear in strictly ascending distance order (5,6,7,8,10,14,18,22).
        let barrier_dists: Vec<f32> = selected
            .iter()
            .filter(|c| c.4.is_charge_barrier)
            .map(|c| c.3.x)
            .collect();
        assert_eq!(barrier_dists, vec![5.0, 6.0, 7.0, 8.0, 10.0, 14.0, 18.0, 22.0]);
    }

    #[test]
    fn overflow_selector_charge_barrier_transferable_budget() {
        // Case 1: 2 pillars + 8 obstacles -> 2 pillars + 6 closest obstacles = 8 total.
        let mut cands: Vec<_> = (0..32)
            .map(|i| mk_landed_pickup(100 + i, "rocks", 1.0 + i as f32))
            .collect();
        for (k, d) in [10.0, 20.0].into_iter().enumerate() {
            cands.push(mk_barrier(200 + k as u32, "pillar_ruins", d, 2.35));
        }
        for (k, d) in [3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 15.0, 25.0]
            .into_iter()
            .enumerate()
        {
            cands.push(mk_barrier(300 + k as u32, "ruins_cavein_obstacle", d, 1.0));
        }
        sort_cands(&mut cands);
        let chosen = ZeroCheatView::select_entity_slots(&cands, |c| (&c.3, c.4));
        let pillars = chosen.iter().filter(|&&i| cands[i].3.prefab == "pillar_ruins").count();
        let obstacles: Vec<u32> = chosen
            .iter()
            .filter(|&&i| cands[i].3.prefab == "ruins_cavein_obstacle")
            .map(|&i| cands[i].2 .0)
            .collect();
        assert_eq!(pillars, 2);
        assert_eq!(obstacles, vec![300, 301, 302, 303, 304, 305]);

        // Case 2: 6 pillars + 1 obstacle -> 6 pillars + 1 obstacle = 7 total.
        let mut cands2: Vec<_> = (0..32)
            .map(|i| mk_landed_pickup(100 + i, "rocks", 1.0 + i as f32))
            .collect();
        for k in 0..6u32 {
            cands2.push(mk_barrier(200 + k, "pillar_ruins", 5.0 + k as f32, 2.35));
        }
        cands2.push(mk_barrier(300, "ruins_cavein_obstacle", 12.0, 1.0));
        sort_cands(&mut cands2);
        let chosen2 = ZeroCheatView::select_entity_slots(&cands2, |c| (&c.3, c.4));
        assert_eq!(
            chosen2.iter().filter(|&&i| cands2[i].4.is_charge_barrier).count(),
            7,
            "unused transient capacity must transfer to established pillars"
        );
    }

    #[test]
    fn overflow_selector_imbalanced_prefix_barrier_rebalancing_and_hazard_budget() {
        // (a) 8 transient barriers in legacy prefix + 4 outsider pillars (even with 24 protected walls!)
        //     -> 4 nearest transient + 4 outsider pillars selected in strictly ascending sort order.
        let mut cands_a: Vec<_> = (0..24)
            .map(|i| {
                let s = ClientEntitySnap {
                    guid: Guid(100 + i),
                    prefab: "wall_ruins".to_owned(),
                    prefab_hash: klei_hash("wall_ruins"),
                    x: 1.0 + i as f32,
                    is_obstacle: true,
                    is_structure: true,
                    ..ClientEntitySnap::default()
                };
                (1u8, f64::from(s.x).to_bits(), Guid(100 + i), s, EntitySelectMeta::default())
            })
            .collect();
        for k in 0..8u32 {
            cands_a.push(mk_barrier(
                300 + k,
                "ruins_cavein_obstacle",
                25.0 + k as f32,
                1.0,
            ));
        }
        for k in 0..4u32 {
            cands_a.push(mk_barrier(200 + k, "pillar_ruins", 34.0 + k as f32, 2.35));
        }
        sort_cands(&mut cands_a);
        let chosen_a = ZeroCheatView::select_entity_slots(&cands_a, |c| (&c.3, c.4));
        assert_eq!(chosen_a.len(), 32);
        assert!(chosen_a.windows(2).all(|w| w[0] < w[1]));
        let pillars_a: Vec<u32> = chosen_a
            .iter()
            .filter(|&&i| cands_a[i].3.prefab == "pillar_ruins")
            .map(|&i| cands_a[i].2 .0)
            .collect();
        let trans_a: Vec<u32> = chosen_a
            .iter()
            .filter(|&&i| cands_a[i].3.prefab == "ruins_cavein_obstacle")
            .map(|&i| cands_a[i].2 .0)
            .collect();
        assert_eq!(pillars_a, vec![200, 201, 202, 203]);
        assert_eq!(trans_a, vec![300, 301, 302, 303]);

        // (b) 7 transient barriers in legacy prefix + 4 outsider pillars (with 25 landed rocks)
        //     -> 4 pillars + 4 nearest transient selected in strictly ascending sort order.
        let mut cands_b: Vec<_> = (0..25)
            .map(|i| mk_landed_pickup(100 + i, "rocks", 1.0 + i as f32))
            .collect();
        for k in 0..7u32 {
            cands_b.push(mk_barrier(
                300 + k,
                "ruins_cavein_obstacle",
                5.0 + k as f32,
                1.0,
            ));
        }
        for k in 0..4u32 {
            cands_b.push(mk_barrier(200 + k, "pillar_ruins", 20.0 + k as f32, 2.35));
        }
        sort_cands(&mut cands_b);
        let chosen_b = ZeroCheatView::select_entity_slots(&cands_b, |c| (&c.3, c.4));
        assert_eq!(chosen_b.len(), 32);
        assert!(chosen_b.windows(2).all(|w| w[0] < w[1]));
        let pillars_b: Vec<u32> = chosen_b
            .iter()
            .filter(|&&i| cands_b[i].3.prefab == "pillar_ruins")
            .map(|&i| cands_b[i].2 .0)
            .collect();
        let trans_b: Vec<u32> = chosen_b
            .iter()
            .filter(|&&i| cands_b[i].3.prefab == "ruins_cavein_obstacle")
            .map(|&i| cands_b[i].2 .0)
            .collect();
        assert_eq!(pillars_b, vec![200, 201, 202, 203]);
        assert_eq!(trans_b, vec![300, 301, 302, 303]);

        // (c) 6 established pillars in legacy prefix + 4 outsider transient (with 26 landed rocks)
        //     -> 4 nearest established pillars + 4 outsider transient selected in ascending order.
        let mut cands_c: Vec<_> = (0..26)
            .map(|i| mk_landed_pickup(100 + i, "rocks", 1.0 + i as f32))
            .collect();
        for k in 0..6u32 {
            cands_c.push(mk_barrier(200 + k, "pillar_ruins", 5.0 + k as f32, 2.35));
        }
        for k in 0..4u32 {
            cands_c.push(mk_barrier(
                300 + k,
                "ruins_cavein_obstacle",
                20.0 + k as f32,
                1.0,
            ));
        }
        sort_cands(&mut cands_c);
        let chosen_c = ZeroCheatView::select_entity_slots(&cands_c, |c| (&c.3, c.4));
        assert_eq!(chosen_c.len(), 32);
        assert!(chosen_c.windows(2).all(|w| w[0] < w[1]));
        let pillars_c: Vec<u32> = chosen_c
            .iter()
            .filter(|&&i| cands_c[i].3.prefab == "pillar_ruins")
            .map(|&i| cands_c[i].2 .0)
            .collect();
        let trans_c: Vec<u32> = chosen_c
            .iter()
            .filter(|&&i| cands_c[i].3.prefab == "ruins_cavein_obstacle")
            .map(|&i| cands_c[i].2 .0)
            .collect();
        assert_eq!(pillars_c, vec![200, 201, 202, 203]);
        assert_eq!(trans_c, vec![300, 301, 302, 303]);

        // (d) Hazard-classified charge_barrier outsider (actually sorted at index >= 32)
        //     counts cleanly against the 8-barrier budget and must NEVER be admitted beyond 8
        //     even when abundant Pass 1 duplicate landed pickups exist in 0..32.
        let mut cands_d: Vec<_> = (0..24)
            .map(|i| mk_landed_pickup(100 + i, "rocks", 1.0 + i as f32))
            .collect();
        for k in 0..4u32 {
            let mut b = mk_barrier(200 + k, "pillar_ruins", 25.0 + k as f32, 2.35);
            b.3.light_radius = 1.0; // Tier 0 so all 32 baseline slots precede the outsider
            b.0 = ZeroCheatView::entity_priority_tier(&b.3);
            cands_d.push(b);
        }
        for k in 0..4u32 {
            let mut b = mk_barrier(300 + k, "ruins_cavein_obstacle", 29.0 + k as f32, 1.0);
            b.3.light_radius = 1.0;
            b.0 = ZeroCheatView::entity_priority_tier(&b.3);
            cands_d.push(b);
        }
        let mut hazard_barrier = mk_barrier(304, "ruins_cavein_obstacle", 33.0, 1.0);
        hazard_barrier.3.is_hazard_or_web = true;
        hazard_barrier.0 = ZeroCheatView::entity_priority_tier(&hazard_barrier.3);
        cands_d.push(hazard_barrier);
        sort_cands(&mut cands_d);
        let hazard_barrier_sorted_idx = cands_d
            .iter()
            .position(|c| c.2 == Guid(304))
            .expect("9th hazard-classified barrier must exist");
        assert!(
            hazard_barrier_sorted_idx >= 32,
            "9th hazard-classified barrier must actually sort as an outsider (got idx {hazard_barrier_sorted_idx})"
        );
        let chosen_d = ZeroCheatView::select_entity_slots(&cands_d, |c| (&c.3, c.4));
        assert_eq!(chosen_d.len(), 32);
        let total_barriers_d = chosen_d
            .iter()
            .filter(|&&i| cands_d[i].4.is_charge_barrier)
            .count();
        assert_eq!(
            total_barriers_d, 8,
            "hazard-classified barrier outsider must respect 8-barrier budget"
        );
        assert!(
            !chosen_d.contains(&hazard_barrier_sorted_idx),
            "9th hazard-classified barrier outsider must NOT be admitted beyond 8-barrier budget"
        );
    }

    #[test]
    fn overflow_selector_9_transient_baseline_preserves_legacy_barriers_and_rejects_fern() {
        // Codex counterexample: 23 landed pickups + 9 transient barriers in baseline (0..32),
        // 4 established pillars + 1 ordinary fern in outsiders (>= 32).
        // Must swap 4 farthest transient barriers 1-for-1 for the 4 pillars -> 4 established +
        // 5 nearest transient = 9 barriers, keep all 23 pickups intact, and NEVER evict a
        // baseline barrier merely to admit the ordinary fern.
        let mut cands: Vec<_> = (0..23)
            .map(|i| mk_landed_pickup(100 + i, "rocks", 1.0 + i as f32))
            .collect();
        for k in 0..9u32 {
            cands.push(mk_barrier(
                300 + k,
                "ruins_cavein_obstacle",
                24.0 + k as f32,
                1.0,
            ));
        }
        for k in 0..4u32 {
            cands.push(mk_barrier(200 + k, "pillar_ruins", 33.0 + k as f32, 2.35));
        }
        let fern_snap = ClientEntitySnap {
            guid: Guid(777),
            prefab: "cave_fern".to_owned(),
            prefab_hash: klei_hash("cave_fern"),
            x: 37.0,
            is_pickable: true,
            ..ClientEntitySnap::default()
        };
        cands.push((
            ZeroCheatView::entity_priority_tier(&fern_snap),
            37.0f64.to_bits(),
            Guid(777),
            fern_snap,
            EntitySelectMeta::default(),
        ));
        sort_cands(&mut cands);
        assert_eq!(cands[36].2, Guid(777));

        let chosen = ZeroCheatView::select_entity_slots(&cands, |c| (&c.3, c.4));
        assert_eq!(chosen.len(), 32);
        assert!(chosen.windows(2).all(|w| w[0] < w[1]));

        let guids: HashSet<u32> = chosen.iter().map(|&i| cands[i].2 .0).collect();
        for i in 0..23u32 {
            assert!(guids.contains(&(100 + i)), "pickup {} must remain intact", 100 + i);
        }
        let pillars: Vec<u32> = chosen
            .iter()
            .filter(|&&i| cands[i].3.prefab == "pillar_ruins")
            .map(|&i| cands[i].2 .0)
            .collect();
        let trans: Vec<u32> = chosen
            .iter()
            .filter(|&&i| cands[i].3.prefab == "ruins_cavein_obstacle")
            .map(|&i| cands[i].2 .0)
            .collect();
        assert_eq!(pillars, vec![200, 201, 202, 203], "all 4 established pillars admitted via 1:1 swap");
        assert_eq!(trans, vec![300, 301, 302, 303, 304], "5 nearest transient barriers preserved");
        assert_eq!(pillars.len() + trans.len(), 9, "total barrier count stays at legacy 9");
        assert!(!guids.contains(&777), "ordinary fern must NOT be admitted");
    }

    #[test]
    fn overflow_selector_excess_baseline_barriers_yield_to_live_designated_and_epic() {
        let mk_protected_wall = |guid: u32, x: f32| {
            let snap = ClientEntitySnap {
                guid: Guid(guid),
                prefab: "wall_ruins".to_owned(),
                prefab_hash: klei_hash("wall_ruins"),
                x,
                is_obstacle: true,
                is_structure: true,
                light_radius: 1.0, // Tier 0 & is_non_barrier_protected
                ..ClientEntitySnap::default()
            };
            (
                ZeroCheatView::entity_priority_tier(&snap),
                f64::from(x).to_bits(),
                Guid(guid),
                snap,
                EntitySelectMeta::default(),
            )
        };
        // Unprotected (rebalanceable) Tier-0 charge_barrier so it sorts inside 0..32 ahead of a
        // farther Tier-0 live designated target / live epic outsider, with zero pickups/fillers.
        let mk_tier0_unprotected_barrier = |guid: u32, prefab: &str, x: f32, phys_radius: f32| {
            let mut b = mk_barrier(guid, prefab, x, phys_radius);
            b.3.is_cooker_or_fire = true; // Tier 0, NOT is_non_barrier_protected, NOT pickup/filler
            b.0 = ZeroCheatView::entity_priority_tier(&b.3);
            b
        };

        // Case A & Case B: 23 protected walls + 9 unprotected transient barriers in baseline
        // (0 pickups/fillers) + 1 live designated target OR 1 live epic outsider at idx 32 ->
        // outsider IS rescued by evicting farthest 9th transient barrier (guid 308), dropping 9 -> 8.
        for is_designated in [true, false] {
            let mut cands: Vec<_> = (0..23)
                .map(|i| mk_protected_wall(100 + i, 1.0 + i as f32))
                .collect();
            for k in 0..9u32 {
                cands.push(mk_tier0_unprotected_barrier(
                    300 + k,
                    "ruins_cavein_obstacle",
                    24.0 + k as f32,
                    1.0,
                ));
            }
            let outsider = if is_designated {
                let snap = ClientEntitySnap {
                    guid: Guid(999),
                    prefab: "rook_nightmare".to_owned(),
                    prefab_hash: klei_hash("rook_nightmare"),
                    x: 33.0,
                    has_combat: true,
                    is_hostile: true,
                    is_designated_target: true,
                    ..ClientEntitySnap::default()
                };
                (
                    ZeroCheatView::entity_priority_tier(&snap),
                    33.0f64.to_bits(),
                    Guid(999),
                    snap,
                    EntitySelectMeta::default(),
                )
            } else {
                mk_boss(999, 33.0)
            };
            cands.push(outsider);
            sort_cands(&mut cands);
            let out_idx = cands.iter().position(|c| c.2 == Guid(999)).unwrap();
            assert_eq!(out_idx, 32, "target/epic must sort as outsider at index 32");

            let chosen = ZeroCheatView::select_entity_slots(&cands, |c| (&c.3, c.4));
            assert_eq!(chosen.len(), 32);
            assert!(chosen.windows(2).all(|w| w[0] < w[1]));

            let guids: HashSet<u32> = chosen.iter().map(|&i| cands[i].2 .0).collect();
            assert!(
                guids.contains(&999),
                "live {} outsider must be rescued via excess 9th barrier eviction",
                if is_designated { "designated target" } else { "epic" }
            );
            for i in 0..23u32 {
                assert!(guids.contains(&(100 + i)), "protected wall {} never evicted", 100 + i);
            }
            let remaining_barriers: Vec<u32> = chosen
                .iter()
                .filter(|&&i| cands[i].4.is_charge_barrier)
                .map(|&i| cands[i].2 .0)
                .collect();
            assert_eq!(
                remaining_barriers,
                vec![300, 301, 302, 303, 304, 305, 306, 307],
                "farthest 9th transient barrier (308) evicted, dropping barriers from 9 to 8"
            );
        }

        // Case C: Both categories exceed target (5 established + 5 transient = 10 > 8) with
        // 3 live designated outsiders -> evicts 2 excess barriers (1 from each category, farthest
        // overall first) to rescue first 2 targets, then stops at 8 barriers (4+4) for the 3rd!
        let mut cands_c: Vec<_> = (0..22)
            .map(|i| mk_protected_wall(100 + i, 1.0 + i as f32))
            .collect();
        for k in 0..5u32 {
            // Interleave distances: est at 23,25,27,29,31; trans at 24,26,28,30,32
            cands_c.push(mk_tier0_unprotected_barrier(
                200 + k,
                "pillar_ruins",
                23.0 + (2 * k) as f32,
                2.35,
            ));
            cands_c.push(mk_tier0_unprotected_barrier(
                300 + k,
                "ruins_cavein_obstacle",
                24.0 + (2 * k) as f32,
                1.0,
            ));
        }
        for k in 0..3u32 {
            let snap = ClientEntitySnap {
                guid: Guid(990 + k),
                prefab: "rook_nightmare".to_owned(),
                prefab_hash: klei_hash("rook_nightmare"),
                x: 33.0 + k as f32,
                has_combat: true,
                is_designated_target: true,
                ..ClientEntitySnap::default()
            };
            cands_c.push((
                ZeroCheatView::entity_priority_tier(&snap),
                f64::from(snap.x).to_bits(),
                Guid(990 + k),
                snap,
                EntitySelectMeta::default(),
            ));
        }
        sort_cands(&mut cands_c);
        let chosen_c = ZeroCheatView::select_entity_slots(&cands_c, |c| (&c.3, c.4));
        let guids_c: HashSet<u32> = chosen_c.iter().map(|&i| cands_c[i].2 .0).collect();
        assert!(guids_c.contains(&990) && guids_c.contains(&991), "first 2 targets rescued");
        assert!(!guids_c.contains(&992), "3rd target stops once barriers reach 8-barrier budget");
        assert!(!guids_c.contains(&304), "farthest transient (dist 32) evicted");
        assert!(!guids_c.contains(&204), "farthest established (dist 31) evicted");
        assert_eq!(
            chosen_c.iter().filter(|&&i| cands_c[i].4.is_charge_barrier).count(),
            8
        );
    }

    #[test]
    fn overflow_selector_duplicate_first_and_airborne_nonpickupable_not_evicted() {
        // 28 landed rocks + 3 unique landed pickups (flint, twigs, cutgrass) = 31 Tier-0 items,
        // plus 1 airborne falling rock (has_inventoryitem_tag=true, is_inventoryitem=false, Tier 1 -> baseline index 31!).
        // 4 farther pillar outsiders (Tier 1, indices 32..36) must evict duplicate landed rocks
        // and NEVER evict the airborne non-pickupable at index 31 or any nearest representative!
        let mut cands: Vec<_> = (0..28)
            .map(|i| mk_landed_pickup(100 + i, "rocks", 1.0 + i as f32 * 0.5))
            .collect();
        cands.push(mk_landed_pickup(200, "flint", 20.0));
        cands.push(mk_landed_pickup(201, "twigs", 21.0));
        cands.push(mk_landed_pickup(202, "cutgrass", 22.0));
        let airborne_snap = ClientEntitySnap {
            guid: Guid(555),
            prefab: "rocks".to_owned(),
            prefab_hash: klei_hash("rocks"),
            x: 2.0,
            z: 0.0,
            phys_radius: 0.25,
            is_inventoryitem: false,
            ..ClientEntitySnap::default()
        };
        let airborne_meta = EntitySelectMeta {
            is_charge_barrier: false,
            has_inventoryitem_tag: true,
        };
        assert_eq!(ZeroCheatView::entity_priority_tier(&airborne_snap), 1);
        cands.push((1, 2.0f64.to_bits(), Guid(555), airborne_snap, airborne_meta));
        for k in 0..4u32 {
            cands.push(mk_barrier(400 + k, "pillar_ruins", 10.0 + k as f32, 2.35));
        }
        sort_cands(&mut cands);
        assert_eq!(cands[31].2, Guid(555), "airborne rock sits at highest baseline slot 31");
        let chosen = ZeroCheatView::select_entity_slots(&cands, |c| (&c.3, c.4));
        let guids: HashSet<u32> = chosen.iter().map(|&i| cands[i].2 .0).collect();
        assert!(guids.contains(&100), "nearest rocks representative retained");
        assert!(guids.contains(&200), "unique flint representative retained");
        assert!(guids.contains(&201), "unique twigs representative retained");
        assert!(guids.contains(&202), "unique cutgrass representative retained");
        assert!(
            guids.contains(&555),
            "airborne non-pickupable (is_inventoryitem == false) MUST NOT be evicted"
        );
        for k in 0..4u32 {
            assert!(guids.contains(&(400 + k)), "pillar {} rescued", 400 + k);
        }

        // Exact no-landed-victims counterexample: 31 protected entities + 1 non-pickupable airborne
        // rock (has_inventoryitem_tag=true, is_inventoryitem=false) + 1 eligible barrier outsider
        // -> airborne rock is NOT treated as Tier-1 decorative filler and MUST NOT be evicted!
        let mut no_landed: Vec<_> = (0..31)
            .map(|i| {
                let s = ClientEntitySnap {
                    guid: Guid(600 + i),
                    prefab: "wall_ruins".to_owned(),
                    prefab_hash: klei_hash("wall_ruins"),
                    x: 1.0 + i as f32,
                    is_obstacle: true,
                    is_structure: true,
                    ..ClientEntitySnap::default()
                };
                (1u8, f64::from(s.x).to_bits(), Guid(600 + i), s, EntitySelectMeta::default())
            })
            .collect();
        let airborne_only = ClientEntitySnap {
            guid: Guid(557),
            prefab: "rocks".to_owned(),
            prefab_hash: klei_hash("rocks"),
            x: 32.0,
            is_inventoryitem: false,
            ..ClientEntitySnap::default()
        };
        no_landed.push((
            1,
            32.0f64.to_bits(),
            Guid(557),
            airborne_only,
            EntitySelectMeta {
                is_charge_barrier: false,
                has_inventoryitem_tag: true,
            },
        ));
        no_landed.push(mk_barrier(498, "pillar_ruins", 33.0, 2.35));
        sort_cands(&mut no_landed);
        assert_eq!(no_landed[31].2, Guid(557));
        let chosen_nl = ZeroCheatView::select_entity_slots(&no_landed, |c| (&c.3, c.4));
        assert_eq!(chosen_nl, (0..32).collect::<Vec<_>>());
        assert!(
            chosen_nl.iter().any(|&i| no_landed[i].2 == Guid(557)),
            "airborne debris with _inventoryitem tag MUST NOT be evicted as Tier-1 filler"
        );

        // Also test Pass 2 with 31 DISTINCT landed pickups + 1 airborne non-pickupable at idx 31
        // + 1 farther pillar outsider (idx 32): Pass 2 evicts farthest landed pickup (idx 30)
        // BEFORE Tier-1 filler, keeping the airborne rock at idx 31 untouched!
        let mut unique: Vec<_> = (0..31)
            .map(|i| mk_landed_pickup(100 + i, &format!("item_{i}"), 1.0 + i as f32))
            .collect();
        let airborne2 = ClientEntitySnap {
            guid: Guid(556),
            prefab: "rocks".to_owned(),
            prefab_hash: klei_hash("rocks"),
            x: 1.5,
            is_inventoryitem: false,
            ..ClientEntitySnap::default()
        };
        unique.push((1, 1.5f64.to_bits(), Guid(556), airborne2, airborne_meta));
        unique.push(mk_barrier(499, "pillar_ruins", 15.0, 2.35));
        sort_cands(&mut unique);
        assert_eq!(unique[31].2, Guid(556));
        let chosen_u = ZeroCheatView::select_entity_slots(&unique, |c| (&c.3, c.4));
        let guids_u: HashSet<u32> = chosen_u.iter().map(|&i| unique[i].2 .0).collect();
        assert!(guids_u.contains(&499), "pillar rescued via Pass 2 landed pickup eviction");
        assert!(guids_u.contains(&556), "airborne non-pickupable still untouched");
        assert!(!guids_u.contains(&130), "farthest unique landed pickup evicted");
    }

    #[test]
    fn overflow_selector_pass2_filler_walls_protected_and_hazard_pass1_only() {
        // 32 distinct landed pickups + 1 hazard-only outsider: Pass 1 has 0 duplicates and
        // hazards do NOT invoke Pass 2 -> legacy 0..32 untouched!
        let mut distinct: Vec<_> = (0..32)
            .map(|i| mk_landed_pickup(100 + i, &format!("item_{i}"), 1.0 + i as f32))
            .collect();
        let hazard = ClientEntitySnap {
            guid: Guid(888),
            prefab: "sporecloud".to_owned(),
            prefab_hash: klei_hash("sporecloud"),
            x: 33.0,
            is_hazard_or_web: true,
            ..ClientEntitySnap::default()
        };
        distinct.push((
            0,
            33.0f64.to_bits(),
            Guid(888),
            hazard,
            EntitySelectMeta::default(),
        ));
        sort_cands(&mut distinct);
        assert_eq!(
            ZeroCheatView::select_entity_slots(&distinct, |c| (&c.3, c.4)),
            (0..32).collect::<Vec<_>>()
        );

        // 20 walls (is_obstacle=true) + 12 ferns (Tier-1 decorative filler) + 4 pillar outsiders:
        // Pass 2 evicts 4 farthest ferns and leaves all 20 walls untouched.
        let mut mixed_t1: Vec<_> = (0..20)
            .map(|i| {
                let s = ClientEntitySnap {
                    guid: Guid(100 + i),
                    prefab: "wall_ruins".to_owned(),
                    prefab_hash: klei_hash("wall_ruins"),
                    x: 1.0 + i as f32,
                    is_obstacle: true,
                    is_structure: true,
                    ..ClientEntitySnap::default()
                };
                (1u8, f64::from(s.x).to_bits(), Guid(100 + i), s, EntitySelectMeta::default())
            })
            .collect();
        for i in 0..12u32 {
            let s = ClientEntitySnap {
                guid: Guid(200 + i),
                prefab: "cave_fern".to_owned(),
                prefab_hash: klei_hash("cave_fern"),
                x: 21.0 + i as f32,
                is_pickable: true,
                ..ClientEntitySnap::default()
            };
            mixed_t1.push((
                1u8,
                f64::from(s.x).to_bits(),
                Guid(200 + i),
                s,
                EntitySelectMeta::default(),
            ));
        }
        for k in 0..4u32 {
            mixed_t1.push(mk_barrier(400 + k, "pillar_ruins", 33.0 + k as f32, 2.35));
        }
        sort_cands(&mut mixed_t1);
        let chosen = ZeroCheatView::select_entity_slots(&mixed_t1, |c| (&c.3, c.4));
        let guids: HashSet<u32> = chosen.iter().map(|&i| mixed_t1[i].2 .0).collect();
        for i in 0..20u32 {
            assert!(guids.contains(&(100 + i)), "wall {} must not be evicted", 100 + i);
        }
        for k in 0..4u32 {
            assert!(guids.contains(&(400 + k)), "pillar {} rescued over ferns", 400 + k);
        }
        for evicted_fern in 208..212u32 {
            assert!(!guids.contains(&evicted_fern), "farthest fern {evicted_fern} evicted");
        }
    }

    #[test]
    fn overflow_selector_shuffled_determinism_and_aux_alignment() {
        #[derive(Clone)]
        struct CandWithAux {
            tier: u8,
            dist_bits: u64,
            guid: Guid,
            snap: ClientEntitySnap,
            meta: EntitySelectMeta,
            aux_tag: u32,
        }

        let mut base: Vec<CandWithAux> = (0..34)
            .map(|i| {
                let (t, d, g, s, meta) = mk_landed_pickup(100 + i, "rocks", 1.0 + i as f32 * 0.5);
                CandWithAux {
                    tier: t,
                    dist_bits: d,
                    guid: g,
                    snap: s,
                    meta,
                    aux_tag: g.0 ^ 0xA5A5,
                }
            })
            .collect();
        let (t, d, g, s, meta) = mk_boss(999, 25.0);
        base.push(CandWithAux {
            tier: t,
            dist_bits: d,
            guid: g,
            snap: s,
            meta,
            aux_tag: g.0 ^ 0xA5A5,
        });
        for k in 0..4u32 {
            let (t, d, g, s, meta) = mk_barrier(400 + k, "pillar_ruins", 8.0 + k as f32, 2.35);
            base.push(CandWithAux {
                tier: t,
                dist_bits: d,
                guid: g,
                snap: s,
                meta,
                aux_tag: g.0 ^ 0xA5A5,
            });
        }
        for k in 0..6u32 {
            let (t, d, g, s, meta) =
                mk_barrier(500 + k, "ruins_cavein_obstacle", 4.0 + k as f32, 1.0);
            base.push(CandWithAux {
                tier: t,
                dist_bits: d,
                guid: g,
                snap: s,
                meta,
                aux_tag: g.0 ^ 0xA5A5,
            });
        }

        let run_perm = |mut v: Vec<CandWithAux>| -> Vec<(u32, u32)> {
            v.sort_unstable_by_key(|c| (c.tier, c.dist_bits, c.guid.0));
            let chosen = ZeroCheatView::select_entity_slots(&v, |c| (&c.snap, c.meta));
            let mut out = Vec::with_capacity(chosen.len());
            let mut next_pick = chosen.into_iter().peekable();
            for (idx, item) in v.into_iter().enumerate() {
                if next_pick.peek() == Some(&idx) {
                    next_pick.next();
                    assert_eq!(item.aux_tag, item.guid.0 ^ 0xA5A5, "aux alignment preserved");
                    out.push((item.guid.0, item.aux_tag));
                }
            }
            out
        };

        let ref_out = run_perm(base.clone());
        assert_eq!(ref_out.len(), 32);
        let mut rev = base.clone();
        rev.reverse();
        assert_eq!(run_perm(rev), ref_out);
        for shift in [7usize, 13, 29] {
            let mut rot = base.clone();
            let len = rot.len();
            rot.rotate_left(shift % len);
            assert_eq!(run_perm(rot), ref_out);
        }
    }
}
