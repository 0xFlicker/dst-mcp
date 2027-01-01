//! JSON client snapshot adapter for live Don't Starve Together clients.
//!
//! Converts strictly client-visible JSON snapshots from `mod/scripts/dst_mcp/native_rl_host.lua`
//! into a canonical [`ZeroCheatView`], reuses 100% of [`ZeroCheatView::select_entity_slots`],
//! [`NativeActionMasks`], [`validate_native_masks`], and [`encode_native_v1_into`], and emits a
//! 1:1 slot-to-GUID dispatch table so Python/Lua never diverges from the encoded neural tensors.

use std::collections::{BTreeMap, HashSet};

use dst_core::{klei_hash, Guid};
use serde::{Deserialize, Serialize};

use crate::error::RlError;
use crate::latency::MAX_CLICK_RANGE;
use crate::zero_cheat::{
    encode_native_v1_into, is_valid_world_action, ClientEntitySnap, ClientInvSlot,
    ClientPlayerSnap, ClientRecipeSnap, ClientWorldEnv, EntitySelectMeta, EquipSlotKind,
    FoodTypeKind, FuelTypeKind, InvSlotKind, NativeActionMasks, PrimaryActionKind,
    TaskConditioning, TaskMode, ZeroCheatView, DEFAULT_ENTITY_OBS_RANGE, NATIVE_V1_MAX_ENT_SLOTS,
    NATIVE_V1_MAX_INV_SLOTS, NATIVE_V1_MAX_REC_SLOTS, NATIVE_V1_RAY_RANGE,
    SANDSTORM_VISION_RANGE_SQ,
};

/// Maximum accepted client snapshot JSON payload size (2 MiB).
pub const MAX_CLIENT_SNAPSHOT_JSON_BYTES: usize = 2 * 1024 * 1024;
/// Maximum entity candidates accepted in a single client snapshot.
pub const MAX_CLIENT_SNAPSHOT_ENTITIES: usize = 512;
/// Maximum recipe candidates accepted in a single client snapshot.
pub const MAX_CLIENT_SNAPSHOT_RECIPES: usize = 512;

fn default_true() -> bool {
    true
}

fn default_one_u32() -> u32 {
    1
}

fn default_one_f32() -> f32 {
    1.0
}

fn default_phys_radius() -> f32 {
    0.5
}

fn default_temp() -> f32 {
    25.0
}

fn default_hp() -> f32 {
    150.0
}

fn default_sanity() -> f32 {
    200.0
}

fn default_clr8() -> [f32; 8] {
    [NATIVE_V1_RAY_RANGE; 8]
}

fn default_ones8() -> [f32; 8] {
    [1.0; 8]
}

/// Optional planner task/mode conditioning + designated kill targets.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ClientSnapshotTask {
    #[serde(default = "default_task_mode")]
    pub mode: u8,
    #[serde(default)]
    pub waypoint: Option<[f32; 2]>,
    #[serde(default)]
    pub designated_guids: Vec<u32>,
}

fn default_task_mode() -> u8 {
    TaskMode::ForageSurvive as u8
}

/// Strictly client-visible local survivor state supplied by the live DST Lua client.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ClientSnapshotPlayer {
    #[serde(default)]
    pub guid: u32,
    pub x: f32,
    #[serde(default)]
    pub y: f32,
    pub z: f32,
    #[serde(default)]
    pub vx: f32,
    #[serde(default)]
    pub vz: f32,
    #[serde(default)]
    pub rot_deg: f32,
    #[serde(default = "default_hp")]
    pub hp: f32,
    #[serde(default = "default_hp")]
    pub hp_max: f32,
    #[serde(default = "default_hp")]
    pub hunger: f32,
    #[serde(default = "default_hp")]
    pub hunger_max: f32,
    #[serde(default = "default_sanity")]
    pub sanity: f32,
    #[serde(default = "default_sanity")]
    pub sanity_max: f32,
    #[serde(default)]
    pub wet_pct: f32,
    #[serde(default = "default_temp")]
    pub temperature: f32,
    #[serde(default = "default_true")]
    pub alive: bool,
    #[serde(default)]
    pub is_ghost: bool,
    #[serde(default)]
    pub moving: bool,
    #[serde(default)]
    pub busy: bool,
    #[serde(default)]
    pub attacking: bool,
    #[serde(default)]
    pub electrocuted: bool,
    #[serde(default)]
    pub frozen: bool,
    #[serde(default)]
    pub on_web: bool,
    #[serde(default)]
    pub on_road: bool,
    #[serde(default)]
    pub fire_dmg: bool,
    #[serde(default)]
    pub has_active_item: bool,
    #[serde(default)]
    pub free_main_slots: u8,
    #[serde(default)]
    pub free_overflow_slots: u8,
    #[serde(default)]
    pub has_overflow_container: bool,
    #[serde(default = "default_true")]
    pub in_light: bool,
    #[serde(default = "default_one_f32")]
    pub light_val: f32,
    #[serde(default)]
    pub vis_radius: Option<f32>,
    #[serde(default)]
    pub darkness_ticks: u32,
    #[serde(default)]
    pub has_nightvision: Option<bool>,
    #[serde(default)]
    pub inked: bool,
    #[serde(default)]
    pub in_storm_without_vision: bool,
    #[serde(default)]
    pub is_riding: bool,
    #[serde(default)]
    pub is_heavy_lifting: bool,
    #[serde(default)]
    pub has_torch_toss: bool,
    #[serde(default)]
    pub builder_busy: bool,
    #[serde(default)]
    pub has_pending_inv_rpc: bool,
}

/// Strictly client-visible world environment & 20u directional 8-ray sensors.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ClientSnapshotWorld {
    #[serde(default = "default_true")]
    pub is_day: bool,
    #[serde(default)]
    pub is_dusk: bool,
    #[serde(default)]
    pub is_night: bool,
    #[serde(default)]
    pub time_in_phase: f32,
    #[serde(default)]
    pub cycles: u32,
    #[serde(default)]
    pub is_caves: bool,
    #[serde(default)]
    pub season_index: u8,
    #[serde(default)]
    pub is_raining: bool,
    #[serde(default = "default_clr8")]
    pub clr8: [f32; 8],
    #[serde(default = "default_ones8")]
    pub light8: [f32; 8],
    #[serde(default = "default_ones8")]
    pub web8: [f32; 8],
}

impl Default for ClientSnapshotWorld {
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
            clr8: default_clr8(),
            light8: default_ones8(),
            web8: default_ones8(),
        }
    }
}

/// One occupied client inventory slot (`slot` in `0..32`).
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ClientSnapshotInvItem {
    pub slot: usize,
    pub guid: u32,
    pub prefab: String,
    #[serde(default = "default_one_u32")]
    pub count: u32,
    #[serde(default = "default_one_u32")]
    pub max_stack: u32,
    #[serde(default = "default_one_f32")]
    pub pct: f32,
    #[serde(default)]
    pub is_edible: bool,
    #[serde(default)]
    pub food_type: Option<String>,
    #[serde(default)]
    pub is_meat_aggro: bool,
    #[serde(default)]
    pub is_fast_eat: bool,
    #[serde(default)]
    pub eat_hp: f32,
    #[serde(default)]
    pub eat_hunger: f32,
    #[serde(default)]
    pub eat_sanity: f32,
    #[serde(default)]
    pub healer_hp: f32,
    #[serde(default)]
    pub is_equippable: bool,
    #[serde(default)]
    pub equip_slot: Option<String>,
    #[serde(default)]
    pub weapon_dmg: f32,
    #[serde(default)]
    pub weapon_range: f32,
    #[serde(default)]
    pub armor_absorb: f32,
    #[serde(default = "default_one_f32")]
    pub speed_mult: f32,
    #[serde(default)]
    pub tool_mask: u8,
    #[serde(default)]
    pub light_active: bool,
    #[serde(default)]
    pub light_radius: f32,
    #[serde(default)]
    pub fuel_type: Option<String>,
    #[serde(default)]
    pub fuel_value: f32,
    #[serde(default)]
    pub fuel_tag: Option<String>,
    #[serde(default)]
    pub accepts_fuel_type: Option<String>,
    #[serde(default)]
    pub accepts_fuel_tags: Vec<String>,
    #[serde(default)]
    pub is_wet_fuel: bool,
    #[serde(default)]
    pub cannot_drop: bool,
    #[serde(default)]
    pub prevent_unequipping: bool,
    #[serde(default)]
    pub equip_restricted: bool,
    #[serde(default)]
    pub has_nightvision: bool,
    #[serde(default)]
    pub can_repair: bool,
    #[serde(default)]
    pub repair_source_tags: Vec<String>,
    #[serde(default)]
    pub is_repairable: bool,
    #[serde(default)]
    pub repair_target_tags: Vec<String>,
    #[serde(default)]
    pub can_sew: bool,
    #[serde(default)]
    pub is_sewable: bool,
    #[serde(default)]
    pub can_cook_item: bool,
    #[serde(default)]
    pub can_deploy: bool,
    #[serde(default)]
    pub can_toss_torch: bool,
    #[serde(default)]
    pub toss_target: Option<[f32; 2]>,
    #[serde(default)]
    pub equip_action: Option<String>,
    #[serde(default)]
    pub use_action: Option<String>,
}

/// Strictly client-visible entity candidate within 34u 3D sight sphere.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ClientSnapshotEntity {
    pub guid: u32,
    pub prefab: String,
    #[serde(default)]
    pub anim: String,
    #[serde(default)]
    pub anim_frame: u32,
    pub x: f32,
    #[serde(default)]
    pub y: f32,
    pub z: f32,
    #[serde(default)]
    pub vx: f32,
    #[serde(default)]
    pub vz: f32,
    #[serde(default)]
    pub rot_deg: f32,
    #[serde(default = "default_phys_radius")]
    pub phys_radius: f32,
    #[serde(default)]
    pub moving: bool,
    #[serde(default)]
    pub attacking: bool,
    #[serde(default)]
    pub is_dead_or_corpse: bool,
    #[serde(default)]
    pub is_hostile: bool,
    #[serde(default)]
    pub is_aggroed: bool,
    #[serde(default)]
    pub has_combat: bool,
    #[serde(default)]
    pub is_monster: bool,
    #[serde(default)]
    pub is_epic: bool,
    #[serde(default)]
    pub is_character_or_player: bool,
    #[serde(default)]
    pub is_inventoryitem: bool,
    #[serde(default)]
    pub is_pickable: bool,
    #[serde(default)]
    pub is_workable: bool,
    #[serde(default)]
    pub is_structure: bool,
    #[serde(default)]
    pub is_container: bool,
    #[serde(default)]
    pub is_cooker_or_fire: bool,
    #[serde(default)]
    pub accepts_fuel_type: Option<String>,
    #[serde(default)]
    pub accepts_fuel_tags: Vec<String>,
    #[serde(default)]
    pub repair_target_tags: Vec<String>,
    #[serde(default)]
    pub is_sewable: bool,
    #[serde(default)]
    pub light_radius: f32,
    #[serde(default)]
    pub effect_radius: Option<f32>,
    #[serde(default)]
    pub is_obstacle: bool,
    #[serde(default)]
    pub is_hazard_or_web: bool,
    #[serde(default)]
    pub primary_action: Option<String>,
    #[serde(default)]
    pub primary_kind: Option<PrimaryActionKind>,
    #[serde(default)]
    pub secondary_action: Option<String>,
    #[serde(default)]
    pub is_designated_target: bool,
    #[serde(default)]
    pub is_charge_barrier: bool,
    #[serde(default)]
    pub has_inventoryitem_tag: bool,
    #[serde(default)]
    pub is_trader: bool,
}

/// Dynamic menu-craftable recipe entry from `AllRecipes` + `replica.builder`.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ClientSnapshotRecipe {
    pub name: String,
    #[serde(default)]
    pub can_build: bool,
    #[serde(default)]
    pub knows_recipe: bool,
    #[serde(default)]
    pub sortkey: f64,
    #[serde(default)]
    pub num_ingredients: u8,
    #[serde(default)]
    pub is_light_or_fire: bool,
    #[serde(default)]
    pub is_tool_or_weapon: bool,
    #[serde(default)]
    pub is_armor: bool,
    #[serde(default)]
    pub is_structure_or_survival: bool,
}

/// Complete client snapshot JSON request decoded by `dst_encode_client_snapshot_json`.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ClientSnapshotInput {
    #[serde(default)]
    pub tick: u64,
    #[serde(default)]
    pub task: ClientSnapshotTask,
    pub player: ClientSnapshotPlayer,
    #[serde(default)]
    pub world: ClientSnapshotWorld,
    #[serde(default)]
    pub inv: Vec<ClientSnapshotInvItem>,
    #[serde(default)]
    pub entities: Vec<ClientSnapshotEntity>,
    #[serde(default)]
    pub recipes: Vec<ClientSnapshotRecipe>,
}

/// Selected entity dispatch entry aligned 1:1 with encoded `ent_obs[slot]`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct DispatchEntityEntry {
    pub slot: usize,
    pub guid: u32,
    pub prefab: String,
    pub x: f32,
    pub z: f32,
    pub primary_action: Option<String>,
    pub secondary_action: Option<String>,
}

/// Occupied inventory dispatch entry aligned 1:1 with encoded `inv_obs[slot]`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct DispatchInvEntry {
    pub slot: usize,
    pub guid: u32,
    pub prefab: String,
    pub equip_action: Option<String>,
    pub use_action: Option<String>,
    pub toss_target: Option<[f32; 2]>,
}

/// Selected recipe dispatch entry aligned 1:1 with encoded `rec_obs[slot]`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct DispatchRecipeEntry {
    pub slot: usize,
    pub name: String,
    pub can_build: bool,
}

/// Slot-to-GUID/action dispatch table emitted alongside encoded tensors.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct ClientSnapshotDispatchMeta {
    pub entities: Vec<DispatchEntityEntry>,
    pub inv: Vec<DispatchInvEntry>,
    pub inv_apply_inv_actions: BTreeMap<String, String>,
    pub inv_apply_world_actions: BTreeMap<String, String>,
    pub recipes: Vec<DispatchRecipeEntry>,
}

fn check_finite_f32(val: f32, field: &str) -> Result<(), RlError> {
    if !val.is_finite() {
        return Err(RlError::InvalidArg(format!(
            "client snapshot field {field} must be finite, got {val}"
        )));
    }
    Ok(())
}

fn infer_primary_kind(action: Option<&str>) -> PrimaryActionKind {
    match action {
        None => PrimaryActionKind::None,
        Some("ATTACK") => PrimaryActionKind::Attack,
        Some("PICKUP") => PrimaryActionKind::Pickup,
        Some("PICK" | "HARVEST") => PrimaryActionKind::PickOrHarvest,
        Some("CHOP" | "MINE" | "DIG" | "HAMMER") => PrimaryActionKind::Work,
        Some(_) => PrimaryActionKind::Other,
    }
}

fn normalized_non_empty(s: Option<String>) -> Option<String> {
    s.filter(|v| !v.is_empty())
}

/// Builds a canonical [`ZeroCheatView`] and 1:1 [`ClientSnapshotDispatchMeta`] from a parsed
/// [`ClientSnapshotInput`], reusing `ZeroCheatView`'s exact 2-tier priority sort, 32-slot
/// `charge_barrier` overflow rescue, and Build `768999` mask construction.
pub fn build_zero_cheat_view_from_snapshot(
    input: ClientSnapshotInput,
) -> Result<(ZeroCheatView, ClientSnapshotDispatchMeta), RlError> {
    let mode = TaskMode::from_u8(input.task.mode).ok_or_else(|| {
        RlError::InvalidArg(format!(
            "client snapshot task.mode must be 0..=4, got {}",
            input.task.mode
        ))
    })?;
    if let Some([wx, wz]) = input.task.waypoint {
        check_finite_f32(wx, "task.waypoint[0]")?;
        check_finite_f32(wz, "task.waypoint[1]")?;
    }
    if input.world.season_index > 3 {
        return Err(RlError::InvalidArg(format!(
            "client snapshot world.season_index must be 0..=3, got {}",
            input.world.season_index
        )));
    }
    if input.entities.len() > MAX_CLIENT_SNAPSHOT_ENTITIES {
        return Err(RlError::InvalidArg(format!(
            "client snapshot entities length {} exceeds limit {MAX_CLIENT_SNAPSHOT_ENTITIES}",
            input.entities.len()
        )));
    }
    if input.recipes.len() > MAX_CLIENT_SNAPSHOT_RECIPES {
        return Err(RlError::InvalidArg(format!(
            "client snapshot recipes length {} exceeds limit {MAX_CLIENT_SNAPSHOT_RECIPES}",
            input.recipes.len()
        )));
    }

    let p_in = &input.player;
    check_finite_f32(p_in.x, "player.x")?;
    check_finite_f32(p_in.y, "player.y")?;
    check_finite_f32(p_in.z, "player.z")?;
    check_finite_f32(p_in.vx, "player.vx")?;
    check_finite_f32(p_in.vz, "player.vz")?;
    check_finite_f32(p_in.rot_deg, "player.rot_deg")?;
    check_finite_f32(p_in.hp, "player.hp")?;
    check_finite_f32(p_in.hp_max, "player.hp_max")?;
    check_finite_f32(p_in.hunger, "player.hunger")?;
    check_finite_f32(p_in.hunger_max, "player.hunger_max")?;
    check_finite_f32(p_in.sanity, "player.sanity")?;
    check_finite_f32(p_in.sanity_max, "player.sanity_max")?;
    check_finite_f32(p_in.wet_pct, "player.wet_pct")?;
    check_finite_f32(p_in.temperature, "player.temperature")?;
    check_finite_f32(p_in.light_val, "player.light_val")?;
    if let Some(vr) = p_in.vis_radius {
        check_finite_f32(vr, "player.vis_radius")?;
    }
    check_finite_f32(input.world.time_in_phase, "world.time_in_phase")?;
    for k in 0..8 {
        check_finite_f32(input.world.clr8[k], "world.clr8")?;
        check_finite_f32(input.world.light8[k], "world.light8")?;
        check_finite_f32(input.world.web8[k], "world.web8")?;
    }

    // 1. Fixed 32-slot inventory
    let mut inv_slots: Vec<Option<ClientInvSlot>> = vec![None; NATIVE_V1_MAX_INV_SLOTS];
    for item in input.inv {
        if item.slot >= NATIVE_V1_MAX_INV_SLOTS {
            return Err(RlError::InvalidArg(format!(
                "client snapshot inv slot {} out of range 0..32",
                item.slot
            )));
        }
        if inv_slots[item.slot].is_some() {
            return Err(RlError::InvalidArg(format!(
                "client snapshot duplicate inv slot {}",
                item.slot
            )));
        }
        check_finite_f32(item.pct, "inv.pct")?;
        let slot_kind = match item.slot {
            0 => InvSlotKind::Hands,
            1 => InvSlotKind::Head,
            2 => InvSlotKind::Body,
            3..=17 => InvSlotKind::Main,
            _ => InvSlotKind::Overflow,
        };
        let prefab_hash = if item.prefab.is_empty() {
            0
        } else {
            klei_hash(&item.prefab)
        };
        let fuel_tag = normalized_non_empty(item.fuel_tag);
        let fuel_type = match item.fuel_type.as_deref() {
            Some(ft) => FuelTypeKind::from_dst_name(ft),
            None => fuel_tag
                .as_deref()
                .map(FuelTypeKind::from_dst_name)
                .unwrap_or(FuelTypeKind::None),
        };
        let accepts_fuel_type = match item.accepts_fuel_type.as_deref() {
            Some(aft) => FuelTypeKind::from_dst_name(aft),
            None => item
                .accepts_fuel_tags
                .first()
                .map(|s| FuelTypeKind::from_dst_name(s))
                .unwrap_or(FuelTypeKind::None),
        };
        let food_type = item
            .food_type
            .as_deref()
            .map(FoodTypeKind::from_dst_name)
            .unwrap_or(FoodTypeKind::None);
        let equip_slot = item
            .equip_slot
            .as_deref()
            .map(EquipSlotKind::from_dst_name)
            .unwrap_or(EquipSlotKind::None);
        let mut repair_target_tags = item.repair_target_tags;
        repair_target_tags.sort_unstable();

        // Derive canonical equip_action if omitted on equippable/equipped slots.
        let mut equip_action = normalized_non_empty(item.equip_action);
        if equip_action.is_none() {
            if item.slot < 3 {
                if !item.prevent_unequipping {
                    equip_action = Some("UNEQUIP".to_owned());
                }
            } else if item.is_equippable && !item.equip_restricted {
                equip_action = Some("EQUIP".to_owned());
            }
        }
        let expected_eq = if item.slot < 3 { "UNEQUIP" } else { "EQUIP" };
        if equip_action.as_deref() != Some(expected_eq) {
            equip_action = None;
        }

        let raw_use_action = normalized_non_empty(item.use_action);
        let valid_toss_target = item
            .toss_target
            .filter(|&[tx, tz]| tx.is_finite() && tz.is_finite());
        let use_action = match raw_use_action.as_deref() {
            Some("EAT") if item.is_edible => raw_use_action,
            Some("HEAL") if item.healer_hp.is_finite() && item.healer_hp > 0.0 => raw_use_action,
            Some("PLAY" | "READ" | "CASTSPELL") => raw_use_action,
            Some("TURNON" | "TURNOFF") if !(item.is_equippable && item.slot >= 3) => raw_use_action,
            Some("TOSS")
                if item.slot == 0
                    && p_in.has_torch_toss
                    && !p_in.has_active_item
                    && item.is_equippable
                    && equip_slot == EquipSlotKind::Hands
                    && !item.prevent_unequipping
                    && !item.equip_restricted
                    && item.can_toss_torch
                    && item.pct > 0.0
                    && valid_toss_target.is_some() =>
            {
                raw_use_action
            }
            _ => None,
        };
        let toss_target = if matches!(use_action.as_deref(), Some("TOSS" | "CASTSPELL")) {
            valid_toss_target
        } else {
            None
        };

        inv_slots[item.slot] = Some(ClientInvSlot {
            guid: Guid(item.guid),
            slot_kind,
            prefab: item.prefab,
            prefab_hash,
            count: item.count,
            max_stack: item.max_stack,
            pct: item.pct,
            is_edible: item.is_edible,
            food_type,
            is_meat_aggro: item.is_meat_aggro,
            is_fast_eat: item.is_fast_eat,
            eat_hp: item.eat_hp,
            eat_hunger: item.eat_hunger,
            eat_sanity: item.eat_sanity,
            healer_hp: item.healer_hp,
            is_equippable: item.is_equippable,
            equip_slot,
            weapon_dmg: item.weapon_dmg,
            weapon_range: item.weapon_range,
            armor_absorb: item.armor_absorb,
            speed_mult: item.speed_mult,
            tool_mask: item.tool_mask,
            light_active: item.light_active,
            light_radius: item.light_radius,
            fuel_type,
            fuel_value: if fuel_tag.is_some() || fuel_type != FuelTypeKind::None {
                item.fuel_value
            } else {
                0.0
            },
            accepts_fuel_type,
            fuel_tag,
            accepts_fuel_tags: item.accepts_fuel_tags,
            is_wet_fuel: item.is_wet_fuel,
            cannot_drop: item.cannot_drop,
            prevent_unequipping: item.prevent_unequipping,
            equip_restricted: item.equip_restricted,
            has_nightvision: item.has_nightvision,
            can_repair: item.can_repair,
            repair_source_tags: item.repair_source_tags,
            is_repairable: item.is_repairable,
            repair_target_tags,
            can_sew: item.can_sew,
            is_sewable: item.is_sewable,
            can_cook_item: item.can_cook_item,
            can_deploy: item.can_deploy,
            can_toss_torch: item.can_toss_torch,
            toss_target,
            equip_action,
            use_action,
        });
    }

    // F-008: Clear stowed EQUIP if destination equipped slot is locked.
    let locked_equip_slots = [
        inv_slots[0].as_ref().is_some_and(|s| s.prevent_unequipping),
        inv_slots[1].as_ref().is_some_and(|s| s.prevent_unequipping),
        inv_slots[2].as_ref().is_some_and(|s| s.prevent_unequipping),
    ];
    for slot in inv_slots.iter_mut().skip(3).flatten() {
        if slot.equip_restricted
            || !slot.is_equippable
            || slot
                .equip_slot
                .equipped_slot_index()
                .is_some_and(|dst_idx| locked_equip_slots[dst_idx])
        {
            slot.equip_action = None;
        }
    }

    let player_has_nightvision = p_in.has_nightvision.unwrap_or_else(|| {
        inv_slots
            .iter()
            .take(3)
            .flatten()
            .any(|it| it.has_nightvision)
    });
    let vis_radius = p_in.vis_radius.unwrap_or_else(|| {
        ZeroCheatView::compute_vis_radius(
            p_in.inked,
            p_in.in_storm_without_vision,
            player_has_nightvision,
            p_in.in_light,
            p_in.light_val,
        )
    });

    let player = ClientPlayerSnap {
        guid: Guid(p_in.guid),
        x: p_in.x,
        z: p_in.z,
        vx: p_in.vx,
        vz: p_in.vz,
        rot_deg: p_in.rot_deg,
        hp: p_in.hp,
        hp_max: p_in.hp_max,
        hunger: p_in.hunger,
        hunger_max: p_in.hunger_max,
        sanity: p_in.sanity,
        sanity_max: p_in.sanity_max,
        wet_pct: p_in.wet_pct,
        temperature: p_in.temperature,
        alive: p_in.alive,
        is_ghost: p_in.is_ghost,
        moving: p_in.moving,
        busy: p_in.busy,
        attacking: p_in.attacking,
        electrocuted: p_in.electrocuted,
        frozen: p_in.frozen,
        on_web: p_in.on_web,
        on_road: p_in.on_road,
        fire_dmg: p_in.fire_dmg,
        has_active_item: p_in.has_active_item,
        free_main_slots: p_in.free_main_slots,
        free_overflow_slots: p_in.free_overflow_slots,
        has_overflow_container: p_in.has_overflow_container,
        in_light: p_in.in_light,
        light_val: p_in.light_val,
        vis_radius,
        darkness_ticks: p_in.darkness_ticks,
        has_nightvision: player_has_nightvision,
        inked: p_in.inked,
        in_storm_without_vision: p_in.in_storm_without_vision,
        is_riding: p_in.is_riding,
        is_heavy_lifting: p_in.is_heavy_lifting,
        has_torch_toss: p_in.has_torch_toss,
        task: TaskConditioning {
            mode,
            waypoint: input.task.waypoint,
        },
    };

    let can_act =
        player.alive && !player.is_ghost && !player.busy && !player.frozen && !player.electrocuted;

    // 2. 2-tier entity priority sort + deterministic 32-slot overflow rescue (EXACT sim_bridge parity!)
    #[derive(Clone, Copy)]
    struct EntAux {
        is_charge_barrier: bool,
        has_inventoryitem_tag: bool,
        is_trader: bool,
    }

    let designated_set: HashSet<u32> = input.task.designated_guids.into_iter().collect();
    let max_range_sq = f64::from(DEFAULT_ENTITY_OBS_RANGE) * f64::from(DEFAULT_ENTITY_OBS_RANGE);
    let storm_range_sq = f64::from(SANDSTORM_VISION_RANGE_SQ);
    let mut ranked: Vec<(u8, u64, Guid, ClientEntitySnap, EntAux)> =
        Vec::with_capacity(input.entities.len());

    for ent in input.entities {
        check_finite_f32(ent.x, "entities[].x")?;
        check_finite_f32(ent.y, "entities[].y")?;
        check_finite_f32(ent.z, "entities[].z")?;
        check_finite_f32(ent.vx, "entities[].vx")?;
        check_finite_f32(ent.vz, "entities[].vz")?;
        check_finite_f32(ent.rot_deg, "entities[].rot_deg")?;
        check_finite_f32(ent.phys_radius, "entities[].phys_radius")?;
        check_finite_f32(ent.light_radius, "entities[].light_radius")?;
        if let Some(er) = ent.effect_radius {
            check_finite_f32(er, "entities[].effect_radius")?;
        }
        if player.inked {
            continue;
        }
        if ent.guid == p_in.guid && p_in.guid != 0 {
            continue;
        }
        let d2 = ZeroCheatView::dist_sq_3d_f64(p_in.x, p_in.y, p_in.z, ent.x, ent.y, ent.z);
        if !d2.is_finite() || d2 > max_range_sq {
            continue;
        }
        if player.in_storm_without_vision {
            let d2_xz = ZeroCheatView::dist_sq_xz_f64(p_in.x, p_in.z, ent.x, ent.z);
            if !d2_xz.is_finite() || d2_xz >= storm_range_sq {
                continue;
            }
        }
        let d3_bits = d2.sqrt().to_bits();
        let prefab_hash = if ent.prefab.is_empty() {
            0
        } else {
            klei_hash(&ent.prefab)
        };
        let anim_hash = if ent.anim.is_empty() {
            0
        } else {
            klei_hash(&ent.anim)
        };
        let accepts_fuel_type = match ent.accepts_fuel_type.as_deref() {
            Some(aft) => FuelTypeKind::from_dst_name(aft),
            None => ent
                .accepts_fuel_tags
                .first()
                .map(|s| FuelTypeKind::from_dst_name(s))
                .unwrap_or(FuelTypeKind::None),
        };
        let mut repair_target_tags = ent.repair_target_tags;
        repair_target_tags.sort_unstable();

        let primary_action = normalized_non_empty(ent.primary_action)
            .filter(|a| is_valid_world_action(a) && !(a == "ATTACK" && ent.is_dead_or_corpse));
        let secondary_action = normalized_non_empty(ent.secondary_action).filter(|a| {
            is_valid_world_action(a)
                && primary_action.as_deref() != Some(a.as_str())
                && !(a == "ATTACK" && ent.is_dead_or_corpse)
        });
        let primary_kind = ent
            .primary_kind
            .unwrap_or_else(|| infer_primary_kind(primary_action.as_deref()));
        let g = Guid(ent.guid);
        let snap = ClientEntitySnap {
            guid: g,
            prefab: ent.prefab,
            prefab_hash,
            anim: ent.anim,
            anim_hash,
            anim_frame: ent.anim_frame,
            x: ent.x,
            z: ent.z,
            vx: ent.vx,
            vz: ent.vz,
            rot_deg: ent.rot_deg,
            phys_radius: ent.phys_radius,
            moving: ent.moving,
            attacking: ent.attacking,
            is_dead_or_corpse: ent.is_dead_or_corpse,
            is_hostile: ent.is_hostile,
            is_aggroed: ent.is_aggroed,
            has_combat: ent.has_combat,
            is_monster: ent.is_monster,
            is_epic: ent.is_epic,
            is_character_or_player: ent.is_character_or_player,
            is_inventoryitem: ent.is_inventoryitem,
            is_pickable: ent.is_pickable,
            is_workable: ent.is_workable,
            is_structure: ent.is_structure,
            is_container: ent.is_container,
            is_cooker_or_fire: ent.is_cooker_or_fire,
            accepts_fuel_type,
            accepts_fuel_tags: ent.accepts_fuel_tags,
            repair_target_tags,
            is_sewable: ent.is_sewable,
            light_radius: ent.light_radius,
            effect_radius: ent.effect_radius.unwrap_or(ent.phys_radius),
            is_obstacle: ent.is_obstacle,
            is_hazard_or_web: ent.is_hazard_or_web,
            primary_action,
            primary_kind,
            secondary_action,
            is_designated_target: ent.is_designated_target || designated_set.contains(&ent.guid),
        };
        let tier = ZeroCheatView::entity_priority_tier(&snap);
        ranked.push((
            tier,
            d3_bits,
            g,
            snap,
            EntAux {
                is_charge_barrier: ent.is_charge_barrier,
                has_inventoryitem_tag: ent.has_inventoryitem_tag || ent.is_inventoryitem,
                is_trader: ent.is_trader,
            },
        ));
    }

    ranked.sort_unstable_by_key(|(tier, d3_bits, g, _, _)| (*tier, *d3_bits, g.0));
    let chosen = ZeroCheatView::select_entity_slots(&ranked, |(_, _, _, snap, aux)| {
        (
            snap,
            EntitySelectMeta {
                is_charge_barrier: aux.is_charge_barrier,
                has_inventoryitem_tag: aux.has_inventoryitem_tag,
            },
        )
    });

    let mut entities: Vec<ClientEntitySnap> = Vec::with_capacity(chosen.len());
    let mut ent_aux: Vec<EntAux> = Vec::with_capacity(chosen.len());
    let mut next_pick = chosen.into_iter().peekable();
    for (idx, (_, _, _, snap, aux)) in ranked.into_iter().enumerate() {
        if next_pick.peek() == Some(&idx) {
            next_pick.next();
            entities.push(snap);
            ent_aux.push(aux);
        }
    }

    // 3. Recipes: buildable-first, then known-first, then (sortkey, name), capped to 24.
    let mut sorted_recipes = input.recipes;
    for r in &sorted_recipes {
        if !r.sortkey.is_finite() {
            return Err(RlError::InvalidArg(format!(
                "client snapshot recipe {} has non-finite sortkey",
                r.name
            )));
        }
    }
    sorted_recipes.retain(|r| !r.name.is_empty() && r.name == r.name.trim());
    let allow_build = can_act && !p_in.builder_busy && !p_in.has_pending_inv_rpc;
    for r in &mut sorted_recipes {
        if !allow_build {
            r.can_build = false;
        }
    }
    sorted_recipes.sort_by(|a, b| {
        (!a.can_build, !a.knows_recipe)
            .cmp(&(!b.can_build, !b.knows_recipe))
            .then_with(|| a.sortkey.total_cmp(&b.sortkey))
            .then_with(|| a.name.cmp(&b.name))
    });
    let recipes: Vec<ClientRecipeSnap> = sorted_recipes
        .into_iter()
        .take(NATIVE_V1_MAX_REC_SLOTS)
        .map(|r| {
            let name_hash = klei_hash(&r.name);
            ClientRecipeSnap {
                name: r.name,
                name_hash,
                can_build: r.can_build,
                knows_recipe: r.knows_recipe,
                num_ingredients: r.num_ingredients,
                is_light_or_fire: r.is_light_or_fire,
                is_tool_or_weapon: r.is_tool_or_weapon,
                is_armor: r.is_armor,
                is_structure_or_survival: r.is_structure_or_survival,
            }
        })
        .collect();

    // 4. Build exact 9-verb legal `NativeActionMasks` matching `sim_bridge.rs` 1:1.
    let mut masks = NativeActionMasks::default();
    let click_range_sq = MAX_CLICK_RANGE * MAX_CLICK_RANGE;
    if can_act {
        for (j, ent) in entities.iter().enumerate() {
            let dx = ent.x - player.x;
            let dz = ent.z - player.z;
            if dx * dx + dz * dz <= click_range_sq {
                if ent.primary_action.is_some() {
                    masks.world_primary_mask[j] = 1;
                }
                if ent.secondary_action.is_some() && ent.secondary_action != ent.primary_action {
                    masks.world_secondary_mask[j] = 1;
                }
            }
        }

        for (i, slot_opt) in inv_slots.iter().enumerate() {
            let Some(slot) = slot_opt.as_ref() else {
                continue;
            };
            let equip_blocked = if i < 3 {
                slot.prevent_unequipping
            } else {
                !slot.is_equippable
                    || slot.equip_restricted
                    || slot
                        .equip_slot
                        .equipped_slot_index()
                        .is_some_and(|dst_idx| locked_equip_slots[dst_idx])
            };
            if !equip_blocked {
                if let Some(ref eq_act) = slot.equip_action {
                    masks.inv_equip_mask[i] = 1;
                    masks.inv_equip_actions[i] = Some(eq_act.clone());
                }
            }
            if let Some(ref u_act) = slot.use_action {
                masks.inv_use_mask[i] = 1;
                masks.inv_use_actions[i] = Some(u_act.clone());
            }
            if !slot.cannot_drop && !(i < 3 && slot.prevent_unequipping) {
                masks.inv_drop_mask[i] = 1;
            }
        }

        for src in 0..NATIVE_V1_MAX_INV_SLOTS {
            let Some(src_it) = inv_slots[src].as_ref() else {
                continue;
            };
            for dst in 0..NATIVE_V1_MAX_INV_SLOTS {
                if src == dst {
                    continue;
                }
                let Some(dst_it) = inv_slots[dst].as_ref() else {
                    continue;
                };
                let action: Option<&'static str> = if (0.0..1.0).contains(&dst_it.pct) {
                    if let Some(fuel_act) = src_it.fuel_action_for_tags(&dst_it.accepts_fuel_tags) {
                        Some(fuel_act)
                    } else if (player.is_riding || !player.is_heavy_lifting)
                        && dst_it.is_repairable
                        && src_it.can_repair_target_tags(&dst_it.repair_target_tags)
                    {
                        Some("REPAIR")
                    } else if src_it.can_sew && dst_it.is_sewable {
                        Some("SEW")
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(act) = action {
                    masks.inv_apply_inv_mask[src * NATIVE_V1_MAX_INV_SLOTS + dst] = 1;
                    masks
                        .inv_apply_inv_actions
                        .insert((src as u8, dst as u8), act.to_owned());
                }
            }
        }

        for src in 0..NATIVE_V1_MAX_INV_SLOTS {
            let Some(src_it) = inv_slots[src].as_ref() else {
                continue;
            };
            let src_equipped = src < 3
                || matches!(
                    src_it.slot_kind,
                    InvSlotKind::Hands | InvSlotKind::Head | InvSlotKind::Body
                );
            for (j, ent) in entities.iter().enumerate() {
                let dx = ent.x - player.x;
                let dz = ent.z - player.z;
                if dx * dx + dz * dz > click_range_sq {
                    continue;
                }
                let action: Option<&'static str> =
                    if let Some(fuel_act) = src_it.fuel_action_for_tags(&ent.accepts_fuel_tags) {
                        Some(fuel_act)
                    } else if src_it.can_cook_item && ent.is_cooker_or_fire {
                        Some("COOK")
                    } else if !player.is_riding
                        && !player.is_heavy_lifting
                        && src_it.can_repair_target_tags(&ent.repair_target_tags)
                    {
                        Some("REPAIR")
                    } else if !player.is_riding && src_it.can_sew && ent.is_sewable {
                        Some("SEW")
                    } else if !src_equipped && ent.is_container {
                        Some("STORE")
                    } else if ent_aux[j].is_trader {
                        Some("GIVE")
                    } else {
                        None
                    };
                if let Some(act) = action {
                    masks.inv_apply_world_mask[src * NATIVE_V1_MAX_ENT_SLOTS + j] = 1;
                    masks
                        .inv_apply_world_actions
                        .insert((src as u8, j as u8), act.to_owned());
                }
            }
        }

        for (r, rec) in recipes.iter().enumerate() {
            if rec.can_build {
                masks.craft_mask[r] = 1;
            }
        }
    }

    masks.apply_player_state_gates(&player);
    masks.recompute_verb_mask();

    let env = ClientWorldEnv {
        is_day: input.world.is_day,
        is_dusk: input.world.is_dusk,
        is_night: input.world.is_night,
        time_in_phase: input.world.time_in_phase,
        cycles: input.world.cycles,
        is_caves: input.world.is_caves,
        season_index: input.world.season_index,
        is_raining: input.world.is_raining,
        clr8: input.world.clr8,
        light8: input.world.light8,
        web8: input.world.web8,
    };

    let mut view = ZeroCheatView {
        tick: input.tick,
        player,
        env,
        inv: inv_slots,
        entities,
        recipes,
        masks,
        revealed_tiles: Vec::new(),
        witnessed_pois: Vec::new(),
        local_obstacles: Vec::new(),
    };
    if p_in.has_pending_inv_rpc {
        view.apply_client_pending_inventory_gate(true);
    }

    // Build 1:1 dispatch table aligned with the final encoded slots.
    let mut dispatch = ClientSnapshotDispatchMeta::default();
    for (slot, ent) in view.entities.iter().enumerate() {
        dispatch.entities.push(DispatchEntityEntry {
            slot,
            guid: ent.guid.0,
            prefab: ent.prefab.clone(),
            x: ent.x,
            z: ent.z,
            primary_action: ent.primary_action.clone(),
            secondary_action: ent.secondary_action.clone(),
        });
    }
    for (slot, opt) in view.inv.iter().enumerate() {
        if let Some(it) = opt {
            dispatch.inv.push(DispatchInvEntry {
                slot,
                guid: it.guid.0,
                prefab: it.prefab.clone(),
                equip_action: view.masks.inv_equip_actions[slot].clone(),
                use_action: view.masks.inv_use_actions[slot].clone(),
                toss_target: it.toss_target,
            });
        }
    }
    for (&(src, dst), act) in &view.masks.inv_apply_inv_actions {
        dispatch
            .inv_apply_inv_actions
            .insert(format!("{src},{dst}"), act.clone());
    }
    for (&(src, ent), act) in &view.masks.inv_apply_world_actions {
        dispatch
            .inv_apply_world_actions
            .insert(format!("{src},{ent}"), act.clone());
    }
    for (slot, rec) in view.recipes.iter().enumerate() {
        dispatch.recipes.push(DispatchRecipeEntry {
            slot,
            name: rec.name.clone(),
            can_build: rec.can_build,
        });
    }

    Ok((view, dispatch))
}

/// Parses a client snapshot JSON slice, runs canonical `ZeroCheatView` encoding into caller
/// buffers, and returns the aligned [`ClientSnapshotDispatchMeta`].
pub fn encode_client_snapshot_json(
    json_bytes: &[u8],
    obs_out: &mut [f32],
    ids_out: &mut [u32],
    masks_out: &mut [u8],
) -> Result<ClientSnapshotDispatchMeta, RlError> {
    if json_bytes.is_empty() || json_bytes.len() > MAX_CLIENT_SNAPSHOT_JSON_BYTES {
        return Err(RlError::InvalidArg(format!(
            "client snapshot JSON length {} outside 1..={MAX_CLIENT_SNAPSHOT_JSON_BYTES}",
            json_bytes.len()
        )));
    }
    let input: ClientSnapshotInput = serde_json::from_slice(json_bytes)?;
    let (view, dispatch) = build_zero_cheat_view_from_snapshot(input)?;
    encode_native_v1_into(&view, obs_out, ids_out, masks_out)?;
    Ok(dispatch)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zero_cheat::{
        encode_native_v1, NATIVE_V1_FLAT_ID_DIM, NATIVE_V1_FLAT_MASK_DIM, NATIVE_V1_FLAT_OBS_DIM,
        NATIVE_V1_MASK_CRAFT_OFFSET, NATIVE_V1_MASK_INV_APPLY_INV_OFFSET,
        NATIVE_V1_MASK_INV_APPLY_WORLD_OFFSET, NATIVE_V1_MASK_WORLD_PRIMARY_OFFSET,
    };

    #[test]
    fn client_snapshot_matches_zero_cheat_view_bit_exact_with_barrier_rescue() {
        // Construct a crowded Ruins-like scene with 36 duplicate pebbles, 4 pillars, 6 cavein
        // obstacles, an Ancient Guardian boss, lantern + lightbulb, and craftable torch.
        let mut entities_in = Vec::new();
        for i in 0..36u32 {
            entities_in.push(ClientSnapshotEntity {
                guid: 100 + i,
                prefab: "rocks".to_owned(),
                x: 2.0 + (i as f32) * 0.25,
                z: 0.0,
                phys_radius: 0.25,
                is_inventoryitem: true,
                has_inventoryitem_tag: true,
                primary_action: Some("PICKUP".to_owned()),
                ..ClientSnapshotEntity::default()
            });
        }
        for k in 0..4u32 {
            entities_in.push(ClientSnapshotEntity {
                guid: 400 + k,
                prefab: "pillar_ruins".to_owned(),
                x: 10.0 + (k as f32) * 1.5,
                z: 3.0,
                phys_radius: 2.35,
                is_obstacle: true,
                is_charge_barrier: true,
                ..ClientSnapshotEntity::default()
            });
        }
        for k in 0..6u32 {
            entities_in.push(ClientSnapshotEntity {
                guid: 500 + k,
                prefab: "ruins_cavein_obstacle".to_owned(),
                x: 12.0 + (k as f32) * 1.2,
                z: -3.0,
                phys_radius: 1.0,
                is_obstacle: true,
                is_charge_barrier: true,
                ..ClientSnapshotEntity::default()
            });
        }
        entities_in.push(ClientSnapshotEntity {
            guid: 999,
            prefab: "minotaur".to_owned(),
            anim: "atk_pre".to_owned(),
            anim_frame: 9,
            x: 18.0,
            z: 0.0,
            vx: -3.5,
            vz: 0.2,
            rot_deg: 180.0,
            phys_radius: 1.75,
            moving: true,
            attacking: true,
            is_hostile: true,
            is_aggroed: true,
            has_combat: true,
            is_monster: true,
            is_epic: true,
            primary_action: Some("ATTACK".to_owned()),
            ..ClientSnapshotEntity::default()
        });
        entities_in.push(ClientSnapshotEntity {
            guid: 888,
            prefab: "campfire".to_owned(),
            x: 4.0,
            z: -2.0,
            is_cooker_or_fire: true,
            light_radius: 5.0,
            accepts_fuel_tags: vec!["BURNABLE".to_owned()],
            ..ClientSnapshotEntity::default()
        });

        let snap = ClientSnapshotInput {
            tick: 123,
            task: ClientSnapshotTask {
                mode: TaskMode::TargetMobs as u8,
                waypoint: Some([12.0, -4.0]),
                designated_guids: vec![999],
            },
            player: ClientSnapshotPlayer {
                guid: 1,
                x: 0.0,
                y: 0.0,
                z: 0.0,
                vx: 1.5,
                vz: -0.5,
                rot_deg: 45.0,
                hp: 120.0,
                hp_max: 150.0,
                hunger: 110.0,
                hunger_max: 150.0,
                sanity: 140.0,
                sanity_max: 200.0,
                wet_pct: 0.1,
                temperature: 22.0,
                alive: true,
                is_ghost: false,
                moving: true,
                busy: false,
                attacking: false,
                electrocuted: false,
                frozen: false,
                on_web: false,
                on_road: false,
                fire_dmg: false,
                has_active_item: false,
                free_main_slots: 12,
                free_overflow_slots: 0,
                has_overflow_container: false,
                in_light: true,
                light_val: 0.9,
                vis_radius: None,
                darkness_ticks: 0,
                has_nightvision: Some(false),
                inked: false,
                in_storm_without_vision: false,
                is_riding: false,
                is_heavy_lifting: false,
                has_torch_toss: true,
                builder_busy: false,
                has_pending_inv_rpc: false,
            },
            world: ClientSnapshotWorld {
                is_day: false,
                is_dusk: false,
                is_night: true,
                time_in_phase: 0.4,
                cycles: 12,
                is_caves: true,
                season_index: 1,
                is_raining: false,
                clr8: [12.0, 14.0, 20.0, 8.0, 6.0, 20.0, 10.0, 16.0],
                light8: [0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.9],
                web8: [1.0, 1.0, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0],
            },
            inv: vec![
                ClientSnapshotInvItem {
                    slot: 0,
                    guid: 10,
                    prefab: "lantern".to_owned(),
                    pct: 0.4,
                    is_equippable: true,
                    equip_slot: Some("hands".to_owned()),
                    light_active: true,
                    light_radius: 4.5,
                    accepts_fuel_tags: vec!["CAVE".to_owned()],
                    equip_action: Some("UNEQUIP".to_owned()),
                    use_action: Some("TURNOFF".to_owned()),
                    ..ClientSnapshotInvItem::default()
                },
                ClientSnapshotInvItem {
                    slot: 3,
                    guid: 11,
                    prefab: "lightbulb".to_owned(),
                    count: 5,
                    max_stack: 40,
                    pct: 0.8,
                    is_edible: true,
                    food_type: Some("VEGGIE".to_owned()),
                    eat_hp: 1.0,
                    fuel_tag: Some("CAVE".to_owned()),
                    fuel_value: 90.0,
                    use_action: Some("EAT".to_owned()),
                    ..ClientSnapshotInvItem::default()
                },
                ClientSnapshotInvItem {
                    slot: 4,
                    guid: 12,
                    prefab: "cutgrass".to_owned(),
                    count: 10,
                    max_stack: 40,
                    pct: 1.0,
                    fuel_tag: Some("BURNABLE".to_owned()),
                    fuel_value: 15.0,
                    is_wet_fuel: true,
                    ..ClientSnapshotInvItem::default()
                },
            ],
            entities: entities_in,
            recipes: vec![
                ClientSnapshotRecipe {
                    name: "campfire".to_owned(),
                    can_build: false,
                    knows_recipe: true,
                    sortkey: 2.0,
                    num_ingredients: 2,
                    is_light_or_fire: true,
                    ..ClientSnapshotRecipe::default()
                },
                ClientSnapshotRecipe {
                    name: "torch".to_owned(),
                    can_build: true,
                    knows_recipe: true,
                    sortkey: 1.0,
                    num_ingredients: 2,
                    is_light_or_fire: true,
                    ..ClientSnapshotRecipe::default()
                },
            ],
        };

        let json_bytes = serde_json::to_vec(&snap).unwrap();
        let (view_ref, meta_ref) = build_zero_cheat_view_from_snapshot(snap).unwrap();
        let expected = encode_native_v1(&view_ref);

        let mut obs = vec![0.0f32; NATIVE_V1_FLAT_OBS_DIM];
        let mut ids = vec![0u32; NATIVE_V1_FLAT_ID_DIM];
        let mut masks = vec![0u8; NATIVE_V1_FLAT_MASK_DIM];
        let meta = encode_client_snapshot_json(&json_bytes, &mut obs, &mut ids, &mut masks).unwrap();

        // 100% bit-exact parity across all 2,347 floats, 120 hashes, and 2,250 mask bits!
        assert_eq!(obs.len(), 2347);
        assert_eq!(ids.len(), 120);
        assert_eq!(masks.len(), 2250);
        for (i, (&a, &b)) in obs.iter().zip(expected.obs.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "obs[{i}] bit mismatch");
        }
        assert_eq!(ids, expected.ids);
        assert_eq!(masks, expected.masks);
        assert_eq!(meta, meta_ref);

        // Verify 32-slot overflow rescue kept designated boss (999), campfire (888),
        // and 4+4 charge_barriers (4 pillars + 4 cavein obstacles)!
        assert_eq!(meta.entities.len(), 32);
        let boss_slot = meta
            .entities
            .iter()
            .position(|e| e.guid == 999)
            .expect("designated boss must be rescued into 32 slots");
        assert_eq!(masks[NATIVE_V1_MASK_WORLD_PRIMARY_OFFSET + boss_slot], 1);
        let pillar_count = meta
            .entities
            .iter()
            .filter(|e| e.prefab == "pillar_ruins")
            .count();
        let cavein_count = meta
            .entities
            .iter()
            .filter(|e| e.prefab == "ruins_cavein_obstacle")
            .count();
        assert_eq!(pillar_count, 4, "4 established charge barriers reserved");
        assert_eq!(cavein_count, 4, "4 transient charge barriers reserved");

        // Verify inv_apply_inv lightbulb(3) -> lantern(0) = ADDFUEL
        assert_eq!(masks[NATIVE_V1_MASK_INV_APPLY_INV_OFFSET + 3 * 32], 1);
        assert_eq!(
            meta.inv_apply_inv_actions.get("3,0").map(String::as_str),
            Some("ADDFUEL")
        );

        // Verify inv_apply_world wet cutgrass(4) -> campfire = ADDWETFUEL
        let fire_slot = meta
            .entities
            .iter()
            .position(|e| e.guid == 888)
            .expect("campfire must be present");
        assert_eq!(
            masks[NATIVE_V1_MASK_INV_APPLY_WORLD_OFFSET + 4 * 32 + fire_slot],
            1
        );
        assert_eq!(
            meta.inv_apply_world_actions
                .get(&format!("4,{fire_slot}"))
                .map(String::as_str),
            Some("ADDWETFUEL")
        );

        // Verify buildable torch sorted to recipe slot 0!
        assert_eq!(meta.recipes[0].name, "torch");
        assert!(meta.recipes[0].can_build);
        assert_eq!(masks[NATIVE_V1_MASK_CRAFT_OFFSET], 1);
        assert_eq!(masks[NATIVE_V1_MASK_CRAFT_OFFSET + 1], 0);
    }

    #[test]
    fn client_snapshot_rejects_malformed_inputs() {
        let mut obs = vec![0.0f32; NATIVE_V1_FLAT_OBS_DIM];
        let mut ids = vec![0u32; NATIVE_V1_FLAT_ID_DIM];
        let mut masks = vec![0u8; NATIVE_V1_FLAT_MASK_DIM];
        assert!(encode_client_snapshot_json(b"", &mut obs, &mut ids, &mut masks).is_err());
        assert!(encode_client_snapshot_json(b"{bad", &mut obs, &mut ids, &mut masks).is_err());
        // Invalid task mode 9
        let bad_mode = br#"{"task":{"mode":9},"player":{"x":0,"z":0}}"#;
        assert!(encode_client_snapshot_json(bad_mode, &mut obs, &mut ids, &mut masks).is_err());
        // Duplicate inv slot
        let dup_inv = br#"{"player":{"x":0,"z":0},"inv":[{"slot":0,"guid":1,"prefab":"axe"},{"slot":0,"guid":2,"prefab":"torch"}]}"#;
        assert!(encode_client_snapshot_json(dup_inv, &mut obs, &mut ids, &mut masks).is_err());
        // Out-of-range inv slot 32
        let oob_inv = br#"{"player":{"x":0,"z":0},"inv":[{"slot":32,"guid":1,"prefab":"axe"}]}"#;
        assert!(encode_client_snapshot_json(oob_inv, &mut obs, &mut ids, &mut masks).is_err());

        // Inked player drops all world entities (zero-cheat parity with CanEntitySeePoint)
        let inked_snap = br#"{"player":{"x":0,"z":0,"inked":true},"entities":[{"guid":99,"prefab":"spider","x":2.0,"z":0.0}]}"#;
        let meta_inked =
            encode_client_snapshot_json(inked_snap, &mut obs, &mut ids, &mut masks).unwrap();
        assert!(meta_inked.entities.is_empty());

        // Storm without goggles enforces strict XZ < 5.0u radius
        let storm_snap = br#"{"player":{"x":0,"z":0,"in_storm_without_vision":true},"entities":[{"guid":10,"prefab":"spider","x":4.0,"z":0.0},{"guid":11,"prefab":"spider","x":5.0,"z":0.0}]}"#;
        let meta_storm =
            encode_client_snapshot_json(storm_snap, &mut obs, &mut ids, &mut masks).unwrap();
        assert_eq!(meta_storm.entities.len(), 1);
        assert_eq!(meta_storm.entities[0].guid, 10);
    }
}
