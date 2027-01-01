//! Read-only importers for sibling `dst-mcp` replay and live trace formats:
//! - `dst_combat_sim_replay` JSON (`combat_v1`/`combat_v2`)
//! - `dst_ag_sim_replay` JSON
//! - Live client `.jsonl` traces (`.local/human-demos/*.jsonl`, `combat_rl` `{req, resp, rpcs}`)
//! - Live heuristic telemetry `*-trace.json` (`samples[]`)

use std::fs;
use std::path::Path;

use dst_core::{Guid, Vec3, TICK_DT_F64};
use serde_json::Value;

use crate::codec::validate_world_dims;
use crate::reader::ReplayReader;
use crate::types::{
    entity_flags, player_flags, ArenaSubtileGrid, EntitySnap, EquipSlotSnap, EventKind,
    InventoryItemSnap, LightSnap, PlayerSnap, ReplayError, ReplayEvent, ReplayFrame,
    ReplayMetadata, ReplayShard, ReplayStaticWorld, RlStepSnap, StaticLight, StaticObstacle,
    StaticWeb, TerrainSegment, TileDelta, WorldEnv, KEYFRAME_INTERVAL, MAX_TILE_DELTAS_PER_FRAME,
    MAX_WORLD_DIM,
};

pub(crate) fn load_legacy_file(path: &Path) -> Result<ReplayReader, ReplayError> {
    let text = fs::read_to_string(path)?;
    let label_hint = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("legacy")
        .to_string();
    import_legacy_str(&text, &label_hint)
}

/// Parses any supported legacy JSON or JSONL string into an in-memory [`ReplayReader`].
pub fn import_legacy_str(text: &str, label_hint: &str) -> Result<ReplayReader, ReplayError> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(ReplayError::LegacyImport("empty replay input".to_string()));
    }

    // Try single JSON document first.
    if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
        if let Some(fmt) = val.get("format").and_then(Value::as_str) {
            if fmt == "dst_combat_sim_replay" {
                return import_combat_sim_json(&val, label_hint);
            }
            if fmt == "dst_ag_sim_replay" {
                return import_ag_sim_json(&val, label_hint);
            }
        }
        if val.get("samples").and_then(Value::as_array).is_some() {
            return import_heuristic_trace_json(&val, label_hint);
        }
        if let Some(frames) = val.get("frames").and_then(Value::as_array) {
            if frames.first().and_then(|f| f.get("ag")).is_some() {
                return import_ag_sim_json(&val, label_hint);
            }
            return import_combat_sim_json(&val, label_hint);
        }
    }

    // Otherwise parse as line-delimited JSONL.
    import_jsonl_trace(trimmed, label_hint)
}

fn val_f32(v: &Value, key: &str) -> Option<f32> {
    v.get(key).and_then(Value::as_f64).map(|x| x as f32)
}

fn val_f64(v: &Value, key: &str) -> Option<f64> {
    v.get(key).and_then(Value::as_f64)
}

fn val_u32(v: &Value, key: &str) -> Option<u32> {
    v.get(key)
        .and_then(Value::as_u64)
        .and_then(|x| u32::try_from(x).ok())
}

fn parse_meta_dim_u16(
    val: &Value,
    key: &str,
    line_no: usize,
) -> Result<Option<u16>, ReplayError> {
    let Some(raw) = val.get(key) else {
        return Ok(None);
    };
    let n = raw.as_u64().ok_or_else(|| {
        ReplayError::LegacyImport(format!(
            "line {}: meta '{key}' must be a non-negative integer (got {raw})",
            line_no + 1
        ))
    })?;
    if n > MAX_WORLD_DIM as u64 {
        return Err(ReplayError::LegacyImport(format!(
            "line {}: meta '{key}' {n} exceeds MAX_WORLD_DIM {MAX_WORLD_DIM}",
            line_no + 1
        )));
    }
    Ok(Some(n as u16))
}

fn val_bool(v: &Value, key: &str) -> Option<bool> {
    v.get(key).and_then(Value::as_bool)
}

fn val_str<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    v.get(key).and_then(Value::as_str)
}

fn parse_guid_like(v: Option<&Value>, fallback: u32) -> Guid {
    match v {
        Some(Value::Number(n)) => Guid(n.as_u64().unwrap_or(fallback as u64) as u32),
        Some(Value::String(s)) => {
            if let Ok(n) = s.parse::<u32>() {
                Guid(n)
            } else {
                // Deterministic non-zero hash for string IDs like "p1", "br3", "lantern".
                let h = dst_core::klei_hash(s);
                Guid(if h == 0 { fallback.max(1) } else { h })
            }
        }
        _ => Guid(fallback),
    }
}

fn parse_bitgrid_u64(v: Option<&Value>) -> Vec<u64> {
    let Some(arr) = v.and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(arr.len());
    for row in arr {
        match row {
            Value::String(s) => {
                let s = s.trim();
                let parsed = if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X"))
                {
                    u64::from_str_radix(hex, 16).unwrap_or(0)
                } else if s.len() == 64 && s.bytes().all(|b| b == b'0' || b == b'1') {
                    let mut bits = 0u64;
                    for (i, b) in s.bytes().enumerate() {
                        if b == b'1' {
                            bits |= 1u64 << i;
                        }
                    }
                    bits
                } else {
                    s.parse::<u64>().unwrap_or(0)
                };
                out.push(parsed);
            }
            Value::Number(n) => out.push(n.as_u64().unwrap_or(0)),
            Value::Array(cells) => {
                let mut bits = 0u64;
                for (i, c) in cells.iter().take(64).enumerate() {
                    if c.as_u64().unwrap_or(0) != 0 || c.as_bool().unwrap_or(false) {
                        bits |= 1u64 << i;
                    }
                }
                out.push(bits);
            }
            _ => out.push(0),
        }
    }
    out
}

fn parse_arena_static_world(arena: &Value) -> Result<ReplayStaticWorld, ReplayError> {
    let size_u = val_f32(arena, "size_u").unwrap_or(64.0);
    if !size_u.is_finite() || size_u <= 0.0 {
        return Err(ReplayError::LegacyImport(format!(
            "invalid arena size_u {size_u}"
        )));
    }
    let tiles_dim_f = (size_u / 4.0).ceil().max(16.0);
    if !tiles_dim_f.is_finite() || tiles_dim_f > MAX_WORLD_DIM as f32 {
        return Err(ReplayError::LegacyImport(format!(
            "arena size_u {size_u} derives {tiles_dim_f} tiles exceeding MAX_WORLD_DIM {MAX_WORLD_DIM}"
        )));
    }
    let tiles_dim = tiles_dim_f as u16;
    validate_world_dims(tiles_dim, tiles_dim)?;

    let grid_res = val_f32(arena, "grid_res").unwrap_or(1.0);
    let origin_x = val_f32(arena, "origin_x").unwrap_or(-size_u * 0.5);
    let origin_z = val_f32(arena, "origin_z").unwrap_or(-size_u * 0.5);

    let passable_grid = parse_bitgrid_u64(arena.get("passable_grid"));
    let road_grid = parse_bitgrid_u64(arena.get("road_grid"));
    let web_grid = parse_bitgrid_u64(arena.get("web_grid"));

    let arena_grid = if !passable_grid.is_empty() || !road_grid.is_empty() || !web_grid.is_empty() {
        Some(ArenaSubtileGrid {
            size_u,
            grid_res,
            origin_x,
            origin_z,
            passable_grid,
            road_grid,
            web_grid,
        })
    } else {
        None
    };

    let mut static_obstacles = Vec::new();
    if let Some(obs) = arena.get("obstacles").and_then(Value::as_array) {
        for (i, o) in obs.iter().enumerate() {
            let kind = val_u32(o, "kind").unwrap_or(0) as u8;
            let prefab = val_str(o, "prefab")
                .unwrap_or(match kind {
                    0 => "evergreen",
                    1 => "rock1",
                    2 => "pillar_ruins",
                    3 => "pighouse",
                    4 => "ruins_statue_mage",
                    5 => "pond",
                    _ => "obstacle",
                })
                .to_string();
            static_obstacles.push(StaticObstacle {
                id: parse_guid_like(o.get("id"), i as u32 + 1).0,
                prefab,
                x: val_f32(o, "x").unwrap_or(0.0),
                z: val_f32(o, "z").unwrap_or(0.0),
                radius: val_f32(o, "r").or_else(|| val_f32(o, "radius")).unwrap_or(0.5),
                kind,
                flags: val_u32(o, "flags").unwrap_or(0) as u8,
            });
        }
    }

    let mut static_lights = Vec::new();
    if let Some(ls) = arena.get("lights").and_then(Value::as_array) {
        for l in ls {
            static_lights.push(StaticLight {
                x: val_f32(l, "x").unwrap_or(0.0),
                z: val_f32(l, "z").unwrap_or(0.0),
                radius: val_f32(l, "r").or_else(|| val_f32(l, "radius")).unwrap_or(3.0),
                kind: val_u32(l, "kind").unwrap_or(0) as u8,
                flags: val_u32(l, "flags").unwrap_or(0) as u8,
            });
        }
    }

    let mut static_webs = Vec::new();
    if let Some(ws) = arena.get("webs").and_then(Value::as_array) {
        for w in ws {
            static_webs.push(StaticWeb {
                x: val_f32(w, "x").unwrap_or(0.0),
                z: val_f32(w, "z").unwrap_or(0.0),
                radius: val_f32(w, "r").or_else(|| val_f32(w, "radius")).unwrap_or(3.0),
                kind: val_u32(w, "kind").unwrap_or(0) as u8,
                flags: val_u32(w, "flags").unwrap_or(0) as u8,
            });
        }
    }
    if let Some(dw) = arena.get("dropper_web") {
        static_webs.push(StaticWeb {
            x: val_f32(dw, "x").unwrap_or(0.0),
            z: val_f32(dw, "z").unwrap_or(0.0),
            radius: val_f32(dw, "r").unwrap_or(5.0),
            kind: 1,
            flags: 1,
        });
    }

    Ok(ReplayStaticWorld {
        width: tiles_dim,
        height: tiles_dim,
        tile_scale: dst_core::TILE_SCALE,
        tiles: Vec::new(),
        arena_grid,
        roads: Vec::new(),
        topology: Vec::new(),
        initial_fog_bitset: Vec::new(),
        static_obstacles,
        static_lights,
        static_webs,
    })
}

fn parse_player_value(p: &Value, lc: Option<&str>, is_live: bool) -> PlayerSnap {
    let mut flags = 0u32;
    if val_bool(p, "mv").unwrap_or(false) {
        flags |= player_flags::MOVING;
    }
    if val_bool(p, "busy").unwrap_or(false) {
        flags |= player_flags::BUSY;
    }
    if val_bool(p, "atk").unwrap_or(false) {
        flags |= player_flags::ATTACKING;
    }
    if val_bool(p, "flinching").unwrap_or(false) {
        flags |= player_flags::FLINCHING;
    }
    if val_bool(p, "crafting").unwrap_or(false) {
        flags |= player_flags::CRAFTING;
    }
    if val_bool(p, "on_road").unwrap_or(false) {
        flags |= player_flags::ON_ROAD;
    }
    if val_bool(p, "on_web").unwrap_or(false) {
        flags |= player_flags::ON_WEB;
    }
    if lc == Some("ghost") {
        flags |= player_flags::GHOST;
    }
    if val_bool(p, "frozen").unwrap_or(false) {
        flags |= player_flags::FROZEN;
    }
    if val_bool(p, "electrocuted").unwrap_or(false) {
        flags |= player_flags::ELECTROCUTED;
    }
    if val_bool(p, "taking_fire_dmg").unwrap_or(false) {
        flags |= player_flags::FIRE_DMG;
    }
    if val_bool(p, "slurper_head").unwrap_or(false) {
        flags |= player_flags::SLURPER_HEAD;
    }
    if val_bool(p, "wearing_backpack").unwrap_or(false) {
        flags |= player_flags::WEARING_BACKPACK;
    }

    let rot_deg = if let Some(r_rad) = val_f32(p, "rot_rad") {
        r_rad.to_degrees()
    } else if let Some(r_deg) = val_f32(p, "rot_deg").or_else(|| val_f32(p, "rot")) {
        if is_live { -r_deg } else { r_deg }
    } else {
        0.0
    };

    let equip_obj = p.get("equip").and_then(Value::as_object);
    let parse_equip_slot = |slot_key: &str, pct_key: &str, alt_pct_key: Option<&str>| -> Option<EquipSlotSnap> {
        if let Some(pr) = val_str(p, slot_key) {
            let pct = val_f32(p, pct_key)
                .or_else(|| alt_pct_key.and_then(|k| val_f32(p, k)))
                .unwrap_or(1.0);
            return Some(EquipSlotSnap {
                prefab: pr.to_string(),
                pct,
            });
        }
        let eq_v = equip_obj.and_then(|m| m.get(slot_key))?;
        if let Some(pr) = eq_v.as_str() {
            return Some(EquipSlotSnap {
                prefab: pr.to_string(),
                pct: 1.0,
            });
        }
        let pr = val_str(eq_v, "prefab")?;
        Some(EquipSlotSnap {
            prefab: pr.to_string(),
            pct: val_f32(eq_v, "pct").or_else(|| val_f32(eq_v, "percent")).unwrap_or(1.0),
        })
    };
    let equip = [
        parse_equip_slot("hands", "hands_pct", Some("hambat_pct")),
        parse_equip_slot("head", "head_pct", None),
        parse_equip_slot("body", "body_pct", None),
    ];

    let mut inventory = Vec::new();
    if let Some(inv) = p.get("inv").and_then(Value::as_object) {
        let mut slot = 1u8;
        for (k, v) in inv {
            if let Some(cnt) = v.as_u64() {
                if cnt > 0 {
                    inventory.push(InventoryItemSnap {
                        slot,
                        prefab: k.clone(),
                        count: cnt.min(u16::MAX as u64) as u16,
                        pct: 1.0,
                    });
                    slot = slot.saturating_add(1);
                }
            } else if v.as_bool() == Some(true) {
                inventory.push(InventoryItemSnap {
                    slot,
                    prefab: k.clone(),
                    count: 1,
                    pct: 1.0,
                });
                slot = slot.saturating_add(1);
            }
        }
    }

    let mut clr_rays = Vec::new();
    if let Some(rays) = p
        .get("rays16")
        .or_else(|| p.get("clr16"))
        .or_else(|| p.get("clr8"))
        .and_then(Value::as_array)
    {
        for r in rays {
            if let Some(n) = r.as_f64() {
                clr_rays.push(n as f32);
            } else if let Some(arr) = r.as_array() {
                // combat_v1 rays16 stores `[norm_dist, ...]` where norm_dist * 12.0 = clearance.
                let d = arr.first().and_then(Value::as_f64).unwrap_or(1.0) as f32;
                clr_rays.push(if d <= 1.0 { d * 12.0 } else { d });
            }
        }
    }

    PlayerSnap {
        guid: Guid(1),
        prefab: val_str(p, "prefab").unwrap_or("wilson").to_string(),
        pos: Vec3::new(
            val_f32(p, "x").unwrap_or(0.0),
            val_f32(p, "y").unwrap_or(0.0),
            val_f32(p, "z").unwrap_or(0.0),
        ),
        vel: Vec3::new(
            val_f32(p, "vx").unwrap_or(0.0),
            0.0,
            val_f32(p, "vz").unwrap_or(0.0),
        ),
        rot_deg,
        phys_radius: 0.5,
        hp: val_f32(p, "hp").unwrap_or(150.0),
        hp_max: val_f32(p, "max_hp")
            .or_else(|| val_f32(p, "hp_max"))
            .unwrap_or(150.0),
        hunger: val_f32(p, "hun")
            .or_else(|| val_f32(p, "hunger"))
            .unwrap_or(150.0),
        hunger_max: val_f32(p, "hunger_max").unwrap_or(150.0),
        sanity: val_f32(p, "san")
            .or_else(|| val_f32(p, "sanity"))
            .unwrap_or(200.0),
        sanity_max: val_f32(p, "sanity_max").unwrap_or(200.0),
        temperature: val_f32(p, "temperature")
            .or_else(|| val_f32(p, "temp"))
            .unwrap_or(25.0),
        moisture: val_f32(p, "moisture")
            .or_else(|| val_f32(p, "wetness"))
            .unwrap_or(0.0),
        in_light: val_bool(p, "lit")
            .or_else(|| val_bool(p, "in_light"))
            .unwrap_or(true),
        light_val: val_f32(p, "lval")
            .or_else(|| val_f32(p, "light_val"))
            .unwrap_or(1.0),
        vis_radius: val_f32(p, "vis_radius")
            .or_else(|| val_f32(p, "vis_r"))
            .unwrap_or(12.0),
        sg_state: val_str(p, "sg")
            .or_else(|| val_str(p, "phase"))
            .unwrap_or("")
            .to_string(),
        sg_elapsed: 0.0,
        anim: val_str(p, "anim").unwrap_or("idle_loop").to_string(),
        anim_frame: val_u32(p, "frame").unwrap_or(0) as i32,
        flags,
        equip,
        inventory,
        clr_rays,
        tags: vec!["player".to_string()],
    }
}

fn parse_world_env(frame: &Value) -> WorldEnv {
    let mut env = WorldEnv::default();
    if let Some(w) = frame.get("world") {
        if let Some(ph) = val_str(w, "phase") {
            env.phase = ph.to_string();
        }
        if let Some(np) = val_str(w, "nightmare_phase") {
            env.nightmare_phase = np.to_string();
        }
        env.is_full_moon = val_bool(w, "full_moon").unwrap_or(false);
    }
    if let Some(day) = val_u32(frame, "day") {
        env.cycles = day;
    }
    if env.phase == "night" {
        env.ambient_rgb = [0.05, 0.05, 0.08];
    } else if env.phase == "dusk" {
        env.ambient_rgb = [0.45, 0.35, 0.3];
    }
    env
}

fn parse_combat_frame(
    f: &Value,
    idx: usize,
    is_live: bool,
) -> ReplayFrame {
    let sim_t = val_f64(f, "sim_t")
        .or_else(|| val_f64(f, "t"))
        .unwrap_or((idx as f64) * TICK_DT_F64);
    let tick = val_u32(f, "tick").unwrap_or(idx as u32);
    let lc = val_str(f, "lc");

    let player = f.get("p").map(|p| parse_player_value(p, lc, is_live));
    let mut entities = Vec::new();
    let mut lights = Vec::new();
    let mut events = Vec::new();

    // Combat mobs.
    if let Some(mobs) = f.get("mobs").and_then(Value::as_array) {
        for (i, m) in mobs.iter().enumerate() {
            let mut flags = 0u32;
            if val_bool(m, "hostile").unwrap_or(false) {
                flags |= entity_flags::HOSTILE;
            }
            if val_bool(m, "targeting").unwrap_or(false) {
                flags |= entity_flags::TARGETING;
            }
            if val_bool(m, "atk").unwrap_or(false) {
                flags |= entity_flags::ATTACKING;
            }
            if val_bool(m, "burning").unwrap_or(false) {
                flags |= entity_flags::BURNING;
            }
            if val_bool(m, "sleeping").unwrap_or(false) {
                flags |= entity_flags::SLEEPING;
            }
            if val_bool(m, "can_see").unwrap_or(true) {
                flags |= entity_flags::CAN_SEE;
            }
            if val_bool(m, "can_attack").unwrap_or(false) {
                flags |= entity_flags::CAN_ATTACK;
            }
            if val_bool(m, "is_goal_target").unwrap_or(false) {
                flags |= entity_flags::IS_GOAL_TARGET;
            }
            let rot_deg = if let Some(rr) = val_f32(m, "rot_rad") {
                rr.to_degrees()
            } else if let Some(rd) = val_f32(m, "rot") {
                if is_live { -rd } else { rd }
            } else {
                0.0
            };
            let mut tags = Vec::new();
            if flags & entity_flags::HOSTILE != 0 {
                tags.push("hostile".to_string());
            }
            if flags & entity_flags::ATTACKING != 0 {
                tags.push("attack".to_string());
            }
            if flags & entity_flags::BURNING != 0 {
                tags.push("fire".to_string());
            }
            if flags & entity_flags::SLEEPING != 0 {
                tags.push("sleeping".to_string());
            }
            entities.push(EntitySnap {
                guid: parse_guid_like(m.get("id"), 100 + i as u32),
                prefab: val_str(m, "prefab").unwrap_or("mob").to_string(),
                pos: Vec3::new(
                    val_f32(m, "x").unwrap_or(0.0),
                    val_f32(m, "y").unwrap_or(0.0),
                    val_f32(m, "z").unwrap_or(0.0),
                ),
                vel: Vec3::new(
                    val_f32(m, "vx").unwrap_or(0.0),
                    0.0,
                    val_f32(m, "vz").unwrap_or(0.0),
                ),
                rot_deg,
                phys_radius: val_f32(m, "phys_r")
                    .or_else(|| val_f32(m, "r"))
                    .unwrap_or(0.5),
                sg_state: val_str(m, "sg").unwrap_or("").to_string(),
                sg_elapsed: val_f32(m, "state_elapsed").unwrap_or(0.0),
                anim: val_str(m, "anim").unwrap_or("").to_string(),
                anim_frame: val_u32(m, "frame").unwrap_or(0) as i32,
                tags,
                light_radius: 0.0,
                hp: if is_live {
                    None
                } else {
                    val_f32(m, "debug_hp").or_else(|| val_f32(m, "hp"))
                },
                hp_max: if is_live {
                    None
                } else {
                    val_f32(m, "debug_max_hp").or_else(|| val_f32(m, "max_hp"))
                },
                flags,
                slot: val_u32(m, "slot").map(|s| s as u8),
            });
        }
    }

    // Hazards.
    if let Some(hazards) = f.get("hazards").and_then(Value::as_array) {
        for (i, h) in hazards.iter().enumerate() {
            let guid = parse_guid_like(h.get("id"), 500 + i as u32);
            let prefab = val_str(h, "prefab").unwrap_or("hazard").to_string();
            let x = val_f32(h, "x").unwrap_or(0.0);
            let z = val_f32(h, "z").unwrap_or(0.0);
            let r = val_f32(h, "r").unwrap_or(1.0);
            let is_light = val_bool(h, "light").unwrap_or(false);
            if is_light && r > 0.05 {
                lights.push(LightSnap {
                    guid,
                    prefab: prefab.clone(),
                    x,
                    z,
                    radius: r,
                    intensity: 0.85,
                    colour: [1.0, 0.85, 0.55],
                });
            }
            entities.push(EntitySnap {
                guid,
                prefab,
                pos: Vec3::new(x, 0.0, z),
                vel: Vec3::new(
                    val_f32(h, "vx").unwrap_or(0.0),
                    0.0,
                    val_f32(h, "vz").unwrap_or(0.0),
                ),
                rot_deg: 0.0,
                phys_radius: r,
                sg_state: String::new(),
                sg_elapsed: val_f32(h, "age").unwrap_or(0.0),
                anim: String::new(),
                anim_frame: 0,
                tags: vec!["hazard".to_string()],
                light_radius: if is_light { r } else { 0.0 },
                hp: None,
                hp_max: None,
                flags: entity_flags::HAZARD,
                slot: None,
            });
        }
    }

    // Loot.
    if let Some(loot) = f.get("loot").and_then(Value::as_array) {
        for (i, l) in loot.iter().enumerate() {
            entities.push(EntitySnap {
                guid: parse_guid_like(l.get("id"), 900 + i as u32),
                prefab: val_str(l, "prefab").unwrap_or("loot").to_string(),
                pos: Vec3::new(
                    val_f32(l, "x").unwrap_or(0.0),
                    0.0,
                    val_f32(l, "z").unwrap_or(0.0),
                ),
                vel: Vec3::ZERO,
                rot_deg: 0.0,
                phys_radius: 0.35,
                sg_state: String::new(),
                sg_elapsed: val_f32(l, "age").unwrap_or(0.0),
                anim: "idle".to_string(),
                anim_frame: 0,
                tags: vec!["loot".to_string()],
                light_radius: 0.0,
                hp: None,
                hp_max: None,
                flags: entity_flags::LOOT,
                slot: val_u32(l, "slot").map(|s| s as u8),
            });
        }
    }

    // AG-specific fields (when present in AG JSON or live human demo JSONL).
    if let Some(ag) = f.get("ag") {
        if ag.is_object() {
            let dead = val_bool(ag, "dead").unwrap_or(false);
            let mut flags = entity_flags::HOSTILE | entity_flags::IS_GOAL_TARGET;
            if val_bool(ag, "atk").unwrap_or(false) {
                flags |= entity_flags::ATTACKING;
            }
            if dead {
                flags |= entity_flags::DEAD;
            }
            let mut tags = vec!["epic".to_string(), "monster".to_string()];
            if val_bool(ag, "p2").unwrap_or(false) {
                tags.push("phase2".to_string());
            }
            entities.push(EntitySnap {
                guid: Guid(2),
                prefab: "minotaur".to_string(),
                pos: Vec3::new(
                    val_f32(ag, "x").unwrap_or(0.0),
                    0.0,
                    val_f32(ag, "z").unwrap_or(0.0),
                ),
                vel: Vec3::ZERO,
                rot_deg: val_f32(ag, "rot").unwrap_or(0.0),
                phys_radius: 1.75,
                sg_state: String::new(),
                sg_elapsed: 0.0,
                anim: val_str(ag, "anim").unwrap_or("idle").to_string(),
                anim_frame: val_u32(ag, "frame").unwrap_or(0) as i32,
                tags,
                light_radius: 0.0,
                hp: if is_live { None } else { val_f32(ag, "hp") },
                hp_max: if is_live { None } else { Some(10000.0) },
                flags,
                slot: Some(0),
            });
        }
    }

    if let Some(pillars) = f.get("pillars").and_then(Value::as_array) {
        for (i, pl) in pillars.iter().enumerate() {
            entities.push(EntitySnap {
                guid: parse_guid_like(pl.get("id"), 2000 + i as u32),
                prefab: val_str(pl, "prefab").unwrap_or("pillar_ruins").to_string(),
                pos: Vec3::new(
                    val_f32(pl, "x").unwrap_or(0.0),
                    val_f32(pl, "y").unwrap_or(0.0),
                    val_f32(pl, "z").unwrap_or(0.0),
                ),
                vel: Vec3::ZERO,
                rot_deg: 0.0,
                phys_radius: val_f32(pl, "r").unwrap_or(2.35),
                sg_state: String::new(),
                sg_elapsed: 0.0,
                anim: val_str(pl, "anim").unwrap_or("idle").to_string(),
                anim_frame: 0,
                tags: vec!["pillar".to_string()],
                light_radius: 0.0,
                hp: None,
                hp_max: None,
                flags: 0,
                slot: None,
            });
        }
    }

    if let Some(shadows) = f.get("shadows").and_then(Value::as_array) {
        for (i, sh) in shadows.iter().enumerate() {
            let mut flags = entity_flags::HOSTILE;
            if val_bool(sh, "atk").unwrap_or(false) {
                flags |= entity_flags::ATTACKING;
            }
            entities.push(EntitySnap {
                guid: parse_guid_like(sh.get("id"), 3000 + i as u32),
                prefab: val_str(sh, "prefab")
                    .unwrap_or("crawlingnightmare")
                    .to_string(),
                pos: Vec3::new(
                    val_f32(sh, "x").unwrap_or(0.0),
                    0.0,
                    val_f32(sh, "z").unwrap_or(0.0),
                ),
                vel: Vec3::ZERO,
                rot_deg: 0.0,
                phys_radius: 0.5,
                sg_state: String::new(),
                sg_elapsed: val_f32(sh, "atk_el").unwrap_or(0.0),
                anim: val_str(sh, "anim").unwrap_or("idle_loop").to_string(),
                anim_frame: val_u32(sh, "frame").unwrap_or(0) as i32,
                tags: vec!["shadowcreature".to_string(), "hostile".to_string()],
                light_radius: 0.0,
                hp: if is_live { None } else { val_f32(sh, "hp") },
                hp_max: None,
                flags,
                slot: None,
            });
        }
    }

    if let Some(tentacles) = f.get("tentacles").and_then(Value::as_array) {
        for (i, tn) in tentacles.iter().enumerate() {
            let mut flags = entity_flags::HAZARD | entity_flags::HOSTILE;
            if val_bool(tn, "atk").unwrap_or(false) {
                flags |= entity_flags::ATTACKING;
            }
            entities.push(EntitySnap {
                guid: parse_guid_like(tn.get("id"), 4000 + i as u32),
                prefab: val_str(tn, "prefab")
                    .unwrap_or("shadowtentacle")
                    .to_string(),
                pos: Vec3::new(
                    val_f32(tn, "x").unwrap_or(0.0),
                    0.0,
                    val_f32(tn, "z").unwrap_or(0.0),
                ),
                vel: Vec3::ZERO,
                rot_deg: 0.0,
                phys_radius: 0.5,
                sg_state: String::new(),
                sg_elapsed: 0.0,
                anim: val_str(tn, "anim").unwrap_or("idle").to_string(),
                anim_frame: 0,
                tags: vec!["shadow".to_string()],
                light_radius: 0.0,
                hp: None,
                hp_max: None,
                flags,
                slot: None,
            });
        }
    }

    if let Some(actors) = f.get("actors").and_then(Value::as_array) {
        for (i, a) in actors.iter().enumerate() {
            let guid = parse_guid_like(a.get("id"), 6000 + i as u32);
            if entities.iter().any(|e| e.guid == guid) {
                continue;
            }
            let mut flags = entity_flags::CAN_SEE;
            if val_bool(a, "hostile").unwrap_or(false) {
                flags |= entity_flags::HOSTILE;
            }
            if val_bool(a, "targeting_player")
                .or_else(|| val_bool(a, "targeting"))
                .unwrap_or(false)
            {
                flags |= entity_flags::TARGETING | entity_flags::HOSTILE;
            }
            if val_bool(a, "attacking")
                .or_else(|| val_bool(a, "atk"))
                .unwrap_or(false)
            {
                flags |= entity_flags::ATTACKING;
            }
            if val_bool(a, "dead").unwrap_or(false) {
                flags |= entity_flags::DEAD;
            }
            let rot_deg = if let Some(rd) = val_f32(a, "rot_deg").or_else(|| val_f32(a, "rot")) {
                if is_live { -rd } else { rd }
            } else {
                0.0
            };
            let mut tags = Vec::new();
            if flags & entity_flags::HOSTILE != 0 {
                tags.push("hostile".to_string());
            }
            if flags & entity_flags::ATTACKING != 0 {
                tags.push("attack".to_string());
            }
            entities.push(EntitySnap {
                guid,
                prefab: val_str(a, "prefab").unwrap_or("actor").to_string(),
                pos: Vec3::new(
                    val_f32(a, "x").unwrap_or(0.0),
                    val_f32(a, "y").unwrap_or(0.0),
                    val_f32(a, "z").unwrap_or(0.0),
                ),
                vel: Vec3::ZERO,
                rot_deg,
                phys_radius: val_f32(a, "phys_r")
                    .or_else(|| val_f32(a, "r"))
                    .unwrap_or(0.5),
                sg_state: val_str(a, "sg").unwrap_or("").to_string(),
                sg_elapsed: 0.0,
                anim: val_str(a, "anim").unwrap_or("").to_string(),
                anim_frame: val_u32(a, "frame").unwrap_or(0) as i32,
                tags,
                light_radius: 0.0,
                hp: None,
                hp_max: None,
                flags,
                slot: val_u32(a, "slot").map(|s| s as u8),
            });
        }
    }

    // Deduplicate entity GUIDs within a single frame so wire validation never rejects overlapping live lists.
    if entities.len() > 1 {
        let mut seen = std::collections::HashSet::with_capacity(entities.len());
        entities.retain(|e| seen.insert(e.guid));
    }

    if let Some(ls) = f.get("lights").and_then(Value::as_array) {
        for (i, l) in ls.iter().enumerate() {
            let r = val_f32(l, "r").unwrap_or(0.0);
            if r <= 0.01 {
                continue;
            }
            lights.push(LightSnap {
                guid: parse_guid_like(l.get("id"), 5000 + i as u32),
                prefab: val_str(l, "prefab").unwrap_or("light").to_string(),
                x: val_f32(l, "x").unwrap_or(0.0),
                z: val_f32(l, "z").unwrap_or(0.0),
                radius: r,
                intensity: 0.85,
                colour: [1.0, 0.9, 0.65],
            });
        }
    }

    // Hit receipts -> events.
    if let Some(hits) = f.get("hit_receipts").and_then(Value::as_array) {
        for hr in hits {
            let kind_s = val_str(hr, "kind").unwrap_or("hit");
            let killed = val_bool(hr, "killed").unwrap_or(false);
            let dmg = val_f32(hr, "dmg").unwrap_or(0.0);
            let target = Some(parse_guid_like(hr.get("target_id"), 0));
            events.push(ReplayEvent {
                tick,
                sim_t,
                kind: if killed && kind_s == "mob_hit" {
                    EventKind::Kill
                } else {
                    EventKind::from_legacy_kind(kind_s)
                },
                actor: Some(Guid(1)),
                target,
                value: dmg,
                detail: format!("{kind_s} dmg={dmg:.1}"),
            });
        }
    }

    // RPCs -> events.
    if let Some(rpcs) = f.get("rpcs").and_then(Value::as_array) {
        for rpc in rpcs {
            let name = val_str(rpc, "rpc").unwrap_or("rpc");
            let act = val_str(rpc, "action").unwrap_or("");
            let detail = if act.is_empty() {
                name.to_string()
            } else {
                format!("{name}({act})")
            };
            events.push(ReplayEvent {
                tick,
                sim_t,
                kind: EventKind::RpcDelivered,
                actor: Some(Guid(1)),
                target: None,
                value: 0.0,
                detail,
            });
        }
    }

    // Action -> rl_step.
    let rl_step = f.get("action").or_else(|| f.get("resp")).and_then(|act| {
        if !act.is_object() {
            return None;
        }
        Some(RlStepSnap {
            move_dir: val_u32(act, "move").unwrap_or(0) as u8,
            move_dx: val_f32(act, "move_dx").unwrap_or(0.0),
            move_dz: val_f32(act, "move_dz").unwrap_or(0.0),
            verb_id: val_u32(act, "verb").unwrap_or(0) as u16,
            verb_name: val_str(act, "verb_name").unwrap_or("NONE").to_string(),
            target_guid: act.get("target_id").filter(|v| !v.is_null()).map(|v| parse_guid_like(Some(v), 0)),
            obs_hash: 0,
            reward: val_f32(f, "reward").unwrap_or(0.0),
            cum_reward: val_f32(f, "cum_reward").unwrap_or(0.0),
            action_probs_top4: Vec::new(),
            verb_mask: 0,
        })
    });

    ReplayFrame {
        tick,
        sim_t,
        world_env: parse_world_env(f),
        player,
        entities,
        lights,
        tile_deltas: Vec::new(),
        fog_deltas: Vec::new(),
        events,
        rl_step,
        map_overlay: None,
    }
}

fn attach_top_level_events(frames: &mut [ReplayFrame], events: &[Value]) {
    if frames.is_empty() {
        return;
    }
    for ev in events {
        let sim_t = val_f64(ev, "sim_t").unwrap_or(0.0);
        let kind_s = val_str(ev, "kind").unwrap_or("note");
        let detail = val_str(ev, "detail").unwrap_or("").to_string();
        // Find nearest frame by sim_t.
        let pos = frames.partition_point(|f| f.sim_t < sim_t);
        let idx = pos.min(frames.len() - 1);
        let tick = frames[idx].tick;
        frames[idx].events.push(ReplayEvent {
            tick,
            sim_t,
            kind: EventKind::from_legacy_kind(kind_s),
            actor: None,
            target: None,
            value: 0.0,
            detail,
        });
    }
}

fn import_combat_sim_json(val: &Value, label_hint: &str) -> Result<ReplayReader, ReplayError> {
    let arena = val.get("arena").cloned().unwrap_or(Value::Null);
    let static_world = if arena.is_object() {
        parse_arena_static_world(&arena)?
    } else {
        ReplayStaticWorld::default()
    };
    let shard_str = arena
        .get("shard")
        .and_then(Value::as_str)
        .unwrap_or("arena");
    let meta = ReplayMetadata {
        label: val_str(val, "label").unwrap_or(label_hint).to_string(),
        world_source: "legacy_combat".to_string(),
        shard: ReplayShard::from_name(shard_str),
        scenario_id: val_str(val, "scenario").unwrap_or("").to_string(),
        seed: val.get("seed").and_then(Value::as_u64).unwrap_or(0),
        rtt_mean_ms: val_f32(val, "rtt_mean_ms").unwrap_or(0.0),
        obs_schema_hash: val_str(val, "obs_schema_hash").unwrap_or("").to_string(),
        engine_fingerprint: val_str(val, "engine_fingerprint").unwrap_or("").to_string(),
        outcome: val_str(val, "outcome").unwrap_or("").to_string(),
        is_live_trace: false,
        keyframe_interval: KEYFRAME_INTERVAL,
        ..ReplayMetadata::default()
    };

    let raw_frames = val
        .get("frames")
        .and_then(Value::as_array)
        .ok_or_else(|| ReplayError::LegacyImport("missing 'frames' array".to_string()))?;
    let mut frames: Vec<ReplayFrame> = raw_frames
        .iter()
        .enumerate()
        .map(|(i, f)| parse_combat_frame(f, i, false))
        .collect();
    validate_chronology(&frames)?;
    if let Some(evs) = val.get("events").and_then(Value::as_array) {
        attach_top_level_events(&mut frames, evs);
    }
    ReplayReader::from_frames(meta, static_world, frames)
}

fn import_ag_sim_json(val: &Value, label_hint: &str) -> Result<ReplayReader, ReplayError> {
    let arena = val.get("arena").cloned().unwrap_or(Value::Null);
    let mut static_world = if arena.is_object() {
        parse_arena_static_world(&arena)?
    } else {
        ReplayStaticWorld::default()
    };
    if static_world.width == 0 {
        static_world.width = 24;
        static_world.height = 24;
    }

    let meta = ReplayMetadata {
        label: val_str(val, "label").unwrap_or(label_hint).to_string(),
        world_source: "legacy_ag".to_string(),
        shard: ReplayShard::Caves,
        scenario_id: "ancient_guardian".to_string(),
        seed: val.get("seed").and_then(Value::as_u64).unwrap_or(0),
        rtt_mean_ms: val_f32(val, "rtt_mean_ms").unwrap_or(0.0),
        obs_schema_hash: val_str(val, "obs_schema_hash").unwrap_or("").to_string(),
        engine_fingerprint: val_str(val, "engine_fingerprint").unwrap_or("").to_string(),
        outcome: val_str(val, "outcome").unwrap_or("").to_string(),
        is_live_trace: false,
        keyframe_interval: KEYFRAME_INTERVAL,
        ..ReplayMetadata::default()
    };

    let raw_frames = val
        .get("frames")
        .and_then(Value::as_array)
        .ok_or_else(|| ReplayError::LegacyImport("missing 'frames' array".to_string()))?;
    let mut frames: Vec<ReplayFrame> = raw_frames
        .iter()
        .enumerate()
        .map(|(i, f)| parse_combat_frame(f, i, false))
        .collect();
    validate_chronology(&frames)?;
    if let Some(evs) = val.get("events").and_then(Value::as_array) {
        attach_top_level_events(&mut frames, evs);
    }
    ReplayReader::from_frames(meta, static_world, frames)
}

fn import_heuristic_trace_json(val: &Value, label_hint: &str) -> Result<ReplayReader, ReplayError> {
    let samples = val
        .get("samples")
        .and_then(Value::as_array)
        .ok_or_else(|| ReplayError::LegacyImport("missing 'samples' array".to_string()))?;

    let meta = ReplayMetadata {
        label: label_hint.to_string(),
        world_source: "heuristic_trace".to_string(),
        shard: ReplayShard::Caves,
        outcome: val_str(val, "outcome").unwrap_or("unknown").to_string(),
        is_live_trace: true,
        keyframe_interval: KEYFRAME_INTERVAL,
        ..ReplayMetadata::default()
    };

    let static_world = ReplayStaticWorld {
        width: 24,
        height: 24,
        tile_scale: dst_core::TILE_SCALE,
        ..ReplayStaticWorld::default()
    };

    let mut t0: Option<f64> = None;
    let mut frames = Vec::with_capacity(samples.len());
    for (idx, s) in samples.iter().enumerate() {
        let t_ms = val_f64(s, "t").unwrap_or((idx as f64) * 100.0);
        let base = *t0.get_or_insert(t_ms);
        let sim_t = (t_ms - base) / 1000.0;
        let tick = idx as u32;

        let px = val_f32(s, "px").unwrap_or(0.0);
        let pz = val_f32(s, "pz").unwrap_or(0.0);
        let player = PlayerSnap {
            guid: Guid(1),
            prefab: "wilson".to_string(),
            pos: Vec3::new(px, 0.0, pz),
            hp: val_f32(s, "hp").unwrap_or(150.0),
            hunger: val_f32(s, "hunger").unwrap_or(150.0),
            sanity: val_f32(s, "sanity").unwrap_or(200.0),
            in_light: val_bool(s, "in_light").unwrap_or(true),
            sg_state: val_str(s, "phase").unwrap_or("").to_string(),
            equip: [
                val_str(s, "hands").map(|pr| EquipSlotSnap {
                    prefab: pr.to_string(),
                    pct: 1.0,
                }),
                val_f32(s, "head_pct").map(|pct| EquipSlotSnap {
                    prefab: "footballhat".to_string(),
                    pct,
                }),
                None,
            ],
            ..PlayerSnap::default()
        };

        let mut entities = Vec::new();
        let mino_dead = val_bool(s, "mino_dead").unwrap_or(false);
        if let Some(dist) = val_f32(s, "mino_dist") {
            if dist.is_finite() {
                entities.push(EntitySnap {
                    guid: Guid(2),
                    prefab: "minotaur".to_string(),
                    pos: Vec3::new(px + dist, 0.0, pz),
                    phys_radius: 1.75,
                    flags: entity_flags::HOSTILE
                        | if mino_dead { entity_flags::DEAD } else { 0 },
                    ..EntitySnap::default()
                });
            }
        }

        frames.push(ReplayFrame {
            tick,
            sim_t,
            world_env: WorldEnv::default(),
            player: Some(player),
            entities,
            ..ReplayFrame::default()
        });
    }

    validate_chronology(&frames)?;
    ReplayReader::from_frames(meta, static_world, frames)
}

fn has_native_frame_markers(v: &Value) -> bool {
    v.get("world_env").is_some()
        || v.get("player").is_some()
        || v.get("entities").is_some()
        || v.get("lights").is_some()
        || v.get("tile_deltas").is_some()
        || v.get("fog_deltas").is_some()
        || v.get("events").is_some()
        || v.get("rl_step").is_some()
        || v.get("map_overlay").is_some()
        || (v.get("type").is_none() && v.get("tick").is_some() && v.get("sim_t").is_some())
}

/// Unwraps a `{frame, action, rpcs}` or `{req, resp, rpcs}` JSONL envelope while preserving
/// outer `action`/`resp`/`policy`/`rpcs`/`tick`/`sim_t` fields so frame decoding and telemetry
/// extraction see identical normalized rows.
pub fn unwrap_jsonl_envelope(val: &Value) -> Value {
    if let Some(inner) = val.get("frame").or_else(|| val.get("req")) {
        let mut obj = inner.clone();
        if let Some(map) = obj.as_object_mut() {
            if let Some(resp) = val.get("action").or_else(|| val.get("resp")) {
                map.entry("action".to_string())
                    .or_insert_with(|| resp.clone());
            }
            if let Some(resp) = val.get("resp") {
                map.entry("resp".to_string()).or_insert_with(|| resp.clone());
            }
            if let Some(pol) = val.get("policy") {
                map.entry("policy".to_string()).or_insert_with(|| pol.clone());
            }
            if let Some(rpcs) = val.get("rpcs") {
                map.entry("rpcs".to_string()).or_insert_with(|| rpcs.clone());
            }
            for k in ["tick", "sim_t", "reward", "cum_reward", "task", "rays", "vision", "masks", "recipes", "entities_obs", "pending_rpcs"] {
                if let Some(v) = val.get(k) {
                    map.entry(k.to_string()).or_insert_with(|| v.clone());
                }
            }
        }
        obj
    } else {
        val.clone()
    }
}

/// Resolves the canonical tick for a normalized JSONL frame record using the exact rule shared
/// between [`import_legacy_str`] and companion RL telemetry extraction.
pub fn resolve_jsonl_frame_tick(merged: &Value, frame_idx: usize) -> u32 {
    if val_str(merged, "type") == Some("tick") {
        val_u32(merged, "rel_tick")
            .or_else(|| val_u32(merged, "tick"))
            .unwrap_or(frame_idx as u32)
    } else {
        val_u32(merged, "tick").unwrap_or(frame_idx as u32)
    }
}

/// Returns `(canonical_tick, unwrapped_value)` for every gameplay frame record in a JSONL trace
/// using the exact same line-filtering, envelope unwrapping, and tick assignment as
/// [`import_legacy_str`].
pub fn canonical_jsonl_frame_records(text: &str) -> Result<Vec<(u32, Value)>, ReplayError> {
    let mut out = Vec::new();
    let mut is_native_jsonl = false;
    for (line_no, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: Value = serde_json::from_str(trimmed).map_err(|e| {
            ReplayError::LegacyImport(format!("line {}: invalid JSON: {e}", line_no + 1))
        })?;
        match val_str(&val, "type") {
            Some("static_world" | "arena" | "header") => continue,
            Some("meta") => {
                is_native_jsonl = true;
                continue;
            }
            Some("tick") => {
                let tick = resolve_jsonl_frame_tick(&val, out.len());
                out.push((tick, val));
                continue;
            }
            _ => {}
        }
        let merged = unwrap_jsonl_envelope(&val);
        if is_native_jsonl || (merged.get("p").is_none() && has_native_frame_markers(&merged)) {
            is_native_jsonl = true;
            let tick = resolve_jsonl_frame_tick(&merged, out.len());
            out.push((tick, merged));
            continue;
        }
        if merged.get("p").is_none() {
            continue;
        }
        let tick = resolve_jsonl_frame_tick(&merged, out.len());
        out.push((tick, merged));
    }
    Ok(out)
}

fn import_jsonl_trace(text: &str, label_hint: &str) -> Result<ReplayReader, ReplayError> {
    let mut static_world = ReplayStaticWorld {
        width: 24,
        height: 24,
        tile_scale: dst_core::TILE_SCALE,
        ..ReplayStaticWorld::default()
    };
    let mut meta = ReplayMetadata {
        label: label_hint.to_string(),
        world_source: "legacy_jsonl".to_string(),
        shard: ReplayShard::Caves,
        is_live_trace: true,
        source: Some("live_dst".to_string()),
        keyframe_interval: KEYFRAME_INTERVAL,
        ..ReplayMetadata::default()
    };

    let mut frames: Vec<ReplayFrame> = Vec::new();
    let mut t0: Option<f64> = None;
    let mut is_native_jsonl = false;
    let mut has_base_static_world = false;
    let mut base_world_id: Option<String> = None;
    let mut current_tiles: Vec<u16> = Vec::new();
    let mut pending_tile_deltas: Vec<TileDelta> = Vec::new();
    let mut pending_world_events: Vec<String> = Vec::new();
    let mut pending_terrain_segments: Vec<TerrainSegment> = Vec::new();

    for (line_no, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: Value = serde_json::from_str(trimmed).map_err(|e| {
            ReplayError::LegacyImport(format!("line {}: invalid JSON: {e}", line_no + 1))
        })?;

        if val_str(&val, "type") == Some("static_world") {
            let sw = val.get("static_world").unwrap_or(&val);
            let w16 = parse_meta_dim_u16(sw, "width", line_no)?.ok_or_else(|| {
                ReplayError::LegacyImport(format!(
                    "line {}: static_world missing 'width'",
                    line_no + 1
                ))
            })?;
            let h16 = parse_meta_dim_u16(sw, "height", line_no)?.ok_or_else(|| {
                ReplayError::LegacyImport(format!(
                    "line {}: static_world missing 'height'",
                    line_no + 1
                ))
            })?;
            let dim_cells = validate_world_dims(w16, h16)?;
            let tile_scale = val_f32(sw, "tile_scale").unwrap_or(dst_core::TILE_SCALE);
            if !tile_scale.is_finite() || tile_scale <= 0.0 {
                return Err(ReplayError::LegacyImport(format!(
                    "line {}: invalid static_world tile_scale {tile_scale}",
                    line_no + 1
                )));
            }
            let mut tiles = Vec::new();
            if let Some(arr) = sw.get("tiles").and_then(Value::as_array) {
                if arr.len() > dim_cells {
                    return Err(ReplayError::LegacyImport(format!(
                        "line {}: static_world tiles length {} exceeds {}x{}={dim_cells}",
                        line_no + 1,
                        arr.len(),
                        w16,
                        h16
                    )));
                }
                tiles.reserve(arr.len());
                for item in arr {
                    let tid = item.as_u64().unwrap_or(1).min(u16::MAX as u64) as u16;
                    tiles.push(tid);
                }
            }
            let incoming_origin = match (val_f32(sw, "origin_x"), val_f32(sw, "origin_z")) {
                (Some(ox), Some(oz)) if ox.is_finite() && oz.is_finite() => Some([ox, oz]),
                _ => None,
            };
            let incoming_shard = val_str(sw, "shard")
                .or_else(|| val_str(&val, "shard"))
                .map(ReplayShard::from_name);
            let incoming_wid = val_str(sw, "world_id")
                .or_else(|| val_str(&val, "world_id"))
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            if !has_base_static_world {
                has_base_static_world = true;
                current_tiles = tiles.clone();
                static_world = ReplayStaticWorld {
                    width: w16,
                    height: h16,
                    tile_scale,
                    tiles,
                    ..ReplayStaticWorld::default()
                };
                if let Some(orig) = incoming_origin {
                    meta.tile_origin = Some(orig);
                }
                if let Some(sh) = incoming_shard {
                    meta.shard = sh;
                }
                if let Some(bld) = val_str(sw, "dst_build").or_else(|| val_str(&val, "dst_build")) {
                    if !bld.is_empty() {
                        meta.dst_build = bld.to_string();
                    }
                }
                if let Some(wid) = incoming_wid.clone() {
                    meta.world_source = format!("live_dst:{wid}");
                    base_world_id = Some(wid);
                } else {
                    meta.world_source = "live_dst".to_string();
                }
                meta.is_live_trace = true;
                meta.source = Some("live_dst".to_string());
            } else {
                // Subsequent static_world (e.g. shard transition or moved patch): NEVER overwrite
                // earlier frames' base static_world or meta.shard backwards in time!
                let same_origin = match (incoming_origin, meta.tile_origin) {
                    (Some(a), Some(b)) => (a[0] - b[0]).abs() <= 1e-4 && (a[1] - b[1]).abs() <= 1e-4,
                    (None, None) => true,
                    _ => false,
                };
                let same_geometry = w16 == static_world.width
                    && h16 == static_world.height
                    && (tile_scale - static_world.tile_scale).abs() <= 1e-4
                    && same_origin;
                let seg_shard = incoming_shard.unwrap_or(meta.shard);
                if same_geometry && meta.terrain_segments.is_empty() && pending_terrain_segments.is_empty() {
                    // Identical geometry & origin: emit lossless per-cell TileDeltas on next frame.
                    let base_w = static_world.width as usize;
                    let base_h = static_world.height as usize;
                    if current_tiles.len() < base_w * base_h {
                        current_tiles.resize(base_w * base_h, 0);
                    }
                    for ty in 0..base_h {
                        for tx in 0..base_w {
                            let idx = ty * base_w + tx;
                            if let Some(&new_tid) = tiles.get(idx) {
                                if current_tiles[idx] != new_tid
                                    && pending_tile_deltas.len() < MAX_TILE_DELTAS_PER_FRAME
                                {
                                    current_tiles[idx] = new_tid;
                                    pending_tile_deltas.push(TileDelta {
                                        tx: tx as u16,
                                        ty: ty as u16,
                                        new_tile: new_tid,
                                    });
                                }
                            }
                        }
                    }
                } else {
                    // Moved origin or different patch dimensions: preserve initial base terrain
                    // as segment 0 and append a dedicated TerrainSegment anchored at the next frame's tick!
                    pending_tile_deltas.clear();
                    if meta.terrain_segments.is_empty() {
                        let first_tick = frames.first().map(|f| f.tick).unwrap_or(0);
                        meta.terrain_segments.push(TerrainSegment {
                            start_tick: first_tick,
                            shard: meta.shard,
                            world_id: base_world_id.clone(),
                            width: static_world.width,
                            height: static_world.height,
                            tile_scale: static_world.tile_scale,
                            origin_x: meta.tile_origin.map(|o| o[0]),
                            origin_z: meta.tile_origin.map(|o| o[1]),
                            tiles: static_world.tiles.clone(),
                        });
                    }
                    pending_terrain_segments.push(TerrainSegment {
                        start_tick: 0, // stamped with the next frame's canonical tick below
                        shard: seg_shard,
                        world_id: incoming_wid.clone(),
                        width: w16,
                        height: h16,
                        tile_scale,
                        origin_x: incoming_origin.map(|o| o[0]),
                        origin_z: incoming_origin.map(|o| o[1]),
                        tiles,
                    });
                }
                let sh = val_str(sw, "shard")
                    .or_else(|| val_str(&val, "shard"))
                    .unwrap_or("unknown");
                let wid = incoming_wid.as_deref().unwrap_or("");
                pending_world_events.push(if wid.is_empty() {
                    format!("shard_transition:{sh}")
                } else {
                    format!("shard_transition:{sh}:{wid}")
                });
            }
            continue;
        }
        if val_str(&val, "type") == Some("arena") {
            if let Some(ar) = val.get("arena") {
                static_world = parse_arena_static_world(ar)?;
                if let Some(sh) = val_str(ar, "shard") {
                    meta.shard = ReplayShard::from_name(sh);
                }
            }
            continue;
        }
        if val_str(&val, "type") == Some("meta") {
            let m = val.get("meta").ok_or_else(|| {
                ReplayError::LegacyImport(format!(
                    "line {}: 'meta' record missing 'meta' object",
                    line_no + 1
                ))
            })?;
            meta = serde_json::from_value::<ReplayMetadata>(m.clone()).map_err(|e| {
                ReplayError::LegacyImport(format!(
                    "line {}: invalid metadata record: {e}",
                    line_no + 1
                ))
            })?;
            let meta_w = parse_meta_dim_u16(&val, "width", line_no)?;
            let meta_h = parse_meta_dim_u16(&val, "height", line_no)?;
            if let (Some(w16), Some(h16)) = (meta_w, meta_h) {
                validate_world_dims(w16, h16)?;
                static_world.width = w16;
                static_world.height = h16;
            } else if meta_w.is_some() || meta_h.is_some() {
                return Err(ReplayError::LegacyImport(format!(
                    "line {}: meta record must specify both 'width' and 'height' together",
                    line_no + 1
                )));
            }
            is_native_jsonl = true;
            continue;
        }
        if val_str(&val, "type") == Some("header") {
            if let Some(sc) = val_str(&val, "scenario") {
                meta.scenario_id = sc.to_string();
                meta.label = sc.to_string();
            }
            if let Some(bld) = val_str(&val, "build") {
                meta.dst_build = bld.to_string();
            }
            meta.world_source = "live_harness_jsonl".to_string();
            meta.is_live_trace = false;
            meta.source = Some("sim".to_string());
            continue;
        }
        if val_str(&val, "type") == Some("tick") {
            let f = parse_live_harness_tick(&val, frames.len()).ok_or_else(|| {
                ReplayError::LegacyImport(format!(
                    "line {}: malformed live-harness 'tick' record (missing 'entities' array)",
                    line_no + 1
                ))
            })?;
            frames.push(f);
            continue;
        }

        // Unwrap `{req, resp, rpcs}` or `{frame, action, rpcs}` envelopes using the shared helper.
        let mut merged = unwrap_jsonl_envelope(&val);

        // Any file declared with native `type:"meta"` OR any record carrying ANY native
        // ReplayFrame marker (`world_env`, `player`, `entities`, `lights`, `tile_deltas`,
        // `fog_deltas`, `events`, `rl_step`, `map_overlay`) without legacy `p` latches
        // `is_native_jsonl = true` so subsequent partial/malformed native rows fail loudly!
        if is_native_jsonl || (merged.get("p").is_none() && has_native_frame_markers(&merged)) {
            is_native_jsonl = true;
            let native_frame = serde_json::from_value::<ReplayFrame>(merged).map_err(|e| {
                ReplayError::LegacyImport(format!(
                    "line {}: malformed native ReplayFrame: {e}",
                    line_no + 1
                ))
            })?;
            frames.push(native_frame);
            continue;
        }

        if merged.get("p").is_none() {
            continue;
        }
        // Normalize raw epoch `t` when `sim_t` is absent.
        if merged.get("sim_t").is_none() {
            if let Some(raw_t) = val_f64(&merged, "t") {
                let base = *t0.get_or_insert(raw_t);
                let rel = raw_t - base;
                if let Some(map) = merged.as_object_mut() {
                    map.insert("sim_t".to_string(), Value::from(rel));
                }
            }
        }
        let idx = frames.len();
        let mut frame = parse_combat_frame(&merged, idx, true);
        if !pending_tile_deltas.is_empty() {
            frame.tile_deltas.append(&mut pending_tile_deltas);
        }
        for mut seg in pending_terrain_segments.drain(..) {
            seg.start_tick = frame.tick;
            meta.terrain_segments.push(seg);
        }
        for detail in pending_world_events.drain(..) {
            frame.events.push(ReplayEvent {
                tick: frame.tick,
                sim_t: frame.sim_t,
                kind: EventKind::StateChange,
                actor: None,
                target: None,
                value: 0.0,
                detail,
            });
        }
        frames.push(frame);
    }

    if frames.is_empty() {
        return Err(ReplayError::LegacyImport(
            "no valid frames found in JSONL trace".to_string(),
        ));
    }

    // Preserve recorded ticks & timestamps and fail explicitly on non-monotonic chronology.
    validate_chronology(&frames)?;

    ReplayReader::from_frames(meta, static_world, frames)
}

fn validate_chronology(frames: &[ReplayFrame]) -> Result<(), ReplayError> {
    let mut prev_tick: Option<u32> = None;
    let mut prev_sim_t: Option<f64> = None;
    for f in frames {
        if !f.sim_t.is_finite() {
            return Err(ReplayError::LegacyImport(format!(
                "non-finite sim_t at tick {}",
                f.tick
            )));
        }
        if let Some(prev) = prev_tick {
            if f.tick < prev {
                return Err(ReplayError::NonMonotonicTick {
                    prev_tick: prev,
                    tick: f.tick,
                });
            }
        }
        if let Some(pt) = prev_sim_t {
            if f.sim_t + 1e-6 < pt {
                return Err(ReplayError::LegacyImport(format!(
                    "non-monotonic sim_t {:.6} after {:.6} at tick {}",
                    f.sim_t, pt, f.tick
                )));
            }
        }
        prev_tick = Some(f.tick);
        prev_sim_t = Some(f.sim_t);
    }
    Ok(())
}

fn parse_live_harness_tick(val: &Value, idx: usize) -> Option<ReplayFrame> {
    let tick = val_u32(val, "rel_tick")
        .or_else(|| val_u32(val, "tick"))
        .unwrap_or(idx as u32);
    let sim_t = val_f64(val, "time").unwrap_or((tick as f64) * TICK_DT_F64);
    let ents_arr = val.get("entities").and_then(Value::as_array)?;

    let mut player = None;
    let mut entities = Vec::new();
    for (i, e) in ents_arr.iter().enumerate() {
        let prefab = val_str(e, "prefab").unwrap_or("unknown").to_string();
        let guid = parse_guid_like(e.get("guid"), i as u32 + 1);
        let pos = Vec3::new(
            val_f32(e, "x").unwrap_or(0.0),
            val_f32(e, "y").unwrap_or(0.0),
            val_f32(e, "z").unwrap_or(0.0),
        );
        let vel = Vec3::new(
            val_f32(e, "vx").unwrap_or(0.0),
            0.0,
            val_f32(e, "vz").unwrap_or(0.0),
        );
        let rot_deg = val_f32(e, "rot").unwrap_or(0.0);
        let sg_state = val_str(e, "sg_state").unwrap_or("").to_string();
        let sg_elapsed = val_f32(e, "sg_time").unwrap_or(0.0);
        let anim_frame = val_u32(e, "anim_frame").unwrap_or(0) as i32;

        if prefab == "wilson" && player.is_none() {
            player = Some(PlayerSnap {
                guid,
                prefab,
                pos,
                vel,
                rot_deg,
                phys_radius: 0.5,
                hp: val_f32(e, "hp").unwrap_or(150.0),
                hunger: val_f32(e, "hunger").unwrap_or(150.0),
                sanity: val_f32(e, "sanity").unwrap_or(200.0),
                in_light: val_bool(e, "in_light").unwrap_or(true),
                light_val: val_f32(e, "light_val").unwrap_or(0.0),
                sg_state,
                sg_elapsed,
                anim: val_str(e, "anim").unwrap_or("").to_string(),
                anim_frame,
                ..PlayerSnap::default()
            });
        } else {
            let phys_radius = match prefab.as_str() {
                "minotaur" => 1.75,
                "pillar_ruins" => 2.35,
                _ => 0.5,
            };
            entities.push(EntitySnap {
                guid,
                prefab,
                pos,
                vel,
                rot_deg,
                phys_radius,
                sg_state,
                sg_elapsed,
                anim: val_str(e, "anim").unwrap_or("").to_string(),
                anim_frame,
                tags: Vec::new(),
                light_radius: 0.0,
                hp: val_f32(e, "hp"),
                hp_max: val_f32(e, "max_hp"),
                flags: 0,
                slot: None,
            });
        }
    }

    let mut events = Vec::new();
    if let Some(evs) = val.get("events").and_then(Value::as_array) {
        for ev in evs {
            let detail = match ev {
                Value::String(s) => s.clone(),
                Value::Object(_) => val_str(ev, "event")
                    .or_else(|| val_str(ev, "detail"))
                    .map(str::to_string)
                    .unwrap_or_else(|| ev.to_string()),
                other => other.to_string(),
            };
            let kind = if detail.contains("death") {
                EventKind::Death
            } else if detail.contains("attacked") || detail.contains("hit") {
                EventKind::Hit
            } else if detail.contains("sg") || detail.contains("enter") {
                EventKind::StateChange
            } else {
                EventKind::Note
            };
            events.push(ReplayEvent {
                tick,
                sim_t,
                kind,
                actor: None,
                target: None,
                value: 0.0,
                detail,
            });
        }
    }

    Some(ReplayFrame {
        tick,
        sim_t,
        world_env: WorldEnv::default(),
        player,
        entities,
        lights: Vec::new(),
        tile_deltas: Vec::new(),
        fog_deltas: Vec::new(),
        events,
        rl_step: None,
        map_overlay: None,
    })
}
