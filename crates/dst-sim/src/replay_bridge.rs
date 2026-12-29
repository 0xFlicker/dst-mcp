//! Bridge converting live `dst-lua` / `dst-world` state into compact `dst-replay` (`DSTRPL01`)
//! static worlds and per-tick `ReplayFrame` snapshots.

use crate::error::SimError;
use dst_core::{Guid, Vec3, TILE_SCALE};
use dst_lua::{DstLuaHost, HostState};
use dst_replay::{
    entity_flags, player_flags, ArenaSubtileGrid, EntitySnap, EquipSlotSnap, EventKind,
    InventoryItemSnap, LightSnap, PlayerSnap, ReplayEvent, ReplayFrame, ReplayShard,
    ReplayStaticWorld, RoadPolyline, TopologyNodeSummary, WorldEnv,
};
use dst_world::ShardKind;
use mlua::{Table, Value};

pub fn shard_to_replay(s: ShardKind) -> ReplayShard {
    match s {
        ShardKind::Surface => ReplayShard::Surface,
        ShardKind::Caves => ReplayShard::Caves,
        ShardKind::Arena => ReplayShard::Arena,
    }
}

/// Builds the static terrain/roads/topology/fog snapshot stored once at the start of a `.dstreplay`.
pub fn build_static_world(st: &HostState) -> ReplayStaticWorld {
    let arena_grid = st.map.subtile_override.as_ref().map(|sub| ArenaSubtileGrid {
        size_u: sub.dim as f32 * sub.grid_res,
        grid_res: sub.grid_res,
        origin_x: sub.origin_x,
        origin_z: sub.origin_z,
        passable_grid: sub.passable_grid.to_vec(),
        road_grid: sub.road_grid.to_vec(),
        web_grid: sub.web_grid.to_vec(),
    });

    let roads = st
        .roads
        .polylines
        .iter()
        .map(|p| RoadPolyline {
            weight: p.weight,
            points: p.control_points.iter().map(|&(x, z)| [x, z]).collect(),
        })
        .collect();

    let topology = st
        .topology
        .nodes
        .iter()
        .enumerate()
        .map(|(i, n)| TopologyNodeSummary {
            id: (i + 1) as u16,
            name: st.topology.ids.get(i).cloned().unwrap_or_default(),
            tags: n.tags.clone(),
            centroid: [n.cent.0, n.cent.1],
            poly: n.poly.iter().map(|&(x, z)| [x, z]).collect(),
        })
        .collect();

    ReplayStaticWorld {
        width: st.map.width as u16,
        height: st.map.height as u16,
        tile_scale: TILE_SCALE,
        tiles: st.map.tiles.clone(),
        arena_grid,
        roads,
        topology,
        initial_fog_bitset: st.map_explorer.seeable.clone(),
        static_obstacles: Vec::new(),
        static_lights: Vec::new(),
        static_webs: Vec::new(),
    }
}

fn read_sg_state(inst: &Table) -> (String, f32) {
    if let Ok(sg) = inst.raw_get::<Table>("sg") {
        let name = sg
            .raw_get::<Table>("currentstate")
            .ok()
            .and_then(|cs| cs.raw_get::<String>("name").ok())
            .unwrap_or_default();
        let elapsed = sg
            .raw_get::<f64>("timeinstate")
            .or_else(|_| {
                let start: f64 = sg.raw_get("statestarttime")?;
                let now: f64 = sg.raw_get("lastupdatetime").unwrap_or(start);
                Ok::<f64, mlua::Error>((now - start).max(0.0))
            })
            .unwrap_or(0.0) as f32;
        return (name, elapsed);
    }
    (String::new(), 0.0)
}

fn read_health(inst: &Table) -> (Option<f32>, Option<f32>) {
    if let Ok(cmps) = inst.raw_get::<Table>("components") {
        if let Ok(hp) = cmps.raw_get::<Table>("health") {
            let cur = hp.get::<f64>("currenthealth").ok().map(|v| v as f32);
            let max = hp.get::<f64>("maxhealth").ok().map(|v| v as f32);
            return (cur, max);
        }
    }
    (None, None)
}

fn read_player_snap(
    host: &DstLuaHost,
    st: &HostState,
    player_guid: Guid,
    ents_tbl: &Table,
) -> Option<PlayerSnap> {
    let rec = st.entities.get(player_guid)?;
    if !rec.valid {
        return None;
    }
    let pos = st.entities.world_position(player_guid);
    let vel = rec
        .physics_body
        .map(|bh| st.physics.get_velocity(bh))
        .unwrap_or(Vec3::ZERO);
    let phys_radius = rec
        .physics_body
        .map(|bh| st.physics.get_radius(bh))
        .unwrap_or(0.5);
    let (anim_name, anim_frame) = match rec.anim_state.as_ref() {
        Some(a) => (
            st.anim_catalog
                .anim_name(a.current_anim_hash)
                .unwrap_or("")
                .to_owned(),
            a.get_current_animation_frame(&st.anim_catalog),
        ),
        None => (String::new(), 0),
    };
    let light_val = st.lights.get_light_at_point(pos);
    let in_light = st
        .lights
        .watcher(player_guid)
        .map(|w| w.in_light)
        .unwrap_or(light_val > 0.075);

    let mut snap = PlayerSnap {
        guid: player_guid,
        prefab: if rec.prefab.is_empty() {
            "wilson".to_owned()
        } else {
            rec.prefab.clone()
        },
        pos,
        vel,
        rot_deg: rec.rotation_deg,
        phys_radius,
        in_light,
        light_val,
        anim: anim_name,
        anim_frame,
        ..PlayerSnap::default()
    };

    if let Ok(inst) = ents_tbl.raw_get::<Table>(player_guid.0) {
        let (sg_state, sg_elapsed) = read_sg_state(&inst);
        snap.sg_state = sg_state;
        snap.sg_elapsed = sg_elapsed;
        if let (Some(hp), Some(max)) = read_health(&inst) {
            snap.hp = hp;
            snap.hp_max = max;
        }
        if let Ok(cmps) = inst.raw_get::<Table>("components") {
            if let Ok(h) = cmps.raw_get::<Table>("hunger") {
                if let Ok(v) = h.get::<f64>("current") {
                    snap.hunger = v as f32;
                }
                if let Ok(v) = h.get::<f64>("max") {
                    snap.hunger_max = v as f32;
                }
            }
            if let Ok(s) = cmps.raw_get::<Table>("sanity") {
                if let Ok(v) = s.get::<f64>("current") {
                    snap.sanity = v as f32;
                }
                if let Ok(v) = s.get::<f64>("max") {
                    snap.sanity_max = v as f32;
                }
            }
            if let Ok(inv) = cmps.raw_get::<Table>("inventory") {
                if let Ok(eq) = inv.raw_get::<Table>("equipslots") {
                    for (idx, slot_key) in ["hands", "head", "body"].iter().enumerate() {
                        if let Ok(item) = eq.raw_get::<Table>(*slot_key) {
                            let prefab = item.raw_get::<String>("prefab").unwrap_or_default();
                            let pct = item
                                .raw_get::<Table>("components")
                                .ok()
                                .and_then(|c| {
                                    c.raw_get::<Table>("armor")
                                        .or_else(|_| c.raw_get::<Table>("finiteuses"))
                                        .or_else(|_| c.raw_get::<Table>("fueled"))
                                        .ok()
                                })
                                .and_then(|c| {
                                    c.get::<f64>("condition")
                                        .ok()
                                        .zip(c.get::<f64>("maxcondition").ok())
                                        .map(|(a, b)| if b > 0.0 { (a / b) as f32 } else { 1.0 })
                                        .or_else(|| {
                                            c.get::<f64>("current")
                                                .ok()
                                                .zip(c.get::<f64>("total").ok())
                                                .map(|(a, b)| {
                                                    if b > 0.0 { (a / b) as f32 } else { 1.0 }
                                                })
                                        })
                                        .or_else(|| {
                                            c.get::<f64>("currentfuel")
                                                .ok()
                                                .zip(c.get::<f64>("maxfuel").ok())
                                                .map(|(a, b)| {
                                                    if b > 0.0 { (a / b) as f32 } else { 1.0 }
                                                })
                                        })
                                })
                                .unwrap_or(1.0);
                            snap.equip[idx] = Some(EquipSlotSnap { prefab, pct });
                        }
                    }
                }
                if let Ok(items) = inv.raw_get::<Table>("itemslots") {
                    for slot in 1u8..=15 {
                        if let Ok(item) = items.raw_get::<Table>(slot) {
                            let prefab = item.raw_get::<String>("prefab").unwrap_or_default();
                            let count = item
                                .raw_get::<Table>("components")
                                .ok()
                                .and_then(|c| c.raw_get::<Table>("stackable").ok())
                                .and_then(|s| s.get::<u16>("stacksize").ok())
                                .unwrap_or(1);
                            snap.inventory.push(InventoryItemSnap {
                                slot,
                                prefab,
                                count,
                                pct: 1.0,
                            });
                        }
                    }
                }
            }
        }
    }

    let mut pflags = 0u32;
    if vel.length_sq_xz() > 0.04 {
        pflags |= player_flags::MOVING;
    }
    if st.roads.is_on_road(&st.map, pos.x, pos.z) {
        pflags |= player_flags::ON_ROAD;
    }
    if st.creep.on_creep(&st.map, pos.x, pos.z) {
        pflags |= player_flags::ON_WEB;
    }
    for (tag_name, flag) in [
        ("busy", player_flags::BUSY),
        ("attack", player_flags::ATTACKING),
        ("playerghost", player_flags::GHOST),
    ] {
        if let Some(tid) = st.tags.lookup(tag_name) {
            if rec.tags.contains(tid) {
                pflags |= flag;
            }
        }
    }
    snap.flags = pflags;

    let _ = host;
    Some(snap)
}

/// Captures a complete `ReplayFrame` for the current simulation tick.
pub fn capture_frame(
    host: &DstLuaHost,
    player_guid: Option<Guid>,
    events: Vec<ReplayEvent>,
) -> Result<ReplayFrame, SimError> {
    let lua = host.lua();
    let ents_tbl: Table = lua.globals().raw_get("Ents")?;

    let mut st = host.state().borrow_mut();
    let tick = st.clock.tick as u32;
    let sim_t = st.clock.time();
    let ambient_rgb = st.lights.get_ambient_colour();

    let mut fog_deltas = Vec::new();
    st.map_explorer.drain_dirty_revealed(&mut fog_deltas);

    let player = player_guid.and_then(|g| read_player_snap(host, &st, g, &ents_tbl));

    // Collect non-limbo, transform-bearing entities in deterministic GUID order.
    let inlimbo_tag = st.tags.lookup("INLIMBO");
    let hostile_tag = st.tags.lookup("hostile");
    let dead_tag = st.tags.lookup("isdead");
    let attack_tag = st.tags.lookup("attack");

    let mut guids: Vec<Guid> = st
        .entities
        .iter_valid()
        .filter(|r| {
            r.has_transform
                && Some(r.guid) != player_guid
                && inlimbo_tag.is_none_or(|t| !r.tags.contains(t))
        })
        .map(|r| r.guid)
        .collect();
    guids.sort_unstable();

    let mut entities = Vec::with_capacity(guids.len().min(256));
    let mut lights = Vec::new();

    for g in guids {
        let Some(rec) = st.entities.get(g) else {
            continue;
        };
        if rec.prefab == "world" || rec.prefab == "forest" || rec.prefab == "cave" {
            continue;
        }
        let pos = st.entities.world_position(g);
        let vel = rec
            .physics_body
            .map(|bh| st.physics.get_velocity(bh))
            .unwrap_or(Vec3::ZERO);
        let phys_radius = rec
            .physics_body
            .map(|bh| st.physics.get_radius(bh))
            .unwrap_or(0.0);
        let (anim, anim_frame) = match rec.anim_state.as_ref() {
            Some(a) => (
                st.anim_catalog
                    .anim_name(a.current_anim_hash)
                    .unwrap_or("")
                    .to_owned(),
                a.get_current_animation_frame(&st.anim_catalog),
            ),
            None => (String::new(), 0),
        };
        let (sg_state, sg_elapsed, hp, hp_max, lua_prefab) =
            if let Ok(inst) = ents_tbl.raw_get::<Table>(g.0) {
                let (s, e) = read_sg_state(&inst);
                let (hp, hp_max) = read_health(&inst);
                let pf = inst.raw_get::<String>("prefab").unwrap_or_default();
                (s, e, hp, hp_max, pf)
            } else {
                (String::new(), 0.0, None, None, String::new())
            };
        let prefab = if !rec.prefab.is_empty() {
            rec.prefab.clone()
        } else {
            lua_prefab
        };
        let mut eflags = 0u32;
        if hostile_tag.is_some_and(|t| rec.tags.contains(t)) {
            eflags |= entity_flags::HOSTILE;
        }
        if attack_tag.is_some_and(|t| rec.tags.contains(t)) {
            eflags |= entity_flags::ATTACKING;
        }
        if dead_tag.is_some_and(|t| rec.tags.contains(t)) {
            eflags |= entity_flags::DEAD;
        }
        if !rec.awake {
            eflags |= entity_flags::SLEEPING;
        }

        let light_radius = st
            .lights
            .emitter(g)
            .filter(|e| e.enabled)
            .map(|e| {
                let r = e.calculated_radius();
                lights.push(LightSnap {
                    guid: g,
                    prefab: prefab.clone(),
                    x: pos.x,
                    z: pos.z,
                    radius: r,
                    intensity: e.intensity,
                    colour: e.colour,
                });
                r
            })
            .unwrap_or(0.0);

        entities.push(EntitySnap {
            guid: g,
            prefab,
            pos,
            vel,
            rot_deg: rec.rotation_deg,
            phys_radius,
            sg_state,
            sg_elapsed,
            anim,
            anim_frame,
            tags: Vec::new(),
            light_radius,
            hp,
            hp_max,
            flags: eflags,
            slot: None,
        });
    }

    // Also include carried/attached enabled lights (e.g. equipped lantern/torch!).
    for em in st.lights.emitters() {
        if !em.enabled || lights.iter().any(|l| l.guid == em.guid) {
            continue;
        }
        let pf = st
            .entities
            .get(em.guid)
            .map(|r| r.prefab.clone())
            .unwrap_or_else(|| "light".to_owned());
        lights.push(LightSnap {
            guid: em.guid,
            prefab: pf,
            x: em.pos.x,
            z: em.pos.z,
            radius: em.calculated_radius(),
            intensity: em.intensity,
            colour: em.colour,
        });
    }

    let phase = lua
        .globals()
        .raw_get::<Table>("TheWorld")
        .ok()
        .and_then(|w| w.raw_get::<Table>("state").ok())
        .and_then(|s| s.raw_get::<String>("phase").ok())
        .unwrap_or_else(|| "day".to_owned());

    let world_env = WorldEnv {
        cycles: 0,
        phase,
        seg_frac: 0.0,
        nightmare_phase: "calm".to_owned(),
        is_full_moon: false,
        ambient_rgb,
        weather_moisture: 0.0,
    };

    // Map any Lua-traced events into ReplayEvent
    let _ = Value::Nil;

    Ok(ReplayFrame {
        tick,
        sim_t,
        world_env,
        player,
        entities,
        lights,
        tile_deltas: Vec::new(),
        fog_deltas,
        events,
        rl_step: None,
        map_overlay: None,
    })
}

/// Converts a raw event name emitted by Lua into a typed [`EventKind`].
pub fn classify_event_kind(ev: &str) -> EventKind {
    match ev {
        "attacked" => EventKind::Damage,
        "onhitother" => EventKind::Hit,
        "death" | "playerdied" => EventKind::Death,
        "worked" | "workfinished" | "oneat" | "equip" | "unequip" => EventKind::ActionExec,
        "collision_stun" | "sg_goto" | "enterdark" | "enterlight" => EventKind::StateChange,
        "groundpound_exec_ring" | "collision" => EventKind::Hazard,
        _ => EventKind::Note,
    }
}
