//! Bridge converting live `dst-lua` / `dst-world` state into compact `dst-replay` (`DSTRPL01`)
//! static worlds and per-tick `ReplayFrame` snapshots.

use crate::error::SimError;
use dst_core::{collision, Guid, Vec3, TILE_SCALE};
use dst_lua::{DstLuaHost, HostState};
use dst_replay::{
    entity_flags, player_flags, ArenaSubtileGrid, EntitySnap, EquipSlotSnap, EventKind,
    InventoryItemSnap, LightSnap, MapOverlaySnap, PlayerSnap, ReplayEvent, ReplayFrame,
    ReplayShard, ReplayStaticWorld, RlStepSnap, RoadPolyline, StaticLight, StaticObstacle,
    StaticWeb, TileDelta, TopologyNodeSummary, WorldEnv,
};
use dst_world::ShardKind;
use mlua::{ObjectLike, Table};

pub fn shard_to_replay(s: ShardKind) -> ReplayShard {
    match s {
        ShardKind::Surface => ReplayShard::Surface,
        ShardKind::Caves => ReplayShard::Caves,
        ShardKind::Arena => ReplayShard::Arena,
    }
}

/// Builds the static terrain/roads/topology/fog snapshot stored once at the start of a `.dstreplay`.
pub fn build_static_world(st: &HostState) -> ReplayStaticWorld {
    let arena_grid = st
        .map
        .subtile_override
        .as_ref()
        .map(|sub| ArenaSubtileGrid {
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

    let mut static_obstacles = Vec::new();
    for rec in st.entities.iter_valid().filter(|r| r.parent.is_none()) {
        let Some(body) = rec.physics_body else {
            continue;
        };
        let group = st.physics.get_collision_group(body);
        let radius = st.physics.get_radius(body);
        if group & (collision::OBSTACLES | collision::SMALLOBSTACLES) == 0 || radius <= 0.0 {
            continue;
        }
        let pos = st.entities.world_position(rec.guid);
        static_obstacles.push(StaticObstacle {
            id: rec.guid.0,
            prefab: rec.prefab.clone(),
            x: pos.x,
            z: pos.z,
            radius,
            ..Default::default()
        });
    }
    static_obstacles.sort_unstable_by_key(|o| o.id);
    let static_lights = st
        .lights
        .emitters()
        .iter()
        .filter(|e| e.enabled && st.entities.get(e.guid).is_none_or(|r| r.parent.is_none()))
        .map(|e| StaticLight {
            x: e.pos.x,
            z: e.pos.z,
            radius: e.calculated_radius(),
            ..Default::default()
        })
        .collect();
    let mut static_webs: Vec<_> = st
        .creep
        .circles
        .iter()
        .filter(|c| c.radius > 0.0)
        .map(|c| StaticWeb {
            x: c.x,
            z: c.z,
            radius: c.radius,
            ..Default::default()
        })
        .collect();
    // Mask-only cells have no source circle. Keep the exact bitgrid alongside their markers.
    if let Some(sub) = &st.map.subtile_override {
        for (iz, row) in sub.web_grid.iter().take(sub.dim).enumerate() {
            for ix in 0..sub.dim.min(64) {
                if row & (1 << ix) == 0 {
                    continue;
                }
                let x = sub.origin_x + (ix as f32 + 0.5) * sub.grid_res;
                let z = sub.origin_z + (iz as f32 + 0.5) * sub.grid_res;
                if !st
                    .creep
                    .circles
                    .iter()
                    .any(|c| (x - c.x).powi(2) + (z - c.z).powi(2) <= c.radius.powi(2))
                {
                    static_webs.push(StaticWeb {
                        x,
                        z,
                        radius: sub.grid_res * 0.5,
                        ..Default::default()
                    });
                }
            }
        }
    }

    ReplayStaticWorld {
        width: st.map.width as u16,
        height: st.map.height as u16,
        tile_scale: TILE_SCALE,
        tiles: st.map.tiles.clone(),
        arena_grid,
        roads,
        topology,
        initial_fog_bitset: st.map_explorer.seeable.clone(),
        static_obstacles,
        static_lights,
        static_webs,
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

/// Optional telemetry supplied by the caller for one captured frame.
#[derive(Default, Debug, Clone)]
pub struct FrameReplayExtras {
    pub rl_step: Option<RlStepSnap>,
    pub map_overlay: Option<MapOverlaySnap>,
    pub extra_events: Vec<ReplayEvent>,
    pub ent_slots: Vec<(u32, u8)>,
}

impl FrameReplayExtras {
    pub(crate) fn apply(self, frame: &mut ReplayFrame) {
        frame.rl_step = self.rl_step;
        frame.map_overlay = self.map_overlay;
        frame.events.extend(self.extra_events);
        // capture_frame emits entities sorted by GUID.
        for (guid, slot) in self.ent_slots {
            if let Ok(i) = frame.entities.binary_search_by_key(&Guid(guid), |e| e.guid) {
                frame.entities[i].slot = Some(slot);
            }
        }
    }
}

fn item_snapshot(item: &Table, slot: u8) -> InventoryItemSnap {
    let mut snap = InventoryItemSnap {
        slot,
        prefab: item.raw_get("prefab").unwrap_or_default(),
        count: 1,
        pct: 1.0,
    };
    let Ok(c) = item.raw_get::<Table>("components") else {
        return snap;
    };
    if let Ok(stack) = c.raw_get::<Table>("stackable") {
        snap.count = stack.get("stacksize").unwrap_or(1);
    }
    // Match the native classified percentused (100 buckets) and perish (62).
    for (name, current, max, buckets) in [
        ("armor", "condition", "maxcondition", 100.0),
        ("finiteuses", "current", "total", 100.0),
        ("fueled", "currentfuel", "maxfuel", 100.0),
        ("perishable", "perishremainingtime", "perishtime", 62.0),
    ] {
        let Ok(component) = c.raw_get::<Table>(name) else {
            continue;
        };
        if let (Ok(value), Ok(total)) = (component.get::<f64>(current), component.get::<f64>(max)) {
            if total > 0.0 && value.is_finite() {
                let min = if buckets == 100.0 && value > 0.0 {
                    1.0
                } else {
                    0.0
                };
                snap.pct = ((value / total * buckets).round().clamp(min, buckets) / buckets) as f32;
                break;
            }
        }
    }
    snap
}

fn read_inventory(inv: &Table, snap: &mut PlayerSnap) {
    if let Ok(eq) = inv.raw_get::<Table>("equipslots") {
        for (slot, key) in ["hands", "head", "body"].into_iter().enumerate() {
            if let Ok(item) = eq.raw_get::<Table>(key) {
                let it = item_snapshot(&item, slot as u8);
                if key == "head" && it.prefab == "slurper" {
                    snap.flags |= player_flags::SLURPER_HEAD;
                }
                snap.equip[slot] = Some(EquipSlotSnap {
                    prefab: it.prefab.clone(),
                    pct: it.pct,
                });
                snap.inventory.push(it);
            }
        }
    }
    let overflow = inv.call_method::<Table>("GetOverflowContainer", ()).ok();
    if overflow.is_some() {
        snap.flags |= player_flags::WEARING_BACKPACK;
    }
    for (slots, start, count) in [
        (inv.raw_get::<Table>("itemslots").ok(), 3u8, 15),
        (
            overflow.and_then(|ov| ov.get::<Table>("slots").ok()),
            18,
            14,
        ),
    ] {
        if let Some(items) = slots {
            for i in 0..count {
                if let Ok(item) = items.raw_get::<Table>(i + 1) {
                    snap.inventory.push(item_snapshot(&item, start + i));
                }
            }
        }
    }
}

#[derive(Default)]
struct Vision {
    inked: bool,
    storm: bool,
    night: bool,
}

impl Vision {
    fn radius(&self, p: &PlayerSnap) -> f32 {
        let base = if self.inked {
            0.0
        } else if self.night {
            34.0
        } else if p.in_light {
            (p.light_val.clamp(0.0, 2.0) * 10.0).max(4.0)
        } else {
            0.0
        };
        if self.storm {
            base.min(5.0)
        } else {
            base
        }
    }

    // Native CanEntitySeePoint checks light at the target, independently of the HUD radius.
    fn visible(&self, st: &HostState, from: Vec3, to: Vec3) -> bool {
        !self.inked
            && from.dist_sq(to) <= 34.0 * 34.0
            && (!self.storm || from.dist_sq_xz(to) < 25.0)
            && (self.night || st.lights.get_light_at_point(to) > 0.0)
    }
}

fn read_player_snap(
    host: &DstLuaHost,
    player_guid: Guid,
    ents_tbl: &Table,
) -> Option<(PlayerSnap, Vision)> {
    let st = host.state().borrow();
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
        .unwrap_or(light_val > 0.0);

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

    if vel.length_sq_xz() > 0.04 {
        snap.flags |= player_flags::MOVING;
    }
    if st.roads.is_on_road(&st.map, pos.x, pos.z) {
        snap.flags |= player_flags::ON_ROAD;
    }
    if st.creep.on_creep(&st.map, pos.x, pos.z) {
        snap.flags |= player_flags::ON_WEB;
    }
    for (tag, flag) in [
        ("busy", player_flags::BUSY),
        ("attack", player_flags::ATTACKING),
        ("hit", player_flags::FLINCHING),
        ("flinch", player_flags::FLINCHING),
        ("crafting", player_flags::CRAFTING),
        ("playerghost", player_flags::GHOST),
        ("frozen", player_flags::FROZEN),
        ("electrocuted", player_flags::ELECTROCUTED),
        ("fire", player_flags::FIRE_DMG),
        ("moving", player_flags::MOVING),
        ("nightvision", 0),
        ("canseeindark", 0),
        ("inked", 0),
    ] {
        if st.tags.lookup(tag).is_some_and(|t| rec.tags.contains(t)) {
            snap.flags |= flag;
            snap.tags.push(tag.to_owned());
        }
    }
    // Component methods may call back into Rust through the host.
    drop(st);
    let mut vision = Vision::default();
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
            if let Ok(temp) = cmps.raw_get::<Table>("temperature") {
                if let Ok(t) = temp.call_method::<f32>("GetCurrent", ()) {
                    if t.is_finite() {
                        snap.temperature = t;
                    }
                }
            }
            if let Ok(wet) = cmps.raw_get::<Table>("moisture") {
                if let (Ok(v), Ok(max)) = (
                    wet.call_method::<f32>("GetMoisture", ()),
                    wet.call_method::<f32>("GetMaxMoisture", ()),
                ) {
                    if max > 0.0 && v.is_finite() {
                        snap.moisture = (v / max).clamp(0.0, 1.0);
                    }
                }
            }
            let pv = cmps.raw_get::<Table>("playervision").ok();
            let inv = cmps.raw_get::<Table>("inventory").ok();
            let equipped = |tag: &str| {
                inv.as_ref()
                    .is_some_and(|i| i.call_method::<bool>("EquipHasTag", tag).unwrap_or(false))
            };
            vision.night = pv
                .as_ref()
                .and_then(|v| v.call_method::<bool>("HasNightVision", ()).ok())
                .unwrap_or_else(|| {
                    snap.tags.iter().any(|t| t == "canseeindark") || equipped("nightvision")
                });
            vision.inked = snap.tags.iter().any(|t| t == "inked")
                || cmps
                    .raw_get::<Table>("inkable")
                    .is_ok_and(|i| i.get::<bool>("inked").unwrap_or(false));
            let storm = inst
                .call_method::<bool>("IsInAnyStormOrCloud", ())
                .unwrap_or_else(|_| {
                    cmps.raw_get::<Table>("stormwatcher").is_ok_and(|w| {
                        w.call_method::<f32>("GetStormLevel", ())
                            .is_ok_and(|v| v >= 0.7)
                    })
                })
                || cmps
                    .raw_get::<Table>("miasmawatcher")
                    .is_ok_and(|m| m.call_method::<bool>("IsInMiasma", ()).unwrap_or(false));
            vision.storm = storm
                && !pv
                    .as_ref()
                    .and_then(|v| v.call_method::<bool>("HasGoggleVision", ()).ok())
                    .unwrap_or_else(|| equipped("goggles"));
            if let Some(inv) = inv {
                read_inventory(&inv, &mut snap);
            }
        }
        if matches!(snap.sg_state.as_str(), "hit" | "hit_soulless" | "knockback") {
            snap.flags |= player_flags::FLINCHING;
        }
        if let Ok(action) = inst.raw_get::<Table>("bufferedaction") {
            if action
                .get::<Table>("action")
                .is_ok_and(|a| a.get::<String>("id").is_ok_and(|id| id == "BUILD"))
            {
                snap.flags |= player_flags::CRAFTING;
            }
        }
    }
    snap.vis_radius = vision.radius(&snap);
    Some((snap, vision))
}

/// Captures a complete `ReplayFrame` for the current simulation tick, including authoritative
/// `TheWorld.state` environmental fields and terrain tile mutations (`tile_deltas`).
pub fn capture_frame(
    host: &DstLuaHost,
    player_guid: Option<Guid>,
    events: Vec<ReplayEvent>,
    tile_deltas: Vec<TileDelta>,
) -> Result<ReplayFrame, SimError> {
    let lua = host.lua();
    let ents_tbl: Table = lua.globals().raw_get("Ents")?;

    let (player, vision) = player_guid
        .and_then(|g| read_player_snap(host, g, &ents_tbl))
        .unzip();
    let vision = vision.unwrap_or_default();
    let mut st = host.state().borrow_mut();
    let tick = st.clock.tick as u32;
    let sim_t = st.clock.time();
    let ambient_rgb = st.lights.get_ambient_colour();

    let mut fog_deltas = Vec::new();
    st.map_explorer.drain_dirty_revealed(&mut fog_deltas);

    // Collect non-limbo, top-level world gameplay entities in deterministic GUID order
    // (excluding internal engine/UI/replica/FX children like `player_classified`, `globalmapicon`, `TheFocalPoint`).
    let inlimbo_tag = st.tags.lookup("INLIMBO");
    let classified_tag = st.tags.lookup("CLASSIFIED");
    let fx_tag = st.tags.lookup("FX");
    let decor_tag = st.tags.lookup("DECOR");
    let noclick = st.tags.lookup("NOCLICK");
    let combat_tag = st.tags.lookup("_combat");
    let entity_tags: Vec<_> = [
        ("hostile", entity_flags::HOSTILE),
        ("attack", entity_flags::ATTACKING),
        ("isdead", entity_flags::DEAD),
        ("corpse", entity_flags::DEAD),
        ("fire", entity_flags::BURNING),
        ("_inventoryitem", entity_flags::LOOT),
        ("_combat", 0),
        ("monster", 0),
        ("web", entity_flags::HAZARD),
        ("dropperweb", entity_flags::HAZARD),
        ("tentacle", entity_flags::HAZARD),
        ("hazard", entity_flags::HAZARD),
        ("spider", 0),
        ("animal", 0),
        ("frozen", 0),
        ("busy", 0),
        ("werepig", 0),
        ("charged", 0),
        ("nightmare", 0),
        ("beardlord", 0),
        ("NOCLICK", 0),
    ]
    .into_iter()
    .filter_map(|(name, flag)| st.tags.lookup(name).map(|id| (id, name, flag)))
    .collect();

    let mut guids: Vec<Guid> = st
        .entities
        .iter_valid()
        .filter(|r| {
            r.has_transform
                && r.parent.is_none()
                && Some(r.guid) != player_guid
                && inlimbo_tag.is_none_or(|t| !r.tags.contains(t))
                && classified_tag.is_none_or(|t| !r.tags.contains(t))
                && (fx_tag.is_none_or(|t| !r.tags.contains(t)) || r.prefab == "sporecloud")
                && decor_tag.is_none_or(|t| !r.tags.contains(t))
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
        if rec.prefab.is_empty()
            || rec.prefab == "world"
            || rec.prefab == "forest"
            || rec.prefab == "cave"
            || rec.prefab == "globalmapicon"
            || rec.prefab.ends_with("_classified")
        {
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
        let (sg_state, sg_elapsed, hp, hp_max) = if let Ok(inst) = ents_tbl.raw_get::<Table>(g.0) {
            let (s, e) = read_sg_state(&inst);
            let (hp, max) = read_health(&inst);
            (s, e, hp, max)
        } else {
            (String::new(), 0.0, None, None)
        };
        let prefab = rec.prefab.clone();
        let mut eflags = 0;
        let mut tags = Vec::new();
        for &(id, name, flag) in &entity_tags {
            if rec.tags.contains(id) {
                tags.push(name.to_owned());
                eflags |= flag;
            }
        }
        if anim == "death" || hp.is_some_and(|v| v <= 0.0) {
            eflags |= entity_flags::DEAD;
        }
        if combat_tag.is_some_and(|t| rec.tags.contains(t)) && eflags & entity_flags::DEAD == 0 {
            eflags |= entity_flags::CAN_ATTACK;
        }
        if matches!(
            prefab.as_str(),
            "web" | "dropperweb" | "tentacle" | "spiderden" | "spiderhole" | "spore_moon" | "sporecloud"
        ) {
            eflags |= entity_flags::HAZARD;
        }
        if prefab == "spore_moon" && matches!(anim.as_str(), "rumble" | "explode") {
            eflags |= entity_flags::ATTACKING;
        }
        if rec.has_network
            && rec.visible
            && noclick.is_none_or(|id| !rec.tags.contains(id))
            && player
                .as_ref()
                .is_some_and(|p| vision.visible(&st, p.pos, pos))
        {
            eflags |= entity_flags::CAN_SEE;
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
            tags,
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

    drop(st);
    if let Some(p) = &player {
        let both = entity_flags::CAN_ATTACK | entity_flags::CAN_SEE;
        for e in entities.iter_mut().filter(|e| e.flags & both == both) {
            let target = ents_tbl
                .raw_get::<Table>(e.guid.0)
                .and_then(|inst| inst.get::<Table>("replica"))
                .and_then(|replica| replica.get::<Table>("combat"))
                .and_then(|combat| combat.call_method::<Table>("GetTarget", ()))
                .and_then(|target| target.raw_get::<u32>("GUID"));
            if target.is_ok_and(|guid| guid == p.guid.0) {
                e.flags |= entity_flags::TARGETING;
            }
        }
    }
    let world_state = lua
        .globals()
        .raw_get::<Table>("TheWorld")
        .ok()
        .and_then(|w| w.get::<Table>("state").ok());

    let cycles = world_state
        .as_ref()
        .and_then(|s| s.get::<u32>("cycles").ok())
        .unwrap_or(0);
    let phase = world_state
        .as_ref()
        .and_then(|s| s.get::<String>("phase").ok())
        .unwrap_or_else(|| "unknown".to_owned());
    let seg_frac = world_state
        .as_ref()
        .and_then(|s| s.get::<f64>("time").ok())
        .map(|v| {
            if v.is_finite() {
                v.clamp(0.0, 1.0) as f32
            } else {
                0.0
            }
        })
        .unwrap_or(0.0);
    let nightmare_phase = world_state
        .as_ref()
        .and_then(|s| s.get::<String>("nightmarephase").ok())
        .unwrap_or_else(|| "unknown".to_owned());
    let is_full_moon = world_state
        .as_ref()
        .and_then(|s| s.get::<bool>("isfullmoon").ok())
        .unwrap_or(false);
    let weather_moisture = world_state
        .as_ref()
        .and_then(|s| s.get::<f64>("moisture").ok())
        .map(|v| if v.is_finite() { v as f32 } else { 0.0 })
        .unwrap_or(0.0);

    let world_env = WorldEnv {
        cycles,
        phase,
        seg_frac,
        nightmare_phase,
        is_full_moon,
        ambient_rgb,
        weather_moisture,
    };

    Ok(ReplayFrame {
        tick,
        sim_t,
        world_env,
        player,
        entities,
        lights,
        tile_deltas,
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
        "killed" => EventKind::Kill,
        "builditem" | "buildstructure" => EventKind::Craft,
        "gotnewitem" | "itemget" => EventKind::Pickup,
        "death" | "playerdied" => EventKind::Death,
        "worked" | "workfinished" | "oneat" | "equip" | "unequip" => EventKind::ActionExec,
        "collision_stun" | "sg_goto" | "enterdark" | "enterlight" => EventKind::StateChange,
        "groundpound_exec_ring" | "collision" => EventKind::Hazard,
        _ => EventKind::Note,
    }
}
