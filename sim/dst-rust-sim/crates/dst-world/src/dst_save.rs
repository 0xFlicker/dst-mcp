//! Real DST dedicated-server snapshot (`Master/save/session/<SID>/000000000N` & `Caves/...`)
//! and `SerializeUserSession` loader supporting Full-World and Region-Cropped descriptors.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use dst_core::Vec3;

use crate::error::WorldError;
use crate::ground_creep::GroundCreep;
use crate::lua_table::{
    extract_tablefunction_body, iter_ent_tablefunctions, iter_top_level_array_items,
    iter_top_level_fields, parse_lua_bool, parse_lua_f32, parse_lua_f32_pair, parse_lua_string,
    parse_lua_string_array, parse_lua_u32, parse_lua_u64, strip_braces, strip_optional_key_prefix,
};
use crate::roads::{RoadManager, RoadPolyline};
use crate::save_codec::{self, UserSessionDecoded};
use crate::tile_groups::world_tiles;
use crate::topology::{TopologyEdge, TopologyGraph, TopologyNode};
use crate::world_map::{WorldMap, MAX_WORLD_MAP_CELLS, MAX_WORLD_MAP_DIM};
use crate::{HydratedEntity, LoadedWorld, ShardKind};

/// Controls whether entity stubs are kept for the entire shard or cropped to a local ROI bubble.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum PopulationMode {
    #[default]
    FullWorld,
    RegionCropped { center: Vec3, radius: f32 },
}

/// Parsed `savedata.meta` fields from a real DST world snapshot.
#[derive(Clone, Debug, Default)]
pub struct DstSaveMetadata {
    pub build_version: String,
    pub build_date: String,
    pub build_time: String,
    pub level_id: String,
    pub seed: u64,
    pub session_identifier: String,
    pub save_version: f32,
    pub generated_on_save_version: f32,
}

/// Parsed `savedata.world_network.persistdata` clock, season, nightmare, and weather summary.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WorldClockSnapshot {
    pub cycles: u32,
    pub phase: String,
    pub total_time_in_phase: f32,
    pub remaining_time_in_phase: f32,
    pub segs_day: u32,
    pub segs_dusk: u32,
    pub segs_night: u32,
    pub moon_phase_cycle: u32,
    pub is_fullmoon: bool,
    pub season: String,
    pub elapsed_days_in_season: u32,
    pub remaining_days_in_season: u32,
    pub nightmare_phase: Option<String>,
    pub nightmare_remaining_time: f32,
    pub moisture: f32,
    pub wetness: f32,
    pub precip_type: String,
    /// Explicitly parsed world temperature (`None` when omitted; preserves valid `0.0°` freezing!).
    pub temperature: Option<f32>,
    pub snow_level: f32,
}

impl WorldClockSnapshot {
    /// Validates dependent phase/season/nightmare fields when populated from a save snapshot.
    pub fn validate(&self) -> Result<(), WorldError> {
        if !self.phase.is_empty()
            && !matches!(
                self.phase.as_str(),
                "day" | "dusk" | "night" | "caveday" | "cavedusk" | "cavenight"
            )
        {
            return Err(WorldError::SaveParse(format!(
                "unsupported saved world clock phase {:?}",
                self.phase
            )));
        }
        if !self.season.is_empty()
            && !matches!(
                self.season.as_str(),
                "autumn" | "winter" | "spring" | "summer"
            )
        {
            return Err(WorldError::SaveParse(format!(
                "unsupported saved world season {:?}",
                self.season
            )));
        }
        if let Some(ref nm) = self.nightmare_phase {
            if !nm.is_empty() && !matches!(nm.as_str(), "calm" | "warn" | "wild" | "dawn") {
                return Err(WorldError::SaveParse(format!(
                    "unsupported saved nightmareclock phase {nm:?}"
                )));
            }
        }
        if self.is_fullmoon && !self.is_night() && !self.phase.is_empty() {
            return Err(WorldError::SaveParse(format!(
                "inconsistent saved clock: is_fullmoon=true during phase {:?}",
                self.phase
            )));
        }
        if let Some(temp) = self.temperature {
            if !temp.is_finite() {
                return Err(WorldError::SaveParse(format!(
                    "non-finite saved world temperature {temp}"
                )));
            }
        }
        Ok(())
    }

    /// Canonical phase string (`"day"`, `"dusk"`, `"night"`), defaulting to `"day"` if empty.
    pub fn normalized_phase(&self) -> &str {
        match self.phase.as_str() {
            "dusk" | "cavedusk" => "dusk",
            "night" | "cavenight" => "night",
            _ => "day",
        }
    }

    pub fn is_day(&self) -> bool {
        self.normalized_phase() == "day"
    }

    pub fn is_dusk(&self) -> bool {
        self.normalized_phase() == "dusk"
    }

    pub fn is_night(&self) -> bool {
        self.normalized_phase() == "night"
    }

    /// Computes initial gameplay ambient RGB matching the saved shard & clock phase.
    pub fn default_ambient_rgb(&self, shard: ShardKind) -> [f32; 3] {
        if shard == ShardKind::Caves {
            return [0.0, 0.0, 0.0];
        }
        match self.normalized_phase() {
            "day" => [1.0, 0.902, 0.620],
            "dusk" => [0.55, 0.45, 0.35],
            "night" => {
                if self.is_fullmoon {
                    [0.45, 0.50, 0.65]
                } else {
                    [0.0, 0.0, 0.0]
                }
            }
            _ => [1.0, 0.902, 0.620],
        }
    }
}

/// Lightweight parsed entity record extracted from `ents_<prefab>_fn` (without full Lua VM).
#[derive(Clone, Debug)]
pub struct SaveEntityStub {
    pub prefab: String,
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub id: Option<u32>,
    pub has_data: bool,
    /// Raw Lua table literal for `data = { ... }` (used by 2-pass `SetPersistData` / `LoadPostPass`).
    pub data_lua: Option<String>,
    /// Optional scenario script name (`scenario = "..."`).
    pub scenario: Option<String>,
}

/// Complete parsed DST snapshot (map grids, roads, topology, creep, clock, entities, raw Lua).
#[derive(Clone, Debug)]
pub struct ParsedDstSave {
    pub shard: ShardKind,
    pub map_prefab: String,
    pub has_ocean: bool,
    pub hide_minimap: bool,
    pub meta: DstSaveMetadata,
    pub clock: WorldClockSnapshot,
    pub world_tile_map: HashMap<String, u16>,
    pub map: WorldMap,
    pub roads: RoadManager,
    pub topology: TopologyGraph,
    pub creep: GroundCreep,
    pub entities: Vec<SaveEntityStub>,
    pub spawn_pos: Vec3,
    pub player_session: Option<UserSessionDecoded>,
    /// Decoded raw Lua source bytes ready for `dst-lua`'s sandboxed 7-step `PopulateWorld`.
    pub raw_lua_source: Vec<u8>,
}

/// Loads and parses a real DST world snapshot file (+ optional binary `SerializeUserSession` file).
pub fn load_dst_save(
    snapshot_path: &Path,
    user_session_path: Option<&Path>,
    expected_shard: Option<ShardKind>,
    population: PopulationMode,
) -> Result<ParsedDstSave, WorldError> {
    let raw_file = fs::read(snapshot_path).map_err(|e| WorldError::io(snapshot_path, e))?;
    let decoded_bytes = save_codec::decode_envelope(&raw_file)?;

    let player_session = match user_session_path {
        Some(p) => {
            let p_bytes = fs::read(p).map_err(|e| WorldError::io(p, e))?;
            Some(save_codec::decode_user_session_detailed(&p_bytes)?)
        }
        None => None,
    };

    parse_dst_save_bytes(&decoded_bytes, player_session, expected_shard, population)
}

/// Parses decoded DST snapshot Lua bytes into [`ParsedDstSave`].
pub fn parse_dst_save_bytes(
    decoded_bytes: &[u8],
    player_session: Option<UserSessionDecoded>,
    expected_shard: Option<ShardKind>,
    population: PopulationMode,
) -> Result<ParsedDstSave, WorldError> {
    let src = String::from_utf8_lossy(decoded_bytes);

    let map_inner = extract_tablefunction_body(&src, "map_fn").ok_or_else(|| {
        WorldError::SaveParse("could not locate tablefunctions[\"map_fn\"]".to_string())
    })?;

    let mut map_prefab = String::new();
    let mut width: u32 = 0;
    let mut height: u32 = 0;
    let mut has_ocean = false;
    let mut hide_minimap = false;
    let mut tiles_b64: Option<String> = None;
    let mut tiledata_b64: Option<String> = None;
    let mut nav_b64: Option<String> = None;
    let mut nodeid_b64: Option<String> = None;
    let mut world_tile_map = HashMap::new();
    let mut road_polylines = Vec::new();
    let mut topology = TopologyGraph::new();
    let mut groundcreep_b64: Option<String> = None;

    for (k, v) in iter_top_level_fields(map_inner) {
        match k {
            "prefab" => {
                if let Some(s) = parse_lua_string(v) {
                    map_prefab = s;
                }
            }
            "width" => {
                if let Some(w) = parse_lua_u32(v) {
                    width = w;
                }
            }
            "height" => {
                if let Some(h) = parse_lua_u32(v) {
                    height = h;
                }
            }
            "has_ocean" => {
                has_ocean = parse_lua_bool(v).unwrap_or(false);
            }
            "hideminimap" => {
                hide_minimap = parse_lua_bool(v).unwrap_or(false);
            }
            "tiles" => tiles_b64 = parse_lua_string(v),
            "tiledata" => tiledata_b64 = parse_lua_string(v),
            "nav" => nav_b64 = parse_lua_string(v),
            "nodeidtilemap" => nodeid_b64 = parse_lua_string(v),
            "world_tile_map" => {
                if let Some(inner) = strip_braces(v) {
                    for (tk, tv) in iter_top_level_fields(inner) {
                        if let Some(tid) = parse_lua_u32(tv) {
                            world_tile_map.insert(tk.to_string(), tid as u16);
                        }
                    }
                }
            }
            "roads" => {
                if let Some(inner) = strip_braces(v) {
                    road_polylines = parse_roads_table(inner);
                }
            }
            "topology" => {
                if let Some(inner) = strip_braces(v) {
                    topology = parse_topology_table(inner);
                }
            }
            "persistdata" => {
                if let Some(inner) = strip_braces(v) {
                    for (pk, pv) in iter_top_level_fields(inner) {
                        if pk == "groundcreep" {
                            groundcreep_b64 = parse_lua_string(pv);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    if width == 0
        || height == 0
        || width > MAX_WORLD_MAP_DIM
        || height > MAX_WORLD_MAP_DIM
    {
        return Err(WorldError::SaveParse(format!(
            "missing or unsupported map dimensions ({width}x{height}, max {MAX_WORLD_MAP_DIM})"
        )));
    }
    let _cell_budget = (width as usize)
        .checked_mul(height as usize)
        .filter(|&n| n <= MAX_WORLD_MAP_CELLS)
        .ok_or_else(|| {
            WorldError::SaveParse(format!(
                "map cell count ({width}x{height}) exceeds limit {MAX_WORLD_MAP_CELLS}"
            ))
        })?;

    let detected_shard = match map_prefab.as_str() {
        "forest" => ShardKind::Surface,
        "cave" => ShardKind::Caves,
        "" => expected_shard.unwrap_or(ShardKind::Surface),
        other => {
            return Err(WorldError::SaveParse(format!(
                "unsupported DST map.prefab {other:?}"
            )));
        }
    };
    if let Some(exp) = expected_shard {
        if exp != ShardKind::Arena && exp != detected_shard {
            return Err(WorldError::SaveParse(format!(
                "shard mismatch: save has {detected_shard:?} (prefab={map_prefab:?}), expected {exp:?}"
            )));
        }
    }

    // Validate & decode mandatory `map.tiles` (and optional `tiledata`) BEFORE allocating WorldMap!
    let tiles_str = tiles_b64
        .as_deref()
        .ok_or_else(|| WorldError::SaveParse("missing map.tiles string".to_string()))?;

    let (decoded_tiles, decoded_tiledata) = if let Some(td_str) = tiledata_b64.as_deref() {
        let t = save_codec::decode_vrsn_u16_grid(tiles_str, width as usize, height as usize)?;
        let td = save_codec::decode_vrsn_u16_grid(td_str, width as usize, height as usize)?;
        (t, Some(td))
    } else {
        // Legacy fallback when tiledata is absent (SetFromStringLegacy).
        let t = save_codec::decode_vrsn_u16_grid(tiles_str, width as usize, height as usize)
            .or_else(|_| {
                save_codec::decode_vrsn_legacy_u8_grid(tiles_str, width as usize, height as usize)
            })?;
        (t, None)
    };

    let mut map = WorldMap::try_new(width, height, world_tiles::IMPASSABLE)?;
    map.tiles = decoded_tiles;
    if let Some(td) = decoded_tiledata {
        map.tiledata = td;
    }

    if let Some(nav_str) = nav_b64.as_deref() {
        map.nav = save_codec::decode_vrsn_u16_grid(nav_str, width as usize, height as usize)?;
    } else {
        map.recompute_nav_islands();
    }

    let had_nodeid = if let Some(nid_str) = nodeid_b64.as_deref() {
        map.node_id_tilemap =
            save_codec::decode_vrsn_u16_grid(nid_str, width as usize, height as usize)?;
        true
    } else {
        false
    };

    // Strip LOOP_BLANK_SUB per gamelogic.lua L848-862 & repopulate nodeidtilemap if mutated.
    let stripped = topology.strip_loop_blank_sub();
    if stripped || !had_nodeid {
        topology.repopulate_node_id_tilemap(&mut map);
    }

    let mut roads = RoadManager::new();
    roads.try_load_polylines(&road_polylines)?;

    let mut creep = GroundCreep::new(width, height);
    if let Some(gc_str) = groundcreep_b64.as_deref() {
        if !gc_str.is_empty() {
            creep.set_from_string(gc_str, width, height)?;
        }
    }

    let meta = extract_tablefunction_body(&src, "meta_fn")
        .map(parse_meta_table)
        .unwrap_or_default();
    let clock = extract_tablefunction_body(&src, "world_network_fn")
        .map(parse_world_network_clock)
        .unwrap_or_default();
    clock.validate()?;

    // Parse all entity stubs and locate default spawn point (multiplayer_portal / cave_exit).
    let mut all_entities = Vec::new();
    let mut spawn_pos: Option<Vec3> = None;

    for (prefab, ents_inner) in iter_ent_tablefunctions(&src) {
        let is_spawn_anchor = matches!(
            prefab,
            "multiplayer_portal"
                | "multiplayer_portal_moonrock"
                | "spawnpoint_multiplayer"
                | "cave_exit"
        );
        for item in iter_top_level_array_items(ents_inner) {
            let Some(rec_inner) = strip_braces(item) else {
                continue;
            };
            let mut x = 0.0f32;
            let mut y = 0.0f32;
            let mut z = 0.0f32;
            let mut id = None;
            let mut has_data = false;
            let mut data_lua = None;
            let mut scenario = None;
            for (fk, fv) in iter_top_level_fields(rec_inner) {
                match fk {
                    "x" => x = parse_lua_f32(fv).unwrap_or(0.0),
                    "y" => y = parse_lua_f32(fv).unwrap_or(0.0),
                    "z" => z = parse_lua_f32(fv).unwrap_or(0.0),
                    "id" => id = parse_lua_u32(fv),
                    "data" => {
                        has_data = true;
                        let trimmed = fv.trim();
                        if trimmed.starts_with('{') && trimmed.ends_with('}') {
                            data_lua = Some(trimmed.to_string());
                        }
                    }
                    "scenario" => scenario = parse_lua_string(fv),
                    _ => {}
                }
            }
            if is_spawn_anchor && spawn_pos.is_none() {
                spawn_pos = Some(Vec3::new(x, y, z));
            }
            all_entities.push(SaveEntityStub {
                prefab: prefab.to_string(),
                x,
                y,
                z,
                id,
                has_data,
                data_lua,
                scenario,
            });
        }
    }

    // Apply population mode with ROI save-ID dependency closure so referenced herd/home/tracker/
    // container entities outside the spatial crop remain resolvable during LoadPostPass.
    let entities = match population {
        PopulationMode::FullWorld => all_entities,
        PopulationMode::RegionCropped { center, radius } => {
            let r2 = radius * radius;
            let mut id_to_idx: HashMap<u32, usize> = HashMap::new();
            for (idx, stub) in all_entities.iter().enumerate() {
                if let Some(sid) = stub.id {
                    id_to_idx.insert(sid, idx);
                }
            }
            let mut keep = vec![false; all_entities.len()];
            let mut queue = std::collections::VecDeque::new();
            for (idx, stub) in all_entities.iter().enumerate() {
                let dx = stub.x - center.x;
                let dz = stub.z - center.z;
                if dx * dx + dz * dz <= r2 {
                    keep[idx] = true;
                    queue.push_back(idx);
                }
            }
            // BFS closure over numeric save-ID references inside `data_lua` (capped at 4096 extras).
            let mut closure_added = 0usize;
            const MAX_ROI_CLOSURE_EXTRAS: usize = 4096;
            while let Some(cur) = queue.pop_front() {
                if closure_added >= MAX_ROI_CLOSURE_EXTRAS {
                    break;
                }
                if let Some(ref lua_str) = all_entities[cur].data_lua {
                    for cand_id in extract_candidate_save_ids(lua_str) {
                        if let Some(&dep_idx) = id_to_idx.get(&cand_id) {
                            if !keep[dep_idx] {
                                keep[dep_idx] = true;
                                queue.push_back(dep_idx);
                                closure_added += 1;
                                if closure_added >= MAX_ROI_CLOSURE_EXTRAS {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            all_entities
                .into_iter()
                .enumerate()
                .filter_map(|(i, e)| if keep[i] { Some(e) } else { None })
                .collect()
        }
    };

    // If a player UserSession was supplied, prefer Wilson's saved position as spawn_pos.
    if let Some(ref ps) = player_session {
        if let Some(ppos) = extract_player_pos_from_lua(&ps.lua_source) {
            spawn_pos = Some(ppos);
        }
    }

    Ok(ParsedDstSave {
        shard: detected_shard,
        map_prefab,
        has_ocean,
        hide_minimap,
        meta,
        clock,
        world_tile_map,
        map,
        roads,
        topology,
        creep,
        entities,
        spawn_pos: spawn_pos.unwrap_or(Vec3::ZERO),
        player_session,
        raw_lua_source: decoded_bytes.to_vec(),
    })
}

impl ParsedDstSave {
    /// Converts this parsed DST snapshot into a unified [`LoadedWorld`].
    pub fn into_loaded_world(self) -> LoadedWorld {
        let width = self.map.width;
        let height = self.map.height;
        let entities = self
            .entities
            .into_iter()
            .map(|e| HydratedEntity {
                prefab: e.prefab,
                pos: Vec3::new(e.x, e.y, e.z),
                save_id: e.id,
                radius: None,
                flags: 0,
                data_lua: e.data_lua,
                scenario: e.scenario,
            })
            .collect();
        let mut loaded = LoadedWorld::from_parts(
            self.shard,
            self.map,
            self.roads,
            self.topology,
            self.creep,
            self.spawn_pos,
            entities,
        );
        loaded.pathfinder.set_map_size(width, height);
        loaded.map_explorer.resize(width, height);
        let amb = self.clock.default_ambient_rgb(self.shard);
        loaded.lights.set_ambient_colour(amb[0], amb[1], amb[2]);
        loaded.save_meta = Some(self.meta);
        loaded.clock = Some(self.clock);
        loaded.player_session = self.player_session;
        loaded.raw_save_lua = Some(self.raw_lua_source);
        loaded
    }
}

fn parse_roads_table(inner: &str) -> Vec<RoadPolyline> {
    let mut out = Vec::new();
    for entry in iter_top_level_array_items(inner) {
        let val = strip_optional_key_prefix(entry);
        let Some(entry_inner) = strip_braces(val) else {
            continue;
        };
        let parts = iter_top_level_array_items(entry_inner);
        if parts.len() < 3 {
            continue;
        }
        let weight = parse_lua_u32(strip_optional_key_prefix(parts[0])).unwrap_or(1) as u8;
        let mut pts = Vec::with_capacity(parts.len() - 1);
        for &p_str in &parts[1..] {
            if let Some(pt) = parse_lua_f32_pair(strip_optional_key_prefix(p_str)) {
                pts.push(pt);
            }
        }
        if pts.len() >= 2 {
            out.push(RoadPolyline {
                weight,
                control_points: pts,
            });
        }
    }
    out
}

fn parse_topology_table(inner: &str) -> TopologyGraph {
    let mut topo = TopologyGraph::new();
    for (k, v) in iter_top_level_fields(inner) {
        match k {
            "ids" => topo.ids = parse_lua_string_array(v),
            "level_type" => {
                if let Some(s) = parse_lua_string(v) {
                    topo.level_type = s;
                }
            }
            "overrides" => {
                if let Some(ov_inner) = strip_braces(v) {
                    for (ok, ov) in iter_top_level_fields(ov_inner) {
                        let val_str = parse_lua_string(ov).unwrap_or_else(|| ov.to_string());
                        topo.overrides.insert(ok.to_string(), val_str);
                    }
                }
            }
            "edges" => {
                if let Some(e_inner) = strip_braces(v) {
                    for item in iter_top_level_array_items(e_inner) {
                        if let Some(ei) = strip_braces(item) {
                            let mut n1 = 0;
                            let mut n2 = 0;
                            let mut c = 0;
                            for (ek, ev) in iter_top_level_fields(ei) {
                                match ek {
                                    "n1" => n1 = parse_lua_u32(ev).unwrap_or(0),
                                    "n2" => n2 = parse_lua_u32(ev).unwrap_or(0),
                                    "c" => c = parse_lua_u32(ev).unwrap_or(0),
                                    _ => {}
                                }
                            }
                            if n1 > 0 && n2 > 0 {
                                topo.edges.push(TopologyEdge { n1, n2, colour: c });
                            }
                        }
                    }
                }
            }
            "nodes" => {
                if let Some(n_inner) = strip_braces(v) {
                    for item in iter_top_level_array_items(n_inner) {
                        if let Some(ni) = strip_braces(item) {
                            let mut node = TopologyNode::default();
                            for (nk, nv) in iter_top_level_fields(ni) {
                                match nk {
                                    "x" => node.x = parse_lua_f32(nv).unwrap_or(0.0),
                                    "y" => node.y = parse_lua_f32(nv).unwrap_or(0.0),
                                    "area" => node.area = parse_lua_f32(nv).unwrap_or(0.0),
                                    "type" => node.node_type = parse_lua_u32(nv).unwrap_or(0) as u8,
                                    "c" => node.colour = parse_lua_u32(nv).unwrap_or(0),
                                    "cent" => {
                                        if let Some(pt) = parse_lua_f32_pair(nv) {
                                            node.cent = pt;
                                        }
                                    }
                                    "tags" => node.tags = parse_lua_string_array(nv),
                                    "poly" => {
                                        if let Some(poly_inner) = strip_braces(nv) {
                                            for pt_s in iter_top_level_array_items(poly_inner) {
                                                if let Some(pt) = parse_lua_f32_pair(pt_s) {
                                                    node.poly.push(pt);
                                                }
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            }
                            topo.nodes.push(node);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    for (i, node) in topo.nodes.iter_mut().enumerate() {
        if let Some(id) = topo.ids.get(i) {
            node.id_name = id.clone();
        }
    }
    topo
}

fn parse_meta_table(inner: &str) -> DstSaveMetadata {
    let mut meta = DstSaveMetadata::default();
    for (k, v) in iter_top_level_fields(inner) {
        match k {
            "build_version" => meta.build_version = parse_lua_string(v).unwrap_or_default(),
            "build_date" => meta.build_date = parse_lua_string(v).unwrap_or_default(),
            "build_time" => meta.build_time = parse_lua_string(v).unwrap_or_default(),
            "level_id" => meta.level_id = parse_lua_string(v).unwrap_or_default(),
            "session_identifier" => {
                meta.session_identifier = parse_lua_string(v).unwrap_or_default();
            }
            "seed" => meta.seed = parse_lua_u64(v).unwrap_or(0),
            "saveversion" => meta.save_version = parse_lua_f32(v).unwrap_or(0.0),
            "generated_on_saveversion" => {
                meta.generated_on_save_version = parse_lua_f32(v).unwrap_or(0.0);
            }
            _ => {}
        }
    }
    meta
}

fn parse_world_network_clock(inner: &str) -> WorldClockSnapshot {
    let mut snap = WorldClockSnapshot::default();
    let Some((_, pd_val)) = iter_top_level_fields(inner)
        .into_iter()
        .find(|(k, _)| *k == "persistdata")
    else {
        return snap;
    };
    let Some(pd_inner) = strip_braces(pd_val) else {
        return snap;
    };
    for (k, v) in iter_top_level_fields(pd_inner) {
        match k {
            "clock" => {
                if let Some(ci) = strip_braces(v) {
                    for (ck, cv) in iter_top_level_fields(ci) {
                        match ck {
                            "cycles" => snap.cycles = parse_lua_u32(cv).unwrap_or(0),
                            "phase" => snap.phase = parse_lua_string(cv).unwrap_or_default(),
                            "totaltimeinphase" => {
                                snap.total_time_in_phase = parse_lua_f32(cv).unwrap_or(0.0);
                            }
                            "remainingtimeinphase" => {
                                snap.remaining_time_in_phase = parse_lua_f32(cv).unwrap_or(0.0);
                            }
                            "mooomphasecycle" | "moonphasecycle" => {
                                snap.moon_phase_cycle = parse_lua_u32(cv).unwrap_or(0);
                            }
                            "segs" => {
                                if let Some(si) = strip_braces(cv) {
                                    for (sk, sv) in iter_top_level_fields(si) {
                                        match sk {
                                            "day" => snap.segs_day = parse_lua_u32(sv).unwrap_or(0),
                                            "dusk" => {
                                                snap.segs_dusk = parse_lua_u32(sv).unwrap_or(0)
                                            }
                                            "night" => {
                                                snap.segs_night = parse_lua_u32(sv).unwrap_or(0)
                                            }
                                            _ => {}
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            "seasons" => {
                if let Some(si) = strip_braces(v) {
                    for (sk, sv) in iter_top_level_fields(si) {
                        match sk {
                            "season" => snap.season = parse_lua_string(sv).unwrap_or_default(),
                            "elapseddaysinseason" => {
                                snap.elapsed_days_in_season = parse_lua_u32(sv).unwrap_or(0);
                            }
                            "remainingdaysinseason" => {
                                snap.remaining_days_in_season = parse_lua_u32(sv).unwrap_or(0);
                            }
                            _ => {}
                        }
                    }
                }
            }
            "nightmareclock" => {
                if let Some(ni) = strip_braces(v) {
                    for (nk, nv) in iter_top_level_fields(ni) {
                        match nk {
                            "phase" => snap.nightmare_phase = parse_lua_string(nv),
                            "remainingtimeinphase" => {
                                snap.nightmare_remaining_time = parse_lua_f32(nv).unwrap_or(0.0);
                            }
                            _ => {}
                        }
                    }
                }
            }
            "weather" | "caveweather" => {
                if let Some(wi) = strip_braces(v) {
                    for (wk, wv) in iter_top_level_fields(wi) {
                        match wk {
                            "moisture" => snap.moisture = parse_lua_f32(wv).unwrap_or(0.0),
                            "wetness" => snap.wetness = parse_lua_f32(wv).unwrap_or(0.0),
                            "preciptype" => {
                                snap.precip_type = parse_lua_string(wv).unwrap_or_default();
                            }
                            "temperature" => snap.temperature = parse_lua_f32(wv),
                            "snowlevel" => snap.snow_level = parse_lua_f32(wv).unwrap_or(0.0),
                            _ => {}
                        }
                    }
                }
            }
            _ => {}
        }
    }
    // DST lunar cycle (scripts/components/clock.lua): full moon occurs on cycle day 11 at night.
    snap.is_fullmoon = snap.is_night() && snap.moon_phase_cycle == 11;
    snap
}

fn extract_player_pos_from_lua(lua_src: &str) -> Option<Vec3> {
    let open = lua_src.find('{')?;
    let (inner, _) = crate::lua_table::extract_balanced_braces(lua_src, open)?;
    let mut x = None;
    let mut y = 0.0f32;
    let mut z = None;
    for (k, v) in iter_top_level_fields(inner) {
        match k {
            "x" => x = parse_lua_f32(v),
            "y" => y = parse_lua_f32(v).unwrap_or(0.0),
            "z" => z = parse_lua_f32(v),
            _ => {}
        }
    }
    Some(Vec3::new(x?, y, z?))
}

/// Extracts candidate positive `u32` entity save-IDs referenced inside a raw Lua `data = { ... }`
/// literal (skipping string literals and floating-point numbers) for ROI dependency closure.
fn extract_candidate_save_ids(lua_src: &str) -> Vec<u32> {
    let bytes = lua_src.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    let n = bytes.len();
    while i < n {
        let b = bytes[i];
        // Skip quoted strings cleanly.
        if b == b'"' || b == b'\'' {
            let quote = b;
            i += 1;
            while i < n {
                if bytes[i] == b'\\' {
                    i += 2;
                    continue;
                }
                if bytes[i] == quote {
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }
        // Check integer token boundary (not preceded by identifier char, '.', or '-').
        if b.is_ascii_digit() {
            let prev = if i > 0 { bytes[i - 1] } else { b' ' };
            let start = i;
            while i < n && bytes[i].is_ascii_digit() {
                i += 1;
            }
            let next = if i < n { bytes[i] } else { b' ' };
            let bad_prev = prev.is_ascii_alphanumeric() || prev == b'_' || prev == b'.' || prev == b'-';
            let bad_next = next.is_ascii_alphanumeric() || next == b'_' || next == b'.';
            if !bad_prev && !bad_next {
                if let Ok(val) = lua_src[start..i].parse::<u32>() {
                    if val > 0 {
                        out.push(val);
                    }
                }
            }
            continue;
        }
        i += 1;
    }
    out
}
