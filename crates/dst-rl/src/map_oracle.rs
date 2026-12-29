//! Fog-gated `MapOracle` trait + dual MapUNet backends (`HttpMapUNetOracle` on `127.0.0.1:8768`
//! AND isolated client-sandboxed `LuaMobileUNetOracle` running unmodified `map_unet_client.lua`)
//! + pure-Rust frontier extractor and road-weighted geodesic Dijkstra ranker.
//!
//! Strict anti-cheat boundary: requests are constructed exclusively from [`ZeroCheatView`]'s
//! `MapExplorer`-revealed tiles (`is_tile_seeable == true`) and witnessed POIs.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use dst_core::Vec3;
use dst_world::{MapExplorer, RoadManager, ShardKind, WorldMap, TAXONOMY_HASH};
use mlua::{Function, Lua, RegistryKey, Table};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value as JsonValue};

use crate::error::RlError;
use crate::lua_policy::{create_isolated_client_lua, json_to_lua, lua_to_json};
use crate::zero_cheat::{ClientRevealedTile, ClientWitnessedPoi, ZeroCheatView};

pub const MAX_TARGETS: usize = 16;
pub const MAX_FRONTIERS: usize = 512;

/// One candidate exploration frontier along the revealed/fog boundary.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FrontierCandidate {
    pub x: f32,
    pub z: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub heading_x: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub heading_z: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub branch_id: Option<String>,
}

/// Previously explored dead-end or branch penalty marker.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VisitedBranch {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub branch_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub x: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub z: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub visits: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub radius: Option<f32>,
}

/// Request payload matching both `map_model/serve.py` (`POST /predict`) and `map_unet_client.lua`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MapPredictRequest {
    pub shard: String,
    pub width: u32,
    pub height: u32,
    pub revealed_tiles: Vec<ClientRevealedTile>,
    pub witnessed_pois: Vec<ClientWitnessedPoi>,
    pub player: [f32; 2],
    pub targets: Vec<String>,
    pub frontiers: Vec<FrontierCandidate>,
    pub visited_branches: Vec<VisitedBranch>,
    pub top_k: usize,
    pub include_oracle_overlay: bool,
}

impl MapPredictRequest {
    /// Builds a strictly fog-gated prediction request directly from [`ZeroCheatView`] + [`MapExplorer`].
    pub fn from_zero_cheat(
        shard: ShardKind,
        map: &WorldMap,
        explorer: &MapExplorer,
        view: &ZeroCheatView,
        targets: Vec<String>,
    ) -> Self {
        let frontiers = extract_frontiers_from_explorer(map, explorer, 64);
        let shard_str = match shard {
            ShardKind::Caves => "caves".to_string(),
            ShardKind::Surface | ShardKind::Arena => "surface".to_string(),
        };
        Self {
            shard: shard_str,
            width: map.width,
            height: map.height,
            revealed_tiles: view.revealed_tiles.clone(),
            witnessed_pois: view.witnessed_pois.clone(),
            player: [view.player.x, view.player.z],
            targets: targets.into_iter().take(MAX_TARGETS).collect(),
            frontiers: frontiers.into_iter().take(MAX_FRONTIERS).collect(),
            visited_branches: Vec::new(),
            top_k: 5,
            include_oracle_overlay: false,
        }
    }

    pub fn with_visited_branches(mut self, visited_branches: Vec<VisitedBranch>) -> Self {
        self.visited_branches = visited_branches;
        self
    }

    pub fn with_top_k(mut self, top_k: usize) -> Self {
        self.top_k = top_k.clamp(1, 10);
        self
    }

    pub fn with_oracle_overlay(mut self, include: bool) -> Self {
        self.include_oracle_overlay = include;
        self
    }

    /// Serializes to the exact JSON body expected by `map_model/serve.py` & `map_unet_client.lua`.
    pub fn to_wire_json(&self) -> JsonValue {
        let tiles_wire: Vec<JsonValue> = self
            .revealed_tiles
            .iter()
            .map(|t| json!([t.tx, t.ty, t.tile, t.passable, t.road]))
            .collect();
        let pois_wire: Vec<JsonValue> = self
            .witnessed_pois
            .iter()
            .map(|p| json!([p.tx, p.ty, p.prefab]))
            .collect();
        json!({
            "shard": self.shard,
            "width": self.width,
            "height": self.height,
            "revealed_tiles": tiles_wire,
            "witnessed_pois": pois_wire,
            "player": { "x": self.player[0], "z": self.player[1] },
            "targets": self.targets,
            "frontiers": self.frontiers,
            "visited_branches": self.visited_branches,
            "top_k": self.top_k,
            "include_oracle_overlay": self.include_oracle_overlay,
        })
    }
}

/// Predicted fog peak for a requested target biome or POI.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MapPeak {
    pub x: f32,
    pub z: f32,
    pub tile_x: i32,
    pub tile_y: i32,
    pub probability: f32,
}

/// Geodesic expected-travel-time ranked frontier entry.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RankedFrontier {
    pub x: f32,
    pub z: f32,
    pub score: f32,
    pub travel_tiles: f32,
    pub branch_id: Option<String>,
}

/// Compact 8×8-tile heat cell (`[wx, wz, prob]`) for `dst-replay` & `dst-viewer` HUD overlays.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct OracleHeatCell {
    pub x: f32,
    pub z: f32,
    pub probability: f32,
}

/// Per-target MapUNet prediction result.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TargetPrediction {
    pub channel: String,
    pub kind: String,
    pub max_fog_prob: f32,
    pub peaks: Vec<MapPeak>,
    pub ranked_frontiers: Vec<RankedFrontier>,
    pub heat_cells: Vec<OracleHeatCell>,
}

/// Unified response returned by both `HttpMapUNetOracle` and `LuaMobileUNetOracle`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MapPredictResponse {
    pub backend: String,
    pub shard: String,
    pub taxonomy_hash: String,
    pub revealed_tiles: usize,
    pub latency_ms: f64,
    pub predictions: HashMap<String, TargetPrediction>,
}

/// Unified fog-gated MapUNet inference interface.
pub trait MapOracle {
    fn predict(&mut self, req: &MapPredictRequest) -> Result<MapPredictResponse, RlError>;
}

// ---------------------------------------------------------------------------
// Frontier Extraction & Road-Weighted Geodesic Dijkstra (Pure Rust)
// ---------------------------------------------------------------------------

/// Extracts passable revealed tiles adjacent to unrevealed fog (`!is_tile_seeable`), computing
/// outward fog-pointing headings and applying greedy NMS spacing so frontier count stays bounded.
pub fn extract_frontiers_from_explorer(
    map: &WorldMap,
    explorer: &MapExplorer,
    max_frontiers: usize,
) -> Vec<FrontierCandidate> {
    let w = map.width as i32;
    let h = map.height as i32;
    let mut raw: Vec<(i32, i32, f32, f32, u32)> = Vec::new();

    for ty in 1..(h - 1) {
        for tx in 1..(w - 1) {
            if !explorer.is_tile_seeable(tx, ty) {
                continue;
            }
            let tile = map.get_tile(tx, ty);
            if !map.tile_groups.is_land_tile(tile) {
                continue;
            }
            let mut fog_dx = 0.0f32;
            let mut fog_dz = 0.0f32;
            let mut fog_neighbors = 0u32;
            for &(dx, dy) in &[
                (1, 0),
                (-1, 0),
                (0, 1),
                (0, -1),
                (1, 1),
                (1, -1),
                (-1, 1),
                (-1, -1),
            ] {
                if !explorer.is_tile_seeable(tx + dx, ty + dy) {
                    fog_dx += dx as f32;
                    fog_dz += dy as f32;
                    fog_neighbors += 1;
                }
            }
            if fog_neighbors > 0 {
                let len = (fog_dx * fog_dx + fog_dz * fog_dz).sqrt().max(1e-5);
                raw.push((tx, ty, fog_dx / len, fog_dz / len, fog_neighbors));
            }
        }
    }

    // Prioritize tiles bordering more fog, then greedy spatial NMS (`>= 4` tiles = `16u` apart).
    raw.sort_by(|a, b| b.4.cmp(&a.4).then_with(|| a.1.cmp(&b.1)).then_with(|| a.0.cmp(&b.0)));

    let mut chosen: Vec<(i32, i32, FrontierCandidate)> = Vec::new();
    let min_sep_sq = 16i32; // 4 tiles
    for (tx, ty, hx, hz, _) in raw {
        if chosen.len() >= max_frontiers {
            break;
        }
        if chosen
            .iter()
            .any(|(cx, cy, _)| (cx - tx).pow(2) + (cy - ty).pow(2) < min_sep_sq)
        {
            continue;
        }
        let pos = map.tile_center(tx, ty);
        chosen.push((
            tx,
            ty,
            FrontierCandidate {
                x: pos.x,
                z: pos.z,
                heading_x: Some(hx),
                heading_z: Some(hz),
                branch_id: Some(format!("f_{tx}_{ty}")),
            },
        ));
    }

    chosen.into_iter().map(|(_, _, f)| f).collect()
}

#[derive(Clone, Copy)]
struct GeoNode {
    cost: f32,
    tx: i32,
    ty: i32,
}
impl PartialEq for GeoNode {
    fn eq(&self, other: &Self) -> bool {
        self.cost.to_bits() == other.cost.to_bits() && self.tx == other.tx && self.ty == other.ty
    }
}
impl Eq for GeoNode {}
impl Ord for GeoNode {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| other.ty.cmp(&self.ty))
            .then_with(|| other.tx.cmp(&self.tx))
    }
}
impl PartialOrd for GeoNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Computes exact road-weighted geodesic travel distance (in tile units, `1/1.3` on road) over
/// **strictly revealed** passable tiles from `start_pos`. Unreached/fogged tiles remain `f32::INFINITY`.
pub fn compute_geodesic_tiles(
    map: &WorldMap,
    roads: &RoadManager,
    explorer: &MapExplorer,
    start_pos: Vec3,
) -> Vec<f32> {
    let w = map.width as usize;
    let h = map.height as usize;
    let mut dist = vec![f32::INFINITY; w * h];
    let (sx, sy) = map.point_to_tile_xy(start_pos.x, start_pos.z);
    let Some(sidx) = map.tile_index(sx, sy) else {
        return dist;
    };

    dist[sidx] = 0.0;
    let mut heap = BinaryHeap::new();
    heap.push(GeoNode {
        cost: 0.0,
        tx: sx,
        ty: sy,
    });

    const DIRS: [(i32, i32, f32); 8] = [
        (1, 0, 1.0),
        (-1, 0, 1.0),
        (0, 1, 1.0),
        (0, -1, 1.0),
        (1, 1, std::f32::consts::SQRT_2),
        (1, -1, std::f32::consts::SQRT_2),
        (-1, 1, std::f32::consts::SQRT_2),
        (-1, -1, std::f32::consts::SQRT_2),
    ];

    while let Some(cur) = heap.pop() {
        let Some(cidx) = map.tile_index(cur.tx, cur.ty) else {
            continue;
        };
        if cur.cost > dist[cidx] {
            continue;
        }
        for &(dx, dy, base_step) in &DIRS {
            let nx = cur.tx + dx;
            let ny = cur.ty + dy;
            let Some(nidx) = map.tile_index(nx, ny) else {
                continue;
            };
            if !explorer.is_tile_seeable(nx, ny) {
                continue;
            }
            let tile = map.tiles[nidx];
            if !map.tile_groups.is_land_tile(tile) {
                continue;
            }
            let nc = map.tile_center(nx, ny);
            let mult = if roads.is_on_road(map, nc.x, nc.z) {
                1.0 / 1.3
            } else {
                1.0
            };
            let next_cost = cur.cost + base_step * mult;
            if next_cost < dist[nidx] {
                dist[nidx] = next_cost;
                heap.push(GeoNode {
                    cost: next_cost,
                    tx: nx,
                    ty: ny,
                });
            }
        }
    }
    dist
}

/// Pure-Rust zero-model geodesic frontier ranker fallback (always available offline/CI).
#[derive(Clone, Debug, Default)]
pub struct HeuristicFrontierOracle;

impl MapOracle for HeuristicFrontierOracle {
    fn predict(&mut self, req: &MapPredictRequest) -> Result<MapPredictResponse, RlError> {
        let px = req.player[0];
        let pz = req.player[1];
        let mut ranked: Vec<RankedFrontier> = req
            .frontiers
            .iter()
            .map(|f| {
                let d_tiles = ((f.x - px).hypot(f.z - pz) / 4.0).max(0.5);
                let mut penalty = 1.0f32;
                for vb in &req.visited_branches {
                    if let (Some(vx), Some(vz)) = (vb.x, vb.z) {
                        let r = vb.radius.unwrap_or(20.0);
                        if (f.x - vx).hypot(f.z - vz) <= r {
                            penalty *= 0.35 / (1.0 + vb.visits.unwrap_or(1.0));
                        }
                    }
                }
                RankedFrontier {
                    x: f.x,
                    z: f.z,
                    score: penalty / (1.0 + 0.1 * d_tiles),
                    travel_tiles: d_tiles,
                    branch_id: f.branch_id.clone(),
                }
            })
            .collect();
        ranked.sort_by(|a, b| b.score.total_cmp(&a.score));

        let mut predictions = HashMap::new();
        for t in &req.targets {
            predictions.insert(
                t.clone(),
                TargetPrediction {
                    channel: t.clone(),
                    kind: if t.starts_with("biome_") {
                        "biome".to_string()
                    } else {
                        "poi".to_string()
                    },
                    max_fog_prob: 0.5,
                    peaks: Vec::new(),
                    ranked_frontiers: ranked.clone(),
                    heat_cells: Vec::new(),
                },
            );
        }
        Ok(MapPredictResponse {
            backend: "heuristic_geodesic".to_string(),
            shard: req.shard.clone(),
            taxonomy_hash: TAXONOMY_HASH.to_string(),
            revealed_tiles: req.revealed_tiles.len(),
            latency_ms: 0.0,
            predictions,
        })
    }
}

// ---------------------------------------------------------------------------
// Backend A: Loopback HTTP 1:1 PyTorch MapUNet Client (`127.0.0.1:8768`)
// ---------------------------------------------------------------------------

/// Loopback-only HTTP client for `dst-mcp`'s 1:1 512×512 PyTorch MapUNet (`map_model/serve.py`).
pub struct HttpMapUNetOracle {
    base_url: String,
    agent: ureq::Agent,
}

impl HttpMapUNetOracle {
    /// Constructs a client bound strictly to loopback (`http://127.0.0.1:<port>` or `localhost`).
    pub fn new(base_url: impl Into<String>, timeout_secs: u64) -> Result<Self, RlError> {
        let raw = base_url.into();
        let trimmed = raw.trim_end_matches('/').to_string();
        if !is_loopback_http_url(&trimmed) {
            return Err(RlError::NonLoopbackEndpoint(trimmed));
        }
        let cfg = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(timeout_secs.max(1))))
            .build();
        Ok(Self {
            base_url: trimmed,
            agent: ureq::Agent::new_with_config(cfg),
        })
    }

    pub fn default_local() -> Self {
        Self::new("http://127.0.0.1:8768", 5).expect("loopback literal valid")
    }

    /// Probes `GET /health` and verifies the server matches `TAXONOMY_HASH`.
    pub fn health(&self) -> Result<JsonValue, RlError> {
        let url = format!("{}/health", self.base_url);
        let mut resp = self
            .agent
            .get(&url)
            .call()
            .map_err(|e| RlError::Http(e.to_string()))?;
        let text = resp
            .body_mut()
            .read_to_string()
            .map_err(|e| RlError::Http(e.to_string()))?;
        let val: JsonValue = serde_json::from_str(&text)?;
        if let Some(h) = val.get("taxonomy_hash").and_then(|v| v.as_str()) {
            if h != TAXONOMY_HASH {
                return Err(RlError::MapOracle(format!(
                    "HTTP MapUNet taxonomy_hash mismatch: {h:?} != {TAXONOMY_HASH:?}"
                )));
            }
        }
        Ok(val)
    }
}

impl MapOracle for HttpMapUNetOracle {
    fn predict(&mut self, req: &MapPredictRequest) -> Result<MapPredictResponse, RlError> {
        let url = format!("{}/predict", self.base_url);
        let body = serde_json::to_string(&req.to_wire_json())?;
        let mut resp = self
            .agent
            .post(&url)
            .header("Content-Type", "application/json")
            .send(body)
            .map_err(|e| RlError::Http(e.to_string()))?;
        let text = resp
            .body_mut()
            .read_to_string()
            .map_err(|e| RlError::Http(e.to_string()))?;
        let raw: JsonValue = serde_json::from_str(&text)?;
        parse_map_predict_response(&raw, "http_1to1", &req.shard, req.revealed_tiles.len())
    }
}

pub fn is_loopback_http_url(url: &str) -> bool {
    let Some(rest) = url.strip_prefix("http://") else {
        return false;
    };
    let host_port = rest.split('/').next().unwrap_or("");
    let host = if let Some(h) = host_port.strip_prefix('[') {
        h.split(']').next().unwrap_or("")
    } else {
        host_port.split(':').next().unwrap_or("")
    };
    matches!(host, "127.0.0.1" | "localhost" | "::1")
}

// ---------------------------------------------------------------------------
// Backend B: Isolated Client-Sandboxed Lua `MobileUNet-64` (`map_unet_client.lua`)
// ---------------------------------------------------------------------------

/// Physically isolated client Lua sandbox hosting unmodified `dst-mcp` `map_unet_client.lua` +
/// lazily loaded `map_unet_surface.lua` / `map_unet_caves.lua` (`TAXONOMY_HASH = 3ad1b680272899b5`).
pub struct LuaMobileUNetOracle {
    lua: Lua,
    predict_sync_fn: RegistryKey,
    status_fn: RegistryKey,
}

impl LuaMobileUNetOracle {
    /// Loads `map_unet_client.lua` from `mod_scripts_dir` (e.g. `<dst-mcp>/mod/scripts/dst_mcp`),
    /// wiring a sandboxed `opts.load_shard` callback that reads `map_unet_<shard>.lua` on demand.
    pub fn load(mod_scripts_dir: &Path) -> Result<Self, RlError> {
        let client_path = mod_scripts_dir.join("map_unet_client.lua");
        let client_bytes =
            fs::read(&client_path).map_err(|e| RlError::io(&client_path, e))?;

        let lua = create_isolated_client_lua()?;
        let client_mod: Table = lua
            .load(&client_bytes)
            .set_name("map_unet_client.lua")
            .eval()?;

        let dir_owned: PathBuf = mod_scripts_dir.to_path_buf();
        let load_shard_cb = lua.create_function(move |lua_ctx, shard: String| {
            if shard != "surface" && shard != "caves" {
                return Err(mlua::Error::RuntimeError(format!(
                    "invalid MapUNet shard {shard:?}"
                )));
            }
            let bundle_path = dir_owned.join(format!("map_unet_{shard}.lua"));
            let bytes = fs::read(&bundle_path).map_err(|e| {
                mlua::Error::RuntimeError(format!("failed reading {bundle_path:?}: {e}"))
            })?;
            let val: mlua::Value = lua_ctx
                .load(&bytes)
                .set_name(format!("map_unet_{shard}.lua"))
                .eval()?;
            Ok(val)
        })?;

        let opts = lua.create_table()?;
        opts.set("load_shard", load_shard_cb)?;
        let new_fn: Function = client_mod.get("new")?;
        let client: Table = new_fn.call((lua.globals(), opts))?;

        let predict_sync_f: Function = client.get("predict_sync")?;
        let status_f: Function = client.get("status")?;
        let predict_sync_fn = lua.create_registry_value(predict_sync_f)?;
        let status_fn = lua.create_registry_value(status_f)?;

        Ok(Self {
            lua,
            predict_sync_fn,
            status_fn,
        })
    }

    pub fn status(&self) -> Result<JsonValue, RlError> {
        let f: Function = self.lua.registry_value(&self.status_fn)?;
        let val: mlua::Value = f.call(())?;
        lua_to_json(val)
    }
}

impl MapOracle for LuaMobileUNetOracle {
    fn predict(&mut self, req: &MapPredictRequest) -> Result<MapPredictResponse, RlError> {
        let wire = req.to_wire_json();
        let lua_req = json_to_lua(&self.lua, &wire)?;
        let f: Function = self.lua.registry_value(&self.predict_sync_fn)?;
        let lua_resp: mlua::Value = f.call(lua_req)?;
        let raw = lua_to_json(lua_resp)?;
        if let Some(err) = raw.get("error").and_then(|v| v.as_str()) {
            return Err(RlError::MapOracle(err.to_string()));
        }
        parse_map_predict_response(&raw, "lua_mobile_unet64", &req.shard, req.revealed_tiles.len())
    }
}

pub fn parse_map_predict_response(
    raw: &JsonValue,
    default_backend: &str,
    default_shard: &str,
    revealed_fallback: usize,
) -> Result<MapPredictResponse, RlError> {
    let backend = raw
        .get("backend")
        .and_then(|v| v.as_str())
        .unwrap_or(default_backend)
        .to_string();
    let shard = raw
        .get("shard")
        .and_then(|v| v.as_str())
        .unwrap_or(default_shard)
        .to_string();
    let taxonomy_hash = raw
        .get("taxonomy_hash")
        .and_then(|v| v.as_str())
        .unwrap_or(TAXONOMY_HASH)
        .to_string();
    let revealed_tiles = raw
        .get("revealed_tiles")
        .and_then(|v| v.as_u64())
        .map(|n| n as usize)
        .unwrap_or(revealed_fallback);
    let latency_ms = raw
        .get("latency_ms")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);

    let mut predictions = HashMap::new();
    if let Some(preds) = raw.get("predictions").and_then(|v| v.as_object()) {
        for (query, entry) in preds {
            let channel = entry
                .get("channel")
                .and_then(|v| v.as_str())
                .unwrap_or(query)
                .to_string();
            let kind = entry
                .get("kind")
                .and_then(|v| v.as_str())
                .unwrap_or("poi")
                .to_string();
            let max_fog_prob = entry
                .get("max_fog_prob")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0) as f32;

            let mut peaks = Vec::new();
            if let Some(arr) = entry.get("peaks").and_then(|v| v.as_array()) {
                for p in arr {
                    peaks.push(MapPeak {
                        x: p.get("x").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                        z: p.get("z").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                        tile_x: p.get("tile_x").and_then(|v| v.as_i64()).unwrap_or(0) as i32,
                        tile_y: p.get("tile_y").and_then(|v| v.as_i64()).unwrap_or(0) as i32,
                        probability: p
                            .get("probability")
                            .and_then(|v| v.as_f64())
                            .unwrap_or(0.0) as f32,
                    });
                }
            }

            let mut ranked_frontiers = Vec::new();
            if let Some(arr) = entry.get("ranked_frontiers").and_then(|v| v.as_array()) {
                for rf in arr {
                    ranked_frontiers.push(RankedFrontier {
                        x: rf.get("x").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                        z: rf.get("z").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                        score: rf.get("score").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                        travel_tiles: rf
                            .get("travel_tiles")
                            .or_else(|| rf.get("geodesic_tiles"))
                            .and_then(|v| v.as_f64())
                            .unwrap_or(0.0) as f32,
                        branch_id: rf
                            .get("branch_id")
                            .and_then(|v| v.as_str())
                            .map(|s| s.to_string()),
                    });
                }
            }

            let mut heat_cells = Vec::new();
            if let Some(heat) = entry
                .get("oracle_overlay")
                .and_then(|o| o.get("heat"))
                .and_then(|v| v.as_array())
            {
                for cell in heat {
                    if let Some(tri) = cell.as_array() {
                        if tri.len() >= 3 {
                            heat_cells.push(OracleHeatCell {
                                x: tri[0].as_f64().unwrap_or(0.0) as f32,
                                z: tri[1].as_f64().unwrap_or(0.0) as f32,
                                probability: tri[2].as_f64().unwrap_or(0.0) as f32,
                            });
                        }
                    }
                }
            }

            predictions.insert(
                query.clone(),
                TargetPrediction {
                    channel,
                    kind,
                    max_fog_prob,
                    peaks,
                    ranked_frontiers,
                    heat_cells,
                },
            );
        }
    }

    Ok(MapPredictResponse {
        backend,
        shard,
        taxonomy_hash,
        revealed_tiles,
        latency_ms,
        predictions,
    })
}
