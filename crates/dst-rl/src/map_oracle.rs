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

use dst_core::{Vec3, TILE_SCALE};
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
    /// Builds a strictly fog-gated prediction request directly from a (possibly delayed)
    /// [`ZeroCheatView`] without consulting live authoritative `MapExplorer` or `WorldMap` (`F-009`).
    pub fn from_delayed_view(
        shard: ShardKind,
        width: u32,
        height: u32,
        view: &ZeroCheatView,
        targets: Vec<String>,
    ) -> Self {
        let frontiers = extract_frontiers_from_revealed(width, height, &view.revealed_tiles, 64);
        let shard_str = match shard {
            ShardKind::Caves => "caves".to_string(),
            ShardKind::Surface | ShardKind::Arena => "surface".to_string(),
        };
        Self {
            shard: shard_str,
            width,
            height,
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

    /// Builds a strictly fog-gated prediction request directly from [`ZeroCheatView`] + [`MapExplorer`].
    /// Frontiers are extracted strictly from `view.revealed_tiles` when present so delayed views
    /// never read newer tiles from live `explorer`.
    pub fn from_zero_cheat(
        shard: ShardKind,
        map: &WorldMap,
        explorer: &MapExplorer,
        view: &ZeroCheatView,
        targets: Vec<String>,
    ) -> Self {
        let frontiers = if !view.revealed_tiles.is_empty() {
            extract_frontiers_from_revealed(map.width, map.height, &view.revealed_tiles, 64)
        } else {
            extract_frontiers_from_explorer(map, explorer, 64)
        };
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

/// Extracts exploration frontiers strictly from a client [`ZeroCheatView`]'s `revealed_tiles`
/// without reading live authoritative `MapExplorer` or `WorldMap` state (`F-009`).
pub fn extract_frontiers_from_revealed(
    width: u32,
    height: u32,
    revealed_tiles: &[ClientRevealedTile],
    max_frontiers: usize,
) -> Vec<FrontierCandidate> {
    let w = width as usize;
    let h = height as usize;
    if w < 3 || h < 3 || revealed_tiles.is_empty() || max_frontiers == 0 {
        return Vec::new();
    }
    let Some(n_cells) = w.checked_mul(h) else {
        return Vec::new();
    };
    if n_cells > dst_world::MAX_WORLD_MAP_CELLS {
        return Vec::new();
    }
    // 0 = fog, 1 = revealed impassable, 2 = revealed passable.
    let mut state = vec![0u8; n_cells];
    for t in revealed_tiles {
        let tx = t.tx as usize;
        let ty = t.ty as usize;
        if tx < w && ty < h {
            state[ty * w + tx] = if t.passable { 2 } else { 1 };
        }
    }

    let wi = width as i32;
    let hi = height as i32;
    let mut raw: Vec<(i32, i32, f32, f32, u32)> = Vec::new();
    for ty in 1..(hi - 1) {
        for tx in 1..(wi - 1) {
            if state[(ty as usize) * w + (tx as usize)] != 2 {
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
                let ntx = (tx + dx) as usize;
                let nty = (ty + dy) as usize;
                if state[nty * w + ntx] == 0 {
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

    raw.sort_by(|a, b| b.4.cmp(&a.4).then_with(|| a.1.cmp(&b.1)).then_with(|| a.0.cmp(&b.0)));

    let mut chosen: Vec<(i32, i32, FrontierCandidate)> = Vec::new();
    let min_sep_sq = 16i32;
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
        let cx = ((tx as f32) - (width as f32) * 0.5) * TILE_SCALE;
        let cz = ((ty as f32) - (height as f32) * 0.5) * TILE_SCALE;
        chosen.push((
            tx,
            ty,
            FrontierCandidate {
                x: cx,
                z: cz,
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
        let resp = MapPredictResponse {
            backend: "heuristic_geodesic".to_string(),
            shard: req.shard.clone(),
            taxonomy_hash: TAXONOMY_HASH.to_string(),
            revealed_tiles: req.revealed_tiles.len(),
            latency_ms: 0.0,
            predictions,
        };
        resp.validate_requested_targets(&req.targets)?;
        Ok(resp)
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
    /// Constructs a client bound strictly to loopback (`http://127.0.0.1:<port>`, `localhost`, or `[::1]`)
    /// with environment proxies disabled and automatic HTTP redirects disabled (`F-002`).
    pub fn new(base_url: impl Into<String>, timeout_secs: u64) -> Result<Self, RlError> {
        let raw = base_url.into();
        let trimmed = raw.trim_end_matches('/').to_string();
        if !is_loopback_http_url(&trimmed) {
            return Err(RlError::NonLoopbackEndpoint(trimmed));
        }
        let cfg = ureq::Agent::config_builder()
            .proxy(None)
            .max_redirects(0)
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

    /// Probes `GET /health` and verifies the server explicitly reports matching `TAXONOMY_HASH`.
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
        let Some(h) = val.get("taxonomy_hash").and_then(|v| v.as_str()) else {
            return Err(RlError::MapOracle(
                "HTTP MapUNet /health response missing taxonomy_hash".to_string(),
            ));
        };
        if h != TAXONOMY_HASH {
            return Err(RlError::MapOracle(format!(
                "HTTP MapUNet taxonomy_hash mismatch: {h:?} != {TAXONOMY_HASH:?}"
            )));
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
        let parsed =
            parse_map_predict_response(&raw, "http_1to1", &req.shard, req.revealed_tiles.len())?;
        parsed.validate_requested_targets(&req.targets)?;
        Ok(parsed)
    }
}

/// Strictly validates that `url` is a plain `http://` loopback URI with no userinfo,
/// no query/fragment smuggling, balanced IPv6 brackets, and a valid loopback host (`F-002`).
pub fn is_loopback_http_url(url: &str) -> bool {
    if url.is_empty()
        || url
            .bytes()
            .any(|b| b.is_ascii_whitespace() || b.is_ascii_control() || b == b'\\')
    {
        return false;
    }
    let Ok(uri) = url.parse::<ureq::http::Uri>() else {
        return false;
    };
    if uri.scheme_str() != Some("http") {
        return false;
    }
    if uri.query().is_some() {
        return false;
    }
    let Some(authority) = uri.authority() else {
        return false;
    };
    let auth_str = authority.as_str();
    // Reject any userinfo (`user@host`, `127.0.0.1@evil.com`) or empty authority.
    if auth_str.is_empty() || auth_str.contains('@') {
        return false;
    }
    if let Some(port) = authority.port_u16() {
        if port == 0 {
            return false;
        }
    }
    let host = authority.host();
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    // Strip brackets for IPv6 literal (`[::1]`) and ensure brackets are well-formed.
    let ip_str = if host.starts_with('[') || host.ends_with(']') {
        let Some(inner) = host.strip_prefix('[').and_then(|s| s.strip_suffix(']')) else {
            return false;
        };
        if inner.contains('[') || inner.contains(']') {
            return false;
        }
        inner
    } else {
        host
    };
    ip_str
        .parse::<std::net::IpAddr>()
        .is_ok_and(|ip| ip.is_loopback())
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
            .set_mode(mlua::ChunkMode::Text)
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
                .set_mode(mlua::ChunkMode::Text)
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

/// In Lua 5.1, an empty table `{}` is indistinguishable between an empty array and an empty
/// object, so `lua_to_json` converts `{}` to `JsonValue::Object({})`. Inside
/// [`LuaMobileUNetOracle::predict`] only, normalize empty objects under known array fields
/// (`peaks`, `ranked_frontiers`, `oracle_overlay.heat`) to `JsonValue::Array([])` while keeping
/// [`parse_map_predict_response`] strictly typed for external HTTP JSON responses (`F-044`).
fn normalize_lua_empty_array_fields(raw: &mut JsonValue) {
    let Some(preds) = raw.get_mut("predictions").and_then(|v| v.as_object_mut()) else {
        return;
    };
    for entry in preds.values_mut() {
        let Some(obj) = entry.as_object_mut() else {
            continue;
        };
        for key in ["peaks", "ranked_frontiers"] {
            if let Some(val) = obj.get_mut(key) {
                if val.as_object().is_some_and(|m| m.is_empty()) {
                    *val = JsonValue::Array(Vec::new());
                }
            }
        }
        if let Some(heat) = obj
            .get_mut("oracle_overlay")
            .and_then(|ov| ov.as_object_mut())
            .and_then(|ov| ov.get_mut("heat"))
        {
            if heat.as_object().is_some_and(|m| m.is_empty()) {
                *heat = JsonValue::Array(Vec::new());
            }
        }
    }
}

impl MapOracle for LuaMobileUNetOracle {
    fn predict(&mut self, req: &MapPredictRequest) -> Result<MapPredictResponse, RlError> {
        let wire = req.to_wire_json();
        let lua_req = json_to_lua(&self.lua, &wire)?;
        let f: Function = self.lua.registry_value(&self.predict_sync_fn)?;
        let lua_resp: mlua::Value = f.call(lua_req)?;
        let mut raw = lua_to_json(lua_resp)?;
        if let Some(err) = raw.get("error").and_then(|v| v.as_str()) {
            return Err(RlError::MapOracle(err.to_string()));
        }
        normalize_lua_empty_array_fields(&mut raw);
        let parsed = parse_map_predict_response(
            &raw,
            "lua_mobile_unet64",
            &req.shard,
            req.revealed_tiles.len(),
        )?;
        parsed.validate_requested_targets(&req.targets)?;
        Ok(parsed)
    }
}

fn checked_f32_val(val: Option<&JsonValue>, field: &str) -> Result<f32, RlError> {
    let raw = val
        .and_then(|v| v.as_f64())
        .ok_or_else(|| RlError::MapOracle(format!("missing/non-numeric field {field}")))?;
    if !raw.is_finite() || raw.abs() > (f32::MAX as f64) {
        return Err(RlError::MapOracle(format!(
            "out-of-range/non-finite float in field {field}: {raw}"
        )));
    }
    Ok(raw as f32)
}

fn checked_f32_opt(val: Option<&JsonValue>, default: f32, field: &str) -> Result<f32, RlError> {
    match val {
        None | Some(JsonValue::Null) => Ok(default),
        Some(_) => checked_f32_val(val, field),
    }
}

impl MapPredictResponse {
    /// Verifies that every requested target is present in `self.predictions` (`F-044`).
    pub fn validate_requested_targets(&self, requested: &[String]) -> Result<(), RlError> {
        for t in requested {
            if !self.predictions.contains_key(t) {
                return Err(RlError::MapOracle(format!(
                    "MapUNet response missing requested target {t:?}"
                )));
            }
        }
        Ok(())
    }
}

pub fn parse_map_predict_response(
    raw: &JsonValue,
    default_backend: &str,
    expected_shard: &str,
    revealed_fallback: usize,
) -> Result<MapPredictResponse, RlError> {
    if !raw.is_object() {
        return Err(RlError::MapOracle(
            "MapUNet response must be a JSON object".to_string(),
        ));
    }
    if let Some(err) = raw.get("error").and_then(|v| v.as_str()) {
        return Err(RlError::MapOracle(format!("oracle error: {err}")));
    }

    let taxonomy_hash = raw
        .get("taxonomy_hash")
        .and_then(|v| v.as_str())
        .ok_or_else(|| {
            RlError::MapOracle("MapUNet response missing required taxonomy_hash".to_string())
        })?;
    if taxonomy_hash != TAXONOMY_HASH {
        return Err(RlError::MapOracle(format!(
            "MapUNet response taxonomy_hash mismatch: {taxonomy_hash:?} != {TAXONOMY_HASH:?}"
        )));
    }

    let shard = raw
        .get("shard")
        .and_then(|v| v.as_str())
        .ok_or_else(|| RlError::MapOracle("MapUNet response missing required shard".to_string()))?;
    if shard != expected_shard {
        return Err(RlError::MapOracle(format!(
            "MapUNet response shard mismatch: got {shard:?}, expected {expected_shard:?}"
        )));
    }

    let backend = match raw.get("backend") {
        None | Some(JsonValue::Null) => default_backend.to_string(),
        Some(v) => v
            .as_str()
            .ok_or_else(|| RlError::MapOracle("non-string backend field".to_string()))?
            .to_string(),
    };
    let revealed_tiles = match raw.get("revealed_tiles") {
        None | Some(JsonValue::Null) => revealed_fallback,
        Some(v) => v
            .as_u64()
            .ok_or_else(|| RlError::MapOracle("non-integer revealed_tiles field".to_string()))?
            as usize,
    };
    let latency_ms = match raw.get("latency_ms") {
        None | Some(JsonValue::Null) => 0.0,
        Some(v) => {
            let f = v
                .as_f64()
                .ok_or_else(|| RlError::MapOracle("non-numeric latency_ms".to_string()))?;
            if !f.is_finite() || f < 0.0 {
                return Err(RlError::MapOracle(format!("invalid latency_ms: {f}")));
            }
            f
        }
    };

    let preds = raw
        .get("predictions")
        .and_then(|v| v.as_object())
        .ok_or_else(|| {
            RlError::MapOracle("MapUNet response missing predictions object".to_string())
        })?;
    if preds.is_empty() {
        return Err(RlError::MapOracle(
            "MapUNet response contains empty predictions object".to_string(),
        ));
    }

    let mut predictions = HashMap::with_capacity(preds.len());
    for (query, entry) in preds {
        let Some(entry_obj) = entry.as_object() else {
            return Err(RlError::MapOracle(format!(
                "prediction entry for {query:?} must be an object"
            )));
        };
        if entry_obj.is_empty() {
            return Err(RlError::MapOracle(format!(
                "prediction entry for {query:?} must not be empty"
            )));
        }
        let has_peaks_key = entry_obj.contains_key("peaks");
        let has_frontiers_key = entry_obj.contains_key("ranked_frontiers");
        if !has_peaks_key && !has_frontiers_key {
            return Err(RlError::MapOracle(format!(
                "prediction entry for {query:?} must include 'peaks' and/or 'ranked_frontiers'"
            )));
        }

        let channel = match entry_obj.get("channel") {
            None | Some(JsonValue::Null) => query.clone(),
            Some(v) => v
                .as_str()
                .ok_or_else(|| {
                    RlError::MapOracle(format!("prediction {query:?} has non-string channel"))
                })?
                .to_string(),
        };
        let kind = match entry_obj.get("kind") {
            None | Some(JsonValue::Null) => "poi".to_string(),
            Some(v) => v
                .as_str()
                .ok_or_else(|| {
                    RlError::MapOracle(format!("prediction {query:?} has non-string kind"))
                })?
                .to_string(),
        };
        let max_fog_prob = checked_f32_opt(entry_obj.get("max_fog_prob"), 0.0, "max_fog_prob")?;

        let mut peaks = Vec::new();
        if let Some(raw_peaks) = entry_obj.get("peaks") {
            let arr = raw_peaks.as_array().ok_or_else(|| {
                RlError::MapOracle(format!("prediction {query:?} 'peaks' must be an array"))
            })?;
            for (idx, p) in arr.iter().enumerate() {
                let Some(po) = p.as_object() else {
                    return Err(RlError::MapOracle(format!(
                        "prediction {query:?} peaks[{idx}] must be an object"
                    )));
                };
                let tile_x = match po.get("tile_x") {
                    None | Some(JsonValue::Null) => 0,
                    Some(v) => {
                        let n = v.as_i64().ok_or_else(|| {
                            RlError::MapOracle(format!(
                                "prediction {query:?} peaks[{idx}].tile_x must be an integer"
                            ))
                        })?;
                        i32::try_from(n).map_err(|_| {
                            RlError::MapOracle(format!(
                                "prediction {query:?} peaks[{idx}].tile_x overflow"
                            ))
                        })?
                    }
                };
                let tile_y = match po.get("tile_y") {
                    None | Some(JsonValue::Null) => 0,
                    Some(v) => {
                        let n = v.as_i64().ok_or_else(|| {
                            RlError::MapOracle(format!(
                                "prediction {query:?} peaks[{idx}].tile_y must be an integer"
                            ))
                        })?;
                        i32::try_from(n).map_err(|_| {
                            RlError::MapOracle(format!(
                                "prediction {query:?} peaks[{idx}].tile_y overflow"
                            ))
                        })?
                    }
                };
                peaks.push(MapPeak {
                    x: checked_f32_val(po.get("x"), "peak.x")?,
                    z: checked_f32_val(po.get("z"), "peak.z")?,
                    tile_x,
                    tile_y,
                    probability: checked_f32_val(po.get("probability"), "peak.probability")?,
                });
            }
        }

        let mut ranked_frontiers = Vec::new();
        if let Some(raw_frontiers) = entry_obj.get("ranked_frontiers") {
            let arr = raw_frontiers.as_array().ok_or_else(|| {
                RlError::MapOracle(format!(
                    "prediction {query:?} 'ranked_frontiers' must be an array"
                ))
            })?;
            for (idx, rf) in arr.iter().enumerate() {
                let Some(rfo) = rf.as_object() else {
                    return Err(RlError::MapOracle(format!(
                        "prediction {query:?} ranked_frontiers[{idx}] must be an object"
                    )));
                };
                let branch_id = match rfo.get("branch_id") {
                    None | Some(JsonValue::Null) => None,
                    Some(v) => Some(
                        v.as_str()
                            .ok_or_else(|| {
                                RlError::MapOracle(format!(
                                    "prediction {query:?} ranked_frontiers[{idx}].branch_id must be a string"
                                ))
                            })?
                            .to_string(),
                    ),
                };
                ranked_frontiers.push(RankedFrontier {
                    x: checked_f32_val(rfo.get("x"), "frontier.x")?,
                    z: checked_f32_val(rfo.get("z"), "frontier.z")?,
                    score: checked_f32_val(rfo.get("score"), "frontier.score")?,
                    travel_tiles: checked_f32_opt(
                        rfo.get("travel_tiles").or_else(|| rfo.get("geodesic_tiles")),
                        0.0,
                        "frontier.travel_tiles",
                    )?,
                    branch_id,
                });
            }
        }

        let mut heat_cells = Vec::new();
        if let Some(raw_overlay) = entry_obj.get("oracle_overlay") {
            if !raw_overlay.is_null() {
                let ov_obj = raw_overlay.as_object().ok_or_else(|| {
                    RlError::MapOracle(format!(
                        "prediction {query:?} 'oracle_overlay' must be an object"
                    ))
                })?;
                if let Some(raw_heat) = ov_obj.get("heat") {
                    if !raw_heat.is_null() {
                        let heat_arr = raw_heat.as_array().ok_or_else(|| {
                            RlError::MapOracle(format!(
                                "prediction {query:?} 'oracle_overlay.heat' must be an array"
                            ))
                        })?;
                        for (idx, cell) in heat_arr.iter().enumerate() {
                            let tri = cell.as_array().ok_or_else(|| {
                                RlError::MapOracle(format!(
                                    "prediction {query:?} heat[{idx}] must be an array [x, z, prob]"
                                ))
                            })?;
                            if tri.len() < 3 {
                                return Err(RlError::MapOracle(format!(
                                    "prediction {query:?} heat[{idx}] must have >= 3 elements, got {}",
                                    tri.len()
                                )));
                            }
                            heat_cells.push(OracleHeatCell {
                                x: checked_f32_val(tri.first(), "heat.x")?,
                                z: checked_f32_val(tri.get(1), "heat.z")?,
                                probability: checked_f32_val(tri.get(2), "heat.prob")?,
                            });
                        }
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

    Ok(MapPredictResponse {
        backend,
        shard: shard.to_string(),
        taxonomy_hash: taxonomy_hash.to_string(),
        revealed_tiles,
        latency_ms,
        predictions,
    })
}
