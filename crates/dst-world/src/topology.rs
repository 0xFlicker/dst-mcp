//! DST Voronoi `TopologyGraph` (`map.topology`), `LOOP_BLANK_SUB` stripping,
//! `WorldPointInPoly` ray-casting, and `Map:RepopulateNodeIdTileMap` rasterization.

use std::collections::HashMap;

use crate::world_map::WorldMap;

/// Single Voronoi room/task node in `savedata.map.topology.nodes`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TopologyNode {
    pub id_name: String,
    pub x: f32,
    pub y: f32,
    pub poly: Vec<(f32, f32)>,
    pub cent: (f32, f32),
    pub area: f32,
    pub node_type: u8,
    pub colour: u32,
    pub tags: Vec<String>,
}

impl TopologyNode {
    /// Returns the task name prefix before `:` (or the whole `id_name` if no `:`, e.g. `"START"`).
    pub fn task_name(&self) -> &str {
        self.id_name
            .split_once(':')
            .map(|(prefix, _)| prefix)
            .unwrap_or(&self.id_name)
    }

    pub fn has_tag(&self, tag: &str) -> bool {
        self.tags.iter().any(|t| t.eq_ignore_ascii_case(tag))
    }
}

/// Graph edge connecting two 1-based node indices (`n1`, `n2`) in `savedata.map.topology.edges`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TopologyEdge {
    pub n1: u32,
    pub n2: u32,
    pub colour: u32,
}

/// Complete DST world topology graph (`TheWorld.topology`).
#[derive(Clone, Debug, Default)]
pub struct TopologyGraph {
    pub ids: Vec<String>,
    pub nodes: Vec<TopologyNode>,
    pub edges: Vec<TopologyEdge>,
    pub level_type: String,
    pub overrides: HashMap<String, String>,
}

impl TopologyGraph {
    pub fn new() -> Self {
        Self::default()
    }

    /// Exact `gamelogic.lua` L848-862 strip of `"LOOP_BLANK_SUB"` nodes and incident edges.
    ///
    /// Returns `true` if any node was removed (in which case caller MUST invoke
    /// [`Self::repopulate_node_id_tilemap`] to rebuild `WorldMap::node_id_tilemap`).
    pub fn strip_loop_blank_sub(&mut self) -> bool {
        let mut removed_any = false;
        // Iterate backwards to match DST's `for i = #ids, 1, -1` index semantics cleanly.
        let mut idx = self.ids.len();
        while idx > 0 {
            idx -= 1;
            if self.ids[idx].contains("LOOP_BLANK_SUB") {
                let removed_one_based = (idx + 1) as u32;
                self.ids.remove(idx);
                if idx < self.nodes.len() {
                    self.nodes.remove(idx);
                }
                self.edges
                    .retain(|e| e.n1 != removed_one_based && e.n2 != removed_one_based);
                for e in &mut self.edges {
                    if e.n1 > removed_one_based {
                        e.n1 -= 1;
                    }
                    if e.n2 > removed_one_based {
                        e.n2 -= 1;
                    }
                }
                removed_any = true;
            }
        }
        removed_any
    }

    /// Mirrors `TheSim:WorldPointInPoly(x, z, poly)` — 2D even-odd ray-casting point-in-polygon test.
    pub fn point_in_poly(x: f32, z: f32, poly: &[(f32, f32)]) -> bool {
        let n = poly.len();
        if n < 3 {
            return false;
        }
        let mut inside = false;
        let mut j = n - 1;
        for i in 0..n {
            let (xi, zi) = poly[i];
            let (xj, zj) = poly[j];
            let intersects = (zi > z) != (zj > z);
            if intersects {
                let denom = zj - zi;
                let x_hit = xi + (z - zi) * (xj - xi) / denom;
                if x < x_hit {
                    inside = !inside;
                }
            }
            j = i;
        }
        inside
    }

    /// Rasterizes a single node polygon into `map.node_id_tilemap` using 1-based `node_index`.
    /// Mirrors `Map:RepopulateNodeIdTileMap(node_index, node.x, node.y, node.poly)`.
    pub fn rasterize_node_into_tilemap(map: &mut WorldMap, node_index_one_based: u16, poly: &[(f32, f32)]) {
        if poly.len() < 3 || map.width == 0 || map.height == 0 {
            return;
        }
        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut min_z = f32::INFINITY;
        let mut max_z = f32::NEG_INFINITY;
        for &(px, pz) in poly {
            min_x = min_x.min(px);
            max_x = max_x.max(px);
            min_z = min_z.min(pz);
            max_z = max_z.max(pz);
        }

        let (tx0_raw, ty0_raw) = map.point_to_tile_xy(min_x, min_z);
        let (tx1_raw, ty1_raw) = map.point_to_tile_xy(max_x, max_z);
        let tx0 = (tx0_raw - 1).max(0);
        let ty0 = (ty0_raw - 1).max(0);
        let tx1 = (tx1_raw + 1).min(map.width as i32 - 1);
        let ty1 = (ty1_raw + 1).min(map.height as i32 - 1);

        for ty in ty0..=ty1 {
            for tx in tx0..=tx1 {
                let c = map.tile_center(tx, ty);
                if Self::point_in_poly(c.x, c.z, poly) {
                    map.set_tile_node_id(tx, ty, node_index_one_based);
                }
            }
        }
    }

    /// Rebuilds the entire `map.node_id_tilemap` from `self.nodes` (`gamelogic.lua` L936-941).
    pub fn repopulate_node_id_tilemap(&self, map: &mut WorldMap) {
        map.node_id_tilemap.fill(0);
        for (i, node) in self.nodes.iter().enumerate() {
            let one_based = (i + 1) as u16;
            Self::rasterize_node_into_tilemap(map, one_based, &node.poly);
        }
    }

    /// O(1) lookup via `map.node_id_tilemap` with point-in-polygon fallback.
    /// Returns `(one_based_node_index, &TopologyNode)`.
    pub fn find_node_at_point(&self, map: &WorldMap, x: f32, z: f32) -> Option<(usize, &TopologyNode)> {
        let id = map.get_node_id_at_point(x, z) as usize;
        if id > 0 && id <= self.nodes.len() {
            return Some((id, &self.nodes[id - 1]));
        }
        // Fallback: polygon containment scan.
        for (i, node) in self.nodes.iter().enumerate() {
            if Self::point_in_poly(x, z, &node.poly) {
                return Some((i + 1, node));
            }
        }
        None
    }

    pub fn node_at_point_has_tag(&self, map: &WorldMap, x: f32, z: f32, tag: &str) -> bool {
        self.find_node_at_point(map, x, z)
            .map(|(_, node)| node.has_tag(tag))
            .unwrap_or(false)
    }

    pub fn get_topology_id_at_point(&self, map: &WorldMap, x: f32, z: f32) -> Option<&str> {
        let (idx, _) = self.find_node_at_point(map, x, z)?;
        self.ids.get(idx - 1).map(|s| s.as_str())
    }
}
