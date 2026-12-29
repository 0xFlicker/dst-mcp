//! Native DST `RoadManager` spline subdivision + spatial grid for O(1) `IsOnRoad(x, 0, z)`.
//!
//! Supports both DST save road polylines (`weight == 3` cobblestone vs dirt trail, subdivided via
//! Catmull-Rom) and rasterized tile/sub-tile masks (`.npz` `roads_packed`, `DSTCA001` `road_grid`,
//! and `WORLD_TILES.ROAD` tile ID 2).

use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

use crate::error::WorldError;
use crate::tile_groups::world_tiles;
use crate::world_map::WorldMap;

const ROAD_GRID_CELL: f32 = 16.0;
/// Maximum supported world coordinate magnitude for road polylines (covers up to 2048x2048 tiles).
pub const MAX_ROAD_COORD: f32 = 4096.0;
/// Hard ceiling on total subdivided road segments (`F-034`).
pub const MAX_ROAD_SEGMENTS: usize = 65_536;
/// Hard ceiling on total spatial-grid cell insertions across all road segments (`F-034`).
pub const MAX_ROAD_GRID_INSERTS: usize = 250_000;

/// Raw road polyline record from `savedata.map.roads`.
#[derive(Clone, Debug, PartialEq)]
pub struct RoadPolyline {
    /// `3` = cobblestone road; other values (`1`, `2`) = dirt trail.
    pub weight: u8,
    pub control_points: Vec<(f32, f32)>,
}

#[derive(Clone, Copy, Debug)]
struct RoadSegment {
    ax: f32,
    az: f32,
    bx: f32,
    bz: f32,
    half_width_sq: f32,
    is_cobblestone: bool,
}

/// Spatial road query engine mirroring DST's `RoadManager`.
#[derive(Clone, Debug, Default)]
pub struct RoadManager {
    pub polylines: Vec<RoadPolyline>,
    pending_points: Vec<(f32, f32)>,
    segments: Vec<RoadSegment>,
    spatial_grid: FxHashMap<(i32, i32), SmallVec<[u32; 4]>>,
    /// Optional tile-level road bitmask (used when loading `.npz` `roads_packed`).
    tile_mask_w: u32,
    tile_mask_h: u32,
    tile_mask: Vec<u64>,
}

impl RoadManager {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.polylines.clear();
        self.pending_points.clear();
        self.segments.clear();
        self.spatial_grid.clear();
        self.tile_mask_w = 0;
        self.tile_mask_h = 0;
        self.tile_mask.clear();
    }

    /// Mirrors `RoadManager:BeginRoad()`.
    pub fn begin_road(&mut self) {
        self.pending_points.clear();
    }

    /// Mirrors `RoadManager:AddControlPoint(x, z)`.
    /// Rejects non-finite or out-of-range coordinates (`|coord| > MAX_ROAD_COORD`).
    pub fn add_control_point(&mut self, x: f32, z: f32) {
        if !x.is_finite() || !z.is_finite() {
            return;
        }
        if x.abs() > MAX_ROAD_COORD || z.abs() > MAX_ROAD_COORD {
            return;
        }
        self.pending_points.push((x, z));
    }

    /// Mirrors `RoadManager:GenerateVB(...)`: subdivides pending control points into ribbon capsules.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_vb(
        &mut self,
        num_subdivisions: u32,
        min_width: f32,
        max_width: f32,
        min_edge_width: f32,
        max_edge_width: f32,
        _width_jitter_scale: f32,
        is_cobblestone: bool,
    ) {
        if self.pending_points.len() < 2 {
            self.pending_points.clear();
            return;
        }
        let weight = if is_cobblestone { 3 } else { 1 };
        let pts = std::mem::take(&mut self.pending_points);
        self.polylines.push(RoadPolyline {
            weight,
            control_points: pts.clone(),
        });

        let subdivs = num_subdivisions.clamp(1, 16) as usize;
        // Effective ribbon half-width matching DST's `ROAD_PARAMETERS` (`constants.lua`):
        // Cobblestone: MIN_WIDTH=2, MAX_WIDTH=3 + edge 0.5..1.0 -> ~2.0u half-width.
        // Dirt trail: width=0, edge=4*0.5..4*1.0 -> ~1.5u half-width.
        let center_w = 0.5 * (min_width + max_width);
        let edge_w = 0.5 * (min_edge_width + max_edge_width);
        let half_width = (0.5 * center_w + 0.5 * edge_w).max(1.25);
        let half_width_sq = half_width * half_width;

        let n = pts.len();
        let mut prev = pts[0];
        for i in 0..(n - 1) {
            let p0 = pts[i.saturating_sub(1)];
            let p1 = pts[i];
            let p2 = pts[i + 1];
            let p3 = pts[(i + 2).min(n - 1)];
            for s in 1..=subdivs {
                let t = (s as f32) / (subdivs as f32);
                let cur = catmull_rom(p0, p1, p2, p3, t);
                self.segments.push(RoadSegment {
                    ax: prev.0,
                    az: prev.1,
                    bx: cur.0,
                    bz: cur.1,
                    half_width_sq,
                    is_cobblestone,
                });
                prev = cur;
            }
        }
    }

    /// Checked `RoadManager:GenerateQuadTree()` enforcing O(1) per-segment deduplication, checked
    /// insertion budget BEFORE inserting, and atomic commit so exhaustion never publishes a
    /// silently truncated spatial index (`F-034`).
    pub fn try_generate_quad_tree(&mut self) -> Result<(), WorldError> {
        if self.segments.len() > MAX_ROAD_SEGMENTS {
            return Err(WorldError::SaveParse(format!(
                "road segment count {} exceeds budget {MAX_ROAD_SEGMENTS}",
                self.segments.len()
            )));
        }
        let mut new_grid: FxHashMap<(i32, i32), SmallVec<[u32; 4]>> = FxHashMap::default();
        let mut seg_cells: FxHashSet<(i32, i32)> = FxHashSet::default();
        let mut total_inserts = 0usize;

        for (idx, seg) in self.segments.iter().enumerate() {
            if !seg.ax.is_finite()
                || !seg.az.is_finite()
                || !seg.bx.is_finite()
                || !seg.bz.is_finite()
                || !seg.half_width_sq.is_finite()
            {
                return Err(WorldError::SaveParse(format!(
                    "road segment {idx} has non-finite geometry"
                )));
            }
            if seg.ax.abs() > MAX_ROAD_COORD
                || seg.az.abs() > MAX_ROAD_COORD
                || seg.bx.abs() > MAX_ROAD_COORD
                || seg.bz.abs() > MAX_ROAD_COORD
            {
                return Err(WorldError::SaveParse(format!(
                    "road segment {idx} exceeds coordinate ceiling {MAX_ROAD_COORD}"
                )));
            }

            let pad = (seg.half_width_sq.max(0.0).sqrt() + 0.5).min(ROAD_GRID_CELL * 2.0);
            let pad_cells = (pad / ROAD_GRID_CELL).ceil() as i32;
            let len = (seg.bx - seg.ax).hypot(seg.bz - seg.az);
            let steps = ((len / (ROAD_GRID_CELL * 0.5)).ceil() as usize).clamp(1, 2048);

            seg_cells.clear();
            for s in 0..=steps {
                let t = (s as f32) / (steps as f32);
                let sx = seg.ax + (seg.bx - seg.ax) * t;
                let sz = seg.az + (seg.bz - seg.az) * t;
                let ccx = (sx / ROAD_GRID_CELL).floor() as i32;
                let ccz = (sz / ROAD_GRID_CELL).floor() as i32;
                for dz in -pad_cells..=pad_cells {
                    for dx in -pad_cells..=pad_cells {
                        let key = (ccx + dx, ccz + dz);
                        if seg_cells.insert(key) {
                            total_inserts += 1;
                            if total_inserts > MAX_ROAD_GRID_INSERTS {
                                return Err(WorldError::SaveParse(format!(
                                    "road spatial grid insertions exceed budget {MAX_ROAD_GRID_INSERTS}"
                                )));
                            }
                            new_grid.entry(key).or_default().push(idx as u32);
                        }
                    }
                }
            }
        }

        self.spatial_grid = new_grid;
        Ok(())
    }

    /// Mirrors `RoadManager:GenerateQuadTree()`. On budget exhaustion clears the index instead of
    /// publishing a half-truncated map; prefer [`Self::try_generate_quad_tree`] when errors can be surfaced.
    pub fn generate_quad_tree(&mut self) {
        if self.try_generate_quad_tree().is_err() {
            self.spatial_grid.clear();
        }
    }

    /// Checked bulk-load of `savedata.map.roads` polylines enforcing coordinate, segment, and
    /// indexing budgets atomically before replacing `self`'s road state (`F-034`).
    pub fn try_load_polylines(&mut self, roads: &[RoadPolyline]) -> Result<(), WorldError> {
        let mut total_segs = 0usize;
        for (ri, r) in roads.iter().enumerate() {
            for &(x, z) in &r.control_points {
                if !x.is_finite() || !z.is_finite() {
                    return Err(WorldError::SaveParse(format!(
                        "road polyline {ri} contains non-finite control point ({x}, {z})"
                    )));
                }
                if x.abs() > MAX_ROAD_COORD || z.abs() > MAX_ROAD_COORD {
                    return Err(WorldError::SaveParse(format!(
                        "road polyline {ri} control point ({x}, {z}) exceeds MAX_ROAD_COORD ({MAX_ROAD_COORD})"
                    )));
                }
            }
            if r.control_points.len() >= 2 {
                let segs = (r.control_points.len() - 1).saturating_mul(4);
                total_segs = total_segs.saturating_add(segs);
                if total_segs > MAX_ROAD_SEGMENTS {
                    return Err(WorldError::SaveParse(format!(
                        "road polylines require {total_segs} segments > budget {MAX_ROAD_SEGMENTS}"
                    )));
                }
            }
        }

        let mut tmp = RoadManager::new();
        for r in roads {
            tmp.begin_road();
            for &(x, z) in &r.control_points {
                tmp.add_control_point(x, z);
            }
            if r.weight == 3 {
                tmp.generate_vb(4, 2.0, 3.0, 0.5, 1.0, 0.5, true);
            } else {
                tmp.generate_vb(4, 0.0, 0.0, 2.0, 4.0, 0.0, false);
            }
        }
        tmp.try_generate_quad_tree()?;
        self.polylines = tmp.polylines;
        self.segments = tmp.segments;
        self.spatial_grid = tmp.spatial_grid;
        self.pending_points.clear();
        Ok(())
    }

    /// Bulk-loads parsed `savedata.map.roads` polylines using standard DST `ROAD_PARAMETERS`.
    /// Prefer [`Self::try_load_polylines`] for untrusted inputs.
    pub fn load_polylines(&mut self, roads: &[RoadPolyline]) {
        let _ = self.try_load_polylines(roads);
    }

    /// Seeds a rasterized per-tile road bitmask (from `.npz` `roads_packed`).
    pub fn set_tile_road_mask(&mut self, width: u32, height: u32, road_tiles: &[u8]) {
        let n = (width as usize) * (height as usize);
        let words = n.div_ceil(64);
        self.tile_mask_w = width;
        self.tile_mask_h = height;
        self.tile_mask.clear();
        self.tile_mask.resize(words, 0);
        for (idx, &v) in road_tiles.iter().take(n).enumerate() {
            if v != 0 {
                self.tile_mask[idx >> 6] |= 1u64 << (idx & 63);
            }
        }
    }

    /// Mirrors `RoadManager:IsOnRoad(x, 0, z)` (also checks `WORLD_TILES.ROAD` & `DSTCA001` road grid).
    ///
    /// When a fine-grained [`SubtileArenaMask`] covers `(x, z)`, its subtile road bit is
    /// authoritative and never falls through to the coarser 4x4 terrain tile.
    pub fn is_on_road(&self, map: &WorldMap, x: f32, z: f32) -> bool {
        if let Some(mask) = &map.subtile_override {
            if mask.contains(x, z) {
                return mask.is_on_road(x, z);
            }
        }
        if map.get_tile_at_point(x, z) == world_tiles::ROAD {
            return true;
        }
        if !self.tile_mask.is_empty()
            && self.tile_mask_w == map.width
            && self.tile_mask_h == map.height
        {
            let (tx, ty) = map.point_to_tile_xy(x, z);
            if let Some(idx) = map.tile_index(tx, ty) {
                if ((self.tile_mask[idx >> 6] >> (idx & 63)) & 1) != 0 {
                    return true;
                }
            }
        }
        self.is_on_spline_road(x, z)
    }

    /// Pure spline-ribbon query (for direct `RoadManager:IsOnRoad` calls without a `WorldMap`).
    pub fn is_on_spline_road(&self, x: f32, z: f32) -> bool {
        if self.segments.is_empty() {
            return false;
        }
        let cx = (x / ROAD_GRID_CELL).floor() as i32;
        let cz = (z / ROAD_GRID_CELL).floor() as i32;
        let Some(bucket) = self.spatial_grid.get(&(cx, cz)) else {
            return false;
        };
        for &seg_idx in bucket {
            let seg = self.segments[seg_idx as usize];
            if point_to_segment_dist_sq(x, z, seg.ax, seg.az, seg.bx, seg.bz) <= seg.half_width_sq {
                return true;
            }
        }
        false
    }

    /// Returns `true` if `(x, z)` lies specifically on a cobblestone (`weight == 3`) spline road.
    pub fn is_on_cobblestone_road(&self, x: f32, z: f32) -> bool {
        if self.segments.is_empty() {
            return false;
        }
        let cx = (x / ROAD_GRID_CELL).floor() as i32;
        let cz = (z / ROAD_GRID_CELL).floor() as i32;
        let Some(bucket) = self.spatial_grid.get(&(cx, cz)) else {
            return false;
        };
        for &seg_idx in bucket {
            let seg = self.segments[seg_idx as usize];
            if seg.is_cobblestone
                && point_to_segment_dist_sq(x, z, seg.ax, seg.az, seg.bx, seg.bz) <= seg.half_width_sq
            {
                return true;
            }
        }
        false
    }

    pub fn segment_count(&self) -> usize {
        self.segments.len()
    }
}

#[inline]
fn catmull_rom(
    p0: (f32, f32),
    p1: (f32, f32),
    p2: (f32, f32),
    p3: (f32, f32),
    t: f32,
) -> (f32, f32) {
    let t2 = t * t;
    let t3 = t2 * t;
    let x = 0.5
        * ((2.0 * p1.0)
            + (-p0.0 + p2.0) * t
            + (2.0 * p0.0 - 5.0 * p1.0 + 4.0 * p2.0 - p3.0) * t2
            + (-p0.0 + 3.0 * p1.0 - 3.0 * p2.0 + p3.0) * t3);
    let z = 0.5
        * ((2.0 * p1.1)
            + (-p0.1 + p2.1) * t
            + (2.0 * p0.1 - 5.0 * p1.1 + 4.0 * p2.1 - p3.1) * t2
            + (-p0.1 + 3.0 * p1.1 - 3.0 * p2.1 + p3.1) * t3);
    (x, z)
}

#[inline]
fn point_to_segment_dist_sq(px: f32, pz: f32, ax: f32, az: f32, bx: f32, bz: f32) -> f32 {
    let abx = bx - ax;
    let abz = bz - az;
    let len_sq = abx * abx + abz * abz;
    if len_sq <= 1e-10 {
        let dx = px - ax;
        let dz = pz - az;
        return dx * dx + dz * dz;
    }
    let t = (((px - ax) * abx + (pz - az) * abz) / len_sq).clamp(0.0, 1.0);
    let cx = ax + t * abx;
    let cz = az + t * abz;
    let dx = px - cx;
    let dz = pz - cz;
    dx * dx + dz * dz
}
