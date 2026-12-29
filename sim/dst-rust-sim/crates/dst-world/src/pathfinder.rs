//! Native DST 1.0-unit `Pathfinder` wall grid, supercover `IsClear`, and deterministic octile A*.
//!
//! Verified on live build `768999` (`LIVE_DST_MEASUREMENTS.md` §5.5):
//! - Pathfinder cell size is exact **`1.0 u`** (`4 x 4` cells per `4 x 4` terrain tile).
//! - On a `426 x 426` world, `(0, 0) -> (854, 854)`, `(0.5, 0) -> (854, 854)`,
//!   `(1.0, 0) -> (855, 854)`, `(4.0, 0) -> (858, 854)`, `(-0.01, 0) -> (853, 854)`.
//! - General exact formula for any `(W, H)`:
//!   `px = floor(x + 2.0 * W + 2.0)`, `py = floor(z + 2.0 * H + 2.0)` so tile `(tx, ty)` covers
//!   exact pathfinder cells `[4*tx .. 4*tx+4) x [4*ty .. 4*ty+4)`.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use dst_core::Vec3;
use rustc_hash::{FxHashMap, FxHashSet};
use slab::Slab;

use crate::ground_creep::GroundCreep;
use crate::world_map::WorldMap;

pub const STATUS_CALCULATING: u8 = 0;
pub const STATUS_FOUNDPATH: u8 = 1;
pub const STATUS_NOPATH: u8 = 2;

const MAX_ASTAR_EXPANSIONS: usize = 32_768;
const ASTAR_ORTHO_COST: i64 = 1000;
const ASTAR_DIAG_COST: i64 = 1414;
const ASTAR_CREEP_PENALTY: i64 = 1500;

/// All 7 DST `pathcaps` flags extracted across all 4,118 scripts (`PHYSICS_AND_SPATIAL.md` §6.2).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PathCaps {
    pub ignore_walls: bool,
    pub ignore_creep: bool,
    pub allow_ocean: bool,
    pub ignore_land: bool,
    pub ignore_bridges: bool,
    pub player: bool,
    pub allow_platform_hopping: bool,
}

#[derive(Clone, Debug)]
struct SearchRecord {
    status: u8,
    remaining_delay_ticks: u32,
    steps: Vec<Vec3>,
}

#[derive(Clone, Copy, Debug)]
struct OpenNode {
    f_cost: i64,
    h_cost: i64,
    cell: (i32, i32),
}

impl PartialEq for OpenNode {
    fn eq(&self, other: &Self) -> bool {
        self.f_cost == other.f_cost && self.h_cost == other.h_cost && self.cell == other.cell
    }
}
impl Eq for OpenNode {}

impl Ord for OpenNode {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap via reversed comparison; deterministic tie-break on (f, h, py, px).
        other
            .f_cost
            .cmp(&self.f_cost)
            .then_with(|| other.h_cost.cmp(&self.h_cost))
            .then_with(|| other.cell.1.cmp(&self.cell.1))
            .then_with(|| other.cell.0.cmp(&self.cell.0))
    }
}

impl PartialOrd for OpenNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Native DST `Pathfinder` subsystem backed by a refcounted 1.0u wall grid + deterministic octile A*.
#[derive(Clone, Debug)]
pub struct Pathfinder {
    width_tiles: u32,
    height_tiles: u32,
    walls: FxHashMap<(i32, i32), u16>,
    static_hoppable_platforms: FxHashSet<(i32, i32)>,
    searches: Slab<SearchRecord>,
    /// Optional delay ticks before a search switches from `STATUS_CALCULATING` to final status.
    pub completion_delay_ticks: u32,
}

impl Default for Pathfinder {
    fn default() -> Self {
        Self::new(0, 0)
    }
}

impl Pathfinder {
    pub fn new(width_tiles: u32, height_tiles: u32) -> Self {
        Self {
            width_tiles,
            height_tiles,
            walls: FxHashMap::default(),
            static_hoppable_platforms: FxHashSet::default(),
            searches: Slab::new(),
            completion_delay_ticks: 0,
        }
    }

    pub fn set_map_size(&mut self, width_tiles: u32, height_tiles: u32) {
        self.width_tiles = width_tiles;
        self.height_tiles = height_tiles;
    }

    /// Exact live `Pathfinder:GetPathTileIndexFromPoint(x, 0, z)` (`#17` §5.5).
    #[inline]
    pub fn path_tile_index(&self, x: f32, z: f32) -> (i32, i32) {
        let ox = (self.width_tiles as f32) * 2.0 + 2.0;
        let oz = (self.height_tiles as f32) * 2.0 + 2.0;
        ((x + ox).floor() as i32, (z + oz).floor() as i32)
    }

    /// World-space center `(wx, 0, wz)` of a 1.0u pathfinder cell `(px, py)`.
    #[inline]
    pub fn cell_center_world(&self, px: i32, py: i32) -> Vec3 {
        let ox = (self.width_tiles as f32) * 2.0 + 2.0;
        let oz = (self.height_tiles as f32) * 2.0 + 2.0;
        Vec3::new((px as f32) + 0.5 - ox, 0.0, (py as f32) + 0.5 - oz)
    }

    pub fn add_wall(&mut self, x: f32, z: f32) {
        let cell = self.path_tile_index(x, z);
        let entry = self.walls.entry(cell).or_insert(0);
        *entry = entry.saturating_add(1);
    }

    pub fn remove_wall(&mut self, x: f32, z: f32) {
        let cell = self.path_tile_index(x, z);
        if let Some(count) = self.walls.get_mut(&cell) {
            if *count <= 1 {
                self.walls.remove(&cell);
            } else {
                *count -= 1;
            }
        }
    }

    #[inline]
    pub fn has_wall(&self, x: f32, z: f32) -> bool {
        let cell = self.path_tile_index(x, z);
        self.walls.contains_key(&cell)
    }

    #[inline]
    pub fn has_wall_cell(&self, cell: (i32, i32)) -> bool {
        self.walls.contains_key(&cell)
    }

    pub fn add_static_hoppable_platform(&mut self, x: f32, z: f32) {
        let cell = self.path_tile_index(x, z);
        self.static_hoppable_platforms.insert(cell);
    }

    pub fn remove_static_hoppable_platform(&mut self, x: f32, z: f32) {
        let cell = self.path_tile_index(x, z);
        self.static_hoppable_platforms.remove(&cell);
    }

    pub fn has_static_hoppable_platform(&self, x: f32, z: f32) -> bool {
        let cell = self.path_tile_index(x, z);
        self.static_hoppable_platforms.contains(&cell)
    }

    /// Evaluates whether 1.0u cell `(px, py)` is traversable under `caps`.
    pub fn is_cell_passable(
        &self,
        map: &WorldMap,
        _creep: &GroundCreep,
        cell: (i32, i32),
        caps: PathCaps,
    ) -> bool {
        if !caps.ignore_walls && self.walls.contains_key(&cell) {
            return false;
        }
        if caps.allow_platform_hopping && self.static_hoppable_platforms.contains(&cell) {
            return true;
        }

        let pos = self.cell_center_world(cell.0, cell.1);
        if let Some(mask) = &map.subtile_override {
            return mask.is_passable(pos.x, pos.z);
        }

        let tile = map.get_tile_at_point(pos.x, pos.z);
        if map.tile_groups.is_invalid_tile(tile) || map.tile_groups.is_impassable_tile(tile) {
            // Check coastline visual overhang for land-capable actors.
            if !caps.ignore_land && map.is_visual_ground_at_point(pos.x, 0.0, pos.z) {
                return true;
            }
            return false;
        }

        // Temporary bridge/dock filter (`ignore_bridges`): dynamic MONKEY_DOCK / ROPE_BRIDGE / CHARLIE_VINE.
        if caps.ignore_bridges && is_temporary_bridge_tile(tile) {
            return false;
        }

        let is_land = map.tile_groups.is_land_tile(tile);
        let is_ocean = map.tile_groups.is_ocean_tile(tile);

        if is_land && !caps.ignore_land {
            return true;
        }
        if is_ocean && caps.allow_ocean {
            return true;
        }
        if !caps.ignore_land && map.is_visual_ground_at_point(pos.x, 0.0, pos.z) {
            return true;
        }
        false
    }

    /// Supercover 2D grid line-of-sight check (`Pathfinder:IsClear`).
    ///
    /// Touches every 1.0u cell crossed by segment `a -> b` (including both adjacent cells when
    /// crossing a grid corner) so `IsClear` never leaks diagonally between two corner-adjacent walls.
    pub fn is_clear(
        &self,
        map: &WorldMap,
        creep: &GroundCreep,
        a: Vec3,
        b: Vec3,
        caps: PathCaps,
    ) -> bool {
        self.supercover_segment_cost(map, creep, a, b, caps).is_some()
    }

    /// Evaluates supercover line-of-sight passability AND exact traversal cost (including creep
    /// penalty when `!caps.ignore_creep`) for segment `a -> b`. Returns `None` if blocked.
    fn supercover_segment_cost(
        &self,
        map: &WorldMap,
        creep: &GroundCreep,
        a: Vec3,
        b: Vec3,
        caps: PathCaps,
    ) -> Option<(i64, bool)> {
        let ox = (self.width_tiles as f32) * 2.0 + 2.0;
        let oz = (self.height_tiles as f32) * 2.0 + 2.0;

        let x0 = a.x + ox;
        let y0 = a.z + oz;
        let x1 = b.x + ox;
        let y1 = b.z + oz;

        let mut cx = x0.floor() as i32;
        let mut cy = y0.floor() as i32;
        let end_x = x1.floor() as i32;
        let end_y = y1.floor() as i32;

        if !self.is_cell_passable(map, creep, (cx, cy), caps) {
            return None;
        }
        let mut total_cost = 0i64;
        let mut touched_creep = false;
        if cx == end_x && cy == end_y {
            return Some((0, false));
        }

        let dx = x1 - x0;
        let dy = y1 - y0;
        let step_x: i32 = if dx > 0.0 { 1 } else if dx < 0.0 { -1 } else { 0 };
        let step_y: i32 = if dy > 0.0 { 1 } else if dy < 0.0 { -1 } else { 0 };

        let t_delta_x = if step_x != 0 { (1.0 / dx).abs() } else { f32::INFINITY };
        let t_delta_y = if step_y != 0 { (1.0 / dy).abs() } else { f32::INFINITY };

        let mut t_max_x = if step_x > 0 {
            ((cx as f32 + 1.0) - x0) * t_delta_x
        } else if step_x < 0 {
            (x0 - (cx as f32)) * t_delta_x
        } else {
            f32::INFINITY
        };
        let mut t_max_y = if step_y > 0 {
            ((cy as f32 + 1.0) - y0) * t_delta_y
        } else if step_y < 0 {
            (y0 - (cy as f32)) * t_delta_y
        } else {
            f32::INFINITY
        };

        let max_steps = ((end_x - cx).abs() + (end_y - cy).abs() + 4) as usize;
        for _ in 0..max_steps {
            if cx == end_x && cy == end_y {
                return Some((total_cost, touched_creep));
            }
            let diff = t_max_x - t_max_y;
            let step_cost = if diff.abs() <= 1e-6 {
                // Exact corner crossing: supercover checks both orthogonal neighbors before diagonal.
                if !self.is_cell_passable(map, creep, (cx + step_x, cy), caps)
                    || !self.is_cell_passable(map, creep, (cx, cy + step_y), caps)
                {
                    return None;
                }
                cx += step_x;
                cy += step_y;
                t_max_x += t_delta_x;
                t_max_y += t_delta_y;
                ASTAR_DIAG_COST
            } else if t_max_x < t_max_y {
                cx += step_x;
                t_max_x += t_delta_x;
                ASTAR_ORTHO_COST
            } else {
                cy += step_y;
                t_max_y += t_delta_y;
                ASTAR_ORTHO_COST
            };
            if !self.is_cell_passable(map, creep, (cx, cy), caps) {
                return None;
            }
            let mut extra = 0i64;
            if !caps.ignore_creep {
                let wp = self.cell_center_world(cx, cy);
                if creep.on_creep(map, wp.x, wp.z) {
                    extra = ASTAR_CREEP_PENALTY;
                    touched_creep = true;
                }
            }
            total_cost = total_cost.saturating_add(step_cost + extra);
        }
        Some((total_cost, touched_creep))
    }

    /// Submits a deterministic 8-connected octile A* search (`Pathfinder:SubmitSearch`).
    pub fn submit_search(
        &mut self,
        map: &WorldMap,
        creep: &GroundCreep,
        a: Vec3,
        b: Vec3,
        caps: PathCaps,
    ) -> u32 {
        let start = self.path_tile_index(a.x, a.z);
        let goal = self.path_tile_index(b.x, b.z);

        // Take direct shortcut only when clear AND creep-free (or ignore_creep is enabled);
        // otherwise let octile A* evaluate whether a creep-avoiding detour is cheaper.
        let can_direct = if start == goal {
            true
        } else if let Some((_, touched_creep)) = self.supercover_segment_cost(map, creep, a, b, caps) {
            caps.ignore_creep || !touched_creep
        } else {
            false
        };

        let steps = if can_direct {
            Some(vec![a, b])
        } else {
            self.run_astar(map, creep, start, goal, a, b, caps)
        };

        let record = match steps {
            Some(path) => SearchRecord {
                status: STATUS_FOUNDPATH,
                remaining_delay_ticks: self.completion_delay_ticks,
                steps: path,
            },
            None => SearchRecord {
                status: STATUS_NOPATH,
                remaining_delay_ticks: self.completion_delay_ticks,
                steps: Vec::new(),
            },
        };
        self.searches.insert(record) as u32
    }

    /// Advances optional async search completion timers by 1 tick.
    pub fn step_tick(&mut self) {
        for (_, rec) in self.searches.iter_mut() {
            if rec.remaining_delay_ticks > 0 {
                rec.remaining_delay_ticks -= 1;
            }
        }
    }

    /// Mirrors `Pathfinder:GetSearchStatus(handle)` (`0=CALCULATING, 1=FOUNDPATH, 2=NOPATH`).
    pub fn status(&self, handle: u32) -> u8 {
        match self.searches.get(handle as usize) {
            Some(rec) if rec.remaining_delay_ticks > 0 => STATUS_CALCULATING,
            Some(rec) => rec.status,
            None => STATUS_NOPATH,
        }
    }

    /// Mirrors `Pathfinder:GetSearchResult(handle)`.
    pub fn result(&self, handle: u32) -> Option<&[Vec3]> {
        let rec = self.searches.get(handle as usize)?;
        if rec.remaining_delay_ticks > 0 || rec.status != STATUS_FOUNDPATH {
            return None;
        }
        Some(&rec.steps)
    }

    /// Mirrors `Pathfinder:KillSearch(handle)`.
    pub fn kill_search(&mut self, handle: u32) {
        self.searches.try_remove(handle as usize);
    }

    #[allow(clippy::too_many_arguments)]
    fn run_astar(
        &self,
        map: &WorldMap,
        creep: &GroundCreep,
        start: (i32, i32),
        goal: (i32, i32),
        start_world: Vec3,
        goal_world: Vec3,
        caps: PathCaps,
    ) -> Option<Vec<Vec3>> {
        if !self.is_cell_passable(map, creep, goal, caps) {
            return None;
        }

        // Fixed-point costs: orthogonal = 1000, diagonal = 1414, creep penalty = +1500.
        const ORTHO: i64 = ASTAR_ORTHO_COST;
        const DIAG: i64 = ASTAR_DIAG_COST;
        const CREEP_PENALTY: i64 = ASTAR_CREEP_PENALTY;

        let heuristic = |c: (i32, i32)| -> i64 {
            let dx = (c.0 - goal.0).abs() as i64;
            let dy = (c.1 - goal.1).abs() as i64;
            let (lo, hi) = if dx < dy { (dx, dy) } else { (dy, dx) };
            lo * DIAG + (hi - lo) * ORTHO
        };

        let mut open = BinaryHeap::new();
        let mut g_score: FxHashMap<(i32, i32), i64> = FxHashMap::default();
        let mut came_from: FxHashMap<(i32, i32), (i32, i32)> = FxHashMap::default();
        let mut closed: FxHashSet<(i32, i32)> = FxHashSet::default();

        let h0 = heuristic(start);
        g_score.insert(start, 0);
        open.push(OpenNode {
            f_cost: h0,
            h_cost: h0,
            cell: start,
        });

        const DIRS: [(i32, i32, i64); 8] = [
            (1, 0, ORTHO),
            (-1, 0, ORTHO),
            (0, 1, ORTHO),
            (0, -1, ORTHO),
            (1, 1, DIAG),
            (1, -1, DIAG),
            (-1, 1, DIAG),
            (-1, -1, DIAG),
        ];

        let mut expansions = 0usize;
        while let Some(cur) = open.pop() {
            if cur.cell == goal {
                let mut cells = Vec::new();
                let mut node = goal;
                cells.push(node);
                while let Some(&prev) = came_from.get(&node) {
                    cells.push(prev);
                    node = prev;
                }
                cells.reverse();

                // Convert to world coordinates with exact start/goal endpoints and string-pull smoothing.
                let mut raw_pts = Vec::with_capacity(cells.len());
                for (i, &c) in cells.iter().enumerate() {
                    if i == 0 {
                        raw_pts.push(start_world);
                    } else if i + 1 == cells.len() {
                        raw_pts.push(goal_world);
                    } else {
                        raw_pts.push(self.cell_center_world(c.0, c.1));
                    }
                }
                return Some(self.smooth_path(map, creep, &raw_pts, caps));
            }

            if !closed.insert(cur.cell) {
                continue;
            }
            expansions += 1;
            if expansions > MAX_ASTAR_EXPANSIONS {
                return None;
            }

            let cur_g = g_score[&cur.cell];
            for &(dx, dy, step_cost) in &DIRS {
                let next = (cur.cell.0 + dx, cur.cell.1 + dy);
                if closed.contains(&next) {
                    continue;
                }
                if !self.is_cell_passable(map, creep, next, caps) {
                    continue;
                }
                // Prevent corner-cutting around walls/impassable tiles on diagonal steps.
                if dx != 0
                    && dy != 0
                    && (!self.is_cell_passable(map, creep, (cur.cell.0 + dx, cur.cell.1), caps)
                        || !self.is_cell_passable(map, creep, (cur.cell.0, cur.cell.1 + dy), caps))
                {
                    continue;
                }

                let mut extra = 0i64;
                if !caps.ignore_creep {
                    let wp = self.cell_center_world(next.0, next.1);
                    if creep.on_creep(map, wp.x, wp.z) {
                        extra = CREEP_PENALTY;
                    }
                }

                let tentative_g = cur_g + step_cost + extra;
                if tentative_g < *g_score.get(&next).unwrap_or(&i64::MAX) {
                    g_score.insert(next, tentative_g);
                    came_from.insert(next, cur.cell);
                    let h = heuristic(next);
                    open.push(OpenNode {
                        f_cost: tentative_g + h,
                        h_cost: h,
                        cell: next,
                    });
                }
            }
        }

        None
    }

    fn smooth_path(
        &self,
        map: &WorldMap,
        creep: &GroundCreep,
        raw: &[Vec3],
        caps: PathCaps,
    ) -> Vec<Vec3> {
        if raw.len() <= 2 {
            return raw.to_vec();
        }
        // Prefix cumulative traversal cost along the A* path so smoothing never replaces a cheaper
        // creep-avoiding detour with a straight shortcut through high-cost spider creep.
        let mut prefix_cost = Vec::with_capacity(raw.len());
        prefix_cost.push(0i64);
        for pair in raw.windows(2) {
            let step_c = self
                .supercover_segment_cost(map, creep, pair[0], pair[1], caps)
                .map(|(c, _)| c)
                .unwrap_or(ASTAR_ORTHO_COST);
            let prev = *prefix_cost.last().unwrap_or(&0);
            prefix_cost.push(prev.saturating_add(step_c));
        }

        let mut out = Vec::with_capacity(raw.len());
        let mut anchor = 0usize;
        out.push(raw[0]);
        while anchor + 1 < raw.len() {
            let mut farthest = anchor + 1;
            let mut probe = raw.len() - 1;
            while probe > anchor + 1 {
                if let Some((shortcut_cost, touched_creep)) =
                    self.supercover_segment_cost(map, creep, raw[anchor], raw[probe], caps)
                {
                    let subpath_cost = prefix_cost[probe].saturating_sub(prefix_cost[anchor]);
                    if caps.ignore_creep || !touched_creep || shortcut_cost <= subpath_cost {
                        farthest = probe;
                        break;
                    }
                }
                probe -= 1;
            }
            out.push(raw[farthest]);
            anchor = farthest;
        }
        out
    }
}

#[inline]
fn is_temporary_bridge_tile(tile: u16) -> bool {
    // MONKEY_DOCK=257 (and nearby dynamic temporary bridge tiles when mapped dynamically).
    matches!(tile, 257)
}
