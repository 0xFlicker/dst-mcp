//! Native DST `WorldMap` terrain grid, coordinate transforms, `+1.0u` coastline overhang,
//! tile-edge collision walls, `DSTCA001` sub-tile arena masks, and Caves `VirtualRoomSet`s.

use std::collections::{HashMap, VecDeque};

use crc32fast::Hasher as Crc32Hasher;
use dst_core::{klei_hash, TileWallSegment, Vec3, COAST_OVERHANG_WORLD, HALF_TILE_SCALE, TILE_SCALE};

use crate::error::WorldError;
use crate::save_codec;
use crate::tile_groups::{world_tiles, TileGroupManager};

/// Exact 1.0u-resolution bitgrid overlay for `DSTCA001` combat arenas (`64x64u` centered at origin).
#[derive(Clone, Debug, PartialEq)]
pub struct SubtileArenaMask {
    pub origin_x: f32,
    pub origin_z: f32,
    pub grid_res: f32,
    pub dim: usize,
    pub passable_grid: [u64; 64],
    pub road_grid: [u64; 64],
    pub web_grid: [u64; 64],
}

impl SubtileArenaMask {
    #[inline]
    fn cell_indices(&self, x: f32, z: f32) -> Option<(usize, usize)> {
        let ix = (x - self.origin_x) / self.grid_res;
        let iz = (z - self.origin_z) / self.grid_res;
        let range = 0.0..self.dim.min(64) as f32;
        if range.contains(&ix) && range.contains(&iz) {
            Some((ix as usize, iz as usize))
        } else {
            None
        }
    }

    #[inline]
    pub fn contains(&self, x: f32, z: f32) -> bool {
        self.cell_indices(x, z).is_some()
    }

    #[inline]
    pub fn is_passable(&self, x: f32, z: f32) -> bool {
        let Some((ix, iz)) = self.cell_indices(x, z) else {
            return false;
        };
        ((self.passable_grid[iz] >> ix) & 1) != 0
    }

    #[inline]
    pub(crate) fn road_at(&self, x: f32, z: f32) -> Option<bool> {
        let (ix, iz) = self.cell_indices(x, z)?;
        Some(((self.road_grid[iz] >> ix) & 1) != 0)
    }

    #[inline]
    pub fn is_on_road(&self, x: f32, z: f32) -> bool {
        self.road_at(x, z).unwrap_or(false)
    }

    #[inline]
    pub fn is_on_web(&self, x: f32, z: f32) -> bool {
        let Some((ix, iz)) = self.cell_indices(x, z) else {
            return false;
        };
        ((self.web_grid[iz] >> ix) & 1) != 0
    }
}

/// Caves Atrium / Vault virtual room region metadata (`Map:*VirtualRoomSet*`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VirtualRoomSet {
    pub name: String,
    pub hash: u32,
    pub origin_tx: i32,
    pub origin_ty: i32,
    pub width: i32,
    pub height: i32,
    pub mask: Vec<u8>,
    pub is_in_lobby: bool,
    pub teleport_in_lobby_prohibited: bool,
    pub teleport_out_prohibited: bool,
}

impl VirtualRoomSet {
    pub fn new(name: impl Into<String>) -> Self {
        let name = name.into();
        let hash = klei_hash(&name);
        Self {
            name,
            hash,
            origin_tx: 0,
            origin_ty: 0,
            width: 0,
            height: 0,
            mask: Vec::new(),
            is_in_lobby: false,
            teleport_in_lobby_prohibited: false,
            teleport_out_prohibited: false,
        }
    }

    pub fn contains_tile(&self, tx: i32, ty: i32) -> bool {
        let lx = tx - self.origin_tx;
        let ly = ty - self.origin_ty;
        if lx < 0 || ly < 0 || lx >= self.width || ly >= self.height {
            return false;
        }
        if self.mask.is_empty() {
            return true;
        }
        let idx = (ly * self.width + lx) as usize;
        self.mask.get(idx).copied().unwrap_or(0) != 0
    }
}

/// Native `Map` state backing the ~25 C++ `MapLuaProxy` primitives (while Lua `components/map.lua`
/// supplies all 110 higher-level methods on `_G.Map`).
#[derive(Clone, Debug)]
pub struct WorldMap {
    pub width: u32,
    pub height: u32,
    pub tiles: Vec<u16>,
    pub tiledata: Vec<u16>,
    pub nav: Vec<u16>,
    pub node_id_tilemap: Vec<u16>,
    pub tile_groups: TileGroupManager,
    /// Optional 1.0u sub-tile passability override for `DSTCA001` arenas.
    pub subtile_override: Option<SubtileArenaMask>,
    pub virtual_rooms: Vec<VirtualRoomSet>,
    pub visited_tiles: Vec<u64>,
    pub instant_physics_rebuild: bool,
    pub physics_wall_distance: f32,
}

/// Hard safety ceiling on single map axis & cell count (supports up to 1024x1024 = 1,048,576 tiles;
/// real DST worlds are 425x425..512x512).
pub const MAX_WORLD_MAP_DIM: u32 = 1024;
pub const MAX_WORLD_MAP_CELLS: usize = 1024 * 1024;

/// Validates map dimensions against per-axis (`1..=MAX_WORLD_MAP_DIM`) and total cell count
/// (`<= MAX_WORLD_MAP_CELLS`) ceilings, returning the checked cell count (`F-031`, `F-057`, `F-058`).
pub fn validate_map_dimensions(width: u32, height: u32) -> Result<usize, WorldError> {
    if width == 0 || height == 0 || width > MAX_WORLD_MAP_DIM || height > MAX_WORLD_MAP_DIM {
        return Err(WorldError::SaveParse(format!(
            "unsupported map dimensions {width}x{height} (must be 1..={MAX_WORLD_MAP_DIM})"
        )));
    }
    (width as usize)
        .checked_mul(height as usize)
        .filter(|&c| c <= MAX_WORLD_MAP_CELLS)
        .ok_or_else(|| {
            WorldError::SaveParse(format!(
                "map cell count overflow/exceeds budget ({width}x{height} > {MAX_WORLD_MAP_CELLS})"
            ))
        })
}

fn try_vec_filled<T: Copy>(n: usize, val: T) -> Result<Vec<T>, WorldError> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|e| WorldError::SaveParse(format!("failed allocating map buffer ({n} elems): {e}")))?;
    v.resize(n, val);
    Ok(v)
}

impl WorldMap {
    /// Checked constructor rejecting zero, oversized, or overflowing dimensions before allocation.
    pub fn try_new(width: u32, height: u32, default_tile: u16) -> Result<Self, WorldError> {
        let n = validate_map_dimensions(width, height)?;
        let bit_words = n.div_ceil(64);
        Ok(Self {
            width,
            height,
            tiles: try_vec_filled(n, default_tile)?,
            tiledata: try_vec_filled(n, 0)?,
            nav: try_vec_filled(n, 0x7FFF)?,
            node_id_tilemap: try_vec_filled(n, 0)?,
            tile_groups: TileGroupManager::with_vanilla_defaults(),
            subtile_override: None,
            virtual_rooms: Vec::new(),
            visited_tiles: try_vec_filled(bit_words, 0)?,
            instant_physics_rebuild: false,
            physics_wall_distance: 0.0,
        })
    }

    /// Allocates a `width x height` map filled with `default_tile` and vanilla `TileGroupManager`.
    /// Enforces the exact same per-axis and total-cell ceilings as [`Self::try_new`].
    pub fn new(width: u32, height: u32, default_tile: u16) -> Self {
        Self::try_new(width, height, default_tile)
            .expect("WorldMap::new dimensions violate MAX_WORLD_MAP_DIM/MAX_WORLD_MAP_CELLS")
    }

    /// Checked resize enforcing per-axis (`1..=MAX_WORLD_MAP_DIM`) and total-cell ceilings BEFORE
    /// mutating any buffer so rejected resizes leave `self` completely unchanged (`F-057`).
    pub fn try_set_size(&mut self, width: u32, height: u32) -> Result<(), WorldError> {
        let n = validate_map_dimensions(width, height)?;
        let bit_words = n.div_ceil(64);
        let tiles = try_vec_filled(n, world_tiles::IMPASSABLE)?;
        let tiledata = try_vec_filled(n, 0)?;
        let nav = try_vec_filled(n, 0x7FFF)?;
        let node_id_tilemap = try_vec_filled(n, 0)?;
        let visited_tiles = try_vec_filled(bit_words, 0)?;
        self.width = width;
        self.height = height;
        self.tiles = tiles;
        self.tiledata = tiledata;
        self.nav = nav;
        self.node_id_tilemap = node_id_tilemap;
        self.visited_tiles = visited_tiles;
        Ok(())
    }

    pub fn set_size(&mut self, width: u32, height: u32) {
        let _ = self.try_set_size(width, height);
    }

    #[inline]
    pub fn get_size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    #[inline]
    pub fn get_world_size(&self) -> (f32, f32) {
        (self.width as f32 * TILE_SCALE, self.height as f32 * TILE_SCALE)
    }

    /// Deterministic CRC32 fingerprint of the current `tiles` grid (for replay/determinism checks).
    pub fn tile_checksum(&self) -> u32 {
        let mut h = Crc32Hasher::new();
        h.update(&self.width.to_le_bytes());
        h.update(&self.height.to_le_bytes());
        for &t in &self.tiles {
            h.update(&t.to_le_bytes());
        }
        h.finalize()
    }

    // --- Native Map:*StringEncode / Set*FromString serialization wrappers ---

    pub fn set_from_string(&mut self, b64: &str) -> Result<(), WorldError> {
        self.tiles = save_codec::decode_vrsn_u16_grid(b64, self.width as usize, self.height as usize)?;
        Ok(())
    }

    pub fn set_from_string_legacy(&mut self, b64: &str) -> Result<(), WorldError> {
        self.tiles = save_codec::decode_vrsn_legacy_u8_grid(b64, self.width as usize, self.height as usize)?;
        Ok(())
    }

    pub fn get_string_encode(&self) -> String {
        save_codec::encode_vrsn_u16_grid(&self.tiles)
    }

    pub fn set_map_data_from_string(&mut self, b64: &str) -> Result<(), WorldError> {
        self.tiledata = save_codec::decode_vrsn_u16_grid(b64, self.width as usize, self.height as usize)?;
        Ok(())
    }

    pub fn get_data_string_encode(&self) -> String {
        save_codec::encode_vrsn_u16_grid(&self.tiledata)
    }

    pub fn set_nav_size(&mut self, width: u32, height: u32) {
        self.nav.resize((width as usize) * (height as usize), 0x7FFF);
    }

    pub fn set_nav_from_string(&mut self, b64: &str) -> Result<(), WorldError> {
        self.nav = save_codec::decode_vrsn_u16_grid(b64, self.width as usize, self.height as usize)?;
        Ok(())
    }

    pub fn get_nav_string_encode(&self) -> String {
        save_codec::encode_vrsn_u16_grid(&self.nav)
    }

    pub fn set_node_id_tile_map_from_string(&mut self, b64: &str) -> Result<(), WorldError> {
        self.node_id_tilemap =
            save_codec::decode_vrsn_u16_grid(b64, self.width as usize, self.height as usize)?;
        Ok(())
    }

    pub fn get_node_id_tile_map_string_encode(&self) -> String {
        save_codec::encode_vrsn_u16_grid(&self.node_id_tilemap)
    }

    /// Mirrors `Map:IsNotValidGroundAtPoint(x, y, z)`.
    #[inline]
    pub fn is_not_valid_ground_at_point(&self, x: f32, y: f32, z: f32) -> bool {
        !self.is_above_ground_at_point(x, y, z, false) && !self.is_visual_ground_at_point(x, y, z)
    }

    #[inline]
    pub fn tile_index(&self, tx: i32, ty: i32) -> Option<usize> {
        if tx < 0 || ty < 0 || (tx as u32) >= self.width || (ty as u32) >= self.height {
            return None;
        }
        Some((ty as usize) * (self.width as usize) + (tx as usize))
    }

    /// Single source-of-truth `f64` coordinate-to-tile transform (`F-017`):
    /// `tx = floor(x / 4.0 + 0.5 + width / 2.0)`, `ty = floor(z / 4.0 + 0.5 + height / 2.0)`.
    ///
    /// Computing in `f64` avoids single-precision boundary drift (e.g., `x = 849.99994f32` on a
    /// `426`-wide map remains in tile `425` rather than rounding to `426`) and keeps spawn
    /// validation, `MapExplorer::reveal_area`, and `point_to_tile_xy` / `is_point_seeable` in
    /// exact agreement.
    #[inline]
    pub fn point_to_tile_xy_f64(&self, x: f32, z: f32) -> Option<(f64, f64)> {
        if !x.is_finite() || !z.is_finite() {
            return None;
        }
        let tx = (f64::from(x) / f64::from(TILE_SCALE) + 0.5 + f64::from(self.width) * 0.5).floor();
        let ty =
            (f64::from(z) / f64::from(TILE_SCALE) + 0.5 + f64::from(self.height) * 0.5).floor();
        Some((tx, ty))
    }

    /// Checked in-bounds tile coordinate lookup using [`Self::point_to_tile_xy_f64`] (`F-017`).
    /// Returns `Some((tx, ty))` iff `(x, z)` are finite and lie within `[0..width) × [0..height)`.
    #[inline]
    pub fn point_to_tile_xy_checked(&self, x: f32, z: f32) -> Option<(usize, usize)> {
        let (tx, ty) = self.point_to_tile_xy_f64(x, z)?;
        if tx < 0.0 || ty < 0.0 || tx >= f64::from(self.width) || ty >= f64::from(self.height) {
            return None;
        }
        Some((tx as usize, ty as usize))
    }

    /// Exact live coordinate transform (`LIVE_DST_MEASUREMENTS.md` §5.5):
    /// `tx = floor(x / 4.0 + 0.5 + width / 2.0)`, `ty = floor(z / 4.0 + 0.5 + height / 2.0)`.
    ///
    /// Verified for both even (`426x426`: `x in [-2.0, +2.0) -> tx=213`) and odd (`425x425`) grids,
    /// using [`Self::point_to_tile_xy_f64`] so boundary rounding matches checked queries (`F-017`).
    #[inline]
    pub fn point_to_tile_xy(&self, x: f32, z: f32) -> (i32, i32) {
        match self.point_to_tile_xy_f64(x, z) {
            Some((tx, ty)) => (tx as i32, ty as i32),
            None => (i32::MIN, i32::MIN),
        }
    }

    /// World-space center of tile `(tx, ty)` (`GetTileCenterPoint(tx, ty)`).
    #[inline]
    pub fn tile_center(&self, tx: i32, ty: i32) -> Vec3 {
        let cx = ((tx as f32) - (self.width as f32) * 0.5) * TILE_SCALE;
        let cz = ((ty as f32) - (self.height as f32) * 0.5) * TILE_SCALE;
        Vec3::new(cx, 0.0, cz)
    }

    /// World-space center of the tile containing `(x, z)` (`GetTileCenterPoint(x, y, z)` overload).
    #[inline]
    pub fn tile_center_at_point(&self, x: f32, z: f32) -> Vec3 {
        let (tx, ty) = self.point_to_tile_xy(x, z);
        self.tile_center(tx, ty)
    }

    #[inline]
    pub fn get_tile(&self, tx: i32, ty: i32) -> u16 {
        self.tile_index(tx, ty)
            .map(|idx| self.tiles[idx])
            .unwrap_or(self.tile_groups.invalid_tile())
    }

    #[inline]
    pub fn get_tile_at_point(&self, x: f32, z: f32) -> u16 {
        let (tx, ty) = self.point_to_tile_xy(x, z);
        self.get_tile(tx, ty)
    }

    #[inline]
    pub fn set_tile(&mut self, tx: i32, ty: i32, tile: u16) {
        if let Some(idx) = self.tile_index(tx, ty) {
            self.tiles[idx] = tile;
        }
    }

    pub fn fill(&mut self, tile: u16) {
        self.tiles.fill(tile);
    }

    pub fn replace(&mut self, old_tile: u16, new_tile: u16) {
        for t in &mut self.tiles {
            if *t == old_tile {
                *t = new_tile;
            }
        }
    }

    /// Rewrites tile IDs in place per `savedata.map.world_tile_map` (`Map:DoDynamicTileConversion`).
    pub fn do_dynamic_tile_conversion(&mut self, remap: &HashMap<u16, u16>) {
        if remap.is_empty() {
            return;
        }
        for tile in &mut self.tiles {
            if let Some(&new_id) = remap.get(tile) {
                *tile = new_id;
            }
        }
    }

    #[inline]
    pub fn is_in_map_bounds(&self, x: f32, z: f32) -> bool {
        let (tx, ty) = self.point_to_tile_xy(x, z);
        self.tile_index(tx, ty).is_some()
    }

    #[inline]
    pub fn is_above_ground_at_point(&self, x: f32, _y: f32, z: f32, allow_water: bool) -> bool {
        if let Some(mask) = &self.subtile_override {
            return mask.is_passable(x, z);
        }
        let tile = self.get_tile_at_point(x, z);
        self.tile_groups.is_land_tile(tile)
            || (allow_water && self.tile_groups.is_ocean_tile(tile))
    }

    /// Marching-squares coastline overhang (`Map:IsVisualGroundAtPoint`).
    ///
    /// Live build `768999` (`#17` §5.5) proved land visual ground & passability extend exact
    /// `+1.0 u = 0.25 * TILE_SCALE` past a land tile border into adjacent ocean/void tiles.
    pub fn is_visual_ground_at_point(&self, x: f32, _y: f32, z: f32) -> bool {
        if let Some(mask) = &self.subtile_override {
            return mask.is_passable(x, z);
        }

        let (tx, ty) = self.point_to_tile_xy(x, z);
        let tile = self.get_tile(tx, ty);
        if self.is_visual_land_tile(tile) {
            return true;
        }

        // Local offset inside tile (tx, ty) in [-2.0, +2.0).
        let center = self.tile_center(tx, ty);
        let dx = x - center.x;
        let dz = z - center.z;
        let overhang = COAST_OVERHANG_WORLD; // 1.0u
        let thresh = HALF_TILE_SCALE - overhang; // 1.0u from center == 1.0u from edge

        // Cardinal neighbor land overhang: e.g. West neighbor (tx - 1, ty) has east edge at dx = -2.0,
        // overhanging into dx <= -1.0 (inclusive, verified live at x = 75.0 where dx = -1.0).
        let west_land = self.is_visual_land_tile(self.get_tile(tx - 1, ty));
        let east_land = self.is_visual_land_tile(self.get_tile(tx + 1, ty));
        let south_land = self.is_visual_land_tile(self.get_tile(tx, ty - 1));
        let north_land = self.is_visual_land_tile(self.get_tile(tx, ty + 1));

        if west_land && dx <= -thresh {
            return true;
        }
        if east_land && dx >= thresh {
            return true;
        }
        if south_land && dz <= -thresh {
            return true;
        }
        if north_land && dz >= thresh {
            return true;
        }

        // Diagonal corner overhang (outer rounded corner of radius 1.0u from shared tile corner).
        let r2 = overhang * overhang;
        if dx <= -thresh && dz <= -thresh && self.is_visual_land_tile(self.get_tile(tx - 1, ty - 1)) {
            let cx = dx + HALF_TILE_SCALE;
            let cz = dz + HALF_TILE_SCALE;
            if cx * cx + cz * cz <= r2 {
                return true;
            }
        }
        if dx >= thresh && dz <= -thresh && self.is_visual_land_tile(self.get_tile(tx + 1, ty - 1)) {
            let cx = HALF_TILE_SCALE - dx;
            let cz = dz + HALF_TILE_SCALE;
            if cx * cx + cz * cz <= r2 {
                return true;
            }
        }
        if dx <= -thresh && dz >= thresh && self.is_visual_land_tile(self.get_tile(tx - 1, ty + 1)) {
            let cx = dx + HALF_TILE_SCALE;
            let cz = HALF_TILE_SCALE - dz;
            if cx * cx + cz * cz <= r2 {
                return true;
            }
        }
        if dx >= thresh && dz >= thresh && self.is_visual_land_tile(self.get_tile(tx + 1, ty + 1)) {
            let cx = HALF_TILE_SCALE - dx;
            let cz = HALF_TILE_SCALE - dz;
            if cx * cx + cz * cz <= r2 {
                return true;
            }
        }

        false
    }

    #[inline]
    fn is_visual_land_tile(&self, tile: u16) -> bool {
        self.tile_groups.is_land_tile(tile) && !self.tile_groups.is_invisible_tile(tile)
    }

    /// Passability test matching `components/map.lua:IsPassableAtPoint` (without dynamic boats).
    #[inline]
    pub fn is_passable_at_point(&self, x: f32, y: f32, z: f32, allow_water: bool) -> bool {
        if self.is_above_ground_at_point(x, y, z, allow_water) {
            return true;
        }
        self.is_visual_ground_at_point(x, y, z)
    }

    /// Generates merged horizontal static collision wall segments for `Map:AddTileCollisionSet`.
    ///
    /// Convention (`prefabs/world.lua` L372-383, live verified `#17` §5.5):
    /// `AddTileCollisionSet(group, LandTiles, false, LandTiles, true, 0.25, 64)` passes
    /// `(group_a, match_a)` for the blocked/non-land side and `(group_b, match_b)` for the
    /// walkable/land side, with `offset` in **tile units** (`0.25 * 4.0 = +1.0u` shifted into
    /// side `A` so a `r=0.5` character on `B` stops at exact `edge + 1.0 - 0.5 = edge + 0.5u`).
    pub fn build_tile_collision_walls(
        &self,
        group_a: u32,
        match_a: bool,
        group_b: u32,
        match_b: bool,
        offset_tiles: f32,
        height: f32,
    ) -> Vec<TileWallSegment> {
        let mut segments = Vec::new();
        let w = self.width as i32;
        let h = self.height as i32;
        if w <= 1 || h <= 1 {
            return segments;
        }

        let offset_world = offset_tiles * TILE_SCALE;
        let is_a = |t: u16| self.tile_groups.contains(group_a, t) == match_a;
        let is_b = |t: u16| self.tile_groups.contains(group_b, t) == match_b;

        // 1. Vertical walls along constant-X boundaries between (tx, ty) and (tx + 1, ty).
        //    Sweep each column x-boundary vertically and merge contiguous runs along Z.
        for tx in 0..(w - 1) {
            let edge_x = ((tx as f32) - (self.width as f32) * 0.5) * TILE_SCALE + HALF_TILE_SCALE;
            // Two orientations: (left=B, right=A -> wall at edge_x + offset) and (left=A, right=B -> edge_x - offset).
            for dir in [1i8, -1i8] {
                let wall_x = edge_x + (dir as f32) * offset_world;
                let mut run_start: Option<i32> = None;
                for ty in 0..=h {
                    let active = if ty < h {
                        let tl = self.get_tile(tx, ty);
                        let tr = self.get_tile(tx + 1, ty);
                        if dir > 0 {
                            is_b(tl) && is_a(tr)
                        } else {
                            is_a(tl) && is_b(tr)
                        }
                    } else {
                        false
                    };
                    match (run_start, active) {
                        (None, true) => run_start = Some(ty),
                        (Some(start_ty), false) => {
                            let z0 = ((start_ty as f32) - (self.height as f32) * 0.5) * TILE_SCALE
                                - HALF_TILE_SCALE;
                            let z1 = ((ty as f32) - (self.height as f32) * 0.5) * TILE_SCALE
                                - HALF_TILE_SCALE;
                            segments.push(TileWallSegment {
                                ax: wall_x,
                                az: z0,
                                bx: wall_x,
                                bz: z1,
                                height,
                            });
                            run_start = None;
                        }
                        _ => {}
                    }
                }
            }
        }

        // 2. Horizontal walls along constant-Z boundaries between (tx, ty) and (tx, ty + 1).
        //    Sweep each row z-boundary horizontally and merge contiguous runs along X.
        for ty in 0..(h - 1) {
            let edge_z = ((ty as f32) - (self.height as f32) * 0.5) * TILE_SCALE + HALF_TILE_SCALE;
            for dir in [1i8, -1i8] {
                let wall_z = edge_z + (dir as f32) * offset_world;
                let mut run_start: Option<i32> = None;
                for tx in 0..=w {
                    let active = if tx < w {
                        let ts = self.get_tile(tx, ty);
                        let tn = self.get_tile(tx, ty + 1);
                        if dir > 0 {
                            is_b(ts) && is_a(tn)
                        } else {
                            is_a(ts) && is_b(tn)
                        }
                    } else {
                        false
                    };
                    match (run_start, active) {
                        (None, true) => run_start = Some(tx),
                        (Some(start_tx), false) => {
                            let x0 = ((start_tx as f32) - (self.width as f32) * 0.5) * TILE_SCALE
                                - HALF_TILE_SCALE;
                            let x1 = ((tx as f32) - (self.width as f32) * 0.5) * TILE_SCALE
                                - HALF_TILE_SCALE;
                            segments.push(TileWallSegment {
                                ax: x0,
                                az: wall_z,
                                bx: x1,
                                bz: wall_z,
                                height,
                            });
                            run_start = None;
                        }
                        _ => {}
                    }
                }
            }
        }

        segments
    }

    // --- Topology node-id & nav island helpers ---

    #[inline]
    pub fn get_tile_node_id(&self, tx: i32, ty: i32) -> u16 {
        self.tile_index(tx, ty)
            .map(|idx| self.node_id_tilemap[idx])
            .unwrap_or(0)
    }

    #[inline]
    pub fn get_node_id_at_point(&self, x: f32, z: f32) -> u16 {
        let (tx, ty) = self.point_to_tile_xy(x, z);
        self.get_tile_node_id(tx, ty)
    }

    #[inline]
    pub fn set_tile_node_id(&mut self, tx: i32, ty: i32, node_id: u16) {
        if let Some(idx) = self.tile_index(tx, ty) {
            self.node_id_tilemap[idx] = node_id;
        }
    }

    #[inline]
    pub fn get_island_at_point(&self, x: f32, z: f32) -> u16 {
        let (tx, ty) = self.point_to_tile_xy(x, z);
        self.tile_index(tx, ty)
            .map(|idx| self.nav[idx])
            .unwrap_or(0x7FFF)
    }

    /// Recomputes connected land-island IDs into `self.nav` (`0x7FFF` = unnavigable).
    pub fn recompute_nav_islands(&mut self) {
        let w = self.width as usize;
        let h = self.height as usize;
        self.nav.fill(0x7FFF);
        let mut next_island: u16 = 0;
        let mut queue = VecDeque::new();

        for start_y in 0..h {
            for start_x in 0..w {
                let idx = start_y * w + start_x;
                if self.nav[idx] != 0x7FFF || !self.tile_groups.is_land_tile(self.tiles[idx]) {
                    continue;
                }
                let island = next_island;
                next_island = next_island.saturating_add(1).min(0x7FFE);
                self.nav[idx] = island;
                queue.push_back((start_x, start_y));
                while let Some((cx, cy)) = queue.pop_front() {
                    let neighbors = [
                        (cx.wrapping_sub(1), cy),
                        (cx + 1, cy),
                        (cx, cy.wrapping_sub(1)),
                        (cx, cy + 1),
                    ];
                    for (nx, ny) in neighbors {
                        if nx < w && ny < h {
                            let nidx = ny * w + nx;
                            if self.nav[nidx] == 0x7FFF
                                && self.tile_groups.is_land_tile(self.tiles[nidx])
                            {
                                self.nav[nidx] = island;
                                queue.push_back((nx, ny));
                            }
                        }
                    }
                }
            }
        }
    }

    // --- Tile statistics & visited bitset ---

    pub fn calc_total_seeable_tiles(&self) -> u32 {
        self.tiles
            .iter()
            .filter(|&&t| self.tile_groups.is_land_tile(t) || self.tile_groups.is_ocean_tile(t))
            .count() as u32
    }

    pub fn calc_percent_ocean_tiles_at_point(&self, x: f32, z: f32, radius: f32) -> f32 {
        self.calc_tile_fraction_in_radius(x, z, radius, |t| self.tile_groups.is_ocean_tile(t))
    }

    pub fn calc_percent_land_tiles_at_point(&self, x: f32, z: f32, radius: f32) -> f32 {
        self.calc_tile_fraction_in_radius(x, z, radius, |t| self.tile_groups.is_land_tile(t))
    }

    fn calc_tile_fraction_in_radius(
        &self,
        x: f32,
        z: f32,
        radius: f32,
        pred: impl Fn(u16) -> bool,
    ) -> f32 {
        let r_tiles = (radius / TILE_SCALE).ceil() as i32;
        let (cx, cy) = self.point_to_tile_xy(x, z);
        let r2 = radius * radius;
        let mut total = 0u32;
        let mut matched = 0u32;
        for dy in -r_tiles..=r_tiles {
            for dx in -r_tiles..=r_tiles {
                let tx = cx + dx;
                let ty = cy + dy;
                if self.tile_index(tx, ty).is_none() {
                    continue;
                }
                let tc = self.tile_center(tx, ty);
                let dist2 = (tc.x - x) * (tc.x - x) + (tc.z - z) * (tc.z - z);
                if dist2 <= r2 {
                    total += 1;
                    if pred(self.get_tile(tx, ty)) {
                        matched += 1;
                    }
                }
            }
        }
        if total == 0 {
            0.0
        } else {
            (matched as f32) / (total as f32)
        }
    }

    pub fn visit_tile(&mut self, tx: i32, ty: i32) {
        if let Some(idx) = self.tile_index(tx, ty) {
            self.visited_tiles[idx >> 6] |= 1u64 << (idx & 63);
        }
    }

    pub fn reset_visited(&mut self) {
        self.visited_tiles.fill(0);
    }

    pub fn tile_visited(&self, tx: i32, ty: i32) -> bool {
        self.tile_index(tx, ty)
            .map(|idx| ((self.visited_tiles[idx >> 6] >> (idx & 63)) & 1) != 0)
            .unwrap_or(false)
    }

    // --- VirtualRoomSet API ---

    pub fn declare_virtual_room_set(&mut self, name: impl Into<String>) -> u32 {
        let name = name.into();
        let h = klei_hash(&name);
        if self.virtual_rooms.iter().all(|r| r.hash != h) {
            self.virtual_rooms.push(VirtualRoomSet::new(name));
        }
        h
    }

    pub fn delete_virtual_room_set(&mut self, name_or_hash: u32) {
        self.virtual_rooms.retain(|r| r.hash != name_or_hash);
    }

    pub fn virtual_room_mut(&mut self, name: &str) -> Option<&mut VirtualRoomSet> {
        let h = klei_hash(name);
        self.virtual_rooms.iter_mut().find(|r| r.hash == h)
    }

    pub fn is_tile_in_virtual_room_set(&self, name: &str, tx: i32, ty: i32) -> bool {
        let h = klei_hash(name);
        self.virtual_rooms
            .iter()
            .find(|r| r.hash == h)
            .map(|r| r.contains_tile(tx, ty))
            .unwrap_or(false)
    }

    pub fn is_point_in_virtual_room_set(&self, name: &str, x: f32, z: f32) -> bool {
        let (tx, ty) = self.point_to_tile_xy(x, z);
        self.is_tile_in_virtual_room_set(name, tx, ty)
    }

    pub fn get_virtual_room_set_hash_at_point(&self, x: f32, z: f32) -> Option<u32> {
        let (tx, ty) = self.point_to_tile_xy(x, z);
        self.virtual_rooms
            .iter()
            .find(|r| r.contains_tile(tx, ty))
            .map(|r| r.hash)
    }
}
