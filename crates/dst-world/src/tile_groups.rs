//! DST `WORLD_TILES` constants and native `TileGroupManager` (all 17 binary-verified methods).

use rustc_hash::FxHashSet;

use crate::error::WorldError;

/// Canonical static `GROUND` / `WORLD_TILES` IDs and `TileManager` dynamic ranges
/// (`scripts/constants.lua`, `scripts/tiledefs.lua`, `scripts/tilemanager.lua`).
pub mod world_tiles {
    pub const INVALID: u16 = 65535;
    pub const IMPASSABLE: u16 = 1;
    pub const ROAD: u16 = 2;
    pub const ROCKY: u16 = 3;
    pub const DIRT: u16 = 4;
    pub const SAVANNA: u16 = 5;
    pub const GRASS: u16 = 6;
    pub const FOREST: u16 = 7;
    pub const MARSH: u16 = 8;
    pub const WEB: u16 = 9;
    pub const WOODFLOOR: u16 = 10;
    pub const CARPET: u16 = 11;
    pub const CHECKER: u16 = 12;
    pub const CAVE: u16 = 13;
    pub const FUNGUS: u16 = 14;
    pub const SINKHOLE: u16 = 15;
    pub const UNDERROCK: u16 = 16;
    pub const MUD: u16 = 17;
    pub const BRICK: u16 = 18;
    pub const BRICK_GLOW: u16 = 19;
    pub const TILES: u16 = 20;
    pub const TILES_GLOW: u16 = 21;
    pub const TRIM: u16 = 22;
    pub const TRIM_GLOW: u16 = 23;
    pub const FUNGUSRED: u16 = 24;
    pub const FUNGUSGREEN: u16 = 25;
    pub const DECIDUOUS: u16 = 30;
    pub const DESERT_DIRT: u16 = 31;
    pub const SCALE: u16 = 32;
    pub const PEBBLEBEACH: u16 = 42;
    pub const METEOR: u16 = 43;
    pub const SHELLBEACH: u16 = 44;
    pub const ARCHIVE: u16 = 45;
    pub const FUNGUSMOON: u16 = 46;
    pub const FARMING_SOIL: u16 = 47;

    pub const NOISE_START: u16 = 120;
    pub const NOISE_END: u16 = 127;
    pub const UNDERGROUND: u16 = 128;
    pub const WALL_START: u16 = 151;
    pub const WALL_END: u16 = 163;
    pub const FAKE_GROUND: u16 = 200;

    pub const OCEAN_START: u16 = 201;
    pub const OCEAN_COASTAL: u16 = 201;
    pub const OCEAN_COASTAL_SHORE: u16 = 202;
    pub const OCEAN_SWELL: u16 = 203;
    pub const OCEAN_ROUGH: u16 = 204;
    pub const OCEAN_BRINEPOOL: u16 = 205;
    pub const OCEAN_BRINEPOOL_SHORE: u16 = 206;
    pub const OCEAN_HAZARDOUS: u16 = 207;
    pub const OCEAN_WATERLOG: u16 = 208;
    pub const OCEAN_END: u16 = 247;

    // TileManager dynamic ranges (inclusive).
    pub const DYNAMIC_LAND_START: u16 = 256;
    pub const DYNAMIC_LAND_END: u16 = 8448;
    pub const DYNAMIC_NOISE_START: u16 = 8449;
    pub const DYNAMIC_NOISE_END: u16 = 10497;
    pub const DYNAMIC_OCEAN_START: u16 = 10498;
    pub const DYNAMIC_OCEAN_END: u16 = 14594;
    pub const DYNAMIC_IMPASSABLE_START: u16 = 14595;
    pub const DYNAMIC_IMPASSABLE_END: u16 = 18691;
}

#[derive(Clone, Debug, Default)]
struct TileGroup {
    parent: Option<u32>,
    valid_ranges: Vec<(u16, u16)>,
    valid_tiles: FxHashSet<u16>,
    invalid_tiles: FxHashSet<u16>,
}

/// Complete native `TileGroupManager` supporting all 17 C++ methods verified in build `768999`.
#[derive(Clone, Debug)]
pub struct TileGroupManager {
    groups: Vec<TileGroup>,
    land_group: Option<u32>,
    ocean_group: Option<u32>,
    transparent_ocean_group: Option<u32>,
    impassable_group: Option<u32>,
    invalid_group: Option<u32>,
    noise_group: Option<u32>,
    invalid_tile: u16,
    default_impassable_tile: u16,
    fake_ground_tile: u16,
    no_ground_overlays: FxHashSet<u16>,
    invisible_tiles: FxHashSet<u16>,
}

impl Default for TileGroupManager {
    fn default() -> Self {
        Self::with_vanilla_defaults()
    }
}

impl TileGroupManager {
    /// Creates an empty `TileGroupManager` (ready for `scripts/tilegroups.lua` to populate from Lua).
    pub fn empty() -> Self {
        Self {
            groups: Vec::new(),
            land_group: None,
            ocean_group: None,
            transparent_ocean_group: None,
            impassable_group: None,
            invalid_group: None,
            noise_group: None,
            invalid_tile: world_tiles::INVALID,
            default_impassable_tile: world_tiles::IMPASSABLE,
            fake_ground_tile: world_tiles::FAKE_GROUND,
            no_ground_overlays: FxHashSet::default(),
            invisible_tiles: FxHashSet::default(),
        }
    }

    /// Creates a `TileGroupManager` pre-populated with vanilla DST Overworld + Caves tile groups,
    /// matching `scripts/tilegroups.lua` and `map_model/taxonomy.py`.
    pub fn with_vanilla_defaults() -> Self {
        let mut mgr = Self::empty();

        // Group 0: LandTiles (legacy 2..119 + dynamic LAND 256..8448).
        let land = mgr.add_tile_group(None);
        mgr.set_valid_tile_range(land, 2, 119);
        mgr.set_valid_tile_range(
            land,
            world_tiles::DYNAMIC_LAND_START,
            world_tiles::DYNAMIC_LAND_END,
        );
        mgr.set_is_land_tile_group(land);

        // Group 1: OceanTiles (legacy 201..247 + dynamic OCEAN 10498..14594).
        let ocean = mgr.add_tile_group(None);
        mgr.set_valid_tile_range(ocean, world_tiles::OCEAN_START, world_tiles::OCEAN_END);
        mgr.set_valid_tile_range(
            ocean,
            world_tiles::DYNAMIC_OCEAN_START,
            world_tiles::DYNAMIC_OCEAN_END,
        );
        mgr.set_is_ocean_tile_group(ocean);

        // Group 2: TransparentOceanTiles (empty by default).
        let trans_ocean = mgr.add_tile_group(None);
        mgr.set_is_transparent_ocean_tile_group(trans_ocean);

        // Group 3: ImpassableTiles (0, 1, 128..200, 255, dynamic IMPASSABLE 14595..18691).
        let impassable = mgr.add_tile_group(None);
        mgr.add_valid_tile(impassable, 0);
        mgr.add_valid_tile(impassable, world_tiles::IMPASSABLE);
        mgr.set_valid_tile_range(impassable, world_tiles::UNDERGROUND, world_tiles::FAKE_GROUND);
        mgr.add_valid_tile(impassable, 255);
        mgr.set_valid_tile_range(
            impassable,
            world_tiles::DYNAMIC_IMPASSABLE_START,
            world_tiles::DYNAMIC_IMPASSABLE_END,
        );
        mgr.set_is_impassable_tile_group(impassable);

        // Group 4: InvalidTiles (65535).
        let invalid = mgr.add_tile_group(None);
        mgr.add_valid_tile(invalid, world_tiles::INVALID);
        mgr.set_is_invalid_tile_group(invalid);

        // Group 5: NoiseTiles (120..127 + dynamic NOISE 8449..10497).
        let noise = mgr.add_tile_group(None);
        mgr.set_valid_tile_range(noise, world_tiles::NOISE_START, world_tiles::NOISE_END);
        mgr.set_valid_tile_range(
            noise,
            world_tiles::DYNAMIC_NOISE_START,
            world_tiles::DYNAMIC_NOISE_END,
        );
        mgr.set_is_noise_tile_group(noise);

        mgr
    }

    // --- 17 Native `TileGroupManager` Methods ---

    /// Adds a new tile group. If `parent` is `Some(p)`, `p` must reference an already-existing
    /// group (`p < new_id`); invalid/forward parent IDs are rejected (preventing parent cycles).
    pub fn add_tile_group(&mut self, parent: Option<u32>) -> u32 {
        let id = self.groups.len() as u32;
        let valid_parent = parent.filter(|&p| (p as usize) < self.groups.len());
        self.groups.push(TileGroup {
            parent: valid_parent,
            ..Default::default()
        });
        id
    }

    /// Checked variant of [`Self::add_tile_group`] returning an error if `parent` does not
    /// identify an already-existing tile group.
    pub fn try_add_tile_group(&mut self, parent: Option<u32>) -> Result<u32, WorldError> {
        if let Some(p) = parent {
            if (p as usize) >= self.groups.len() {
                return Err(WorldError::SaveParse(format!(
                    "invalid tile group parent id {p} (only {} groups exist)",
                    self.groups.len()
                )));
            }
        }
        Ok(self.add_tile_group(parent))
    }

    pub fn set_valid_tile_range(&mut self, group_id: u32, start: u16, end: u16) {
        if let Some(g) = self.groups.get_mut(group_id as usize) {
            let (lo, hi) = if start <= end { (start, end) } else { (end, start) };
            g.valid_ranges.push((lo, hi));
        }
    }

    pub fn add_valid_tile(&mut self, group_id: u32, tile: u16) {
        if let Some(g) = self.groups.get_mut(group_id as usize) {
            g.invalid_tiles.remove(&tile);
            g.valid_tiles.insert(tile);
        }
    }

    pub fn remove_valid_tile(&mut self, group_id: u32, tile: u16) {
        if let Some(g) = self.groups.get_mut(group_id as usize) {
            g.valid_tiles.remove(&tile);
        }
    }

    pub fn add_invalid_tile(&mut self, group_id: u32, tile: u16) {
        if let Some(g) = self.groups.get_mut(group_id as usize) {
            g.valid_tiles.remove(&tile);
            g.invalid_tiles.insert(tile);
        }
    }

    pub fn remove_invalid_tile(&mut self, group_id: u32, tile: u16) {
        if let Some(g) = self.groups.get_mut(group_id as usize) {
            g.invalid_tiles.remove(&tile);
        }
    }

    pub fn set_is_land_tile_group(&mut self, group_id: u32) {
        self.land_group = Some(group_id);
    }

    pub fn set_is_ocean_tile_group(&mut self, group_id: u32) {
        self.ocean_group = Some(group_id);
    }

    pub fn set_is_transparent_ocean_tile_group(&mut self, group_id: u32) {
        self.transparent_ocean_group = Some(group_id);
    }

    pub fn set_is_impassable_tile_group(&mut self, group_id: u32) {
        self.impassable_group = Some(group_id);
    }

    pub fn set_is_invalid_tile_group(&mut self, group_id: u32) {
        self.invalid_group = Some(group_id);
    }

    pub fn set_is_noise_tile_group(&mut self, group_id: u32) {
        self.noise_group = Some(group_id);
    }

    pub fn set_invalid_tile(&mut self, tile: u16) {
        self.invalid_tile = tile;
    }

    pub fn set_default_impassable_tile(&mut self, tile: u16) {
        self.default_impassable_tile = tile;
    }

    pub fn set_fake_ground_tile(&mut self, tile: u16) {
        self.fake_ground_tile = tile;
    }

    pub fn set_no_ground_overlays(&mut self, tile: u16) {
        self.no_ground_overlays.insert(tile);
    }

    pub fn set_invisible_tile(&mut self, tile: u16) {
        self.invisible_tiles.insert(tile);
    }

    // --- Query Methods ---

    /// Tests whether `tile` belongs to `group_id` (respecting inheritance & explicit overrides)
    /// using bounded iterative traversal (immune to stack overflow or parent cycles).
    pub fn contains(&self, group_id: u32, tile: u16) -> bool {
        let mut cur = Some(group_id);
        let mut steps = 0usize;
        let max_steps = self.groups.len();
        while let Some(gid) = cur {
            if steps >= max_steps {
                return false;
            }
            steps += 1;
            let Some(g) = self.groups.get(gid as usize) else {
                return false;
            };
            if g.invalid_tiles.contains(&tile) {
                return false;
            }
            if g.valid_tiles.contains(&tile) {
                return true;
            }
            for &(lo, hi) in &g.valid_ranges {
                if tile >= lo && tile <= hi {
                    return true;
                }
            }
            cur = g.parent.filter(|&p| p != gid);
        }
        false
    }

    pub fn land_tile_group(&self) -> Option<u32> {
        self.land_group
    }

    pub fn ocean_tile_group(&self) -> Option<u32> {
        self.ocean_group
    }

    pub fn impassable_tile_group(&self) -> Option<u32> {
        self.impassable_group
    }

    pub fn is_land_tile(&self, tile: u16) -> bool {
        self.land_group
            .map(|g| self.contains(g, tile))
            .unwrap_or(false)
    }

    pub fn is_ocean_tile(&self, tile: u16) -> bool {
        self.ocean_group
            .map(|g| self.contains(g, tile))
            .unwrap_or(false)
    }

    pub fn is_transparent_ocean_tile(&self, tile: u16) -> bool {
        self.transparent_ocean_group
            .map(|g| self.contains(g, tile))
            .unwrap_or(false)
    }

    pub fn is_impassable_tile(&self, tile: u16) -> bool {
        self.impassable_group
            .map(|g| self.contains(g, tile))
            .unwrap_or(tile == self.default_impassable_tile || tile == self.fake_ground_tile)
    }

    pub fn is_invalid_tile(&self, tile: u16) -> bool {
        tile == self.invalid_tile
            || self
                .invalid_group
                .map(|g| self.contains(g, tile))
                .unwrap_or(false)
    }

    pub fn is_noise_tile(&self, tile: u16) -> bool {
        self.noise_group
            .map(|g| self.contains(g, tile))
            .unwrap_or(false)
    }

    pub fn is_no_ground_overlays(&self, tile: u16) -> bool {
        self.no_ground_overlays.contains(&tile)
    }

    pub fn is_invisible_tile(&self, tile: u16) -> bool {
        self.invisible_tiles.contains(&tile)
    }

    pub fn invalid_tile(&self) -> u16 {
        self.invalid_tile
    }

    pub fn default_impassable_tile(&self) -> u16 {
        self.default_impassable_tile
    }

    pub fn fake_ground_tile(&self) -> u16 {
        self.fake_ground_tile
    }
}
