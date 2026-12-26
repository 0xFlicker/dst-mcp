//! Zero-allocation `DSTCA001` v1 combat arena bank loader, built-in procedural fallback bank,
//! smooth cliff/obstacle collision, Rook obstacle shattering, road (`1.3x`) / web (`0.6x`)
//! queries, and the exact 16-ray `proj > 0` escape-hemisphere sensor (`combat_v1`).

use std::fs;
use std::path::Path;
use std::sync::Arc;

use crate::config::{
    NUM_RAYS, RAY_LIGHT_DIST, RAY_MAX_DIST, RAY_ROAD_MAX_DIST, RAY_ROAD_MIN_DIST,
    WILSON_PHYSICS_RADIUS,
};
use crate::latency::COMPASS_16;

pub const DSTCA_MAGIC: &[u8; 8] = b"DSTCA001";
pub const DSTCA_VERSION: u32 = 1;
pub const DSTCA_HEADER_BYTES: usize = 64;
pub const DSTCA_ARENA_STRIDE: usize = 1600;
pub const DSTCA_SUB_STRIDE: usize = 16;

// Obstacle flags (`docs/COMBAT_ONTOLOGY.md` Section 5.1)
pub const OBS_FLAG_DESTRUCTIBLE: u8 = 1;
pub const OBS_FLAG_CHARGE_BARRIER: u8 = 2;
pub const OBS_FLAG_WATER_HAZARD: u8 = 4;
pub const OBS_FLAG_SMALL_OBSTACLE: u8 = 8;
pub const OBS_FLAG_SPAWNER: u8 = 16;
pub const OBS_FLAG_NON_SOLID: u8 = 32;

// Light flags
pub const LIGHT_FLAG_ALWAYS_ON: u8 = 1;
pub const LIGHT_FLAG_FLOWER_CYCLE: u8 = 2;
pub const LIGHT_FLAG_NIGHTMARE_CYCLE: u8 = 4;

// Web flags
pub const WEB_FLAG_TRIGGERS_SPAWN: u8 = 1;

// Spawn flags
pub const SPAWN_FLAG_ON_ROAD: u8 = 1;
pub const SPAWN_FLAG_ON_WEB: u8 = 2;
pub const SPAWN_FLAG_IN_LIGHT: u8 = 4;

// Arena archetypes (`0..=14`)
pub const ARCH_SURFACE_OPEN_FIELD: u8 = 0;
pub const ARCH_SURFACE_COAST: u8 = 1;
pub const ARCH_SURFACE_ROAD: u8 = 2;
pub const ARCH_SURFACE_FOREST: u8 = 3;
pub const ARCH_SURFACE_ROCKY: u8 = 4;
pub const ARCH_SURFACE_SAVANNA: u8 = 5;
pub const ARCH_SURFACE_SWAMP: u8 = 6;
pub const ARCH_SURFACE_PIG_VILLAGE: u8 = 7;
pub const ARCH_SURFACE_SPIDER_NEST: u8 = 8;
pub const ARCH_CAVES_MUD: u8 = 9;
pub const ARCH_CAVES_FUNGAL: u8 = 10;
pub const ARCH_CAVES_STALAGMITE: u8 = 11;
pub const ARCH_CAVES_RUINS_ROOM: u8 = 12;
pub const ARCH_CAVES_LABYRINTH_BRIDGE: u8 = 13;
pub const ARCH_CAVES_BUNNY_VILLAGE: u8 = 14;

#[inline]
pub fn dist_sq(ax: f32, az: f32, bx: f32, bz: f32) -> f32 {
    let dx = ax - bx;
    let dz = az - bz;
    dx * dx + dz * dz
}

#[inline]
pub fn dist(ax: f32, az: f32, bx: f32, bz: f32) -> f32 {
    dist_sq(ax, az, bx, bz).sqrt()
}

/// Exact `1600 B` `DSTCA001` v1 arena record (`#[repr(C)]`, zero padding).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ArenaRecord {
    pub id: u32,
    pub split: u8,
    pub shard: u8,
    pub source: u8,
    pub archetype: u8,
    pub size_u: f32,
    pub grid_res: f32,
    pub origin_x: f32,
    pub origin_z: f32,
    pub passable_frac: f32,
    pub source_world_id: u32,
    pub obs_off: u32,
    pub obs_cnt: u32,
    pub light_off: u32,
    pub light_cnt: u32,
    pub web_off: u32,
    pub web_cnt: u32,
    pub spawn_off: u32,
    pub spawn_cnt: u32,
    pub passable_grid: [u64; 64],
    pub road_grid: [u64; 64],
    pub web_grid: [u64; 64],
}
const _: () = assert!(std::mem::size_of::<ArenaRecord>() == DSTCA_ARENA_STRIDE);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ObstacleRec {
    pub x: f32,
    pub z: f32,
    pub radius: f32,
    pub kind: u8,
    pub flags: u8,
    pub reserved: u16,
}
const _: () = assert!(std::mem::size_of::<ObstacleRec>() == DSTCA_SUB_STRIDE);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LightRec {
    pub x: f32,
    pub z: f32,
    pub radius: f32,
    pub kind: u8,
    pub flags: u8,
    pub reserved: u16,
}
const _: () = assert!(std::mem::size_of::<LightRec>() == DSTCA_SUB_STRIDE);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct WebRec {
    pub x: f32,
    pub z: f32,
    pub radius: f32,
    pub kind: u8,
    pub flags: u8,
    pub reserved: u16,
}
const _: () = assert!(std::mem::size_of::<WebRec>() == DSTCA_SUB_STRIDE);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SpawnRec {
    pub x: f32,
    pub z: f32,
    pub clearance: f32,
    pub role: u8,
    pub flags: u8,
    pub reserved: u16,
}
const _: () = assert!(std::mem::size_of::<SpawnRec>() == DSTCA_SUB_STRIDE);

/// Immutable parsed bank shared across all worker threads via `Arc<ArenaBank>`.
#[derive(Clone, Debug)]
pub struct ArenaBank {
    pub split: u32,
    pub arenas: Vec<ArenaRecord>,
    pub obstacles: Vec<ObstacleRec>,
    pub lights: Vec<LightRec>,
    pub webs: Vec<WebRec>,
    pub spawns: Vec<SpawnRec>,
    /// Pre-indexed arena indices per archetype (`0..15`) for O(1) curriculum sampling.
    pub by_archetype: [Vec<usize>; 15],
    pub surface_indices: Vec<usize>,
    pub cave_indices: Vec<usize>,
}

fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn read_u64_le(bytes: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
        bytes[off + 4],
        bytes[off + 5],
        bytes[off + 6],
        bytes[off + 7],
    ])
}

fn read_u16_le(bytes: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([bytes[off], bytes[off + 1]])
}

fn read_f32_le(bytes: &[u8], off: usize) -> f32 {
    f32::from_bits(read_u32_le(bytes, off))
}

impl ArenaBank {
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path).map_err(|e| format!("read arena bank {}: {e}", path.display()))?;
        Self::from_bytes(&bytes)
    }

    /// Load `DSTCA001` v1 binary arena bank from raw bytes, validating every header field,
    /// stride, and subrecord slice bound.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < DSTCA_HEADER_BYTES {
            return Err(format!(
                "DSTCA001 truncated header: {} < {}",
                bytes.len(),
                DSTCA_HEADER_BYTES
            ));
        }
        if &bytes[0..8] != DSTCA_MAGIC {
            return Err("DSTCA001 bad magic".to_string());
        }
        let version = read_u32_le(bytes, 8);
        if version != DSTCA_VERSION {
            return Err(format!("DSTCA001 unsupported version {version}"));
        }
        let split = read_u32_le(bytes, 12);
        let num_arenas = read_u32_le(bytes, 16) as usize;
        let num_obstacles = read_u32_le(bytes, 20) as usize;
        let num_lights = read_u32_le(bytes, 24) as usize;
        let num_webs = read_u32_le(bytes, 28) as usize;
        let num_spawns = read_u32_le(bytes, 32) as usize;
        let arena_stride = read_u32_le(bytes, 36) as usize;
        let obs_stride = read_u32_le(bytes, 40) as usize;
        let light_stride = read_u32_le(bytes, 44) as usize;
        let web_stride = read_u32_le(bytes, 48) as usize;
        let spawn_stride = read_u32_le(bytes, 52) as usize;

        if arena_stride != DSTCA_ARENA_STRIDE
            || obs_stride != DSTCA_SUB_STRIDE
            || light_stride != DSTCA_SUB_STRIDE
            || web_stride != DSTCA_SUB_STRIDE
            || spawn_stride != DSTCA_SUB_STRIDE
        {
            return Err(format!(
                "DSTCA001 unexpected strides: {arena_stride}/{obs_stride}/{light_stride}/{web_stride}/{spawn_stride}"
            ));
        }
        if num_arenas == 0 {
            return Err("DSTCA001 contains 0 arenas".to_string());
        }

        let sec1_bytes = num_arenas
            .checked_mul(DSTCA_ARENA_STRIDE)
            .ok_or("overflow sec1")?;
        let sec2_bytes = num_obstacles
            .checked_mul(DSTCA_SUB_STRIDE)
            .ok_or("overflow sec2")?;
        let sec3_bytes = num_lights
            .checked_mul(DSTCA_SUB_STRIDE)
            .ok_or("overflow sec3")?;
        let sec4_bytes = num_webs
            .checked_mul(DSTCA_SUB_STRIDE)
            .ok_or("overflow sec4")?;
        let sec5_bytes = num_spawns
            .checked_mul(DSTCA_SUB_STRIDE)
            .ok_or("overflow sec5")?;

        let expected_len = DSTCA_HEADER_BYTES
            .checked_add(sec1_bytes)
            .and_then(|v| v.checked_add(sec2_bytes))
            .and_then(|v| v.checked_add(sec3_bytes))
            .and_then(|v| v.checked_add(sec4_bytes))
            .and_then(|v| v.checked_add(sec5_bytes))
            .ok_or("overflow total size")?;

        if bytes.len() < expected_len {
            return Err(format!(
                "DSTCA001 truncated body: {} < {}",
                bytes.len(),
                expected_len
            ));
        }

        let mut off = DSTCA_HEADER_BYTES;
        let mut arenas = Vec::with_capacity(num_arenas);
        for _ in 0..num_arenas {
            let id = read_u32_le(bytes, off);
            let a_split = bytes[off + 4];
            let shard = bytes[off + 5];
            let source = bytes[off + 6];
            let archetype = bytes[off + 7];
            let size_u = read_f32_le(bytes, off + 8);
            let grid_res = read_f32_le(bytes, off + 12);
            let origin_x = read_f32_le(bytes, off + 16);
            let origin_z = read_f32_le(bytes, off + 20);
            let passable_frac = read_f32_le(bytes, off + 24);
            let source_world_id = read_u32_le(bytes, off + 28);
            let obs_off = read_u32_le(bytes, off + 32);
            let obs_cnt = read_u32_le(bytes, off + 36);
            let light_off = read_u32_le(bytes, off + 40);
            let light_cnt = read_u32_le(bytes, off + 44);
            let web_off = read_u32_le(bytes, off + 48);
            let web_cnt = read_u32_le(bytes, off + 52);
            let spawn_off = read_u32_le(bytes, off + 56);
            let spawn_cnt = read_u32_le(bytes, off + 60);

            if (obs_off as usize) + (obs_cnt as usize) > num_obstacles
                || (light_off as usize) + (light_cnt as usize) > num_lights
                || (web_off as usize) + (web_cnt as usize) > num_webs
                || (spawn_off as usize) + (spawn_cnt as usize) > num_spawns
            {
                return Err(format!("DSTCA001 out-of-bounds subrecord range on arena id={id}"));
            }

            let mut passable_grid = [0u64; 64];
            let mut road_grid = [0u64; 64];
            let mut web_grid = [0u64; 64];
            for i in 0..64 {
                passable_grid[i] = read_u64_le(bytes, off + 64 + i * 8);
            }
            for i in 0..64 {
                road_grid[i] = read_u64_le(bytes, off + 64 + 512 + i * 8);
            }
            for i in 0..64 {
                web_grid[i] = read_u64_le(bytes, off + 64 + 1024 + i * 8);
            }
            arenas.push(ArenaRecord {
                id,
                split: a_split,
                shard,
                source,
                archetype,
                size_u,
                grid_res,
                origin_x,
                origin_z,
                passable_frac,
                source_world_id,
                obs_off,
                obs_cnt,
                light_off,
                light_cnt,
                web_off,
                web_cnt,
                spawn_off,
                spawn_cnt,
                passable_grid,
                road_grid,
                web_grid,
            });
            off += DSTCA_ARENA_STRIDE;
        }

        let mut obstacles = Vec::with_capacity(num_obstacles);
        for _ in 0..num_obstacles {
            obstacles.push(ObstacleRec {
                x: read_f32_le(bytes, off),
                z: read_f32_le(bytes, off + 4),
                radius: read_f32_le(bytes, off + 8),
                kind: bytes[off + 12],
                flags: bytes[off + 13],
                reserved: read_u16_le(bytes, off + 14),
            });
            off += DSTCA_SUB_STRIDE;
        }

        let mut lights = Vec::with_capacity(num_lights);
        for _ in 0..num_lights {
            lights.push(LightRec {
                x: read_f32_le(bytes, off),
                z: read_f32_le(bytes, off + 4),
                radius: read_f32_le(bytes, off + 8),
                kind: bytes[off + 12],
                flags: bytes[off + 13],
                reserved: read_u16_le(bytes, off + 14),
            });
            off += DSTCA_SUB_STRIDE;
        }

        let mut webs = Vec::with_capacity(num_webs);
        for _ in 0..num_webs {
            webs.push(WebRec {
                x: read_f32_le(bytes, off),
                z: read_f32_le(bytes, off + 4),
                radius: read_f32_le(bytes, off + 8),
                kind: bytes[off + 12],
                flags: bytes[off + 13],
                reserved: read_u16_le(bytes, off + 14),
            });
            off += DSTCA_SUB_STRIDE;
        }

        let mut spawns = Vec::with_capacity(num_spawns);
        for _ in 0..num_spawns {
            spawns.push(SpawnRec {
                x: read_f32_le(bytes, off),
                z: read_f32_le(bytes, off + 4),
                clearance: read_f32_le(bytes, off + 8),
                role: bytes[off + 12],
                flags: bytes[off + 13],
                reserved: read_u16_le(bytes, off + 14),
            });
            off += DSTCA_SUB_STRIDE;
        }

        Ok(Self::build_indices(split, arenas, obstacles, lights, webs, spawns))
    }

    fn build_indices(
        split: u32,
        arenas: Vec<ArenaRecord>,
        obstacles: Vec<ObstacleRec>,
        lights: Vec<LightRec>,
        webs: Vec<WebRec>,
        spawns: Vec<SpawnRec>,
    ) -> Self {
        let mut by_archetype: [Vec<usize>; 15] = Default::default();
        let mut surface_indices = Vec::new();
        let mut cave_indices = Vec::new();
        for (idx, a) in arenas.iter().enumerate() {
            if (a.archetype as usize) < 15 {
                by_archetype[a.archetype as usize].push(idx);
            }
            if a.shard == 0 {
                surface_indices.push(idx);
            } else {
                cave_indices.push(idx);
            }
        }
        Self {
            split,
            arenas,
            obstacles,
            lights,
            webs,
            spawns,
            by_archetype,
            surface_indices,
            cave_indices,
        }
    }

    /// Embedded minimal procedural fallback bank (open field, road, forest, spider nest,
    /// caves pillar room, labyrinth bridge, bunny village) so unit tests pass even without
    /// `.local/combat_arenas/{train,val,test}.bin`.
    pub fn fallback() -> Self {
        let mut arenas = Vec::new();
        let mut obstacles = Vec::new();
        let mut lights = Vec::new();
        let mut webs = Vec::new();
        let mut spawns = Vec::new();

        let make_box_grid = |hx: i32, hz: i32| -> [u64; 64] {
            let mut g = [0u64; 64];
            for iz in (32 - hz).max(0)..(32 + hz).min(64) {
                let mut row = 0u64;
                for ix in (32 - hx).max(0)..(32 + hx).min(64) {
                    row |= 1u64 << (ix as u32);
                }
                g[iz as usize] = row;
            }
            g
        };

        let std_spawns = |spawns: &mut Vec<SpawnRec>, on_road: bool| -> (u32, u32) {
            let off = spawns.len() as u32;
            let flags = if on_road { SPAWN_FLAG_ON_ROAD } else { 0 };
            spawns.push(SpawnRec { x: 0.0, z: 0.0, clearance: 12.0, role: 2, flags, reserved: 0 });
            for &(x, z, role) in &[
                (-8.0, 0.0, 0), (8.0, 0.0, 1), (0.0, -8.0, 0), (0.0, 8.0, 1),
                (-12.0, -6.0, 1), (12.0, 6.0, 1), (-12.0, 6.0, 1), (12.0, -6.0, 1),
                (-6.0, -10.0, 1), (6.0, 10.0, 1),
            ] {
                spawns.push(SpawnRec { x, z, clearance: 5.0, role, flags: 0, reserved: 0 });
            }
            (off, (spawns.len() as u32) - off)
        };

        // 0: Open Surface Field
        {
            let (spawn_off, spawn_cnt) = std_spawns(&mut spawns, false);
            arenas.push(ArenaRecord {
                id: 1, split: 0, shard: 0, source: 2, archetype: ARCH_SURFACE_OPEN_FIELD,
                size_u: 64.0, grid_res: 1.0, origin_x: -32.0, origin_z: -32.0,
                passable_frac: 0.85, source_world_id: 0,
                obs_off: 0, obs_cnt: 0, light_off: 0, light_cnt: 0, web_off: 0, web_cnt: 0,
                spawn_off, spawn_cnt,
                passable_grid: make_box_grid(28, 28),
                road_grid: [0u64; 64],
                web_grid: [0u64; 64],
            });
        }
        // 1: Surface Road + Trees (destructible!)
        {
            let obs_off = obstacles.len() as u32;
            for &(x, z) in &[(-10.0, -10.0), (10.0, -10.0), (-10.0, 10.0), (10.0, 10.0), (0.0, 13.0), (0.0, -13.0)] {
                obstacles.push(ObstacleRec {
                    x, z, radius: 0.65, kind: 0, flags: OBS_FLAG_DESTRUCTIBLE, reserved: 0,
                });
            }
            let obs_cnt = (obstacles.len() as u32) - obs_off;
            let (spawn_off, spawn_cnt) = std_spawns(&mut spawns, true);
            let mut road_grid = [0u64; 64];
            for iz in 30..34 {
                road_grid[iz] = (!0u64) >> 4 << 2;
            }
            arenas.push(ArenaRecord {
                id: 2, split: 0, shard: 0, source: 2, archetype: ARCH_SURFACE_ROAD,
                size_u: 64.0, grid_res: 1.0, origin_x: -32.0, origin_z: -32.0,
                passable_frac: 0.85, source_world_id: 0,
                obs_off, obs_cnt, light_off: 0, light_cnt: 0, web_off: 0, web_cnt: 0,
                spawn_off, spawn_cnt,
                passable_grid: make_box_grid(28, 28),
                road_grid,
                web_grid: [0u64; 64],
            });
        }
        // 2: Surface Spider Nest (road + overlapping spiderweb creep!)
        {
            let web_off = webs.len() as u32;
            webs.push(WebRec { x: 4.0, z: 0.0, radius: 6.0, kind: 0, flags: WEB_FLAG_TRIGGERS_SPAWN, reserved: 0 });
            let web_cnt = (webs.len() as u32) - web_off;
            let mut web_grid = [0u64; 64];
            let mut road_grid = [0u64; 64];
            for iz in 0..64 {
                let wz = (iz as f32) - 31.5;
                if (30..34).contains(&iz) {
                    road_grid[iz] = (!0u64) >> 4 << 2;
                }
                for ix in 0..64 {
                    let wx = (ix as f32) - 31.5;
                    if dist_sq(wx, wz, 4.0, 0.0) <= 36.0 {
                        web_grid[iz] |= 1u64 << ix;
                    }
                }
            }
            let (spawn_off, spawn_cnt) = std_spawns(&mut spawns, false);
            arenas.push(ArenaRecord {
                id: 3, split: 0, shard: 0, source: 2, archetype: ARCH_SURFACE_SPIDER_NEST,
                size_u: 64.0, grid_res: 1.0, origin_x: -32.0, origin_z: -32.0,
                passable_frac: 0.85, source_world_id: 0,
                obs_off: 0, obs_cnt: 0, light_off: 0, light_cnt: 0, web_off, web_cnt,
                spawn_off, spawn_cnt,
                passable_grid: make_box_grid(28, 28),
                road_grid,
                web_grid,
            });
        }
        // 3: Caves Ruins Room (4 permanent pillars + destructible statues + ambient flower_cave + nightmarelight)
        {
            let obs_off = obstacles.len() as u32;
            for &(x, z) in &[(-11.0, -11.0), (11.0, -11.0), (-11.0, 11.0), (11.0, 11.0)] {
                obstacles.push(ObstacleRec {
                    x, z, radius: 2.35, kind: 2, flags: OBS_FLAG_CHARGE_BARRIER, reserved: 0,
                });
            }
            for &(x, z) in &[(-5.0, 12.0), (5.0, -12.0)] {
                obstacles.push(ObstacleRec {
                    x, z, radius: 0.75, kind: 4, flags: OBS_FLAG_DESTRUCTIBLE, reserved: 0,
                });
            }
            let obs_cnt = (obstacles.len() as u32) - obs_off;
            let light_off = lights.len() as u32;
            lights.push(LightRec { x: -6.0, z: -4.0, radius: 8.19, kind: 0, flags: LIGHT_FLAG_ALWAYS_ON, reserved: 0 });
            lights.push(LightRec { x: 6.0, z: 5.0, radius: 8.19, kind: 1, flags: LIGHT_FLAG_ALWAYS_ON, reserved: 0 });
            lights.push(LightRec { x: 0.0, z: 0.0, radius: 5.5, kind: 2, flags: LIGHT_FLAG_NIGHTMARE_CYCLE, reserved: 0 });
            let light_cnt = (lights.len() as u32) - light_off;
            let (spawn_off, spawn_cnt) = std_spawns(&mut spawns, false);
            arenas.push(ArenaRecord {
                id: 4, split: 0, shard: 1, source: 2, archetype: ARCH_CAVES_RUINS_ROOM,
                size_u: 64.0, grid_res: 1.0, origin_x: -32.0, origin_z: -32.0,
                passable_frac: 0.65, source_world_id: 0,
                obs_off, obs_cnt, light_off, light_cnt, web_off: 0, web_cnt: 0,
                spawn_off, spawn_cnt,
                passable_grid: make_box_grid(22, 22),
                road_grid: [0u64; 64],
                web_grid: [0u64; 64],
            });
        }
        // 4: Caves Labyrinth Corridor (narrow bridge + web + cliffs)
        {
            let web_off = webs.len() as u32;
            webs.push(WebRec { x: 2.0, z: 0.0, radius: 4.5, kind: 2, flags: WEB_FLAG_TRIGGERS_SPAWN, reserved: 0 });
            let web_cnt = (webs.len() as u32) - web_off;
            let light_off = lights.len() as u32;
            lights.push(LightRec { x: -8.0, z: 0.0, radius: 8.19, kind: 0, flags: LIGHT_FLAG_ALWAYS_ON, reserved: 0 });
            let light_cnt = (lights.len() as u32) - light_off;
            let mut web_grid = [0u64; 64];
            for iz in 27..37 {
                let wz = (iz as f32) - 31.5;
                for ix in 29..39 {
                    let wx = (ix as f32) - 31.5;
                    if dist_sq(wx, wz, 2.0, 0.0) <= 20.25 {
                        web_grid[iz] |= 1u64 << ix;
                    }
                }
            }
            let spawn_off = spawns.len() as u32;
            for &(x, z, role) in &[
                (0.0, 0.0, 2), (-14.0, 0.0, 0), (10.0, 0.0, 1), (-6.0, 2.0, 0), (6.0, -2.0, 1), (14.0, 1.0, 1),
            ] {
                spawns.push(SpawnRec { x, z, clearance: 3.5, role, flags: 0, reserved: 0 });
            }
            let spawn_cnt = (spawns.len() as u32) - spawn_off;
            arenas.push(ArenaRecord {
                id: 5, split: 0, shard: 1, source: 2, archetype: ARCH_CAVES_LABYRINTH_BRIDGE,
                size_u: 64.0, grid_res: 1.0, origin_x: -32.0, origin_z: -32.0,
                passable_frac: 0.25, source_world_id: 0,
                obs_off: 0, obs_cnt: 0, light_off, light_cnt, web_off, web_cnt,
                spawn_off, spawn_cnt,
                passable_grid: make_box_grid(24, 6),
                road_grid: [0u64; 64],
                web_grid,
            });
        }
        // 5: Caves Mud / Bunny Village
        {
            let obs_off = obstacles.len() as u32;
            obstacles.push(ObstacleRec { x: -8.0, z: 8.0, radius: 1.2, kind: 3, flags: OBS_FLAG_DESTRUCTIBLE, reserved: 0 });
            obstacles.push(ObstacleRec { x: 9.0, z: -8.0, radius: 1.0, kind: 1, flags: OBS_FLAG_DESTRUCTIBLE, reserved: 0 });
            let obs_cnt = (obstacles.len() as u32) - obs_off;
            let light_off = lights.len() as u32;
            lights.push(LightRec { x: 0.0, z: 0.0, radius: 10.0, kind: 9, flags: LIGHT_FLAG_ALWAYS_ON, reserved: 0 });
            let light_cnt = (lights.len() as u32) - light_off;
            let (spawn_off, spawn_cnt) = std_spawns(&mut spawns, false);
            arenas.push(ArenaRecord {
                id: 6, split: 0, shard: 1, source: 2, archetype: ARCH_CAVES_BUNNY_VILLAGE,
                size_u: 64.0, grid_res: 1.0, origin_x: -32.0, origin_z: -32.0,
                passable_frac: 0.78, source_world_id: 0,
                obs_off, obs_cnt, light_off, light_cnt, web_off: 0, web_cnt: 0,
                spawn_off, spawn_cnt,
                passable_grid: make_box_grid(25, 25),
                road_grid: [0u64; 64],
                web_grid: [0u64; 64],
            });
        }

        Self::build_indices(0, arenas, obstacles, lights, webs, spawns)
    }

    pub fn try_load_default_split(split_name: &str) -> Arc<Self> {
        let candidates = [
            format!(".local/combat_arenas/{split_name}.bin"),
            format!("../../.local/combat_arenas/{split_name}.bin"),
            format!("../.local/combat_arenas/{split_name}.bin"),
        ];
        for c in &candidates {
            let p = Path::new(c);
            if p.exists() {
                if let Ok(bank) = Self::from_file(p) {
                    return Arc::new(bank);
                }
            }
        }
        Arc::new(Self::fallback())
    }
}

/// Per-episode lightweight runtime view of one arena inside an `Arc<ArenaBank>`.
#[derive(Clone, Debug)]
pub struct ArenaState {
    pub bank: Arc<ArenaBank>,
    pub arena_idx: usize,
    /// Inline bitmask for up to 256 obstacles (`true` = shattered by Rook charge).
    pub obs_destroyed: [u64; 4],
    /// Extra ambient lights placed by scenario (e.g., campfire at dusk/night).
    pub extra_lights: Vec<(f32, f32, f32, u8)>, // (x, z, radius, kind)
    /// Whether the world currently requires artificial light (`true` at night or in dark caves).
    pub needs_light: bool,
    /// Whether this arena is in the Caves/Ruins shard (`record.shard != 0`).
    pub is_cave: bool,
    /// Cave-phase day flag (`false` = cave dusk/night on Val & Ruins wild cycles; `true` = cave day).
    pub cave_is_day: bool,
    /// Optional scheduled dusk->night transition tick (e.g., beefalo dusk-to-night scenario).
    pub night_start_tick: Option<u64>,
    /// Whether Nightmare Cycle is active ("wild"/"dawn") for fissures & ruins lights.
    pub nightmare_wild: bool,
    /// Total obstacles destroyed this episode (for Truth Gate / metrics).
    pub obstacles_shattered: u32,
    /// CX-05 (`prefabs/rook.lua:77-93`): 2-frame deferred workable shatter `(obs_idx, rem_ticks)`.
    pub pending_shatters: Vec<(usize, u8)>,
}

impl ArenaState {
    pub fn new(bank: Arc<ArenaBank>, arena_idx: usize, needs_light: bool) -> Self {
        let idx = arena_idx.min(bank.arenas.len().saturating_sub(1));
        let is_cave = bank.arenas[idx].shard != 0;
        Self {
            bank,
            arena_idx: idx,
            obs_destroyed: [0u64; 4],
            extra_lights: Vec::new(),
            needs_light,
            is_cave,
            cave_is_day: false,
            night_start_tick: None,
            nightmare_wild: false,
            obstacles_shattered: 0,
            pending_shatters: Vec::new(),
        }
    }

    pub fn tick_pending_shatters(&mut self) {
        if self.pending_shatters.is_empty() {
            return;
        }
        let mut i = 0;
        while i < self.pending_shatters.len() {
            if self.pending_shatters[i].1 > 0 {
                self.pending_shatters[i].1 -= 1;
            }
            if self.pending_shatters[i].1 == 0 {
                let (obs_idx, _) = self.pending_shatters.swap_remove(i);
                self.destroy_obstacle(obs_idx);
            } else {
                i += 1;
            }
        }
    }

    #[inline]
    pub fn record(&self) -> &ArenaRecord {
        &self.bank.arenas[self.arena_idx]
    }

    #[inline]
    pub fn obstacles(&self) -> &[ObstacleRec] {
        let r = self.record();
        let off = r.obs_off as usize;
        &self.bank.obstacles[off..off + r.obs_cnt as usize]
    }

    #[inline]
    pub fn lights(&self) -> &[LightRec] {
        let r = self.record();
        let off = r.light_off as usize;
        &self.bank.lights[off..off + r.light_cnt as usize]
    }

    #[inline]
    pub fn webs(&self) -> &[WebRec] {
        let r = self.record();
        let off = r.web_off as usize;
        &self.bank.webs[off..off + r.web_cnt as usize]
    }

    #[inline]
    pub fn spawns(&self) -> &[SpawnRec] {
        let r = self.record();
        let off = r.spawn_off as usize;
        &self.bank.spawns[off..off + r.spawn_cnt as usize]
    }

    #[inline]
    pub fn is_obstacle_destroyed(&self, local_idx: usize) -> bool {
        if local_idx >= 256 {
            return false;
        }
        ((self.obs_destroyed[local_idx >> 6] >> (local_idx & 63)) & 1) != 0
    }

    #[inline]
    pub fn destroy_obstacle(&mut self, local_idx: usize) {
        if local_idx < 256 && !self.is_obstacle_destroyed(local_idx) {
            self.obs_destroyed[local_idx >> 6] |= 1u64 << (local_idx & 63);
            self.obstacles_shattered += 1;
        }
    }

    #[inline]
    fn grid_test(grid: &[u64; 64], origin_x: f32, origin_z: f32, x: f32, z: f32) -> bool {
        let ix = (x - origin_x).floor() as i32;
        let iz = (z - origin_z).floor() as i32;
        if (0..64).contains(&ix) && (0..64).contains(&iz) {
            ((grid[iz as usize] >> (ix as u32)) & 1) != 0
        } else {
            false
        }
    }

    #[inline]
    pub fn is_passable(&self, x: f32, z: f32) -> bool {
        let r = self.record();
        Self::grid_test(&r.passable_grid, r.origin_x, r.origin_z, x, z)
    }

    #[inline]
    pub fn is_on_road(&self, x: f32, z: f32) -> bool {
        let r = self.record();
        Self::grid_test(&r.road_grid, r.origin_x, r.origin_z, x, z)
    }

    #[inline]
    pub fn is_on_web(&self, x: f32, z: f32) -> bool {
        let r = self.record();
        if Self::grid_test(&r.web_grid, r.origin_x, r.origin_z, x, z) {
            return true;
        }
        for w in self.webs() {
            if dist_sq(x, z, w.x, w.z) <= w.radius * w.radius {
                return true;
            }
        }
        false
    }

    /// Ambient light radius remaining at `(x, z)` from arena lights & campfires (excluding player/ground lights).
    pub fn ambient_light_at(&self, x: f32, z: f32) -> f32 {
        let mut best = 0.0f32;
        for l in self.lights() {
            let lit = if (l.flags & LIGHT_FLAG_NIGHTMARE_CYCLE) != 0 {
                self.nightmare_wild
            } else {
                true
            };
            if !lit || l.radius <= 0.1 {
                continue;
            }
            let d = dist(x, z, l.x, l.z);
            if d < l.radius {
                best = best.max(l.radius - d);
            }
        }
        for &(lx, lz, lr, _) in &self.extra_lights {
            let d = dist(x, z, lx, lz);
            if d < lr {
                best = best.max(lr - d);
            }
        }
        best
    }

    /// Clamp a point to the nearest passable cell in the arena.
    pub fn clamp_passable(&self, x: f32, z: f32) -> (f32, f32) {
        if self.is_passable(x, z) {
            return (x, z);
        }
        for &rad in &[0.5f32, 1.0, 2.0, 3.5, 6.0] {
            for &(ux, uz) in &COMPASS_16 {
                let cx = x + ux * rad;
                let cz = z + uz * rad;
                if self.is_passable(cx, cz) {
                    return (cx, cz);
                }
            }
        }
        // Binary pull toward first anchor spawn (or 0,0)
        let (ax, az) = self
            .spawns()
            .first()
            .map_or((0.0, 0.0), |s| (s.x, s.z));
        let mut lo = 0.0f32;
        let mut hi = 1.0f32;
        for _ in 0..10 {
            let mid = 0.5 * (lo + hi);
            let mx = ax + (x - ax) * mid;
            let mz = az + (z - az) * mid;
            if self.is_passable(mx, mz) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        (ax + (x - ax) * lo, az + (z - az) * lo)
    }

    /// Resolve movement with smooth cliff sliding and solid obstacle circle projection.
    /// `is_ghost = true` skips solid obstacles & cliffs (used by shadows & fliers, clamped to `[-30, 30]`).
    pub fn resolve_move(
        &self,
        prev_x: f32,
        prev_z: f32,
        raw_x: f32,
        raw_z: f32,
        phys_r: f32,
        is_ghost: bool,
    ) -> (f32, f32) {
        if is_ghost {
            return (raw_x.clamp(-30.5, 30.5), raw_z.clamp(-30.5, 30.5));
        }
        let (mut nx, mut nz) = if self.is_passable(raw_x, raw_z) {
            (raw_x, raw_z)
        } else if self.is_passable(raw_x, prev_z) {
            (raw_x, prev_z)
        } else if self.is_passable(prev_x, raw_z) {
            (prev_x, raw_z)
        } else if self.is_passable(prev_x, prev_z) {
            (prev_x, prev_z)
        } else {
            self.clamp_passable(raw_x, raw_z)
        };

        let obs = self.obstacles();
        for _ in 0..2 {
            for (i, o) in obs.iter().enumerate() {
                if (o.flags & OBS_FLAG_NON_SOLID) != 0 || self.is_obstacle_destroyed(i) {
                    continue;
                }
                let r = o.radius + phys_r;
                let dx = nx - o.x;
                let dz = nz - o.z;
                let d2 = dx * dx + dz * dz;
                if d2 < r * r {
                    let (ux, uz) = if d2 > 1e-10 {
                        let d = d2.sqrt();
                        (dx / d, dz / d)
                    } else {
                        let pdx = prev_x - o.x;
                        let pdz = prev_z - o.z;
                        let pd = pdx.hypot(pdz);
                        if pd > 1e-4 {
                            (pdx / pd, pdz / pd)
                        } else {
                            (1.0, 0.0)
                        }
                    };
                    nx = o.x + ux * (r + 0.01);
                    nz = o.z + uz * (r + 0.01);
                }
            }
            if !self.is_passable(nx, nz) {
                let c = self.clamp_passable(nx, nz);
                nx = c.0;
                nz = c.1;
            }
        }
        (nx, nz)
    }

    /// Rook charge collision against obstacles: queues 2-frame deferred shatter on `OBS_FLAG_DESTRUCTIBLE`
    /// when `speed^2 >= 42` (`>= ROOK_DESTROY_MIN_SPEED`) with exact `o.radius + rook_r` (`CX-05`: no `+0.25u` padding!),
    /// and returns `true` if the Rook slammed into a non-destructible `OBS_FLAG_CHARGE_BARRIER`!
    pub fn rook_charge_obstacles(&mut self, rx: f32, rz: f32, rook_r: f32, speed: f32) -> bool {
        let mut hit_barrier = false;
        let obs_len = self.record().obs_cnt as usize;
        let obs_off = self.record().obs_off as usize;
        for i in 0..obs_len {
            if self.is_obstacle_destroyed(i) {
                continue;
            }
            let o = self.bank.obstacles[obs_off + i];
            if (o.flags & OBS_FLAG_NON_SOLID) != 0 {
                continue;
            }
            let rr = o.radius + rook_r;
            if dist_sq(rx, rz, o.x, o.z) <= rr * rr {
                if (o.flags & OBS_FLAG_DESTRUCTIBLE) != 0
                    && speed * speed >= 42.0
                {
                    if !self.pending_shatters.iter().any(|&(idx, _)| idx == i) {
                        self.pending_shatters.push((i, 2));
                    }
                } else if (o.flags & OBS_FLAG_CHARGE_BARRIER) != 0 {
                    hit_barrier = true;
                }
            }
        }
        hit_barrier
    }

    /// Exact `combat_v1` 16-ray sensor (`[16][4]` = `[ground_obs_clr/20, web_clr/20, light_cov, road_ahead]`).
    ///
    /// Enforces the `rev 11` escape-hemisphere invariant: obstacle clipping tests strictly
    /// **`proj > 0.0`** so brushing an obstacle NEVER zeros backward escape rays!
    pub fn compute_rays16(
        &self,
        px: f32,
        pz: f32,
        player_lit_r: f32,
        holding_lit_hand: bool,
        dynamic_lights: &[(f32, f32, f32)],
    ) -> [[f32; 4]; NUM_RAYS] {
        let mut out = [[0.0f32; 4]; NUM_RAYS];
        let obs = self.obstacles();
        let start_on_web = self.is_on_web(px, pz);
        // P0-1 exact 1:1 parity with `dataset.py:1624` and `mod/modmain.lua:5982`:
        // holding a lit hand light (torch or lantern) guarantees light everywhere (`light_cov = 1.0`).
        let full_day_light = !self.needs_light || holding_lit_hand || player_lit_r >= RAY_LIGHT_DIST;

        for (i, &(dx, dz)) in COMPASS_16.iter().enumerate() {
            // 1. Ground passability ray march (`0.5u` step + 2-step binary refine to `0.125u`).
            let mut clr = RAY_MAX_DIST;
            let mut d = 0.5f32;
            while d <= RAY_MAX_DIST {
                if !self.is_passable(px + dx * d, pz + dz * d) {
                    let mut lo = d - 0.5;
                    let mut hi = d;
                    for _ in 0..2 {
                        let mid = 0.5 * (lo + hi);
                        if self.is_passable(px + dx * mid, pz + dz * mid) {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    clr = lo;
                    break;
                }
                d += 0.5;
            }

            // 2. Solid obstacle ray clipping with STRICT `proj > 0.0` escape-hemisphere invariant!
            for (oi, o) in obs.iter().enumerate() {
                if (o.flags & OBS_FLAG_NON_SOLID) != 0 || self.is_obstacle_destroyed(oi) {
                    continue;
                }
                let ox = o.x - px;
                let oz = o.z - pz;
                let proj = ox * dx + oz * dz;
                if proj <= 0.0 || proj >= clr + o.radius + WILSON_PHYSICS_RADIUS {
                    continue;
                }
                let eff_r = o.radius + WILSON_PHYSICS_RADIUS;
                let perp_sq = (ox * ox + oz * oz) - proj * proj;
                let r_sq = eff_r * eff_r;
                if perp_sq < r_sq {
                    let hit_d = (proj - (r_sq - perp_sq).sqrt()).max(0.0);
                    if hit_d < clr {
                        clr = hit_d;
                    }
                }
            }

            // 3. Web clearance along ray (`0.0` if currently on web, `1.0` if clear all `20u`).
            let web_clr = if start_on_web {
                0.0
            } else {
                let mut wc = RAY_MAX_DIST;
                let mut wd = 0.5f32;
                let max_w = clr.min(RAY_MAX_DIST);
                while wd <= max_w {
                    if self.is_on_web(px + dx * wd, pz + dz * wd) {
                        wc = wd - 0.5;
                        break;
                    }
                    wd += 0.5;
                }
                wc
            };

            // 4. Light coverage fraction over `[0, min(8.0, clr)]`.
            let light_cov = if full_day_light {
                1.0
            } else {
                let span = clr.min(RAY_LIGHT_DIST);
                if span <= 0.25 {
                    if self.point_is_lit(px, pz, player_lit_r, dynamic_lights) {
                        1.0
                    } else {
                        0.0
                    }
                } else {
                    const SAMPLES: usize = 8;
                    let mut lit_hits = 0u32;
                    for s in 1..=SAMPLES {
                        let sd = span * (s as f32) / (SAMPLES as f32);
                        if self.point_is_lit(px + dx * sd, pz + dz * sd, player_lit_r, dynamic_lights)
                        {
                            lit_hits += 1;
                        }
                    }
                    (lit_hits as f32) / (SAMPLES as f32)
                }
            };

            // 5. Road ahead in `[1.0, min(6.0, clr)]`.
            let mut road_ahead = 0.0f32;
            let road_end = clr.min(RAY_ROAD_MAX_DIST);
            if road_end >= RAY_ROAD_MIN_DIST {
                let mut rd = RAY_ROAD_MIN_DIST;
                while rd <= road_end {
                    if self.is_on_road(px + dx * rd, pz + dz * rd) {
                        road_ahead = 1.0;
                        break;
                    }
                    rd += 1.0;
                }
            }

            out[i] = [
                (clr / RAY_MAX_DIST).clamp(0.0, 1.0),
                (web_clr / RAY_MAX_DIST).clamp(0.0, 1.0),
                light_cov,
                road_ahead,
            ];
        }
        out
    }

    #[inline]
    fn point_is_lit(
        &self,
        x: f32,
        z: f32,
        player_lit_r: f32,
        dynamic_lights: &[(f32, f32, f32)],
    ) -> bool {
        if !self.needs_light {
            return true;
        }
        for &(lx, lz, lr) in dynamic_lights {
            if lr > 0.05 && dist_sq(x, z, lx, lz) <= lr * lr {
                return true;
            }
        }
        let _ = player_lit_r; // Player hand/glow light is included in `dynamic_lights` at `(px, pz, player_lit_r)`.
        self.ambient_light_at(x, z) > 0.05
    }
}
