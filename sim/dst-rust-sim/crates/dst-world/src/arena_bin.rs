//! Binary reader and playable-world hydrator for `DSTCA001` v1 combat arena banks
//! (`<dst-mcp>/.local/combat_arenas/{train,val,test}.bin`, 4,552 total `64x64u` arenas).

use std::fs;
use std::path::Path;

use byteorder::{ByteOrder, LittleEndian};
use dst_core::{DeterministicRng, Guid, Vec3};

use crate::error::WorldError;
use crate::ground_creep::{CreepCircle, GroundCreep};
use crate::light::LightEmitter;
use crate::roads::RoadManager;
use crate::tile_groups::world_tiles;
use crate::topology::TopologyGraph;
use crate::world_map::{SubtileArenaMask, WorldMap};
use crate::{HydratedEntity, LoadedWorld, ShardKind};

const PLAYER_RADIUS: f32 = 0.5;

fn clears_terrain(mask: &SubtileArenaMask, x: f32, z: f32) -> bool {
    let r = PLAYER_RADIUS;
    let cell = mask.grid_res;
    let side = mask.dim as f32 * cell;
    if !mask.is_passable(x, z)
        || x - r < mask.origin_x
        || z - r < mask.origin_z
        || x + r > mask.origin_x + side
        || z + r > mask.origin_z + side
    {
        return false;
    }
    let cells = |v: f32, origin: f32| {
        ((v - r - origin) / cell) as usize..=(((v + r - origin) / cell) as usize).min(mask.dim - 1)
    };
    for iz in cells(z, mask.origin_z) {
        for ix in cells(x, mask.origin_x) {
            if mask.passable_grid[iz] & (1 << ix) != 0 {
                continue;
            }
            let left = mask.origin_x + ix as f32 * cell;
            let top = mask.origin_z + iz as f32 * cell;
            let dx = x - x.clamp(left, left + cell);
            let dz = z - z.clamp(top, top + cell);
            if dx * dx + dz * dz < r * r {
                return false;
            }
        }
    }
    true
}

pub const DSTCA_MAGIC: [u8; 8] = *b"DSTCA001";
pub const DSTCA_VERSION: u32 = 1;
pub const HEADER_BYTES: usize = 64;
pub const ARENA_STRIDE_BYTES: usize = 1600;
pub const ITEM_STRIDE_BYTES: usize = 16;

/// One 1,600-byte `ArenaRecord` from a `DSTCA001` bank.
#[derive(Clone, Debug)]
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

/// 16-byte obstacle record (`<fffBBH`).
#[derive(Clone, Copy, Debug)]
pub struct ObstacleRec {
    pub x: f32,
    pub z: f32,
    pub radius: f32,
    pub kind: u8,
    pub flags: u8,
}

/// 16-byte light record (`<fffBBH`).
#[derive(Clone, Copy, Debug)]
pub struct LightRec {
    pub x: f32,
    pub z: f32,
    pub radius: f32,
    pub kind: u8,
    pub flags: u8,
}

/// 16-byte web creep zone record (`<fffBBH`).
#[derive(Clone, Copy, Debug)]
pub struct WebRec {
    pub x: f32,
    pub z: f32,
    pub radius: f32,
    pub kind: u8,
    pub flags: u8,
}

/// 16-byte spawn anchor record (`<fffBBH`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpawnRec {
    pub x: f32,
    pub z: f32,
    pub clearance: f32,
    pub role: u8,
    pub flags: u8,
}

/// In-memory parsed `DSTCA001` v1 combat arena bank.
#[derive(Clone, Debug)]
pub struct CombatArenaBank {
    pub version: u32,
    pub split: u32,
    pub arenas: Vec<ArenaRecord>,
    pub obstacles: Vec<ObstacleRec>,
    pub lights: Vec<LightRec>,
    pub webs: Vec<WebRec>,
    pub spawns: Vec<SpawnRec>,
}

impl CombatArenaBank {
    pub fn open(path: &Path) -> Result<Self, WorldError> {
        let bytes = fs::read(path).map_err(|e| WorldError::io(path, e))?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(buf: &[u8]) -> Result<Self, WorldError> {
        if buf.len() < HEADER_BYTES {
            return Err(WorldError::ArenaBin(format!(
                "file too small: {} bytes (need >= {HEADER_BYTES})",
                buf.len()
            )));
        }
        if buf[0..8] != DSTCA_MAGIC {
            return Err(WorldError::ArenaBin("invalid DSTCA001 magic".to_string()));
        }
        let version = LittleEndian::read_u32(&buf[8..12]);
        if version != DSTCA_VERSION {
            return Err(WorldError::ArenaBin(format!(
                "unsupported DSTCA001 version {version} (expected {DSTCA_VERSION})"
            )));
        }
        let split = LittleEndian::read_u32(&buf[12..16]);
        let num_arenas = LittleEndian::read_u32(&buf[16..20]) as usize;
        let num_obstacles = LittleEndian::read_u32(&buf[20..24]) as usize;
        let num_lights = LittleEndian::read_u32(&buf[24..28]) as usize;
        let num_webs = LittleEndian::read_u32(&buf[28..32]) as usize;
        let num_spawns = LittleEndian::read_u32(&buf[32..36]) as usize;
        let arena_stride = LittleEndian::read_u32(&buf[36..40]) as usize;
        let obs_stride = LittleEndian::read_u32(&buf[40..44]) as usize;
        let light_stride = LittleEndian::read_u32(&buf[44..48]) as usize;
        let web_stride = LittleEndian::read_u32(&buf[48..52]) as usize;
        let spawn_stride = LittleEndian::read_u32(&buf[52..56]) as usize;

        if arena_stride != ARENA_STRIDE_BYTES
            || obs_stride != ITEM_STRIDE_BYTES
            || light_stride != ITEM_STRIDE_BYTES
            || web_stride != ITEM_STRIDE_BYTES
            || spawn_stride != ITEM_STRIDE_BYTES
        {
            return Err(WorldError::ArenaBin(format!(
                "unexpected strides: arena={arena_stride}, obs={obs_stride}, light={light_stride}, web={web_stride}, spawn={spawn_stride}"
            )));
        }

        let expected_len = HEADER_BYTES
            + num_arenas * ARENA_STRIDE_BYTES
            + (num_obstacles + num_lights + num_webs + num_spawns) * ITEM_STRIDE_BYTES;
        if buf.len() < expected_len {
            return Err(WorldError::ArenaBin(format!(
                "truncated DSTCA001 bank: {} bytes < expected {expected_len}",
                buf.len()
            )));
        }

        let mut cursor = HEADER_BYTES;
        let mut arenas = Vec::with_capacity(num_arenas);
        for _ in 0..num_arenas {
            let r = &buf[cursor..cursor + ARENA_STRIDE_BYTES];
            cursor += ARENA_STRIDE_BYTES;
            let mut passable_grid = [0u64; 64];
            let mut road_grid = [0u64; 64];
            let mut web_grid = [0u64; 64];
            LittleEndian::read_u64_into(&r[64..576], &mut passable_grid);
            LittleEndian::read_u64_into(&r[576..1088], &mut road_grid);
            LittleEndian::read_u64_into(&r[1088..1600], &mut web_grid);

            if u32::from(r[4]) != split {
                return Err(WorldError::ArenaBin(format!(
                    "arena {} split {} differs from bank split {split}",
                    arenas.len(),
                    r[4]
                )));
            }
            arenas.push(ArenaRecord {
                id: LittleEndian::read_u32(&r[0..4]),
                split: r[4],
                shard: r[5],
                source: r[6],
                archetype: r[7],
                size_u: LittleEndian::read_f32(&r[8..12]),
                grid_res: LittleEndian::read_f32(&r[12..16]),
                origin_x: LittleEndian::read_f32(&r[16..20]),
                origin_z: LittleEndian::read_f32(&r[20..24]),
                passable_frac: LittleEndian::read_f32(&r[24..28]),
                source_world_id: LittleEndian::read_u32(&r[28..32]),
                obs_off: LittleEndian::read_u32(&r[32..36]),
                obs_cnt: LittleEndian::read_u32(&r[36..40]),
                light_off: LittleEndian::read_u32(&r[40..44]),
                light_cnt: LittleEndian::read_u32(&r[44..48]),
                web_off: LittleEndian::read_u32(&r[48..52]),
                web_cnt: LittleEndian::read_u32(&r[52..56]),
                spawn_off: LittleEndian::read_u32(&r[56..60]),
                spawn_cnt: LittleEndian::read_u32(&r[60..64]),
                passable_grid,
                road_grid,
                web_grid,
            });
        }

        let mut obstacles = Vec::with_capacity(num_obstacles);
        for _ in 0..num_obstacles {
            let r = &buf[cursor..cursor + ITEM_STRIDE_BYTES];
            cursor += ITEM_STRIDE_BYTES;
            obstacles.push(ObstacleRec {
                x: LittleEndian::read_f32(&r[0..4]),
                z: LittleEndian::read_f32(&r[4..8]),
                radius: LittleEndian::read_f32(&r[8..12]),
                kind: r[12],
                flags: r[13],
            });
        }

        let mut lights = Vec::with_capacity(num_lights);
        for _ in 0..num_lights {
            let r = &buf[cursor..cursor + ITEM_STRIDE_BYTES];
            cursor += ITEM_STRIDE_BYTES;
            lights.push(LightRec {
                x: LittleEndian::read_f32(&r[0..4]),
                z: LittleEndian::read_f32(&r[4..8]),
                radius: LittleEndian::read_f32(&r[8..12]),
                kind: r[12],
                flags: r[13],
            });
        }

        let mut webs = Vec::with_capacity(num_webs);
        for _ in 0..num_webs {
            let r = &buf[cursor..cursor + ITEM_STRIDE_BYTES];
            cursor += ITEM_STRIDE_BYTES;
            webs.push(WebRec {
                x: LittleEndian::read_f32(&r[0..4]),
                z: LittleEndian::read_f32(&r[4..8]),
                radius: LittleEndian::read_f32(&r[8..12]),
                kind: r[12],
                flags: r[13],
            });
        }

        let mut spawns = Vec::with_capacity(num_spawns);
        for _ in 0..num_spawns {
            let r = &buf[cursor..cursor + ITEM_STRIDE_BYTES];
            cursor += ITEM_STRIDE_BYTES;
            spawns.push(SpawnRec {
                x: LittleEndian::read_f32(&r[0..4]),
                z: LittleEndian::read_f32(&r[4..8]),
                clearance: LittleEndian::read_f32(&r[8..12]),
                role: r[12],
                flags: r[13],
            });
        }

        Ok(Self {
            version,
            split,
            arenas,
            obstacles,
            lights,
            webs,
            spawns,
        })
    }

    pub fn obstacles_for(&self, rec: &ArenaRecord) -> &[ObstacleRec] {
        let start = rec.obs_off as usize;
        let end = (start + rec.obs_cnt as usize).min(self.obstacles.len());
        &self.obstacles[start.min(end)..end]
    }

    pub fn lights_for(&self, rec: &ArenaRecord) -> &[LightRec] {
        let start = rec.light_off as usize;
        let end = (start + rec.light_cnt as usize).min(self.lights.len());
        &self.lights[start.min(end)..end]
    }

    pub fn webs_for(&self, rec: &ArenaRecord) -> &[WebRec] {
        let start = rec.web_off as usize;
        let end = (start + rec.web_cnt as usize).min(self.webs.len());
        &self.webs[start.min(end)..end]
    }

    pub fn spawns_for(&self, rec: &ArenaRecord) -> &[SpawnRec] {
        let start = rec.spawn_off as usize;
        let end = (start + rec.spawn_cnt as usize).min(self.spawns.len());
        &self.spawns[start.min(end)..end]
    }

    fn mask(rec: &ArenaRecord) -> SubtileArenaMask {
        SubtileArenaMask {
            origin_x: rec.origin_x,
            origin_z: rec.origin_z,
            grid_res: rec.grid_res,
            dim: 64,
            passable_grid: rec.passable_grid,
            road_grid: rec.road_grid,
            web_grid: rec.web_grid,
        }
    }

    /// Select a player or general anchor with room for Wilson's 0.5-unit capsule.
    pub fn player_spawn(&self, rec: &ArenaRecord) -> Result<Vec3, WorldError> {
        let mask = Self::mask(rec);
        self.spawns_for(rec)
            .iter()
            .find(|s| {
                matches!(s.role, 0 | 2)
                    && clears_terrain(&mask, s.x, s.z)
                    && self.obstacles_for(rec).iter().all(|o| {
                        (s.x - o.x).powi(2) + (s.z - o.z).powi(2)
                            >= (o.radius + PLAYER_RADIUS).powi(2)
                    })
            })
            .map(|s| Vec3::new(s.x, 0.0, s.z))
            .ok_or_else(|| {
                WorldError::ArenaBin(format!("arena {} has no clear player anchor", rec.id))
            })
    }

    /// Hydrates arena `arena_index` into a playable `24x24`-tile (`96x96u`) [`LoadedWorld`] with
    /// exact 1.0u `SubtileArenaMask` passability/road/web grids and typed DST prefab entities.
    pub fn hydrate_arena(&self, arena_index: usize, seed: u64) -> Result<LoadedWorld, WorldError> {
        let rec = self
            .arenas
            .get(arena_index)
            .ok_or(WorldError::ArenaIndexOutOfBounds {
                index: arena_index,
                count: self.arenas.len(),
            })?;

        let _rng = DeterministicRng::seed_from_u64(seed);
        let shard = if rec.shard == 0 {
            ShardKind::Surface
        } else {
            ShardKind::Caves
        };
        let default_tile = archetype_default_tile(rec.archetype, shard);

        // 24x24 tiles = 96x96u centered around (0, 0), comfortably enclosing the 64x64u arena.
        let mut map = WorldMap::new(24, 24, world_tiles::IMPASSABLE);
        let mask = Self::mask(rec);
        let spawn_pos = self.player_spawn(rec)?;
        // Populate underlying coarse 4x4 terrain tiles from the 1.0u passable_grid for visual parity.
        for ty in 0..24i32 {
            for tx in 0..24i32 {
                let c = map.tile_center(tx, ty);
                // Locomotor also checks the coarse tile for road speed. A ROAD tile here
                // would grant the bonus to all 16 cells even on a one-cell-wide path.
                if mask.is_passable(c.x, c.z) {
                    map.set_tile(tx, ty, default_tile);
                } else if shard == ShardKind::Surface {
                    map.set_tile(tx, ty, world_tiles::OCEAN_COASTAL);
                } else {
                    map.set_tile(tx, ty, world_tiles::IMPASSABLE);
                }
            }
        }
        map.subtile_override = Some(mask);
        map.recompute_nav_islands();

        let roads = RoadManager::new();
        let topology = TopologyGraph::new();
        let mut creep = GroundCreep::new(24, 24);
        let mut entities = Vec::new();
        let mut synth_guid = Guid::STATIC_BASE;

        for o in self.obstacles_for(rec) {
            entities.push(HydratedEntity {
                prefab: obstacle_kind_prefab(o.kind, shard).to_string(),
                pos: Vec3::new(o.x, 0.0, o.z),
                save_id: None,
                radius: Some(o.radius),
                flags: o.flags,
                data_lua: None,
                scenario: None,
            });
        }

        let mut arena_lights = Vec::new();
        for l in self.lights_for(rec) {
            synth_guid += 1;
            entities.push(HydratedEntity {
                prefab: light_kind_prefab(l.kind).to_string(),
                pos: Vec3::new(l.x, 0.0, l.z),
                save_id: None,
                radius: Some(l.radius),
                flags: l.flags,
                data_lua: None,
                scenario: None,
            });
            arena_lights.push(LightEmitter {
                guid: Guid(synth_guid),
                enabled: true,
                pos: Vec3::new(l.x, 0.0, l.z),
                radius: l.radius.max(1.0),
                intensity: 0.75,
                falloff: 0.5,
                colour: [1.0, 0.9, 0.75],
                disable_on_scene_removal: true,
            });
        }

        for w in self.webs_for(rec) {
            synth_guid += 1;
            creep.upsert_circle(CreepCircle {
                guid: Guid(synth_guid),
                x: w.x,
                z: w.z,
                radius: w.radius,
                spawner_guid: None,
            });
            entities.push(HydratedEntity {
                prefab: web_kind_prefab(w.kind).to_string(),
                pos: Vec3::new(w.x, 0.0, w.z),
                save_id: None,
                radius: Some(w.radius),
                flags: w.flags,
                data_lua: None,
                scenario: None,
            });
        }

        let spawns = self.spawns_for(rec);
        if spawns.len() != rec.spawn_cnt as usize {
            return Err(WorldError::ArenaBin(format!(
                "arena {} references missing spawn anchors",
                rec.id
            )));
        }
        let mut loaded =
            LoadedWorld::from_parts(shard, map, roads, topology, creep, spawn_pos, entities);
        loaded.arena_spawns = spawns.to_vec();
        loaded.arena_archetype = Some(rec.archetype.into());
        if shard == ShardKind::Caves {
            loaded.lights.set_ambient_colour(0.0, 0.0, 0.0);
        }
        for le in arena_lights {
            loaded.lights.upsert_emitter(le);
        }
        Ok(loaded)
    }
}

fn archetype_default_tile(archetype: u8, shard: ShardKind) -> u16 {
    match archetype {
        0..=3 => world_tiles::GRASS,
        4 => world_tiles::ROCKY,
        5 => world_tiles::SAVANNA,
        6 => world_tiles::MARSH,
        7 => world_tiles::DECIDUOUS,
        8 => world_tiles::FOREST,
        9 => world_tiles::MUD,
        10 => world_tiles::FUNGUS,
        11 => world_tiles::UNDERROCK,
        12 | 13 => world_tiles::BRICK,
        14 => world_tiles::SINKHOLE,
        _ => {
            if shard == ShardKind::Surface {
                world_tiles::GRASS
            } else {
                world_tiles::CAVE
            }
        }
    }
}

fn obstacle_kind_prefab(kind: u8, shard: ShardKind) -> &'static str {
    match kind {
        0 => {
            if shard == ShardKind::Surface {
                "evergreen"
            } else {
                "mushtree_tall"
            }
        }
        1 => {
            if shard == ShardKind::Surface {
                "rock1"
            } else {
                "stalagmite"
            }
        }
        2 => "pillar_ruins",
        3 => {
            if shard == ShardKind::Surface {
                "pighouse"
            } else {
                "rabbithouse"
            }
        }
        4 => "ruins_statue_head",
        5 => "pond",
        _ => "rock_flintless_low",
    }
}

fn light_kind_prefab(kind: u8) -> &'static str {
    match kind {
        0 => "flower_cave",
        1 => "flower_cave_triple",
        2 => "nightmarelight",
        3 => "nightmarefissure",
        4 => "campfire",
        5 => "pigtorch",
        6 => "lava_pond",
        7 => "mushtree_tall",
        8 => "wormlight_plant",
        _ => "cavelight",
    }
}

fn web_kind_prefab(kind: u8) -> &'static str {
    match kind {
        0 => "spiderden",
        1 => "spiderhole",
        2 => "dropperweb",
        _ => "spiderden",
    }
}
