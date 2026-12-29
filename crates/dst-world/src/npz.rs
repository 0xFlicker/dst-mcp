//! Pure-Rust ZIP + NumPy `.npy` reader and deterministic playable-world hydrator for `dst-mcp`'s
//! 1:1 native-tile MapUNet dataset (`<dst-mcp>/.local/map_dataset/{surface,caves}/*.npz`).
//!
//! Zero Python dependency. Verifies `TAXONOMY_HASH = "3ad1b680272899b5"` and `width/height <= 512`.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use byteorder::{ByteOrder, LittleEndian};
use dst_core::{DeterministicRng, Vec3};
use zip::ZipArchive;

use crate::error::WorldError;
use crate::ground_creep::GroundCreep;
use crate::roads::RoadManager;
use crate::tile_groups::world_tiles;
use crate::topology::{TopologyGraph, TopologyNode};
use crate::world_map::WorldMap;
use crate::{HydratedEntity, LoadedWorld, ShardKind};

pub const TAXONOMY_HASH: &str = "3ad1b680272899b5";
pub const MAX_MAP_DIM: u32 = 512;
const MAX_NPZ_ENTRY_BYTES: usize = 16 * 1024 * 1024;
const MAX_NPZ_AGGREGATE_BYTES: usize = 64 * 1024 * 1024;

/// Canonical 17 Overworld biome channels matching `map_model/taxonomy.py`.
pub const SURFACE_BIOMES: [&str; 17] = [
    "biome_spawn_grassland",
    "biome_pig_king",
    "biome_deciduous_other",
    "biome_rocky_gold",
    "biome_savanna",
    "biome_swamp",
    "biome_forest",
    "biome_dragonfly_desert",
    "biome_oasis_desert",
    "biome_bees",
    "biome_pig_village",
    "biome_spider_quarry",
    "biome_mosaic_meadow",
    "biome_lunar_island",
    "biome_ocean_coastal",
    "biome_ocean_deep",
    "biome_land_passable",
];

/// Canonical representative prefab for each of the 26 Overworld POI channels.
pub const SURFACE_POI_PREFABS: [&str; 26] = [
    "pigking",
    "pighouse",
    "pigtorch",
    "grass",
    "rock2",
    "rock1",
    "sapling",
    "berrybush",
    "reeds",
    "evergreen",
    "deciduoustree",
    "beefalo",
    "spiderden",
    "tallbirdnest",
    "beehive",
    "walrus_camp",
    "cave_entrance",
    "wormhole",
    "knight",
    "moonbase",
    "statueglommer",
    "dragonfly_spawner",
    "oasislake",
    "cactus",
    "gravestone",
    "resurrectionstone",
];

/// Canonical 18 Caves biome channels matching `map_model/taxonomy.py`.
pub const CAVES_BIOMES: [&str; 18] = [
    "biome_mud",
    "biome_ruins_all",
    "biome_ruins_wilds",
    "biome_ruins_village",
    "biome_ruins_military",
    "biome_ruins_sacred",
    "biome_labyrinth",
    "biome_atrium",
    "biome_blue_mushtree",
    "biome_green_mushtree",
    "biome_red_mushtree",
    "biome_lunar_grotto",
    "biome_archive",
    "biome_bat_cave",
    "biome_rocky_spillagmite",
    "biome_sinkhole_forest",
    "biome_cave_swamp_bunny",
    "biome_land_passable",
];

/// Canonical representative prefab for each of the 20 Caves POI channels.
pub const CAVES_POI_PREFABS: [&str; 20] = [
    "flower_cave",
    "wormlight_plant",
    "ancient_altar",
    "minotaur",
    "lichen",
    "cave_banana_tree",
    "cave_exit",
    "tentacle_pillar",
    "monkeybarrel",
    "dropperweb",
    "rabbithouse",
    "spiderhole",
    "slurtlehole",
    "stalagmite",
    "mushtree_tall",
    "rook_nightmare",
    "nightmarelight",
    "toadstool_cap",
    "archive_orchestrina_main",
    "cave_fern",
];

/// Decoded contents of a single `.npz` file from `map_dataset`.
#[derive(Clone, Debug)]
pub struct NpzMapData {
    pub shard: ShardKind,
    pub taxonomy_hash: String,
    pub width: u32,
    pub height: u32,
    /// Row-major `height * width` exact `WORLD_TILES` IDs.
    pub tiles: Vec<u16>,
    /// Unpacked `height * width` binary road mask (`0` or `1`).
    pub roads: Vec<u8>,
    /// Unpacked `[num_biomes][height * width]` binary biome masks (`0` or `1`).
    pub biomes: Vec<Vec<u8>>,
    /// Sparse `(poi_idx, ty, tx)` entity records.
    pub poi_coords: Vec<(i16, i16, i16)>,
    /// Spawn anchor `(ty, tx)` coordinates (`multiplayer_portal` or `cave_exit`).
    pub spawn_tiles: Vec<(i16, i16)>,
}

impl NpzMapData {
    /// Loads and validates a compressed `.npz` file using pure-Rust ZIP + `.npy` parsing.
    pub fn load(path: &Path) -> Result<Self, WorldError> {
        let file = File::open(path).map_err(|e| WorldError::io(path, e))?;
        let mut archive = ZipArchive::new(file)?;

        let mut total_read = 0usize;
        let shard_str = read_npy_string(&mut archive, "shard.npy", &mut total_read)?;
        let taxonomy_hash = read_npy_string(&mut archive, "taxonomy_hash.npy", &mut total_read)?;
        if taxonomy_hash != TAXONOMY_HASH {
            return Err(WorldError::Npz(format!(
                "taxonomy_hash mismatch: got {taxonomy_hash:?}, expected {TAXONOMY_HASH:?}"
            )));
        }

        let shard = match shard_str.as_str() {
            "surface" => ShardKind::Surface,
            "caves" => ShardKind::Caves,
            other => {
                return Err(WorldError::Npz(format!(
                    "unsupported shard {other:?} in .npz"
                )));
            }
        };

        let raw_w = read_npy_i32_scalar(&mut archive, "width.npy", &mut total_read)?;
        let raw_h = read_npy_i32_scalar(&mut archive, "height.npy", &mut total_read)?;
        if raw_w <= 0 || raw_h <= 0 || (raw_w as u32) > MAX_MAP_DIM || (raw_h as u32) > MAX_MAP_DIM {
            return Err(WorldError::Npz(format!(
                "invalid .npz dimensions {raw_w}x{raw_h} (must be 1..={MAX_MAP_DIM})"
            )));
        }
        let width = raw_w as u32;
        let height = raw_h as u32;
        let n_pix = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| WorldError::Npz(format!("pixel count overflow: {width}x{height}")))?;
        let expected_packed_bytes = n_pix.div_ceil(8);

        let (tiles_shape, tiles) = read_npy_u16(&mut archive, "tiles.npy", &mut total_read)?;
        if tiles_shape != [height as usize, width as usize] || tiles.len() != n_pix {
            return Err(WorldError::Npz(format!(
                "tiles.npy shape mismatch: {tiles_shape:?} vs [{height}, {width}]"
            )));
        }

        let (roads_shape, roads_packed) =
            read_npy_u8(&mut archive, "roads_packed.npy", &mut total_read)?;
        if roads_shape.len() != 1 || roads_packed.len() != expected_packed_bytes {
            return Err(WorldError::Npz(format!(
                "roads_packed.npy size mismatch: shape={roads_shape:?} len={} expected={expected_packed_bytes}",
                roads_packed.len()
            )));
        }
        let roads = unpack_bits_msb(&roads_packed, n_pix);

        let (biomes_shape, biomes_packed) =
            read_npy_u8(&mut archive, "biomes_packed.npy", &mut total_read)?;
        if biomes_shape.len() != 2 {
            return Err(WorldError::Npz(format!(
                "expected 2D biomes_packed.npy, got shape {biomes_shape:?}"
            )));
        }
        let num_biomes = biomes_shape[0];
        let packed_stride = biomes_shape[1];
        let expected_biomes = match shard {
            ShardKind::Surface => SURFACE_BIOMES.len(),
            ShardKind::Caves => CAVES_BIOMES.len(),
            ShardKind::Arena => num_biomes,
        };
        if num_biomes != expected_biomes {
            return Err(WorldError::Npz(format!(
                "biomes_packed channel count {num_biomes} != expected {expected_biomes} for {shard:?}"
            )));
        }
        if packed_stride != expected_packed_bytes {
            return Err(WorldError::Npz(format!(
                "biomes_packed stride mismatch: got {packed_stride}, expected {expected_packed_bytes}"
            )));
        }
        let expected_biome_bytes = num_biomes
            .checked_mul(packed_stride)
            .ok_or_else(|| WorldError::Npz("biomes_packed size overflow".to_string()))?;
        if biomes_packed.len() != expected_biome_bytes {
            return Err(WorldError::Npz(format!(
                "biomes_packed payload truncated: got {} bytes, expected {expected_biome_bytes}",
                biomes_packed.len()
            )));
        }
        let mut biomes = Vec::with_capacity(num_biomes);
        for b in 0..num_biomes {
            let start = b * packed_stride;
            let row = &biomes_packed[start..start + packed_stride];
            biomes.push(unpack_bits_msb(row, n_pix));
        }

        let (poi_shape, poi_flat) = read_npy_i16(&mut archive, "poi_coords.npy", &mut total_read)?;
        if poi_shape.len() != 2 || poi_shape[1] != 3 {
            return Err(WorldError::Npz(format!(
                "expected [N, 3] poi_coords.npy, got {poi_shape:?}"
            )));
        }
        let expected_poi_elems = poi_shape[0]
            .checked_mul(3)
            .ok_or_else(|| WorldError::Npz("poi_coords shape overflow".to_string()))?;
        if poi_flat.len() != expected_poi_elems {
            return Err(WorldError::Npz(format!(
                "poi_coords.npy truncated: got {} elements, expected {expected_poi_elems}",
                poi_flat.len()
            )));
        }
        let mut poi_coords = Vec::with_capacity(poi_shape[0]);
        for row in poi_flat.as_chunks::<3>().0 {
            poi_coords.push((row[0], row[1], row[2]));
        }

        let (spawn_shape, spawn_flat) =
            read_npy_i16(&mut archive, "spawn_tiles.npy", &mut total_read)?;
        if spawn_shape.len() != 2 || spawn_shape[1] != 2 {
            return Err(WorldError::Npz(format!(
                "expected [S, 2] spawn_tiles.npy, got {spawn_shape:?}"
            )));
        }
        let expected_spawn_elems = spawn_shape[0]
            .checked_mul(2)
            .ok_or_else(|| WorldError::Npz("spawn_tiles shape overflow".to_string()))?;
        if spawn_flat.len() != expected_spawn_elems {
            return Err(WorldError::Npz(format!(
                "spawn_tiles.npy truncated: got {} elements, expected {expected_spawn_elems}",
                spawn_flat.len()
            )));
        }
        let mut spawn_tiles = Vec::with_capacity(spawn_shape[0]);
        for row in spawn_flat.as_chunks::<2>().0 {
            spawn_tiles.push((row[0], row[1]));
        }

        Ok(Self {
            shard,
            taxonomy_hash,
            width,
            height,
            tiles,
            roads,
            biomes,
            poi_coords,
            spawn_tiles,
        })
    }

    /// Deterministically hydrates this `.npz` map into a playable [`LoadedWorld`].
    pub fn hydrate(&self, seed: u64) -> LoadedWorld {
        let mut rng = DeterministicRng::seed_from_u64(seed);
        let mut map = WorldMap::new(self.width, self.height, world_tiles::IMPASSABLE);
        map.tiles = self.tiles.clone();
        map.recompute_nav_islands();

        let mut roads = RoadManager::new();
        roads.set_tile_road_mask(self.width, self.height, &self.roads);

        // Synthesize minimal biome topology nodes and fill `node_id_tilemap` per biome channel.
        let mut topology = TopologyGraph::new();
        let biome_names: &[&str] = match self.shard {
            ShardKind::Surface => &SURFACE_BIOMES,
            ShardKind::Caves => &CAVES_BIOMES,
            ShardKind::Arena => &[],
        };
        for (b_idx, &b_name) in biome_names.iter().enumerate() {
            // Skip aggregate passable/ocean mask channels as node labels so land biomes win.
            if matches!(
                b_name,
                "biome_land_passable" | "biome_ocean_coastal" | "biome_ocean_deep" | "biome_ruins_all"
            ) {
                continue;
            }
            let tags = synthetic_biome_tags(b_name);
            let node_idx_one_based = (topology.nodes.len() + 1) as u16;
            topology.ids.push(b_name.to_string());
            topology.nodes.push(TopologyNode {
                id_name: b_name.to_string(),
                tags,
                ..Default::default()
            });
            if let Some(mask) = self.biomes.get(b_idx) {
                for (i, &v) in mask.iter().enumerate() {
                    if v != 0 && map.node_id_tilemap[i] == 0 {
                        map.node_id_tilemap[i] = node_idx_one_based;
                    }
                }
            }
        }

        let poi_table: &[&str] = match self.shard {
            ShardKind::Surface => &SURFACE_POI_PREFABS,
            ShardKind::Caves => &CAVES_POI_PREFABS,
            ShardKind::Arena => &[],
        };

        let mut entities = Vec::with_capacity(self.poi_coords.len() + self.spawn_tiles.len());
        for &(poi_idx, ty, tx) in &self.poi_coords {
            let Some(&prefab) = poi_table.get(poi_idx as usize) else {
                continue;
            };
            let base = map.tile_center(tx as i32, ty as i32);
            let jx = ((rng.next_f64() as f32) - 0.5) * 2.4;
            let jz = ((rng.next_f64() as f32) - 0.5) * 2.4;
            let cand = Vec3::new(base.x + jx, 0.0, base.z + jz);
            let pos = if map.is_passable_at_point(cand.x, 0.0, cand.z, false) {
                cand
            } else {
                base
            };
            entities.push(HydratedEntity {
                prefab: prefab.to_string(),
                pos,
                save_id: None,
                radius: None,
                flags: 0,
            });
        }

        let spawn_prefab = match self.shard {
            ShardKind::Surface => "multiplayer_portal",
            ShardKind::Caves => "cave_exit",
            ShardKind::Arena => "spawnpoint_multiplayer",
        };
        let mut spawn_pos = Vec3::ZERO;
        for (i, &(ty, tx)) in self.spawn_tiles.iter().enumerate() {
            let c = map.tile_center(tx as i32, ty as i32);
            if i == 0 {
                spawn_pos = c;
            }
            entities.push(HydratedEntity {
                prefab: spawn_prefab.to_string(),
                pos: c,
                save_id: None,
                radius: None,
                flags: 0,
            });
        }

        let creep = GroundCreep::new(self.width, self.height);
        let mut loaded = LoadedWorld::from_parts(
            self.shard,
            map,
            roads,
            topology,
            creep,
            spawn_pos,
            entities,
        );
        if self.shard == ShardKind::Caves {
            loaded.lights.set_ambient_colour(0.0, 0.0, 0.0);
        }
        loaded
    }
}

fn synthetic_biome_tags(biome_name: &str) -> Vec<String> {
    match biome_name {
        "biome_lunar_island" => vec!["lunacyarea".to_string()],
        "biome_ruins_wilds"
        | "biome_ruins_village"
        | "biome_ruins_military"
        | "biome_ruins_sacred"
        | "biome_labyrinth" => vec!["Nightmare".to_string()],
        "biome_atrium" => vec!["Nightmare".to_string(), "Atrium".to_string()],
        "biome_swamp" => vec!["Mist".to_string()],
        "biome_dragonfly_desert" | "biome_oasis_desert" => vec!["sandstorm".to_string()],
        _ => Vec::new(),
    }
}

fn unpack_bits_msb(packed: &[u8], count: usize) -> Vec<u8> {
    let mut out = vec![0u8; count];
    for (i, slot) in out.iter_mut().enumerate() {
        let byte = packed.get(i >> 3).copied().unwrap_or(0);
        *slot = (byte >> (7 - (i & 7))) & 1;
    }
    out
}

// ---------------------------------------------------------------------------
// Minimal Pure-Rust NumPy `.npy` v1.0 / v2.0 / v3.0 Parser
// ---------------------------------------------------------------------------

struct NpyRaw {
    descr: String,
    shape: Vec<usize>,
    data: Vec<u8>,
}

fn checked_shape_elems(shape: &[usize], entry_name: &str) -> Result<usize, WorldError> {
    let mut prod = 1usize;
    for &dim in shape {
        prod = prod.checked_mul(dim).ok_or_else(|| {
            WorldError::Npz(format!("{entry_name}: shape product overflow ({shape:?})"))
        })?;
    }
    Ok(prod)
}

fn read_npy_raw(
    archive: &mut ZipArchive<File>,
    entry_name: &str,
    total_read: &mut usize,
) -> Result<NpyRaw, WorldError> {
    let entry = archive
        .by_name(entry_name)
        .map_err(|e| WorldError::Npz(format!("missing {entry_name}: {e}")))?;
    let remaining_budget = MAX_NPZ_AGGREGATE_BYTES.saturating_sub(*total_read);
    let cap = MAX_NPZ_ENTRY_BYTES.min(remaining_budget);
    let mut buf = Vec::new();
    entry
        .take((cap as u64).saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| WorldError::Npz(format!("read {entry_name}: {e}")))?;
    if buf.len() > cap {
        return Err(WorldError::Npz(format!(
            "{entry_name}: exceeds decompressed archive byte budget ({cap} bytes)"
        )));
    }
    *total_read = total_read.saturating_add(buf.len());

    if buf.len() < 10 || &buf[0..6] != b"\x93NUMPY" {
        return Err(WorldError::Npz(format!(
            "{entry_name}: invalid .npy magic"
        )));
    }
    let major = buf[6];
    let (hdr_len, hdr_start) = match major {
        1 => (LittleEndian::read_u16(&buf[8..10]) as usize, 10usize),
        2 | 3 => {
            if buf.len() < 12 {
                return Err(WorldError::Npz(format!(
                    "{entry_name}: truncated v{major} header"
                )));
            }
            (LittleEndian::read_u32(&buf[8..12]) as usize, 12usize)
        }
        other => {
            return Err(WorldError::Npz(format!(
                "{entry_name}: unsupported .npy major version {other}"
            )));
        }
    };
    let data_start = hdr_start
        .checked_add(hdr_len)
        .ok_or_else(|| WorldError::Npz(format!("{entry_name}: header length overflow")))?;
    if data_start > buf.len() {
        return Err(WorldError::Npz(format!(
            "{entry_name}: .npy header extends past EOF"
        )));
    }
    let hdr_str = std::str::from_utf8(&buf[hdr_start..data_start])
        .map_err(|e| WorldError::Npz(format!("{entry_name}: non-UTF8 header: {e}")))?;

    let descr = parse_npy_header_str_field(hdr_str, "'descr'")
        .ok_or_else(|| WorldError::Npz(format!("{entry_name}: missing 'descr' in header")))?;
    let shape = parse_npy_header_shape(hdr_str)
        .ok_or_else(|| WorldError::Npz(format!("{entry_name}: missing 'shape' in header")))?;
    let data = buf[data_start..].to_vec();
    Ok(NpyRaw { descr, shape, data })
}

fn parse_npy_header_str_field(hdr: &str, key: &str) -> Option<String> {
    let idx = hdr.find(key)?;
    let rest = &hdr[idx + key.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let quote = after.as_bytes().first().copied()?;
    if quote != b'\'' && quote != b'"' {
        return None;
    }
    let body = &after[1..];
    let end = body.find(quote as char)?;
    Some(body[..end].to_string())
}

fn parse_npy_header_shape(hdr: &str) -> Option<Vec<usize>> {
    let idx = hdr.find("'shape'")?;
    let rest = &hdr[idx + "'shape'".len()..];
    let open = rest.find('(')?;
    let close = rest[open + 1..].find(')')?;
    let inside = rest[open + 1..open + 1 + close].trim();
    if inside.is_empty() {
        return Some(Vec::new());
    }
    let mut dims = Vec::new();
    for part in inside.split(',') {
        let p = part.trim();
        if !p.is_empty() {
            dims.push(p.parse::<usize>().ok()?);
        }
    }
    Some(dims)
}

fn read_npy_string(
    archive: &mut ZipArchive<File>,
    name: &str,
    total_read: &mut usize,
) -> Result<String, WorldError> {
    let raw = read_npy_raw(archive, name, total_read)?;
    if let Some(rest) = raw.descr.strip_prefix("<U") {
        let chars: usize = rest.parse().map_err(|_| {
            WorldError::Npz(format!("{name}: invalid unicode dtype {}", raw.descr))
        })?;
        let expected = chars
            .checked_mul(4)
            .ok_or_else(|| WorldError::Npz(format!("{name}: unicode dtype overflow")))?;
        if raw.data.len() != expected {
            return Err(WorldError::Npz(format!(
                "{name}: unicode payload size {} != expected {expected}",
                raw.data.len()
            )));
        }
        let mut s = String::new();
        for chunk in raw.data.as_chunks::<4>().0 {
            let cp = LittleEndian::read_u32(chunk);
            if cp == 0 {
                break;
            }
            if let Some(ch) = char::from_u32(cp) {
                s.push(ch);
            }
        }
        Ok(s)
    } else if let Some(rest) = raw.descr.strip_prefix("|S").or_else(|| raw.descr.strip_prefix('S')) {
        let expected: usize = rest
            .parse()
            .map_err(|_| WorldError::Npz(format!("{name}: invalid bytes dtype {}", raw.descr)))?;
        if raw.data.len() != expected {
            return Err(WorldError::Npz(format!(
                "{name}: bytes payload size {} != expected {expected}",
                raw.data.len()
            )));
        }
        let end = raw
            .data
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(raw.data.len());
        Ok(String::from_utf8_lossy(&raw.data[..end]).into_owned())
    } else {
        Err(WorldError::Npz(format!(
            "{name}: expected unicode/bytes dtype, got {}",
            raw.descr
        )))
    }
}

fn read_npy_i32_scalar(
    archive: &mut ZipArchive<File>,
    name: &str,
    total_read: &mut usize,
) -> Result<i32, WorldError> {
    let raw = read_npy_raw(archive, name, total_read)?;
    let elems = checked_shape_elems(&raw.shape, name)?;
    if elems != 1 {
        return Err(WorldError::Npz(format!(
            "{name}: expected scalar (1 element), got shape {:?}",
            raw.shape
        )));
    }
    match raw.descr.as_str() {
        "<i4" | "i4" if raw.data.len() == 4 => Ok(LittleEndian::read_i32(&raw.data[..4])),
        "<i8" | "i8" if raw.data.len() == 8 => {
            let v = LittleEndian::read_i64(&raw.data[..8]);
            i32::try_from(v).map_err(|_| {
                WorldError::Npz(format!("{name}: i64 scalar {v} out of i32 range"))
            })
        }
        other => Err(WorldError::Npz(format!(
            "{name}: expected int scalar, got {other} ({} bytes)",
            raw.data.len()
        ))),
    }
}

fn read_npy_u8(
    archive: &mut ZipArchive<File>,
    name: &str,
    total_read: &mut usize,
) -> Result<(Vec<usize>, Vec<u8>), WorldError> {
    let raw = read_npy_raw(archive, name, total_read)?;
    if raw.descr != "|u1" && raw.descr != "u1" {
        return Err(WorldError::Npz(format!(
            "{name}: expected |u1, got {}",
            raw.descr
        )));
    }
    let expected = checked_shape_elems(&raw.shape, name)?;
    if raw.data.len() != expected {
        return Err(WorldError::Npz(format!(
            "{name}: u8 payload length {} != expected {expected} for shape {:?}",
            raw.data.len(),
            raw.shape
        )));
    }
    Ok((raw.shape, raw.data))
}

fn read_npy_u16(
    archive: &mut ZipArchive<File>,
    name: &str,
    total_read: &mut usize,
) -> Result<(Vec<usize>, Vec<u16>), WorldError> {
    let raw = read_npy_raw(archive, name, total_read)?;
    if raw.descr != "<u2" {
        return Err(WorldError::Npz(format!(
            "{name}: expected <u2, got {}",
            raw.descr
        )));
    }
    let expected_elems = checked_shape_elems(&raw.shape, name)?;
    let expected_bytes = expected_elems
        .checked_mul(2)
        .ok_or_else(|| WorldError::Npz(format!("{name}: u16 byte length overflow")))?;
    if raw.data.len() != expected_bytes {
        return Err(WorldError::Npz(format!(
            "{name}: u16 payload length {} != expected {expected_bytes} for shape {:?}",
            raw.data.len(),
            raw.shape
        )));
    }
    let mut out = vec![0u16; expected_elems];
    LittleEndian::read_u16_into(&raw.data, &mut out);
    Ok((raw.shape, out))
}

fn read_npy_i16(
    archive: &mut ZipArchive<File>,
    name: &str,
    total_read: &mut usize,
) -> Result<(Vec<usize>, Vec<i16>), WorldError> {
    let raw = read_npy_raw(archive, name, total_read)?;
    if raw.descr != "<i2" {
        return Err(WorldError::Npz(format!(
            "{name}: expected <i2, got {}",
            raw.descr
        )));
    }
    let expected_elems = checked_shape_elems(&raw.shape, name)?;
    let expected_bytes = expected_elems
        .checked_mul(2)
        .ok_or_else(|| WorldError::Npz(format!("{name}: i16 byte length overflow")))?;
    if raw.data.len() != expected_bytes {
        return Err(WorldError::Npz(format!(
            "{name}: i16 payload length {} != expected {expected_bytes} for shape {:?}",
            raw.data.len(),
            raw.shape
        )));
    }
    let mut out = vec![0i16; expected_elems];
    LittleEndian::read_i16_into(&raw.data, &mut out);
    Ok((raw.shape, out))
}
