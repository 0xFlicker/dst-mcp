//! Local DST multi-frame animated sprite-sheet extractor (`ANIM v4` + `BILD v6` + `KTEX`).
//!
//! Strictly reads local Steam DST `anim/*.zip` archives (read-only) and writes rasterized
//! sprite sheets (`anim_sheets/<prefab>.png`) plus metadata (`anim_sheets/index.json`) ONLY
//! to the operator-specified output directory (typically gitignored `.local/textures/`).
//! Zero Klei assets are ever committed to this repository.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::Write;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use byteorder::{LittleEndian as Le, ReadBytesExt};
use serde::{Deserialize, Serialize};
use zip::ZipArchive;

use super::{
    atomic_write, charge, decode_ktex, output_dir, parse_ktex_header, read_zip_entry_bounded,
    reject_link, resolve_dst_data_dir, validate_stem, ExtractionBudget, KtexError, RgbaImage,
    MAX_ZIP_ENTRY_BYTES,
};

const MAX_SHEET_WIDTH: u32 = 4096;
const MAX_FRAMES_PER_CLIP: usize = 8;
const MAX_RASTER_WORK_PER_FRAME: u64 = 12_000_000;
const MAX_LOOKUP_STEPS_PER_POSE: u64 = 16_384;

/// Metadata for one logical animation clip span inside a sprite sheet.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct AnimClipSpan {
    /// Zero-based starting cell index in the packed sheet (row-major).
    pub start: u32,
    /// Number of sampled frames in this clip.
    pub count: u32,
    /// Playback frame rate (adjusted for frame sub-sampling so wall-clock cadence matches DST).
    pub fps: f32,
}

/// Metadata for one extracted actor sprite sheet (`anim_sheets/<sheet_file>`).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct AnimSheetEntry {
    pub prefab: String,
    /// Relative path under `out_dir` (e.g. `anim_sheets/gen-.../wilson.png`).
    pub path: String,
    /// Relative path under `anim_sheets/` (e.g. `gen-.../wilson.png`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sheet_file: Option<String>,
    pub frame_w: u32,
    pub frame_h: u32,
    pub cols: u32,
    pub rows: u32,
    pub total_frames: u32,
    /// Normalized `[0, 1]` horizontal foot anchor inside each frame cell.
    pub anchor_x: f32,
    /// Normalized `[0, 1]` vertical ground anchor from top of each frame cell.
    pub anchor_y: f32,
    /// Canonical in-world billboard height in DST world units.
    pub world_height: f32,
    /// Default animation FPS.
    pub fps: f32,
    /// Available camera-relative facings (subset of `["down", "side", "up"]`).
    pub facings: Vec<String>,
    /// Map: `facing -> logical_clip ("idle"|"run"|"atk"|"hit"|"death") -> AnimClipSpan`.
    pub clips: BTreeMap<String, BTreeMap<String, AnimClipSpan>>,
}

/// Root manifest written to `<out_dir>/anim_sheets/index.json`.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct AnimSheetManifest {
    pub version: u32,
    #[serde(default)]
    pub sheets: BTreeMap<String, AnimSheetEntry>,
}

#[derive(Clone, Copy)]
struct ActorSpec {
    prefab: &'static str,
    build_zip: &'static str,
    bank_zips: &'static [&'static str],
    frame_size: u32,
    world_height: f32,
    max_frames: usize,
    static_prop: bool,
    tone_ruins_magenta: bool,
    idle_clips: &'static [&'static str],
    run_clips: &'static [&'static str],
    atk_clips: &'static [&'static str],
    hit_clips: &'static [&'static str],
    death_clips: &'static [&'static str],
}

const ACTOR_SPECS: &[ActorSpec] = &[
    ActorSpec {
        prefab: "wilson",
        build_zip: "wilson",
        bank_zips: &[
            "player_idles",
            "player_basic",
            "player_attacks",
            "player_hit_darkness",
        ],
        frame_size: 128,
        world_height: 2.35,
        max_frames: 8,
        static_prop: false,
        tone_ruins_magenta: false,
        idle_clips: &["idle_loop", "idle"],
        run_clips: &["run_loop", "walk_loop"],
        atk_clips: &["atk", "punch"],
        hit_clips: &["hit", "hit_darkness"],
        death_clips: &["death", "corpse"],
    },
    ActorSpec {
        prefab: "minotaur",
        build_zip: "rook_rhino",
        bank_zips: &["rook", "rook_attacks"],
        frame_size: 160,
        world_height: 4.5,
        max_frames: 8,
        static_prop: false,
        tone_ruins_magenta: false,
        idle_clips: &["idle", "idle_loop"],
        run_clips: &["walk_loop", "run_loop"],
        atk_clips: &["atk", "gore", "bite", "jump_atk_loop"],
        hit_clips: &["hit"],
        death_clips: &["death"],
    },
    ActorSpec {
        prefab: "rook",
        build_zip: "rook_build",
        bank_zips: &["rook", "rook_attacks"],
        frame_size: 144,
        world_height: 3.4,
        max_frames: 8,
        static_prop: false,
        tone_ruins_magenta: false,
        idle_clips: &["idle", "idle_loop"],
        run_clips: &["walk_loop", "run_loop"],
        atk_clips: &["atk", "gore", "bite"],
        hit_clips: &["hit"],
        death_clips: &["death"],
    },
    ActorSpec {
        prefab: "bishop",
        build_zip: "bishop_build",
        bank_zips: &["bishop", "bishop_attack"],
        frame_size: 144,
        world_height: 3.2,
        max_frames: 8,
        static_prop: false,
        tone_ruins_magenta: false,
        idle_clips: &["idle_loop", "idle"],
        run_clips: &["walk_loop", "run_loop"],
        atk_clips: &["atk", "attack"],
        hit_clips: &["hit"],
        death_clips: &["death"],
    },
    ActorSpec {
        prefab: "knight",
        build_zip: "knight_build",
        bank_zips: &["knight"],
        frame_size: 144,
        world_height: 3.1,
        max_frames: 8,
        static_prop: false,
        tone_ruins_magenta: false,
        idle_clips: &["idle_loop", "idle"],
        run_clips: &["walk_loop", "run_loop"],
        atk_clips: &["atk", "attack"],
        hit_clips: &["hit"],
        death_clips: &["death"],
    },
    ActorSpec {
        prefab: "spider",
        build_zip: "spider_build",
        bank_zips: &["ds_spider_basic"],
        frame_size: 112,
        world_height: 1.45,
        max_frames: 6,
        static_prop: false,
        tone_ruins_magenta: false,
        idle_clips: &["idle", "idle_loop"],
        run_clips: &["walk_loop", "run_loop"],
        atk_clips: &["atk"],
        hit_clips: &["hit", "evade"],
        death_clips: &["death"],
    },
    ActorSpec {
        prefab: "spider_warrior",
        build_zip: "spider_warrior_build",
        bank_zips: &["ds_spider_basic", "ds_spider_warrior"],
        frame_size: 120,
        world_height: 1.75,
        max_frames: 6,
        static_prop: false,
        tone_ruins_magenta: false,
        idle_clips: &["idle", "idle_loop"],
        run_clips: &["walk_loop", "run_loop"],
        atk_clips: &["warrior_atk", "atk"],
        hit_clips: &["hit", "evade"],
        death_clips: &["death"],
    },
    ActorSpec {
        prefab: "tallbird",
        build_zip: "ds_tallbird_basic",
        bank_zips: &["ds_tallbird_basic"],
        frame_size: 144,
        world_height: 3.15,
        max_frames: 8,
        static_prop: false,
        tone_ruins_magenta: false,
        idle_clips: &["idle", "idle_loop"],
        run_clips: &["walk_loop", "run_loop"],
        atk_clips: &["atk", "atk_pre"],
        hit_clips: &["hit"],
        death_clips: &["death"],
    },
    ActorSpec {
        prefab: "beefalo",
        build_zip: "beefalo_build",
        bank_zips: &["beefalo_basic", "beefalo_actions"],
        frame_size: 144,
        world_height: 3.15,
        max_frames: 8,
        static_prop: false,
        tone_ruins_magenta: false,
        idle_clips: &["idle_loop", "idle"],
        run_clips: &["walk_loop", "run_loop"],
        atk_clips: &["atk", "atk_pre"],
        hit_clips: &["hit"],
        death_clips: &["death"],
    },
    ActorSpec {
        prefab: "pigman",
        build_zip: "pig_build",
        bank_zips: &["ds_pig_basic", "ds_pig_attacks", "ds_pig_actions"],
        frame_size: 128,
        world_height: 2.35,
        max_frames: 8,
        static_prop: false,
        tone_ruins_magenta: false,
        idle_clips: &["idle_loop", "idle"],
        run_clips: &["walk_loop", "run_loop"],
        atk_clips: &["atk"],
        hit_clips: &["hit"],
        death_clips: &["death"],
    },
    ActorSpec {
        prefab: "hound",
        build_zip: "hound",
        bank_zips: &["hound_basic"],
        frame_size: 120,
        world_height: 1.75,
        max_frames: 6,
        static_prop: false,
        tone_ruins_magenta: false,
        idle_clips: &["idle", "idle_loop"],
        run_clips: &["run_loop", "walk_loop"],
        atk_clips: &["atk"],
        hit_clips: &["hit"],
        death_clips: &["death"],
    },
    ActorSpec {
        prefab: "tentacle",
        build_zip: "tentacle",
        bank_zips: &["tentacle"],
        frame_size: 144,
        world_height: 3.35,
        max_frames: 6,
        static_prop: false,
        tone_ruins_magenta: false,
        idle_clips: &["breach_loop", "idle"],
        run_clips: &["ground_loop", "breach_pre"],
        atk_clips: &["atk_loop", "atk_pre"],
        hit_clips: &["hit"],
        death_clips: &["death"],
    },
    ActorSpec {
        prefab: "deerclops",
        build_zip: "deerclops_build",
        bank_zips: &["deerclops_basic", "deerclops_actions"],
        frame_size: 160,
        world_height: 5.4,
        max_frames: 8,
        static_prop: false,
        tone_ruins_magenta: false,
        idle_clips: &["idle_loop", "idle"],
        run_clips: &["walk_loop"],
        atk_clips: &["atk", "atk2"],
        hit_clips: &["hit"],
        death_clips: &["death"],
    },
    ActorSpec {
        prefab: "dragonfly",
        build_zip: "dragonfly_build",
        bank_zips: &["dragonfly_basic", "dragonfly_actions"],
        frame_size: 160,
        world_height: 4.8,
        max_frames: 8,
        static_prop: false,
        tone_ruins_magenta: false,
        idle_clips: &["idle", "idle_loop"],
        run_clips: &["walk", "walk_loop"],
        atk_clips: &["atk", "pound"],
        hit_clips: &["hit"],
        death_clips: &["death"],
    },
    ActorSpec {
        prefab: "bearger",
        build_zip: "bearger_build",
        bank_zips: &["bearger_basic", "bearger_actions"],
        frame_size: 160,
        world_height: 4.8,
        max_frames: 8,
        static_prop: false,
        tone_ruins_magenta: false,
        idle_clips: &["idle_loop", "idle"],
        run_clips: &["walk_loop", "charge_loop"],
        atk_clips: &["atk", "ground_pound"],
        hit_clips: &["hit"],
        death_clips: &["death"],
    },
    ActorSpec {
        prefab: "pillar_ruins",
        build_zip: "pillar_ruins",
        bank_zips: &["pillar_ruins"],
        frame_size: 160,
        world_height: 5.6,
        max_frames: 1,
        static_prop: true,
        tone_ruins_magenta: true,
        idle_clips: &["idle"],
        run_clips: &[],
        atk_clips: &[],
        hit_clips: &[],
        death_clips: &[],
    },
    ActorSpec {
        prefab: "wall_ruins",
        build_zip: "wall_ruins",
        bank_zips: &["wall"],
        frame_size: 128,
        world_height: 1.9,
        max_frames: 1,
        static_prop: true,
        tone_ruins_magenta: true,
        idle_clips: &["fullA", "idle"],
        run_clips: &[],
        atk_clips: &[],
        hit_clips: &[],
        death_clips: &["broken"],
    },
    ActorSpec {
        prefab: "campfire",
        build_zip: "campfire",
        bank_zips: &["campfire"],
        frame_size: 112,
        world_height: 1.5,
        max_frames: 1,
        static_prop: true,
        tone_ruins_magenta: false,
        idle_clips: &["idle", "preview"],
        run_clips: &[],
        atk_clips: &[],
        hit_clips: &[],
        death_clips: &["dead"],
    },
    ActorSpec {
        prefab: "evergreen",
        build_zip: "evergreen_new",
        bank_zips: &["evergreen_short_normal", "evergreen_tall_old"],
        frame_size: 160,
        world_height: 5.2,
        max_frames: 4,
        static_prop: true,
        tone_ruins_magenta: false,
        idle_clips: &["idle_normal", "idle_tall", "idle_short", "idle"],
        run_clips: &["sway1_loop_normal", "sway1_loop_short"],
        atk_clips: &[],
        hit_clips: &["chop_normal", "chop_short"],
        death_clips: &["stump_normal", "stump_short"],
    },
];

fn invalid(msg: &str) -> KtexError {
    KtexError::Malformed(format!("anim_sheets: {msg}"))
}

fn take<'a>(bytes: &mut &'a [u8], len: usize) -> Result<&'a [u8], KtexError> {
    let (head, tail) = bytes
        .split_at_checked(len)
        .ok_or_else(|| invalid("truncated binary stream"))?;
    *bytes = tail;
    Ok(head)
}

fn count(bytes: &mut &[u8], limit: usize) -> Result<usize, KtexError> {
    let n = bytes.read_u32::<Le>()? as usize;
    if n > limit {
        return Err(invalid("record limit exceeded"));
    }
    Ok(n)
}

fn read_str<'a>(bytes: &mut &'a [u8]) -> Result<&'a str, KtexError> {
    let len = count(bytes, 256)?;
    std::str::from_utf8(take(bytes, len)?).map_err(|_| invalid("invalid UTF-8 name"))
}

fn read_f32_finite(bytes: &mut &[u8]) -> Result<f32, KtexError> {
    let v = bytes.read_f32::<Le>()?;
    if !v.is_finite() || v.abs() > 1_000_000.0 {
        return Err(invalid("non-finite or out-of-range float"));
    }
    Ok(v)
}

/// Reads the optional Klei trailing hash-to-string lookup table at the end of `build.bin`/`anim.bin`.
fn parse_hash_table(mut bytes: &[u8]) -> HashMap<u32, String> {
    let mut map = HashMap::new();
    let Ok(n) = count(&mut bytes, 16_384) else {
        return map;
    };
    for _ in 0..n {
        let Ok(hash) = bytes.read_u32::<Le>() else {
            break;
        };
        let Ok(name) = read_str(&mut bytes) else {
            break;
        };
        map.insert(hash, name.to_ascii_lowercase());
    }
    map
}

/// Klei canonical case-insensitive hash (matches `anim.bin` / `build.bin` symbol hashes).
fn klei_hash(name: &str) -> u32 {
    let mut h: u32 = 0;
    for b in name.bytes() {
        let lower = b.to_ascii_lowercase();
        h = h.wrapping_mul(65_599).wrapping_add(u32::from(lower));
    }
    h
}

/// Returns true for DST default-hidden seasonal/baked-shadow overlay symbols (e.g. winter `snow`
/// on evergreens, baked flat `shdw` discs replaced by WebGL2 dynamic shadows, `swap_grown` overlays).
fn is_hidden_symbol(symbol_hash: u32, symbol_names: &HashMap<u32, String>) -> bool {
    if symbol_hash == klei_hash("snow")
        || symbol_hash == klei_hash("shdw")
        || symbol_hash == klei_hash("swap_grown")
        || symbol_hash == klei_hash("swap_fire")
    {
        return true;
    }
    if let Some(name) = symbol_names.get(&symbol_hash) {
        if name == "snow"
            || name.starts_with("snow_")
            || name.ends_with("_snow")
            || name.contains("snow")
            || name == "shdw"
            || name == "swap_grown"
            || name == "swap_fire"
        {
            return true;
        }
    }
    false
}

#[derive(Clone, Debug)]
struct Layer {
    symbol: u32,
    frame: u32,
    transform: [f32; 6],
}

#[derive(Clone, Debug)]
struct ParsedClip {
    name: String,
    facing: u8,
    fps: f32,
    frames: Vec<Vec<Layer>>,
}

/// Parses all clips from an `ANIM v4` binary buffer.
fn parse_anim_v4(mut bytes: &[u8]) -> Result<Vec<ParsedClip>, KtexError> {
    if take(&mut bytes, 8)? != b"ANIM\x04\0\0\0" {
        return Err(invalid("expected ANIM v4"));
    }
    take(&mut bytes, 12)?; // total elements, frames, events
    let anim_count = count(&mut bytes, 4096)?;
    let mut clips = Vec::with_capacity(anim_count);
    for _ in 0..anim_count {
        let clip_name = read_str(&mut bytes)?.to_owned();
        let facing = bytes.read_u8()?;
        let _bank_hash = bytes.read_u32::<Le>()?;
        let raw_fps = bytes.read_f32::<Le>()?;
        let fps = if raw_fps.is_finite() && (1.0..=120.0).contains(&raw_fps) {
            raw_fps
        } else {
            30.0
        };
        let frame_count = count(&mut bytes, 16_384)?;
        let mut frames = Vec::with_capacity(frame_count.min(256));
        for _ in 0..frame_count {
            take(&mut bytes, 16)?; // frame bbox
            let event_count = count(&mut bytes, 4096)?;
            take(&mut bytes, event_count * 4)?;
            let layer_count = count(&mut bytes, 4096)?;
            let mut layer_data = take(&mut bytes, layer_count * 40)?;
            let mut layers = Vec::with_capacity(layer_count);
            for _ in 0..layer_count {
                let symbol = layer_data.read_u32::<Le>()?;
                let frame = layer_data.read_u32::<Le>()?;
                take(&mut layer_data, 4)?; // layer name hash
                let mut transform = [0.0f32; 6];
                for slot in &mut transform {
                    *slot = read_f32_finite(&mut layer_data)?;
                }
                take(&mut layer_data, 4)?; // z depth
                layers.push(Layer {
                    symbol,
                    frame,
                    transform,
                });
            }
            frames.push(layers);
        }
        clips.push(ParsedClip {
            name: clip_name,
            facing,
            fps,
            frames,
        });
    }
    Ok(clips)
}

struct Piece {
    symbol: u32,
    frames: Range<u32>,
    vertices: Range<usize>,
}

#[derive(Clone, Copy)]
struct Vertex {
    x: f32,
    y: f32,
    u: f32,
    v: f32,
    page: usize,
}

struct ParsedBuild<'a> {
    pages: Vec<&'a str>,
    pieces: Vec<Piece>,
    /// O(1) symbol-hash -> indices into `pieces`, sorted ascending by `frames.start`.
    pieces_by_symbol: HashMap<u32, Vec<usize>>,
    vertices: Vec<Vertex>,
    symbol_names: HashMap<u32, String>,
}

/// Parses a `BILD v6` binary buffer including its trailing hash-name table.
fn parse_build_v6(mut bytes: &[u8]) -> Result<ParsedBuild<'_>, KtexError> {
    if take(&mut bytes, 8)? != b"BILD\x06\0\0\0" {
        return Err(invalid("expected BILD v6"));
    }
    let symbols = count(&mut bytes, 2048)?;
    let frames = count(&mut bytes, 8192)?;
    let _build_name = read_str(&mut bytes)?;
    let page_count = count(&mut bytes, 16)?;
    let mut pages = Vec::with_capacity(page_count);
    for _ in 0..page_count {
        let file = read_str(&mut bytes)?;
        validate_stem(file)?;
        pages.push(file);
    }
    let mut pieces = Vec::with_capacity(frames);
    for _ in 0..symbols {
        let symbol = bytes.read_u32::<Le>()?;
        let sym_frames = count(&mut bytes, frames.saturating_sub(pieces.len()))?;
        for _ in 0..sym_frames {
            let frame = bytes.read_u32::<Le>()?;
            let duration = bytes.read_u32::<Le>()?;
            let end = frame
                .checked_add(duration)
                .ok_or_else(|| invalid("symbol frame overflow"))?;
            take(&mut bytes, 16)?; // bbox
            let first = count(&mut bytes, 131_072)?;
            let len = count(&mut bytes, 131_072)?;
            if len % 3 != 0 {
                return Err(invalid("incomplete triangle vertex count"));
            }
            pieces.push(Piece {
                symbol,
                frames: frame..end,
                vertices: first..first + len,
            });
        }
    }
    let nverts = count(&mut bytes, 131_072)?;
    if pieces.len() != frames || pieces.iter().any(|p| p.vertices.end > nverts) {
        return Err(invalid("invalid symbol frame vertex table"));
    }
    let mut vertices = Vec::with_capacity(nverts);
    for _ in 0..nverts {
        let x = read_f32_finite(&mut bytes)?;
        let y = read_f32_finite(&mut bytes)?;
        take(&mut bytes, 4)?; // z
        let u = read_f32_finite(&mut bytes)?;
        let v = 1.0 - read_f32_finite(&mut bytes)?; // decode_ktex flips vertically to top-down
        let page = read_f32_finite(&mut bytes)?;
        if !(0.0..=1.0).contains(&u)
            || !(0.0..=1.0).contains(&v)
            || page.fract() != 0.0
            || page < 0.0
            || (page as usize) >= pages.len()
        {
            return Err(invalid("invalid vertex UV or page index"));
        }
        vertices.push(Vertex {
            x,
            y,
            u,
            v,
            page: page as usize,
        });
    }
    let mut pieces_by_symbol: HashMap<u32, Vec<usize>> = HashMap::new();
    for (idx, p) in pieces.iter().enumerate() {
        pieces_by_symbol.entry(p.symbol).or_default().push(idx);
    }
    for bucket in pieces_by_symbol.values_mut() {
        bucket.sort_by_key(|&i| pieces[i].frames.start);
    }
    let symbol_names = parse_hash_table(bytes);
    Ok(ParsedBuild {
        pages,
        pieces,
        pieces_by_symbol,
        vertices,
        symbol_names,
    })
}

fn facing_match_rank(facing_mask: u8, target: &str) -> Option<u8> {
    match target {
        "down" => {
            if facing_mask == 0x08 {
                Some(0)
            } else if (facing_mask & 0x08) != 0 && facing_mask != 0xFF {
                Some(1)
            } else if (facing_mask & 0xC0) != 0 && facing_mask != 0xFF {
                Some(2)
            } else if facing_mask == 0xFF {
                Some(3)
            } else {
                None
            }
        }
        "side" => {
            if facing_mask == 0x05 {
                Some(0)
            } else if (facing_mask & 0x05) != 0 && facing_mask != 0xFF {
                Some(1)
            } else if facing_mask == 0xFF {
                Some(2)
            } else {
                None
            }
        }
        "up" => {
            if facing_mask == 0x02 {
                Some(0)
            } else if (facing_mask & 0x02) != 0 && facing_mask != 0xFF {
                Some(1)
            } else if (facing_mask & 0x30) != 0 && facing_mask != 0xFF {
                Some(2)
            } else if facing_mask == 0xFF {
                Some(3)
            } else {
                None
            }
        }
        _ => Some(3),
    }
}

fn pick_clip<'a>(
    clips: &'a [ParsedClip],
    candidates: &[&str],
    facing: &str,
) -> Option<&'a ParsedClip> {
    for &cand in candidates {
        let mut best: Option<(u8, &'a ParsedClip)> = None;
        for clip in clips {
            if clip.name == cand && !clip.frames.is_empty() {
                if let Some(rank) = facing_match_rank(clip.facing, facing) {
                    if best.is_none_or(|(r, _)| rank < r) {
                        best = Some((rank, clip));
                    }
                }
            }
        }
        if let Some((_, found)) = best {
            return Some(found);
        }
    }
    None
}

fn sample_indices(total: usize, max_frames: usize) -> Vec<usize> {
    if total == 0 {
        return Vec::new();
    }
    let count = total.min(max_frames.clamp(1, MAX_FRAMES_PER_CLIP));
    if count == 1 {
        return vec![0];
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let idx = (i * total) / count;
        if out.last().copied() != Some(idx) {
            out.push(idx);
        }
    }
    out
}

/// O(1) symbol bucket + O(log k) binary search lookup with explicit step accounting.
fn find_piece<'a>(
    build: &'a ParsedBuild<'_>,
    symbol: u32,
    frame: u32,
    lookup_budget: &mut u64,
) -> Result<Option<&'a Piece>, KtexError> {
    charge(lookup_budget, 1, "pose symbol lookup")?;
    let Some(bucket) = build.pieces_by_symbol.get(&symbol) else {
        return Ok(None);
    };
    if bucket.is_empty() {
        return Ok(None);
    }
    // Find first piece whose `frames.start > frame` using binary search on sorted bucket.
    let pos = bucket.partition_point(|&idx| build.pieces[idx].frames.start <= frame);
    let steps = (bucket.len().ilog2() as u64).max(1);
    charge(lookup_budget, steps, "pose piece search")?;
    // Check immediate predecessor (`pos - 1`) and scan backwards slightly only for overlapping ranges.
    let mut best_earlier: Option<&'a Piece> = None;
    let mut scan = pos;
    let mut scanned = 0usize;
    while scan > 0 && scanned < 4 {
        scan -= 1;
        scanned += 1;
        charge(lookup_budget, 1, "pose piece scan")?;
        let p = &build.pieces[bucket[scan]];
        if p.frames.contains(&frame) {
            return Ok(Some(p));
        }
        if best_earlier.is_none() && p.frames.start <= frame {
            best_earlier = Some(p);
        }
    }
    // Only fill interior frame gaps (e.g. `rook_rhino` jaw frames [0, 2, 4, 5] missing 1).
    // Trailing frames beyond the symbol's max frame (e.g. `pillar_ruins` frame 5) stay empty.
    if pos < bucket.len() {
        Ok(best_earlier)
    } else {
        Ok(None)
    }
}

fn transform_pose(build: &ParsedBuild<'_>, layers: &[Layer]) -> Result<Vec<Vertex>, KtexError> {
    let mut verts = Vec::new();
    let mut lookup_budget = MAX_LOOKUP_STEPS_PER_POSE;
    for layer in layers.iter().rev() {
        charge(&mut lookup_budget, 1, "pose layer")?;
        if is_hidden_symbol(layer.symbol, &build.symbol_names) {
            continue;
        }
        let Some(piece) = find_piece(build, layer.symbol, layer.frame, &mut lookup_budget)? else {
            continue;
        };
        if verts.len() + piece.vertices.len() > 65_536 {
            return Err(invalid("pose vertex limit exceeded"));
        }
        let [a, b, c, d, tx, ty] = layer.transform;
        for &v in &build.vertices[piece.vertices.clone()] {
            verts.push(Vertex {
                x: a * v.x + c * v.y + tx,
                y: b * v.x + d * v.y + ty,
                ..v
            });
        }
    }
    Ok(verts)
}

#[derive(Clone, Copy)]
struct SharedFrameFit {
    frame_w: u32,
    frame_h: u32,
    scale: f32,
    origin_x: f32,
    origin_y: f32,
    anchor_x: f32,
    anchor_y: f32,
}

/// Computes a uniform projection across all sampled poses, prioritizing standing poses so
/// grounded feet align right at the bottom margin of each cell (`anchor_y ~= 0.96`) instead
/// of sinking below `y = 0` into the WebGL2 ground depth buffer.
fn compute_shared_fit(
    poses: &[(Vec<Vertex>, bool)], // (verts, is_standing)
    frame_w: u32,
    frame_h: u32,
) -> Result<SharedFrameFit, KtexError> {
    let has_standing = poses.iter().any(|(v, st)| *st && !v.is_empty());
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut standing_max_y = f32::NEG_INFINITY;
    let mut any = false;

    for (verts, is_standing) in poses {
        if has_standing && !is_standing {
            continue;
        }
        for v in verts {
            min_x = min_x.min(v.x);
            max_x = max_x.max(v.x);
            min_y = min_y.min(v.y);
            max_y = max_y.max(v.y);
            if *is_standing {
                standing_max_y = standing_max_y.max(v.y);
            }
            any = true;
        }
    }
    // Expand horizontal/top bounds gently for death poses without shifting the standing foot line.
    if has_standing {
        for (verts, is_standing) in poses {
            if *is_standing {
                continue;
            }
            for v in verts {
                min_x = min_x.min(v.x);
                max_x = max_x.max(v.x);
                min_y = min_y.min(v.y);
                max_y = max_y.max(v.y);
            }
        }
    }
    if !any {
        return Err(invalid("all sampled poses are empty"));
    }
    let foot_y = if standing_max_y.is_finite() {
        standing_max_y
    } else {
        max_y
    };
    let span_x = (max_x - min_x).max(1.0);
    let span_y = (max_y - min_y).max(1.0);
    let pad = 4.0f32;
    let avail_w = (frame_w as f32 - pad * 2.0).max(8.0);
    let avail_h = (frame_h as f32 - pad * 2.0).max(8.0);
    let scale = (avail_w / span_x).min(avail_h / span_y);
    if !scale.is_finite() || scale <= 0.0 {
        return Err(invalid("degenerate pose scale"));
    }
    let mid_x = (min_x + max_x) * 0.5;
    let origin_x = (frame_w as f32) * 0.5 - mid_x * scale;
    let origin_y = (frame_h as f32 - pad) - max_y * scale;
    // Foot anchor pixel Y corresponds to the lowest point of standing feet in the cell!
    let foot_px_y = foot_y * scale + origin_y;
    let anchor_x = (origin_x / frame_w as f32).clamp(0.2, 0.8);
    let anchor_y = (foot_px_y / frame_h as f32).clamp(0.88, 0.99);
    Ok(SharedFrameFit {
        frame_w,
        frame_h,
        scale,
        origin_x,
        origin_y,
        anchor_x,
        anchor_y,
    })
}

/// Converts raw Klei Ruins nightmare-key hot-magenta patches (`#FF00C8`) into authentic weathered
/// ancient ruins stone with subtle dusty amethyst veins (matching calm-phase DST Caves Ruins).
fn tone_ruins_magenta_pixels(rgba: &mut [u8]) {
    for px in rgba.as_chunks_mut::<4>().0.iter_mut() {
        if px[3] < 12 {
            continue;
        }
        let r = f32::from(px[0]);
        let g = f32::from(px[1]);
        let b = f32::from(px[2]);
        let rb_min = r.min(b);
        // Detect saturated magenta/hot-pink crystal runes while leaving warm gold/grey stone intact.
        if r > 120.0 && b > 85.0 && g < rb_min * 0.68 {
            let magenta_strength = ((rb_min - g) / 140.0).clamp(0.0, 1.0);
            let lum = (0.299 * r + 0.587 * g + 0.114 * b) * 0.72;
            let stone_r = (lum * 0.86 + 24.0).clamp(0.0, 255.0);
            let stone_g = (lum * 0.78 + 18.0).clamp(0.0, 255.0);
            let stone_b = (lum * 0.96 + 34.0).clamp(0.0, 255.0);
            px[0] = (r * (1.0 - magenta_strength) + stone_r * magenta_strength).round() as u8;
            px[1] = (g * (1.0 - magenta_strength) + stone_g * magenta_strength).round() as u8;
            px[2] = (b * (1.0 - magenta_strength) + stone_b * magenta_strength).round() as u8;
        }
    }
}

fn rasterize_pose_into_cell(
    verts: &[Vertex],
    fit: SharedFrameFit,
    textures: &[RgbaImage],
    tone_ruins_magenta: bool,
) -> Result<Vec<u8>, KtexError> {
    let w = fit.frame_w as usize;
    let h = fit.frame_h as usize;
    let mut data = vec![0u8; w * h * 4];
    let mut work = MAX_RASTER_WORK_PER_FRAME;
    let project = |v: Vertex| Vertex {
        x: v.x * fit.scale + fit.origin_x,
        y: v.y * fit.scale + fit.origin_y,
        ..v
    };

    for &[ra, rb, rc] in verts.as_chunks::<3>().0 {
        if rb.page != ra.page || rc.page != ra.page {
            return Err(invalid("triangle spans texture pages"));
        }
        let image = &textures[ra.page];
        if image.width == 0 || image.height == 0 {
            continue;
        }
        let a = project(ra);
        let b = project(rb);
        let c = project(rc);
        let edge = |p: Vertex, q: Vertex, x: f32, y: f32| {
            (q.x - p.x) * (y - p.y) - (q.y - p.y) * (x - p.x)
        };
        let det = edge(a, b, c.x, c.y);
        if det.abs() < 1e-5 {
            continue;
        }
        let inside = |weight: f32, p: Vertex, q: Vertex| {
            weight > 0.0 || (weight == 0.0 && ((p.y, p.x) < (q.y, q.x)) == (det > 0.0))
        };
        let x_lo = a.x.min(b.x).min(c.x).floor().max(0.0) as usize;
        let x_hi = (a.x.max(b.x).max(c.x).ceil().max(0.0) as usize).min(w);
        let y_lo = a.y.min(b.y).min(c.y).floor().max(0.0) as usize;
        let y_hi = (a.y.max(b.y).max(c.y).ceil().max(0.0) as usize).min(h);
        if x_lo >= x_hi || y_lo >= y_hi {
            continue;
        }
        charge(
            &mut work,
            ((x_hi - x_lo) * (y_hi - y_lo)) as u64,
            "anim raster",
        )?;
        for y in y_lo..y_hi {
            for x in x_lo..x_hi {
                let px = x as f32 + 0.5;
                let py = y as f32 + 0.5;
                let wa = edge(b, c, px, py) / det;
                let wb = edge(c, a, px, py) / det;
                let wc = edge(a, b, px, py) / det;
                if !inside(wa, b, c) || !inside(wb, c, a) || !inside(wc, a, b) {
                    continue;
                }
                let sample =
                    |val: f32, dim: u32| ((val.clamp(0.0, 1.0) * dim as f32) as u32).min(dim - 1);
                let u = sample(a.u * wa + b.u * wb + c.u * wc, image.width);
                let v = sample(a.v * wa + b.v * wb + c.v * wc, image.height);
                let src = ((v * image.width + u) as usize) * 4;
                let dst = (y * w + x) * 4;
                // Premultiplied-alpha Porter-Duff over.
                let remaining = 255 - u16::from(image.data[src + 3]);
                for j in 0..4 {
                    let back = (u16::from(data[dst + j]) * remaining + 127) / 255;
                    data[dst + j] = image.data[src + j].saturating_add(back as u8);
                }
            }
        }
    }

    // Un-premultiply to straight RGBA8 for WebGL2 / PNG output.
    for px in data.as_chunks_mut::<4>().0.iter_mut() {
        let alpha = u16::from(px[3]);
        if alpha < 8 {
            *px = [0; 4];
            continue;
        }
        for ch in &mut px[..3] {
            *ch = ((u16::from(*ch) * 255 + alpha / 2) / alpha).min(255) as u8;
        }
    }
    if tone_ruins_magenta {
        tone_ruins_magenta_pixels(&mut data);
    }
    Ok(data)
}

fn open_anim_zip(anim_root: &Path, stem: &str) -> Result<Option<ZipArchive<File>>, KtexError> {
    validate_stem(stem)?;
    let path = anim_root.join(format!("{stem}.zip"));
    reject_link(&path)?;
    if !path.try_exists()? {
        return Ok(None);
    }
    let meta = path.metadata()?;
    if !meta.is_file() || meta.len() > MAX_ZIP_ENTRY_BYTES {
        return Err(invalid(&format!("unsafe or oversized archive {stem}.zip")));
    }
    ZipArchive::new(File::open(path)?)
        .map(Some)
        .map_err(|e| invalid(&format!("cannot open {stem}.zip: {e}")))
}

fn extract_actor_sheet(
    anim_root: &Path,
    gen_dir: &Path,
    gen_name: &str,
    spec: &ActorSpec,
    budget: &mut ExtractionBudget,
) -> Result<Option<AnimSheetEntry>, KtexError> {
    let Some(mut build_zip) = open_anim_zip(anim_root, spec.build_zip)? else {
        return Ok(None);
    };
    let Some(build_bytes) = read_zip_entry_bounded(&mut build_zip, "build.bin", budget)? else {
        return Ok(None);
    };
    let build = parse_build_v6(&build_bytes)?;
    if build.pages.is_empty() {
        return Ok(None);
    }

    // Decode atlas textures (use mip 1 when atlas >= 1024px to keep extraction snappy).
    let mut textures = Vec::with_capacity(build.pages.len());
    for page in &build.pages {
        let Some(tex_bytes) = read_zip_entry_bounded(&mut build_zip, page, budget)? else {
            return Ok(None);
        };
        let (hdr, _) = parse_ktex_header(&tex_bytes)?;
        let mip = usize::from(hdr.mips.len() > 1 && hdr.mips[0].width >= 1024);
        budget.pixels(hdr.mips[mip])?;
        textures.push(decode_ktex(&tex_bytes, mip)?);
    }

    // Parse all available animation banks for this actor.
    let mut all_clips = Vec::new();
    for &bank_name in spec.bank_zips {
        let anim_bytes = if bank_name == spec.build_zip {
            read_zip_entry_bounded(&mut build_zip, "anim.bin", budget)?
        } else if let Some(mut bank_zip) = open_anim_zip(anim_root, bank_name)? {
            read_zip_entry_bounded(&mut bank_zip, "anim.bin", budget)?
        } else {
            None
        };
        if let Some(bytes) = anim_bytes {
            if let Ok(parsed) = parse_anim_v4(&bytes) {
                all_clips.extend(parsed);
            }
        }
    }
    if all_clips.is_empty() {
        return Ok(None);
    }

    let logical_clips: [(&str, &[&str]); 5] = [
        ("idle", spec.idle_clips),
        ("run", spec.run_clips),
        ("atk", spec.atk_clips),
        ("hit", spec.hit_clips),
        ("death", spec.death_clips),
    ];
    let target_facings: &[&str] = if spec.static_prop {
        &["down"]
    } else {
        &["down", "side", "up"]
    };

    // Collect sampled poses + clip metadata.
    let mut sampled_poses: Vec<(Vec<Vertex>, bool)> = Vec::new();
    let mut clips_by_facing: BTreeMap<String, BTreeMap<String, AnimClipSpan>> = BTreeMap::new();
    let mut facings_found: Vec<String> = Vec::new();
    let mut default_fps = 12.0f32;

    for &facing in target_facings {
        let mut facing_clips: BTreeMap<String, AnimClipSpan> = BTreeMap::new();
        for (logical_name, candidates) in logical_clips {
            if candidates.is_empty() {
                continue;
            }
            let Some(clip) = pick_clip(&all_clips, candidates, facing) else {
                continue;
            };
            let indices = sample_indices(clip.frames.len(), spec.max_frames);
            if indices.is_empty() {
                continue;
            }
            let start = sampled_poses.len() as u32;
            let is_standing = logical_name != "death";
            let mut added = 0u32;
            for idx in &indices {
                let verts = transform_pose(&build, &clip.frames[*idx])?;
                sampled_poses.push((verts, is_standing));
                added += 1;
            }
            if added > 0 {
                let sampled_fps = (clip.fps * (added as f32)
                    / (clip.frames.len().max(1) as f32))
                    .clamp(2.0, 30.0);
                if logical_name == "idle" && facings_found.is_empty() {
                    default_fps = sampled_fps;
                }
                facing_clips.insert(
                    logical_name.to_owned(),
                    AnimClipSpan {
                        start,
                        count: added,
                        fps: (sampled_fps * 10.0).round() / 10.0,
                    },
                );
            }
        }
        if !facing_clips.is_empty() {
            facings_found.push(facing.to_owned());
            clips_by_facing.insert(facing.to_owned(), facing_clips);
        }
    }

    if sampled_poses.is_empty() {
        return Ok(None);
    }

    let fit = compute_shared_fit(&sampled_poses, spec.frame_size, spec.frame_size)?;
    let total_frames = sampled_poses.len() as u32;
    let max_cols = (MAX_SHEET_WIDTH / fit.frame_w).max(1);
    let cols = total_frames.min(max_cols).max(1);
    let rows = total_frames.div_ceil(cols).max(1);
    let sheet_w = cols * fit.frame_w;
    let sheet_h = rows * fit.frame_h;
    charge(
        &mut budget.crop_pixels,
        u64::from(sheet_w) * u64::from(sheet_h),
        "anim sheet pixels",
    )?;
    charge(&mut budget.sprites, 1, "sprites")?;

    let mut sheet_data = vec![0u8; (sheet_w as usize) * (sheet_h as usize) * 4];
    for (idx, (pose_verts, _)) in sampled_poses.iter().enumerate() {
        let cell = rasterize_pose_into_cell(pose_verts, fit, &textures, spec.tone_ruins_magenta)?;
        let col = (idx as u32) % cols;
        let row = (idx as u32) / cols;
        let dst_x0 = (col * fit.frame_w) as usize;
        let dst_y0 = (row * fit.frame_h) as usize;
        let cw = fit.frame_w as usize;
        let ch = fit.frame_h as usize;
        let sw = sheet_w as usize;
        for y in 0..ch {
            let src_off = y * cw * 4;
            let dst_off = ((dst_y0 + y) * sw + dst_x0) * 4;
            sheet_data[dst_off..dst_off + cw * 4].copy_from_slice(&cell[src_off..src_off + cw * 4]);
        }
    }

    let sheet_img = RgbaImage {
        width: sheet_w,
        height: sheet_h,
        data: sheet_data,
    };
    let png_name = format!("{}.png", spec.prefab);
    sheet_img.write_png(&gen_dir.join(&png_name))?;
    let sheet_file = format!("{gen_name}/{png_name}");

    Ok(Some(AnimSheetEntry {
        prefab: spec.prefab.to_owned(),
        path: format!("anim_sheets/{sheet_file}"),
        sheet_file: Some(sheet_file),
        frame_w: fit.frame_w,
        frame_h: fit.frame_h,
        cols,
        rows,
        total_frames,
        anchor_x: (fit.anchor_x * 1000.0).round() / 1000.0,
        anchor_y: (fit.anchor_y * 1000.0).round() / 1000.0,
        world_height: spec.world_height,
        fps: (default_fps * 10.0).round() / 10.0,
        facings: facings_found,
        clips: clips_by_facing,
    }))
}

fn next_generation_name() -> String {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    format!(
        "gen-{}-{ms}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    )
}

/// RAII cleanup guard that removes our own staging/uncommitted generation directory on error.
/// Never touches any sibling `gen-*` or `.tmp-gen-*` directory owned by concurrent readers/writers.
struct OwnDirGuard {
    path: Option<PathBuf>,
}

impl OwnDirGuard {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for OwnDirGuard {
    fn drop(&mut self) {
        if let Some(p) = self.path.take() {
            let _ = fs::remove_dir_all(p);
        }
    }
}

/// Scans local Steam DST `anim/*.zip` under `dst_data_dir` (read-only) and rasterizes multi-frame
/// sprite sheets into a hidden `.tmp-gen-...` staging directory, renames it to `gen-...`, and
/// commits atomically via a single rename of `<out_dir>/anim_sheets/index.json`.
/// Previously published `gen-*` directories are retained non-destructively so concurrent readers
/// using an earlier manifest never encounter 404s.
pub fn extract_anim_sheets(
    dst_data_dir: &Path,
    out_dir: &Path,
) -> Result<AnimSheetManifest, String> {
    extract_anim_sheets_with_hook(dst_data_dir, out_dir, |_| Ok(())).map_err(|e| e.to_string())
}

fn extract_anim_sheets_with_hook(
    dst_data_dir: &Path,
    out_dir: &Path,
    before_publish: impl FnOnce(&Path) -> Result<(), KtexError>,
) -> Result<AnimSheetManifest, KtexError> {
    let data_dir = resolve_dst_data_dir(dst_data_dir);
    let anim_root = data_dir.join("anim");
    reject_link(&anim_root)?;
    output_dir(out_dir)?;
    let sheets_dir = out_dir.join("anim_sheets");
    output_dir(&sheets_dir)?;
    reject_link(&sheets_dir.join("index.json"))?;

    let gen_name = next_generation_name();
    let stage_name = format!(".tmp-{gen_name}");
    let stage_dir = sheets_dir.join(&stage_name);
    let gen_dir = sheets_dir.join(&gen_name);
    reject_link(&stage_dir)?;
    reject_link(&gen_dir)?;
    output_dir(&stage_dir)?;
    let mut stage_guard = OwnDirGuard::new(stage_dir.clone());

    let mut manifest = AnimSheetManifest {
        version: 1,
        sheets: BTreeMap::new(),
    };

    if anim_root.is_dir() {
        let mut budget = ExtractionBudget {
            bytes: 512 * 1024 * 1024,
            pixels: 256 * 1024 * 1024,
            crop_pixels: 256 * 1024 * 1024,
            sprites: 16_384,
            ..Default::default()
        };
        for spec in ACTOR_SPECS {
            match extract_actor_sheet(&anim_root, &stage_dir, &gen_name, spec, &mut budget) {
                Ok(Some(entry)) => {
                    manifest.sheets.insert(entry.prefab.clone(), entry);
                }
                Ok(None) => {}
                Err(KtexError::Malformed(_)) => {
                    // Skip individual incompatible/partial archive cleanly without aborting the batch.
                }
                Err(e) => return Err(e),
            }
        }
    }

    before_publish(&stage_dir)?;

    // Promote our staging directory to its immutable `gen-...` name only if sheets were staged;
    // otherwise let `stage_guard` remove the empty `.tmp-gen-...` directory on drop.
    let mut gen_guard = if manifest.sheets.is_empty() {
        None
    } else {
        fs::rename(&stage_dir, &gen_dir)?;
        stage_guard.disarm();
        Some(OwnDirGuard::new(gen_dir))
    };

    let json = serde_json::to_vec_pretty(&manifest)?;
    atomic_write(&sheets_dir.join("index.json"), |f| {
        f.write_all(&json)?;
        Ok(())
    })?;
    if let Some(g) = gen_guard.as_mut() {
        g.disarm();
    }
    Ok(manifest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    use std::time::{SystemTime, UNIX_EPOCH};
    use zip::write::SimpleFileOptions;
    use zip::ZipWriter;

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "dst-anim-sheets-{tag}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn push_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u32).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    /// Synthesizes a valid 4x4 RGBA8 KTEX image with solid color.
    fn make_synthetic_ktex(rgba: [u8; 4]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"KTEX");
        let packed: u32 = (4 << 4) | (1 << 13);
        out.extend_from_slice(&packed.to_le_bytes());
        let w: u16 = 4;
        let h: u16 = 4;
        let pitch: u16 = w * 4;
        let data_size: u32 = u32::from(w) * u32::from(h) * 4;
        out.extend_from_slice(&w.to_le_bytes());
        out.extend_from_slice(&h.to_le_bytes());
        out.extend_from_slice(&pitch.to_le_bytes());
        out.extend_from_slice(&data_size.to_le_bytes());
        for _ in 0..(w * h) {
            out.extend_from_slice(&rgba);
        }
        out
    }

    /// Synthesizes a valid `BILD v6` with body symbol + optional snow symbol and hash table.
    fn make_synthetic_bild(page_name: &str, include_snow: bool) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"BILD\x06\0\0\0");
        let nsym = if include_snow { 2u32 } else { 1u32 };
        out.extend_from_slice(&nsym.to_le_bytes());
        out.extend_from_slice(&nsym.to_le_bytes()); // 1 frame per symbol
        push_str(&mut out, "synthetic_actor");
        out.extend_from_slice(&1u32.to_le_bytes());
        push_str(&mut out, page_name);

        let body_hash = klei_hash("body");
        out.extend_from_slice(&body_hash.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&[0u8; 16]);
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&6u32.to_le_bytes());

        if include_snow {
            let snow_hash = klei_hash("snow");
            out.extend_from_slice(&snow_hash.to_le_bytes());
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&[0u8; 16]);
            out.extend_from_slice(&6u32.to_le_bytes());
            out.extend_from_slice(&6u32.to_le_bytes());
        }

        let nverts = if include_snow { 12u32 } else { 6u32 };
        out.extend_from_slice(&nverts.to_le_bytes());
        let body_verts: [(f32, f32, f32, f32); 6] = [
            (-30.0, -90.0, 0.0, 1.0),
            (30.0, -90.0, 1.0, 1.0),
            (30.0, 0.0, 1.0, 0.0),
            (-30.0, -90.0, 0.0, 1.0),
            (30.0, 0.0, 1.0, 0.0),
            (-30.0, 0.0, 0.0, 0.0),
        ];
        for (x, y, u, v) in body_verts {
            out.extend_from_slice(&x.to_le_bytes());
            out.extend_from_slice(&y.to_le_bytes());
            out.extend_from_slice(&0.0f32.to_le_bytes());
            out.extend_from_slice(&u.to_le_bytes());
            out.extend_from_slice(&v.to_le_bytes());
            out.extend_from_slice(&0.0f32.to_le_bytes());
        }
        if include_snow {
            // Huge snow box far outside body that would bloat bounds if not skipped!
            let snow_verts: [(f32, f32, f32, f32); 6] = [
                (-120.0, -250.0, 0.0, 1.0),
                (120.0, -250.0, 1.0, 1.0),
                (120.0, -100.0, 1.0, 0.0),
                (-120.0, -250.0, 0.0, 1.0),
                (120.0, -100.0, 1.0, 0.0),
                (-120.0, -100.0, 0.0, 0.0),
            ];
            for (x, y, u, v) in snow_verts {
                out.extend_from_slice(&x.to_le_bytes());
                out.extend_from_slice(&y.to_le_bytes());
                out.extend_from_slice(&0.0f32.to_le_bytes());
                out.extend_from_slice(&u.to_le_bytes());
                out.extend_from_slice(&v.to_le_bytes());
                out.extend_from_slice(&0.0f32.to_le_bytes());
            }
        }
        // Hash table
        out.extend_from_slice(&nsym.to_le_bytes());
        out.extend_from_slice(&body_hash.to_le_bytes());
        push_str(&mut out, "body");
        if include_snow {
            out.extend_from_slice(&klei_hash("snow").to_le_bytes());
            push_str(&mut out, "snow");
        }
        out
    }

    /// Synthesizes a valid `ANIM v4` referencing `body` (and optional `snow`).
    fn make_synthetic_anim(clips: &[(&str, u8, f32, usize)], include_snow: bool) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"ANIM\x04\0\0\0");
        out.extend_from_slice(&[0u8; 12]);
        out.extend_from_slice(&(clips.len() as u32).to_le_bytes());
        let body_hash = klei_hash("body");
        let snow_hash = klei_hash("snow");
        for &(cname, facing, fps, nframes) in clips {
            push_str(&mut out, cname);
            out.push(facing);
            out.extend_from_slice(&0xCAFEBABEu32.to_le_bytes());
            out.extend_from_slice(&fps.to_le_bytes());
            out.extend_from_slice(&(nframes as u32).to_le_bytes());
            for fi in 0..nframes {
                out.extend_from_slice(&[0u8; 16]);
                out.extend_from_slice(&0u32.to_le_bytes());
                let nlayers = if include_snow { 2u32 } else { 1u32 };
                out.extend_from_slice(&nlayers.to_le_bytes());
                if include_snow {
                    out.extend_from_slice(&snow_hash.to_le_bytes());
                    out.extend_from_slice(&0u32.to_le_bytes());
                    out.extend_from_slice(&snow_hash.to_le_bytes());
                    for val in [1.0f32, 0.0, 0.0, 1.0, 0.0, 0.0] {
                        out.extend_from_slice(&val.to_le_bytes());
                    }
                    out.extend_from_slice(&0.0f32.to_le_bytes());
                }
                out.extend_from_slice(&body_hash.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&body_hash.to_le_bytes());
                let tx = (fi as f32) * 3.0 - 6.0;
                let ty = -((fi % 2) as f32) * 4.0;
                for val in [1.0f32, 0.0, 0.0, 1.0, tx, ty] {
                    out.extend_from_slice(&val.to_le_bytes());
                }
                out.extend_from_slice(&0.0f32.to_le_bytes());
            }
        }
        out
    }

    fn write_zip(path: &Path, entries: &[(&str, &[u8])]) {
        let file = File::create(path).unwrap();
        let mut zip = ZipWriter::new(file);
        let opts = SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
        for &(name, data) in entries {
            zip.start_file(name, opts).unwrap();
            zip.write_all(data).unwrap();
        }
        zip.finish().unwrap();
    }

    #[test]
    fn extracts_synthetic_multi_facing_sprite_sheet_and_manifest() {
        let root = temp_dir("synth");
        let dst_data = root.join("dst_data");
        let anim_dir = dst_data.join("anim");
        let out_dir = root.join("out");
        std::fs::create_dir_all(&anim_dir).unwrap();

        let ktex = make_synthetic_ktex([220, 180, 90, 255]);
        let bild = make_synthetic_bild("atlas-0.tex", true);
        let anim_idles = make_synthetic_anim(
            &[
                ("idle_loop", 0x08, 30.0, 4),
                ("idle_loop", 0x05, 30.0, 4),
                ("idle_loop", 0x02, 30.0, 4),
            ],
            true,
        );
        let anim_basic = make_synthetic_anim(
            &[
                ("run_loop", 0x08, 30.0, 12),
                ("run_loop", 0x05, 30.0, 12),
                ("run_loop", 0x02, 30.0, 12),
                ("corpse", 0xFF, 30.0, 2),
            ],
            false,
        );
        let anim_atk = make_synthetic_anim(
            &[
                ("atk", 0x08, 30.0, 6),
                ("atk", 0x05, 30.0, 6),
                ("atk", 0x02, 30.0, 6),
            ],
            false,
        );

        write_zip(
            &anim_dir.join("wilson.zip"),
            &[("build.bin", &bild), ("atlas-0.tex", &ktex)],
        );
        write_zip(
            &anim_dir.join("player_idles.zip"),
            &[("anim.bin", &anim_idles)],
        );
        write_zip(
            &anim_dir.join("player_basic.zip"),
            &[("anim.bin", &anim_basic)],
        );
        write_zip(
            &anim_dir.join("player_attacks.zip"),
            &[("anim.bin", &anim_atk)],
        );

        let manifest = extract_anim_sheets(&dst_data, &out_dir).expect("extraction succeeds");
        assert_eq!(manifest.version, 1);
        let wilson = manifest.sheets.get("wilson").expect("wilson sheet present");
        let sf = wilson.sheet_file.as_deref().expect("sheet_file set");
        assert!(sf.starts_with("gen-") && sf.ends_with("/wilson.png"));
        assert_eq!(wilson.path, format!("anim_sheets/{sf}"));
        assert_eq!(wilson.frame_w, 128);
        assert_eq!(wilson.frame_h, 128);
        assert_eq!(wilson.facings, vec!["down", "side", "up"]);
        assert_eq!(wilson.total_frames, 60);
        // Standing foot bottom must sit cleanly near bottom margin (>= 0.90) so feet never clip.
        assert!(
            wilson.anchor_y >= 0.90 && wilson.anchor_y <= 0.99,
            "unexpected anchor_y {}",
            wilson.anchor_y
        );

        let png_bytes = std::fs::read(out_dir.join(&wilson.path)).unwrap();
        let decoder = png::Decoder::new(Cursor::new(png_bytes));
        let mut reader = decoder.read_info().unwrap();
        let mut buf = vec![0u8; reader.output_buffer_size()];
        let info = reader.next_frame(&mut buf).unwrap();
        assert_eq!(info.width, wilson.cols * wilson.frame_w);
        assert_eq!(info.height, wilson.rows * wilson.frame_h);
        let opaque_pixels = buf
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[3] > 200)
            .count();
        assert!(
            opaque_pixels > 10_000,
            "expected rendered actor pixels, got {opaque_pixels}"
        );

        let index_bytes = std::fs::read(out_dir.join("anim_sheets/index.json")).unwrap();
        let parsed: AnimSheetManifest = serde_json::from_slice(&index_bytes).unwrap();
        assert_eq!(parsed, manifest);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn hides_winter_snow_symbols_and_tones_ruins_magenta() {
        let mut names = HashMap::new();
        names.insert(klei_hash("snow"), "snow".to_owned());
        names.insert(klei_hash("trunk"), "trunk".to_owned());
        assert!(is_hidden_symbol(klei_hash("snow"), &names));
        assert!(is_hidden_symbol(klei_hash("shdw"), &names));
        assert!(!is_hidden_symbol(klei_hash("trunk"), &names));

        let mut px = [255u8, 10, 210, 255, 110, 105, 100, 255];
        tone_ruins_magenta_pixels(&mut px);
        // Hot magenta neutralized to muted stone-amethyst; neutral grey stone untouched.
        assert!(px[0] < 160 && px[2] < 180, "expected toned magenta, got {:?}", &px[0..4]);
        assert_eq!(&px[4..8], &[110, 105, 100, 255]);
    }

    #[test]
    fn missing_anim_dir_writes_empty_manifest_cleanly() {
        let root = temp_dir("empty");
        let dst_data = root.join("no_anim");
        let out_dir = root.join("out");
        std::fs::create_dir_all(&dst_data).unwrap();

        let manifest = extract_anim_sheets(&dst_data, &out_dir).expect("empty ok");
        assert!(manifest.sheets.is_empty());
        assert!(out_dir.join("anim_sheets/index.json").is_file());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rejects_invalid_anim_and_bild_magic() {
        assert!(parse_anim_v4(b"NOPE\x04\0\0\0").is_err());
        assert!(parse_build_v6(b"NOPE\x06\0\0\0").is_err());
    }

    #[test]
    fn facing_match_ranks_exact_over_wildcard() {
        assert_eq!(facing_match_rank(0x08, "down"), Some(0));
        assert_eq!(facing_match_rank(0xFF, "down"), Some(3));
        assert_eq!(facing_match_rank(0x05, "side"), Some(0));
        assert_eq!(facing_match_rank(0x02, "up"), Some(0));
        assert_eq!(facing_match_rank(0x08, "up"), None);
    }

    #[test]
    fn failed_extraction_preserves_prior_manifest_and_sheets() {
        let root = temp_dir("atomic-preserve");
        let dst_data = root.join("dst_data");
        let anim_dir = dst_data.join("anim");
        let out_dir = root.join("out");
        std::fs::create_dir_all(&anim_dir).unwrap();

        let ktex = make_synthetic_ktex([180, 140, 80, 255]);
        let bild = make_synthetic_bild("atlas-0.tex", false);
        let anim_idles = make_synthetic_anim(&[("idle_loop", 0x08, 30.0, 2)], false);
        write_zip(
            &anim_dir.join("wilson.zip"),
            &[("build.bin", &bild), ("atlas-0.tex", &ktex)],
        );
        write_zip(
            &anim_dir.join("player_idles.zip"),
            &[("anim.bin", &anim_idles)],
        );

        let first = extract_anim_sheets(&dst_data, &out_dir).expect("initial extract ok");
        let first_entry = first.sheets.get("wilson").expect("wilson present");
        let first_png_path = out_dir.join(&first_entry.path);
        let first_index_bytes = fs::read(out_dir.join("anim_sheets/index.json")).unwrap();
        let first_png_bytes = fs::read(&first_png_path).unwrap();

        // Fail mid-extraction AFTER staging wilson.png inside `.tmp-gen-*` and BEFORE publishing `index.json`.
        let mut saw_staged_png = false;
        let mid_err = extract_anim_sheets_with_hook(&dst_data, &out_dir, |stage_dir| {
            let staged_png = stage_dir.join("wilson.png");
            saw_staged_png = staged_png.is_file()
                && stage_dir
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with(".tmp-gen-"));
            Err(KtexError::Io(std::io::Error::other("injected mid-staging failure")))
        });
        assert!(mid_err.is_err());
        assert!(saw_staged_png, "expected staged .tmp-gen-*/wilson.png before failure");
        // Prior manifest and prior generation PNG remain byte-for-byte intact.
        assert_eq!(
            fs::read(out_dir.join("anim_sheets/index.json")).unwrap(),
            first_index_bytes
        );
        assert_eq!(fs::read(&first_png_path).unwrap(), first_png_bytes);
        // Failed `.tmp-gen-*` staging directory was cleaned up by RAII guard.
        let tmp_dirs: Vec<_> = fs::read_dir(out_dir.join("anim_sheets"))
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_str().is_some_and(|n| n.starts_with(".tmp-")))
            .collect();
        assert!(tmp_dirs.is_empty(), "leaked staging dirs: {tmp_dirs:?}");

        // Clean second extraction publishes a new `gen-*` and retains the previous `gen-*` non-destructively!
        let second = extract_anim_sheets(&dst_data, &out_dir).expect("second extract ok");
        let second_entry = second.sheets.get("wilson").expect("wilson present");
        assert_ne!(first_entry.path, second_entry.path);
        assert!(out_dir.join(&second_entry.path).is_file());
        assert!(first_png_path.is_file(), "prior generation must be retained for concurrent readers");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn high_layer_and_piece_counts_respect_o1_index_and_lookup_budget() {
        // Build with 256 symbols × 32 pieces = 8,192 pieces (the BILD ceiling) — lookup must be O(log k).
        let mut pieces = Vec::new();
        let mut pieces_by_symbol: HashMap<u32, Vec<usize>> = HashMap::new();
        for sym in 0..256u32 {
            for f in 0..32u32 {
                let idx = pieces.len();
                pieces.push(Piece {
                    symbol: sym,
                    frames: (f * 2)..(f * 2 + 1), // interior gaps at odd frame indices
                    vertices: 0..0,
                });
                pieces_by_symbol.entry(sym).or_default().push(idx);
            }
        }
        let build = ParsedBuild {
            pages: vec!["atlas-0.tex"],
            pieces,
            pieces_by_symbol,
            vertices: Vec::new(),
            symbol_names: HashMap::new(),
        };

        // 1,000 layers hitting interior gaps & trailing frames terminate cleanly within budget.
        let ok_layers: Vec<Layer> = (0..1000u32)
            .map(|i| Layer {
                symbol: i % 256,
                frame: (i % 66),
                transform: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            })
            .collect();
        assert!(transform_pose(&build, &ok_layers).is_ok());

        // Pathological layer count exceeding MAX_LOOKUP_STEPS_PER_POSE fails fast even with 0 vertices!
        let huge_layers: Vec<Layer> = (0..4096u32)
            .map(|i| Layer {
                symbol: i % 256,
                frame: 1,
                transform: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            })
            .collect();
        assert!(transform_pose(&build, &huge_layers).is_err());
    }
}
