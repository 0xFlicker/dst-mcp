//! Local DST multi-frame animated sprite-sheet & worn-gear atlas extractor (`ANIM v4` + `BILD v6` + `KTEX`).
//!
//! Strictly reads local Steam DST `anim/*.zip` archives (read-only) and writes rasterized
//! sprite sheets (`anim_sheets/gen-.../<prefab>.png`), Wilson's companion carry sheet
//! (`wilson_carry.png`), packed worn-gear atlas (`gear_atlas.png`), plus metadata
//! (`anim_sheets/index.json`) ONLY to the operator-specified output directory (typically
//! gitignored `.local/textures/`). Zero Klei assets are ever committed to this repository.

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

/// Manifest schema version; bumped whenever sheet layout, pivots, sockets, or gear atlas change.
pub const SCHEMA_VERSION: u32 = 4;
/// Native DST `ANIM v4` pixels per DST world unit (exact engine constant for `Transform:SetScale(1)`).
pub const KLEI_ANIM_PX_PER_WORLD_UNIT: f32 = 150.0;

const MAX_SHEET_WIDTH: u32 = 4096;
const MAX_SHEET_HEIGHT: u32 = 4096;
const MAX_SHEET_PAGES: u32 = 8;
const MULTIPAGE_MIN_CELL_SIZE: u32 = 320;
const MAX_FRAMES_PER_CLIP: usize = 12;
const MAX_GEAR_ATLAS_DIM: u32 = 2048;
const MAX_GEAR_FRAMES: u32 = 64;
const MAX_GEAR_RASTER_PIXELS: u64 = 16 * 1024 * 1024;
const GEAR_GUTTER_PX: u32 = 2;
const GEAR_RASTER_SCALE: f32 = 0.45;
const MAX_GEAR_SPRITE_DIM: u32 = 128;
const MAX_RASTER_WORK_PER_FRAME: u64 = 32_000_000;
const MAX_LOOKUP_STEPS_PER_POSE: u64 = 16_384;

fn is_false(v: &bool) -> bool {
    !*v
}

/// Metadata for one logical animation clip span inside a sprite sheet.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct AnimClipSpan {
    /// Zero-based starting cell index in the packed sheet (row-major).
    pub start: u32,
    /// Number of sampled frames in this clip.
    pub count: u32,
    /// Playback frame rate (adjusted for frame sub-sampling so wall-clock cadence matches DST).
    pub fps: f32,
    /// Original unsampled frame count from DST's `ANIM v4` clip.
    #[serde(default)]
    pub orig_frames: u32,
    /// Whether this clip loops continuously (`true`) or plays once and holds (`false`).
    #[serde(default)]
    pub looping: bool,
}

/// Shared Klei-px -> cell-px projection parameters used when rasterizing a sprite sheet.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct SheetFitMeta {
    pub scale: f32,
    pub origin_x: f32,
    pub origin_y: f32,
}

/// Per-frame Klei `ANIM v4` bone socket transform for attaching worn gear / held weapons.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct SocketPose {
    /// Exact 2D affine matrix `[a, b, c, d, tx, ty]` in Klei anim px (`layer.transform`).
    pub m: [f32; 6],
    /// Klei `BILD` symbol frame index requested by the animation layer.
    pub frame: u32,
    /// `true` when the socket layer sits behind `torso` (or behind `headbase` for `swap_hat`).
    pub behind: bool,
}

/// Per-frame socket poses for an equippable actor (e.g. `wilson`), indexed by cell `0..total_frames`.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct FrameSockets {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub swap_object: Option<SocketPose>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub swap_hat: Option<SocketPose>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub swap_body: Option<SocketPose>,
}

/// Packed sprite UV + Klei local-space bounding box for one gear symbol frame.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct GearFrameEntry {
    /// Normalized `[u0, v0, uw, vh]` inside `gear_atlas.png` (top-down PNG coordinates).
    pub uv: [f32; 4],
    /// `[min_x, min_y, max_x, max_y]` in Klei `BILD` local coords (matches `layer.transform`).
    pub bbox: [f32; 4],
}

/// Worn gear / held weapon atlas metadata entry.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct GearEntry {
    /// Equipment slot: `"hands"`, `"head"`, or `"body"`.
    pub slot: String,
    /// `true` for open-top headwear (`flowerhat`, `eyebrellahat`) that keeps hair visible.
    #[serde(default, skip_serializing_if = "is_false")]
    pub open_top: bool,
    /// Indexed by Klei `BILD` frame number (`0..n`).
    pub frames: Vec<GearFrameEntry>,
}

/// Metadata for one extracted actor sprite sheet (`anim_sheets/<sheet_file>`).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct AnimSheetEntry {
    pub prefab: String,
    /// Relative path under `out_dir` (e.g. `anim_sheets/gen-.../wilson.png`).
    pub path: String,
    /// Relative path under `anim_sheets/` (e.g. `gen-.../wilson.png`; page 0 for multi-page sheets).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sheet_file: Option<String>,
    /// Relative paths under `anim_sheets/` for multi-page high-res boss sheets
    /// (e.g. `["gen-.../minotaur_p0.png", ..., "gen-.../minotaur_p5.png"]`). Omitted when single-page.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pages: Option<Vec<String>>,
    /// Uniform cell count per page (`cols * rows`) when `pages` has more than one page.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cells_per_page: Option<u32>,
    /// Relative path under `anim_sheets/` for companion carry-arm sheet (e.g. `gen-.../wilson_carry.png`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub carry_sheet: Option<String>,
    pub frame_w: u32,
    pub frame_h: u32,
    pub cols: u32,
    pub rows: u32,
    pub total_frames: u32,
    /// Cell-relative horizontal ground origin (`origin_x / frame_w`); may fall outside `[0, 1]`
    /// when the ground pivot lies outside the sprite cell (e.g., off-center poses).
    pub anchor_x: f32,
    /// Cell-relative vertical ground origin from top of cell (`origin_y / frame_h`); may fall
    /// outside `[0, 1]` when the ground pivot lies outside the sprite cell (e.g., airborne flyers
    /// or hanging ceiling props like `pillar_stalactite` with `anchor_y > 1.0`).
    pub anchor_y: f32,
    /// Exact native DST billboard height in world units (`frame_h / (scale * 150.0) * transform_scale`).
    pub world_height: f32,
    /// Default animation FPS.
    pub fps: f32,
    /// `true` for flat Klei `ANIM_ORIENTATION.OnGround` prefabs (ponds, lava pools, oasis, ground FX).
    #[serde(default, skip_serializing_if = "is_false")]
    pub on_ground: bool,
    /// Shared projection parameters (`Klei anim px -> cell px`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit: Option<SheetFitMeta>,
    /// Available camera-relative facings (subset of `["down", "side", "up"]`).
    pub facings: Vec<String>,
    /// Map: `facing -> clip_name -> AnimClipSpan`.
    pub clips: BTreeMap<String, BTreeMap<String, AnimClipSpan>>,
    /// Per-frame bone sockets (`0..total_frames`), populated for actors with gear attachment slots.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sockets: Option<Vec<FrameSockets>>,
}

/// Root manifest written to `<out_dir>/anim_sheets/index.json`.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct AnimSheetManifest {
    pub version: u32,
    /// Relative path under `anim_sheets/` for the packed worn-gear sprite atlas (e.g. `gen-.../gear_atlas.png`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gear_atlas: Option<String>,
    /// Map: gear prefab name -> `GearEntry` (hands, head, body).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub gear: BTreeMap<String, GearEntry>,
    #[serde(default)]
    pub sheets: BTreeMap<String, AnimSheetEntry>,
}

/// Convenience alias matching the manifest index filename (`anim_sheets/index.json`).
pub type AnimSheetsIndex = AnimSheetManifest;

#[derive(Clone, Copy)]
struct ClipSpec {
    name: &'static str,
    candidates: &'static [&'static str],
    aliases: &'static [&'static str],
    looping: bool,
}

const fn clip(name: &'static str, looping: bool) -> ClipSpec {
    ClipSpec {
        name,
        candidates: &[],
        aliases: &[],
        looping,
    }
}

const fn clip_aliased(
    name: &'static str,
    candidates: &'static [&'static str],
    aliases: &'static [&'static str],
    looping: bool,
) -> ClipSpec {
    ClipSpec {
        name,
        candidates,
        aliases,
        looping,
    }
}

#[derive(Clone, Copy)]
struct ActorSpec {
    prefab: &'static str,
    build_zip: &'static str,
    bank_zips: &'static [&'static str],
    frame_size: u32,
    transform_scale: f32,
    max_frames: usize,
    static_prop: bool,
    on_ground: bool,
    tone_ruins_magenta: bool,
    wilson_rig: bool,
    hide_layers: &'static [&'static str],
    hide_symbols: &'static [&'static str],
    clips: &'static [ClipSpec],
}

const WILSON_CLIPS: &[ClipSpec] = &[
    clip_aliased("idle_loop", &["idle_loop", "idle"], &["idle"], true),
    clip("run_pre", false),
    clip_aliased("run_loop", &["run_loop", "walk_loop"], &["run"], true),
    clip("run_pst", false),
    clip("atk_pre", false),
    clip_aliased("atk", &["atk", "punch"], &[], false),
    clip("atk_lag", false),
    clip("punch", false),
    clip_aliased("hit", &["hit", "hit_darkness"], &[], false),
    clip("lighthit", false),
    clip("knockback_low", false),
    clip("hit_darkness", false),
    clip_aliased("death", &["death", "corpse"], &[], false),
    clip("corpse", false),
    clip("eat", false),
    clip("quick_eat", false),
    clip("pickup", false),
    clip("item_in", false),
    clip("item_out", false),
    clip("item_hat", false),
    clip("build_loop", true),
    clip("chop_loop", true),
    clip("pickaxe_loop", true),
];

const ROOK_CLIPS: &[ClipSpec] = &[
    clip_aliased("idle", &["idle", "idle_loop"], &[], true),
    clip_aliased("walk_loop", &["walk_loop", "run_loop", "atk"], &["run"], true),
    clip("walk_pre", false),
    clip("walk_pst", false),
    clip("paw_loop", true),
    clip("atk_pre", false),
    clip("atk", true),
    clip("atk_skid", false),
    clip("atk_collide", false),
    clip("atk_pst", false),
    clip("bite", false),
    clip("gore", false),
    clip("taunt", false),
    clip("jump_atk_pre", false),
    clip("jump_atk_loop", true),
    clip("jump_atk_pst", false),
    clip("stun_jump_pre", false),
    clip("stun_pre", false),
    clip("stun_loop", true),
    clip("stun_hit", false),
    clip("stun_pst", false),
    clip("hit", false),
    clip("death", false),
];

const CLOCKWORK_ROOK_CLIPS: &[ClipSpec] = &[
    clip_aliased("idle", &["idle", "idle_loop"], &[], true),
    clip_aliased("walk_loop", &["walk_loop", "run_loop", "atk"], &["run"], true),
    clip("walk_pre", false),
    clip("walk_pst", false),
    clip("paw_loop", true),
    clip("atk_pre", false),
    clip("atk", true),
    clip("atk_skid", false),
    clip("atk_collide", false),
    clip("atk_pst", false),
    clip("taunt", false),
    clip("stun_pre", false),
    clip("stun_loop", true),
    clip("stun_hit", false),
    clip("stun_pst", false),
    clip("hit", false),
    clip("death", false),
];

const KNIGHT_CLIPS: &[ClipSpec] = &[
    clip_aliased("idle_loop", &["idle_loop", "idle"], &["idle"], true),
    clip_aliased("walk_loop", &["walk_loop", "run_loop"], &["run"], true),
    clip("atk", false),
    clip("joust_pre", false),
    clip("joust_loop", true),
    clip("taunt", false),
    clip("stun_pre", false),
    clip("stun_loop", true),
    clip("stun_pst", false),
    clip("hit", false),
    clip("death", false),
];

const BISHOP_CLIPS: &[ClipSpec] = &[
    clip_aliased("idle_loop", &["idle_loop", "idle"], &["idle"], true),
    clip_aliased("walk_loop", &["walk_loop", "run_loop"], &["run"], true),
    clip("atk", false),
    clip("atk2_pre", false),
    clip("atk2_loop", true),
    clip("taunt", false),
    clip("stun_pre", false),
    clip("stun_loop", true),
    clip("stun_pst", false),
    clip("hit", false),
    clip("death", false),
];

const SPIDER_CLIPS: &[ClipSpec] = &[
    clip_aliased("idle", &["idle", "idle_loop"], &[], true),
    clip_aliased("walk_loop", &["walk_loop", "run_loop"], &["run"], true),
    clip("atk", false),
    clip("warrior_atk", false),
    clip("taunt", false),
    clip("evade", false),
    clip("hit", false),
    clip("eat", false),
    clip("sleep_loop", true),
    clip("death", false),
];

const TENTACLE_CLIPS: &[ClipSpec] = &[
    clip_aliased("breach_loop", &["breach_loop", "idle"], &["idle"], true),
    clip_aliased("ground_loop", &["ground_loop", "breach_pre"], &["run"], true),
    clip("breach_pre", false),
    clip("breach_pst", false),
    clip("atk_pre", false),
    clip_aliased("atk_loop", &["atk_loop", "atk_pre"], &["atk"], true),
    clip("atk_idle", true),
    clip("atk_pst", false),
    clip("hit", false),
    clip("death", false),
];

const SHADOW_TENTACLE_CLIPS: &[ClipSpec] = &[
    clip("idle", true),
    clip("breach_pre", false),
    clip("breach_loop", true),
    clip("breach_pst", false),
    clip("atk_pre", false),
    clip_aliased("atk_loop", &["atk_loop", "atk_pre"], &["atk"], true),
    clip("atk_idle", false),
    clip("atk_pst", false),
    clip("hit", false),
    clip("death", false),
];

const TALLBIRD_CLIPS: &[ClipSpec] = &[
    clip_aliased("idle", &["idle", "idle_loop"], &[], true),
    clip("idle_blink", false),
    clip_aliased("walk_loop", &["walk_loop", "run_loop"], &["run"], true),
    clip("walk_pre", false),
    clip("walk_pst", false),
    clip("atk_pre", false),
    clip("atk", false),
    clip("taunt", false),
    clip("hit", false),
    clip("sleep_pre", false),
    clip("sleep_loop", true),
    clip("sleep_pst", false),
    clip("death", false),
];

const BEEFALO_CLIPS: &[ClipSpec] = &[
    clip_aliased("idle_loop", &["idle_loop", "idle"], &["idle"], true),
    clip("walk_loop", true),
    clip_aliased("run_loop", &["run_loop", "walk_loop"], &["run"], true),
    clip("atk_pre", false),
    clip("atk", false),
    clip("bellow", false),
    clip("alert_idle", true),
    clip("graze_loop", true),
    clip("hit", false),
    clip("sleep_loop", true),
    clip("death", false),
];

const BUNNYMAN_CLIPS: &[ClipSpec] = &[
    clip_aliased("idle_loop", &["idle_loop", "idle"], &["idle"], true),
    clip("idle_angry", true),
    clip("walk_loop", true),
    clip_aliased("run_loop", &["run_loop", "walk_loop"], &["run"], true),
    clip("atk", false),
    clip("hit", false),
    clip("eat", false),
    clip("sleep_loop", true),
    clip("death", false),
];

const PIGMAN_CLIPS: &[ClipSpec] = &[
    clip_aliased("idle_loop", &["idle_loop", "idle"], &["idle"], true),
    clip("idle_angry", true),
    clip("walk_loop", true),
    clip_aliased("run_loop", &["run_loop", "walk_loop"], &["run"], true),
    clip("atk", false),
    clip("hit", false),
    clip("eat", false),
    clip("sleep_loop", true),
    clip("death", false),
];

const WEREPIG_CLIPS: &[ClipSpec] = &[
    clip_aliased("were_idle_loop", &["were_idle_loop", "idle_loop"], &["idle"], true),
    clip("were_walk_loop", true),
    clip_aliased("were_run_loop", &["were_run_loop", "were_walk_loop"], &["run"], true),
    clip("were_atk_pre", false),
    clip_aliased("were_atk", &["were_atk"], &["atk"], false),
    clip("were_atk_pst", false),
    clip("howl", false),
    clip("trans_pig_were", false),
    clip("trans_were_pig", false),
    clip("hit", false),
    clip("sleep_loop", true),
    clip("death", false),
];

const BEARDLORD_CLIPS: &[ClipSpec] = &[
    clip_aliased("beard_idle_loop", &["beard_idle_loop", "idle_loop"], &["idle"], true),
    clip("beard_walk_loop", true),
    clip_aliased("beard_run_loop", &["beard_run_loop", "beard_walk_loop"], &["run"], true),
    clip_aliased("beard_atk", &["beard_atk", "atk"], &["atk"], false),
    clip("beard_taunt", false),
    clip("hit", false),
    clip("sleep_loop", true),
    clip("death", false),
];

const LIGHTNINGGOAT_CLIPS: &[ClipSpec] = &[
    clip_aliased("idle_loop", &["idle_loop", "idle"], &["idle"], true),
    clip_aliased("walk", &["walk"], &["run", "walk_loop"], true),
    clip("walk_pre", false),
    clip("walk_pst", false),
    clip("atk", false),
    clip("taunt", false),
    clip("bleet", false),
    clip("hit", false),
    clip("shock", false),
    clip("sleep_loop", true),
    clip("death", false),
];

const CATCOON_CLIPS: &[ClipSpec] = &[
    clip_aliased("idle_loop", &["idle_loop", "idle"], &["idle"], true),
    clip_aliased("walk_loop", &["walk_loop"], &["run"], true),
    clip("walk_pre", false),
    clip("walk_pst", false),
    clip("atk", false),
    clip("jump_atk", false),
    clip("taunt", false),
    clip("hit", false),
    clip("sleep_loop", true),
    clip("death", false),
];

const FROG_CLIPS: &[ClipSpec] = &[
    clip_aliased("idle", &["idle"], &["idle_loop"], true),
    clip("jump_pre", false),
    clip_aliased("jump", &["jump"], &["run", "walk_loop"], true),
    clip("jump_pst", false),
    clip("atk_pre", false),
    clip("atk", false),
    clip("hit", false),
    clip("sleep_loop", true),
    clip("death", false),
];

const OTTER_CLIPS: &[ClipSpec] = &[
    clip_aliased("idle", &["idle"], &["idle_loop"], true),
    clip("run_pre", false),
    clip_aliased("run_loop", &["run_loop"], &["run", "walk_loop"], true),
    clip("run_pst", false),
    clip_aliased("attack", &["attack", "bite"], &["atk"], false),
    clip("bite", false),
    clip("jump", false),
    clip("hit", false),
    clip("death", false),
];

const SPIDER_HIDER_CLIPS: &[ClipSpec] = &[
    clip_aliased("idle", &["idle", "idle_loop"], &[], true),
    clip_aliased("walk_loop", &["walk_loop", "run_loop"], &["run"], true),
    clip("atk", false),
    clip("taunt", false),
    clip("evade", false),
    clip("hide", false),
    clip("hide_loop", true),
    clip("hit_shield", false),
    clip("unhide", false),
    clip("hit", false),
    clip("sleep_loop", true),
    clip("death", false),
];

const SPIDER_SPITTER_CLIPS: &[ClipSpec] = &[
    clip_aliased("idle", &["idle", "idle_loop"], &[], true),
    clip_aliased("walk_loop", &["walk_loop", "run_loop"], &["run"], true),
    clip("atk", false),
    clip("spit", false),
    clip("taunt", false),
    clip("evade", false),
    clip("hit", false),
    clip("sleep_loop", true),
    clip("death", false),
];

const MUSHGNOME_CLIPS: &[ClipSpec] = &[
    clip_aliased("idle_loop", &["idle_loop", "idle"], &["idle"], true),
    clip_aliased("walk_loop", &["walk_loop"], &["run"], true),
    clip("atk_pre", false),
    clip_aliased("atk_loop", &["atk_loop"], &["atk"], true),
    clip("atk_pst", false),
    clip("taunt", false),
    clip("hit", false),
    clip("sleep_loop", true),
    clip("death", false),
];

const MOLEBAT_CLIPS: &[ClipSpec] = &[
    clip_aliased("idle_sit", &["idle_sit", "idle_smell"], &["idle"], true),
    clip("idle_smell", true),
    clip_aliased("walk_loop", &["walk_loop"], &["run"], true),
    clip("pre_attack", false),
    clip_aliased("attack", &["attack"], &["atk"], false),
    clip("pst_attack", false),
    clip("ally_call", false),
    clip("hit", false),
    clip("sleep_loop", true),
    clip("death", false),
];

const SLURPER_CLIPS: &[ClipSpec] = &[
    clip_aliased("idle_loop", &["idle_loop", "idle_rumble"], &["idle"], true),
    clip("idle_rumble", true),
    clip("roll_pre", false),
    clip_aliased("roll_loop", &["roll_loop"], &["run", "walk_loop"], true),
    clip("roll_pst", false),
    clip("atk", false),
    clip("headslurp", false),
    clip("hit", false),
    clip("sleep_loop", true),
    clip("death", false),
];

const MERMHOUSE_CLIPS: &[ClipSpec] = &[
    clip("idle", true),
    clip("hit", false),
    clip("burnt", true),
];

const BEEHIVE_CLIPS: &[ClipSpec] = &[
    clip_aliased("cocoon_small", &["cocoon_small"], &["idle"], true),
    clip_aliased("cocoon_small_hit", &["cocoon_small_hit"], &["hit"], false),
    clip_aliased("cocoon_dead", &["cocoon_dead"], &["death"], false),
];

const MONKEYBARREL_CLIPS: &[ClipSpec] = &[
    clip("idle", true),
    clip("hit", false),
    clip("shake", false),
    clip_aliased("idle_broken", &["idle_broken", "break"], &["death"], true),
];

const TALLBIRDNEST_CLIPS: &[ClipSpec] = &[
    clip_aliased("eggnest", &["eggnest", "nest"], &["idle"], true),
    clip("nest", true),
];

const SLURTLEHOLE_CLIPS: &[ClipSpec] = &[
    clip("idle", true),
    clip("hit", false),
    clip("shake", false),
    clip_aliased("idle_broken", &["idle_broken", "break"], &["death"], true),
];

const FISSURE_CLIPS: &[ClipSpec] = &[
    clip_aliased("idle_closed", &["idle_closed"], &["idle"], true),
    clip("open_1", false),
    clip("open_2", false),
    clip("idle_open", true),
    clip("close_1", false),
    clip("close_2", false),
];

const HOUND_CLIPS: &[ClipSpec] = &[
    clip_aliased("idle", &["idle", "idle_loop"], &[], true),
    clip_aliased("run_loop", &["run_loop", "walk_loop"], &["run"], true),
    clip("atk_pre", false),
    clip("atk", false),
    clip("taunt", false),
    clip("howl", false),
    clip("hit", false),
    clip("sleep_loop", true),
    clip("death", false),
];

const SLURTLE_CLIPS: &[ClipSpec] = &[
    clip_aliased("idle", &["idle", "idle_loop"], &[], true),
    clip_aliased("walk_loop", &["walk_loop", "run_loop"], &["run"], true),
    clip("atk", false),
    clip("hide", false),
    clip("hide_loop", true),
    clip_aliased("hit_shield", &["hit_shield"], &["hit"], false),
    clip("emerge", false),
    clip("sleep_loop", true),
    clip("death", false),
];

const WORM_CLIPS: &[ClipSpec] = &[
    clip_aliased("mound_idle", &["mound_idle"], &["idle"], true),
    clip("idle_loop", true),
    clip_aliased("walk_loop", &["walk_loop", "mound"], &["run"], true),
    clip("walk_pre", false),
    clip("walk_pst", false),
    clip("mound", true),
    clip("mound_out", false),
    clip("lure_enter", false),
    clip("lure_exit", false),
    clip("pickup", false),
    clip("atk_pre", false),
    clip("atk", false),
    clip("taunt", false),
    clip("hit", false),
    clip("eat", false),
    clip("death", false),
];

const BAT_CLIPS: &[ClipSpec] = &[
    clip_aliased("fly_loop", &["fly_loop", "fly_loop_nofaced"], &["idle", "run"], true),
    clip("atk", false),
    clip("taunt", false),
    clip("hit", false),
    clip("eat", false),
    clip("sleep_loop", true),
    clip("death", false),
];

const MONKEY_CLIPS: &[ClipSpec] = &[
    clip_aliased("idle_loop", &["idle_loop", "idle"], &["idle"], true),
    clip_aliased("walk_loop", &["walk_loop", "run_loop"], &["run"], true),
    clip("atk", false),
    clip("throw", false),
    clip("taunt", false),
    clip("hit", false),
    clip("eat", false),
    clip("sleep_loop", true),
    clip("death", false),
];

const SHADOW_CLIPS: &[ClipSpec] = &[
    clip_aliased("idle_loop", &["idle_loop", "idle"], &["idle"], true),
    clip_aliased("walk_loop", &["walk_loop", "run_loop"], &["run"], true),
    clip("atk_pre", false),
    clip("atk", false),
    clip("taunt", false),
    clip("appear", false),
    clip_aliased("disappear", &["disappear"], &["death"], false),
];

const DEERCLOPS_CLIPS: &[ClipSpec] = &[
    clip_aliased("idle_loop", &["idle_loop", "idle"], &["idle"], true),
    clip_aliased("walk_loop", &["walk_loop"], &["run"], true),
    clip("atk", false),
    clip("atk2", false),
    clip("taunt", false),
    clip("hit", false),
    clip("sleep_loop", true),
    clip("death", false),
];

const DRAGONFLY_CLIPS: &[ClipSpec] = &[
    clip_aliased("idle", &["idle", "idle_loop"], &[], true),
    clip("idle_angry", true),
    clip_aliased("walk", &["walk", "walk_loop"], &["run"], true),
    clip("walk_angry", true),
    clip("atk", false),
    clip("taunt", false),
    clip("vomit", false),
    clip("hit", false),
    clip("sleep_loop", true),
    clip("death", false),
];

const BEARGER_CLIPS: &[ClipSpec] = &[
    clip_aliased("idle_loop", &["idle_loop", "idle"], &["idle"], true),
    clip("standing_idle", true),
    clip_aliased("walk_loop", &["walk_loop", "charge_loop"], &["run"], true),
    clip("charge_loop", true),
    clip("atk", false),
    clip("ground_pound", false),
    clip("taunt", false),
    clip("yawn", false),
    clip("hit", false),
    clip("sleep_loop", true),
    clip("death", false),
];

const STATUE_RUINS_CLIPS: &[ClipSpec] = &[
    clip_aliased("idle_full", &["idle_full", "idle"], &["idle"], true),
    clip("hit_med", false),
    clip("hit_low", false),
];

const PILLAR_RUINS_CLIPS: &[ClipSpec] = &[
    clip("idle", true),
    clip("hit", false),
];

const PILLAR_CAVE_CLIPS: &[ClipSpec] = &[
    clip("idle", true),
];

const FLOWER_CAVE_CLIPS: &[ClipSpec] = &[
    clip("idle", true),
    clip("picked", true),
    clip("off", true),
];

const ROCK_CLIPS: &[ClipSpec] = &[
    clip_aliased("full", &["full", "rock", "rock2", "idle"], &["idle"], true),
    clip("med", true),
    clip("low", true),
];

const SPIDERDEN_CLIPS: &[ClipSpec] = &[
    clip_aliased("cocoon_small", &["cocoon_small", "idle"], &["idle"], true),
    clip("cocoon_medium", true),
    clip("cocoon_large", true),
    clip("cocoon_small_hit", false),
    clip("cocoon_medium_hit", false),
    clip("cocoon_large_hit", false),
    clip("cocoon_large_hit_combat", false),
    clip_aliased("cocoon_dead", &["cocoon_dead"], &["death"], false),
];

const SPIDERHOLE_CLIPS: &[ClipSpec] = &[
    clip_aliased("full", &["full", "idle"], &["idle"], true),
    clip("med", true),
    clip("low", true),
];

const ANCIENT_ALTAR_CLIPS: &[ClipSpec] = &[
    clip_aliased("idle_full", &["idle_full", "idle"], &["idle"], true),
    clip("idle_half", true),
    clip("idle_broken", true),
    clip("proximity_loop", true),
    clip("hit", false),
];

const WALL_RUINS_CLIPS: &[ClipSpec] = &[
    clip_aliased("fullA", &["fullA", "idle"], &["idle"], true),
    clip_aliased("broken", &["broken"], &["death"], false),
];

const CAMPFIRE_CLIPS: &[ClipSpec] = &[
    clip_aliased("idle", &["idle", "preview"], &[], true),
    clip_aliased("dead", &["dead"], &["death"], false),
];

const EVERGREEN_CLIPS: &[ClipSpec] = &[
    clip_aliased("idle_normal", &["idle_normal", "idle_tall", "idle_short", "idle"], &["idle"], true),
    clip_aliased("sway1_loop_normal", &["sway1_loop_normal", "sway1_loop_short"], &["run"], true),
    clip_aliased("chop_normal", &["chop_normal", "chop_short"], &["hit"], false),
    clip_aliased("stump_normal", &["stump_normal", "stump_short"], &["death"], false),
];

const RUINS_CAVEIN_CLIPS: &[ClipSpec] = &[
    clip_aliased("full1", &["full1"], &["idle"], false),
    clip("full2", false),
    clip("full3", false),
    clip("full4", false),
    clip("fall1", false),
    clip("fall2", false),
    clip("fall3", false),
    clip("fall4", false),
    clip_aliased("break_big", &["break_big"], &["death"], false),
    clip("break_small", false),
];

const CAVE_FERN_CLIPS: &[ClipSpec] = &[
    clip_aliased("f1", &["f1"], &["idle"], true),
    clip("f2", true),
    clip("f3", true),
    clip("f4", true),
    clip("f5", true),
    clip("f6", true),
    clip("f7", true),
    clip("f8", true),
    clip("f9", true),
    clip("f10", true),
];

const PIGHOUSE_CLIPS: &[ClipSpec] = &[
    clip("idle", true),
    clip("lit", true),
    clip("hit", false),
    clip("burnt", true),
];

const POND_CLIPS: &[ClipSpec] = &[
    clip("idle", true),
    clip("frozen", true),
];

const POND_MOS_CLIPS: &[ClipSpec] = &[
    clip_aliased("idle_mos", &["idle_mos"], &["idle"], true),
    clip("frozen", true),
];

const POND_CAVE_CLIPS: &[ClipSpec] = &[
    clip_aliased("idle_cave", &["idle_cave"], &["idle"], true),
    clip("bubble_cave", true),
    clip("splash_cave", false),
    clip_aliased("idle_nitre", &["idle_nitre", "Idle_Nitre"], &[], true),
];

const LAVA_POND_CLIPS: &[ClipSpec] = &[
    clip_aliased("bubble_lava", &["bubble_lava"], &["idle"], true),
];

const OASISLAKE_CLIPS: &[ClipSpec] = &[
    clip("idle", true),
    clip("dry_idle", true),
    clip("wet", true),
];

const BISHOP_TARGETING_FX_CLIPS: &[ClipSpec] = &[
    clip("reticule_pre", false),
    clip_aliased("reticule_loop", &["reticule_loop"], &["idle"], true),
    clip("reticule_pst", false),
];

const BISHOP_CHARGE2_FX_CLIPS: &[ClipSpec] = &[
    clip_aliased("crackle_hit", &["crackle_hit"], &["idle"], false),
];

const BEE_CLIPS: &[ClipSpec] = &[
    clip("idle", true),
    clip("idle_angry", true),
    clip_aliased("walk_loop", &["walk_loop"], &["run"], true),
    clip("walk_pre", false),
    clip("walk_pst", false),
    clip("atk", false),
    clip("hit", false),
    clip("land", false),
    clip("land_idle", true),
    clip("take_off", false),
    clip("sleep_loop", true),
    clip("death", false),
];

const BUTTERFLY_CLIPS: &[ClipSpec] = &[
    clip_aliased("idle", &["idle", "idle_flight_loop"], &[], true),
    clip_aliased("flight_cycle", &["flight_cycle", "idle_flight_loop"], &["run"], true),
    clip("idle_flight_loop", true),
    clip("land", false),
    clip("take_off", false),
    clip("death", false),
];

const MOSQUITO_CLIPS: &[ClipSpec] = &[
    clip("idle", true),
    clip("idle_angry", true),
    clip_aliased("walk_loop", &["walk_loop"], &["run"], true),
    clip("walk_pre", false),
    clip("walk_pst", false),
    clip("atk", false),
    clip("explode_pre", false),
    clip("explode", false),
    clip("hit", false),
    clip("sleep_loop", true),
    clip("death", false),
];

const LIGHTFLIER_CLIPS: &[ClipSpec] = &[
    clip_aliased("idle", &["idle"], &["idle_loop"], true),
    clip_aliased("walk_loop", &["walk_loop"], &["run"], true),
    clip("walk_pre", false),
    clip("walk_pst", false),
    clip_aliased("attack", &["attack"], &["atk"], false),
    clip("hit", false),
    clip("sleep_pre", false),
    clip("sleep_loop", true),
    clip("death", false),
];

const GLOMMER_CLIPS: &[ClipSpec] = &[
    clip_aliased("idle_loop", &["idle_loop"], &["idle"], true),
    clip_aliased("walk_loop", &["walk_loop"], &["run"], true),
    clip("walk_pre", false),
    clip("walk_pst", false),
    clip("bored", false),
    clip("hit", false),
    clip("sleep_loop", true),
    clip("death", false),
];

const ACTOR_SPECS: &[ActorSpec] = &[
    ActorSpec {
        prefab: "wilson",
        build_zip: "wilson",
        bank_zips: &[
            "player_idles",
            "player_basic",
            "player_attacks",
            "player_actions",
            "player_actions_eat",
            "player_actions_item",
            "player_actions_axe",
            "player_actions_pickaxe",
            "player_hit_darkness",
        ],
        frame_size: 184,
        transform_scale: 1.0,
        max_frames: 10,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: true,
        hide_layers: &[],
        hide_symbols: &[],
        clips: WILSON_CLIPS,
    },
    ActorSpec {
        prefab: "minotaur",
        build_zip: "rook_rhino",
        bank_zips: &["rook", "rook_attacks"],
        frame_size: 448,
        transform_scale: 1.0,
        max_frames: 10,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: ROOK_CLIPS,
    },
    ActorSpec {
        prefab: "minotaur_damaged",
        build_zip: "rook_rhino_damaged_build",
        bank_zips: &["rook", "rook_attacks"],
        frame_size: 448,
        transform_scale: 1.0,
        max_frames: 10,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: ROOK_CLIPS,
    },
    ActorSpec {
        prefab: "rook",
        build_zip: "rook_build",
        bank_zips: &["rook", "rook_attacks"],
        frame_size: 320,
        transform_scale: 0.66,
        max_frames: 10,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: CLOCKWORK_ROOK_CLIPS,
    },
    ActorSpec {
        prefab: "rook_nightmare",
        build_zip: "rook_nightmare",
        bank_zips: &["rook", "rook_attacks"],
        frame_size: 320,
        transform_scale: 0.66,
        max_frames: 10,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: CLOCKWORK_ROOK_CLIPS,
    },
    ActorSpec {
        prefab: "knight",
        build_zip: "knight_build",
        bank_zips: &["knight"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 10,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: KNIGHT_CLIPS,
    },
    ActorSpec {
        prefab: "knight_nightmare",
        build_zip: "knight_nightmare",
        bank_zips: &["knight"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 10,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: KNIGHT_CLIPS,
    },
    ActorSpec {
        prefab: "bishop",
        build_zip: "bishop_build",
        bank_zips: &["bishop"],
        frame_size: 320,
        transform_scale: 1.0,
        max_frames: 10,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: BISHOP_CLIPS,
    },
    ActorSpec {
        prefab: "bishop_nightmare",
        build_zip: "bishop_nightmare",
        bank_zips: &["bishop"],
        frame_size: 320,
        transform_scale: 1.0,
        max_frames: 10,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: BISHOP_CLIPS,
    },
    ActorSpec {
        prefab: "spider",
        build_zip: "spider_build",
        bank_zips: &["ds_spider_basic"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 8,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: SPIDER_CLIPS,
    },
    ActorSpec {
        prefab: "spider_warrior",
        build_zip: "spider_warrior_build",
        bank_zips: &["ds_spider_basic", "ds_spider_warrior"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 8,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: SPIDER_CLIPS,
    },
    ActorSpec {
        prefab: "tentacle",
        build_zip: "tentacle",
        bank_zips: &["tentacle"],
        frame_size: 384,
        transform_scale: 1.0,
        max_frames: 8,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: TENTACLE_CLIPS,
    },
    ActorSpec {
        prefab: "bigshadowtentacle",
        build_zip: "tentacle_arm_black_build",
        bank_zips: &["tentacle_arm"],
        frame_size: 320,
        transform_scale: 1.3,
        max_frames: 8,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: SHADOW_TENTACLE_CLIPS,
    },
    ActorSpec {
        prefab: "shadowtentacle",
        build_zip: "tentacle_arm_black_build",
        bank_zips: &["tentacle_arm"],
        frame_size: 256,
        transform_scale: 0.5,
        max_frames: 8,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: SHADOW_TENTACLE_CLIPS,
    },
    ActorSpec {
        prefab: "tallbird",
        build_zip: "ds_tallbird_basic",
        bank_zips: &["ds_tallbird_basic"],
        frame_size: 320,
        transform_scale: 1.0,
        max_frames: 10,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &["beakfull"],
        hide_symbols: &[],
        clips: TALLBIRD_CLIPS,
    },
    ActorSpec {
        prefab: "beefalo",
        build_zip: "beefalo_build",
        bank_zips: &["beefalo_basic", "beefalo_actions"],
        frame_size: 320,
        transform_scale: 1.0,
        max_frames: 8,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &["HEAT"],
        hide_symbols: &[],
        clips: BEEFALO_CLIPS,
    },
    ActorSpec {
        prefab: "bunnyman",
        build_zip: "manrabbit_build",
        bank_zips: &["manrabbit_basic", "manrabbit_attacks", "manrabbit_actions"],
        frame_size: 320,
        transform_scale: 1.25,
        max_frames: 8,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &["hat", "ARM_carry", "HAIR_HAT"],
        hide_symbols: &[],
        clips: BUNNYMAN_CLIPS,
    },
    ActorSpec {
        prefab: "pigman",
        build_zip: "pig_build",
        bank_zips: &["ds_pig_basic", "ds_pig_attacks", "ds_pig_actions"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 8,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &["hat", "ARM_carry", "ARM_carry_up"],
        hide_symbols: &[],
        clips: PIGMAN_CLIPS,
    },
    ActorSpec {
        prefab: "werepig",
        build_zip: "werepig_build",
        bank_zips: &["werepig_basic", "werepig_actions", "ds_pig_basic", "ds_pig_attacks"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 8,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &["hat", "ARM_carry", "ARM_carry_up", "belt"],
        hide_symbols: &[],
        clips: WEREPIG_CLIPS,
    },
    ActorSpec {
        prefab: "pigguard",
        build_zip: "pig_guard_build",
        bank_zips: &["ds_pig_basic", "ds_pig_attacks", "ds_pig_actions"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 8,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &["hat", "ARM_carry", "ARM_carry_up", "belt"],
        hide_symbols: &[],
        clips: PIGMAN_CLIPS,
    },
    ActorSpec {
        prefab: "merm",
        build_zip: "merm_build",
        bank_zips: &["ds_pig_basic", "ds_pig_attacks", "ds_pig_actions", "merm_actions"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 8,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &["hat", "ARM_carry", "ARM_carry_up"],
        hide_symbols: &[],
        clips: PIGMAN_CLIPS,
    },
    ActorSpec {
        prefab: "mermguard",
        build_zip: "merm_guard_build",
        bank_zips: &["ds_pig_basic", "ds_pig_attacks", "ds_pig_actions", "merm_actions"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 8,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &["hat", "ARM_carry", "ARM_carry_up"],
        hide_symbols: &[],
        clips: PIGMAN_CLIPS,
    },
    ActorSpec {
        prefab: "lightninggoat",
        build_zip: "lightning_goat_build",
        bank_zips: &["lightning_goat_basic", "lightning_goat_actions"],
        frame_size: 320,
        transform_scale: 1.0,
        max_frames: 8,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &["fx"],
        hide_symbols: &[],
        clips: LIGHTNINGGOAT_CLIPS,
    },
    ActorSpec {
        prefab: "lightninggoat_charged",
        build_zip: "lightning_goat_shocked_build",
        bank_zips: &["lightning_goat_basic", "lightning_goat_actions"],
        frame_size: 320,
        transform_scale: 1.0,
        max_frames: 8,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: LIGHTNINGGOAT_CLIPS,
    },
    ActorSpec {
        prefab: "catcoon",
        build_zip: "catcoon_build",
        bank_zips: &["catcoon_basic", "catcoon_actions"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 8,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: CATCOON_CLIPS,
    },
    ActorSpec {
        prefab: "frog",
        build_zip: "frog",
        bank_zips: &["frog"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 8,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: FROG_CLIPS,
    },
    ActorSpec {
        prefab: "otter",
        build_zip: "otter_build",
        bank_zips: &["otter_basic"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 8,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: OTTER_CLIPS,
    },
    ActorSpec {
        prefab: "bunnyman_beardlord",
        build_zip: "manrabbit_beard_build",
        bank_zips: &[
            "manrabbit_beard_basic",
            "manrabbit_beard_actions",
            "manrabbit_basic",
            "manrabbit_attacks",
            "manrabbit_actions",
        ],
        frame_size: 320,
        transform_scale: 1.25,
        max_frames: 8,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &["hat", "ARM_carry", "HAIR_HAT"],
        hide_symbols: &[],
        clips: BEARDLORD_CLIPS,
    },
    ActorSpec {
        prefab: "spider_hider",
        build_zip: "ds_spider_caves",
        bank_zips: &["ds_spider_basic", "ds_spider_caves"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 8,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: SPIDER_HIDER_CLIPS,
    },
    ActorSpec {
        prefab: "spider_spitter",
        build_zip: "ds_spider2_caves",
        bank_zips: &["ds_spider_basic", "ds_spider2_caves"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 8,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: SPIDER_SPITTER_CLIPS,
    },
    ActorSpec {
        prefab: "spider_dropper",
        build_zip: "spider_white",
        bank_zips: &["ds_spider_basic", "ds_spider_warrior"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 8,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: SPIDER_CLIPS,
    },
    ActorSpec {
        prefab: "snurtle",
        build_zip: "slurtle_snaily",
        bank_zips: &["slurtle"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 8,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: SLURTLE_CLIPS,
    },
    ActorSpec {
        prefab: "mushgnome",
        build_zip: "grotto_mushgnome",
        bank_zips: &["grotto_mushgnome"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 8,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: MUSHGNOME_CLIPS,
    },
    ActorSpec {
        prefab: "molebat",
        build_zip: "molebat",
        bank_zips: &["molebat"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 8,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: MOLEBAT_CLIPS,
    },
    ActorSpec {
        prefab: "slurper",
        build_zip: "slurper_basic",
        bank_zips: &["slurper_basic"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 8,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: SLURPER_CLIPS,
    },
    ActorSpec {
        prefab: "monkey_nightmare",
        build_zip: "kiki_nightmare_skin",
        bank_zips: &["kiki_basic"],
        frame_size: 320,
        transform_scale: 0.8,
        max_frames: 8,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: MONKEY_CLIPS,
    },
    ActorSpec {
        prefab: "hound",
        build_zip: "hound",
        bank_zips: &["hound_basic"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 8,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: HOUND_CLIPS,
    },
    ActorSpec {
        prefab: "firehound",
        build_zip: "hound_red",
        bank_zips: &["hound_basic"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 8,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: HOUND_CLIPS,
    },
    ActorSpec {
        prefab: "icehound",
        build_zip: "hound_ice",
        bank_zips: &["hound_basic"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 8,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: HOUND_CLIPS,
    },
    ActorSpec {
        prefab: "slurtle",
        build_zip: "slurtle",
        bank_zips: &["slurtle"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 8,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: SLURTLE_CLIPS,
    },
    ActorSpec {
        prefab: "worm",
        build_zip: "worm",
        bank_zips: &["worm"],
        frame_size: 320,
        transform_scale: 1.0,
        max_frames: 12,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: WORM_CLIPS,
    },
    ActorSpec {
        prefab: "bat",
        build_zip: "bat_basic",
        bank_zips: &["bat_basic"],
        frame_size: 320,
        transform_scale: 0.75,
        max_frames: 8,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: BAT_CLIPS,
    },
    ActorSpec {
        prefab: "bee",
        build_zip: "bee_build",
        bank_zips: &["bee"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 8,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: BEE_CLIPS,
    },
    ActorSpec {
        prefab: "killerbee",
        build_zip: "bee_angry_build",
        bank_zips: &["bee"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 8,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: BEE_CLIPS,
    },
    ActorSpec {
        prefab: "butterfly",
        build_zip: "butterfly_basic",
        bank_zips: &["butterfly_basic"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 8,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: BUTTERFLY_CLIPS,
    },
    ActorSpec {
        prefab: "mosquito",
        build_zip: "mosquito",
        bank_zips: &["mosquito"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 8,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &["body_2", "body_3", "body_4"],
        hide_symbols: &[],
        clips: MOSQUITO_CLIPS,
    },
    ActorSpec {
        prefab: "lightflier",
        build_zip: "lightflier",
        bank_zips: &["lightflier"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 8,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: LIGHTFLIER_CLIPS,
    },
    ActorSpec {
        prefab: "glommer",
        build_zip: "glommer",
        bank_zips: &["glommer"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 8,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: GLOMMER_CLIPS,
    },
    ActorSpec {
        prefab: "monkey",
        build_zip: "kiki_basic",
        bank_zips: &["kiki_basic"],
        frame_size: 320,
        transform_scale: 1.0,
        max_frames: 8,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: MONKEY_CLIPS,
    },
    ActorSpec {
        prefab: "crawlinghorror",
        build_zip: "shadow_insanity1_basic",
        bank_zips: &["shadow_insanity1_basic"],
        frame_size: 320,
        transform_scale: 1.0,
        max_frames: 8,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: SHADOW_CLIPS,
    },
    ActorSpec {
        prefab: "terrorbeak",
        build_zip: "shadow_insanity2_basic",
        bank_zips: &["shadow_insanity2_basic"],
        frame_size: 320,
        transform_scale: 1.0,
        max_frames: 8,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: SHADOW_CLIPS,
    },
    ActorSpec {
        prefab: "deerclops",
        build_zip: "deerclops_build",
        bank_zips: &["deerclops_basic", "deerclops_actions"],
        frame_size: 512,
        transform_scale: 1.65,
        max_frames: 10,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &["head_neutral", "gestalt_eye"],
        hide_symbols: &[],
        clips: DEERCLOPS_CLIPS,
    },
    ActorSpec {
        prefab: "dragonfly",
        build_zip: "dragonfly_build",
        bank_zips: &["dragonfly_basic", "dragonfly_actions"],
        frame_size: 512,
        transform_scale: 1.30,
        max_frames: 10,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: DRAGONFLY_CLIPS,
    },
    ActorSpec {
        prefab: "bearger",
        build_zip: "bearger_build",
        bank_zips: &["bearger_basic", "bearger_actions"],
        frame_size: 512,
        transform_scale: 1.0,
        max_frames: 10,
        static_prop: false,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: BEARGER_CLIPS,
    },
    ActorSpec {
        prefab: "ruins_statue_mage",
        build_zip: "statue_ruins",
        bank_zips: &["statue_ruins"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 1,
        static_prop: true,
        on_ground: false,
        tone_ruins_magenta: true,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: STATUE_RUINS_CLIPS,
    },
    ActorSpec {
        prefab: "ruins_statue_head",
        build_zip: "statue_ruins_small",
        bank_zips: &["statue_ruins_small"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 1,
        static_prop: true,
        on_ground: false,
        tone_ruins_magenta: true,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: STATUE_RUINS_CLIPS,
    },
    ActorSpec {
        prefab: "pillar_ruins",
        build_zip: "pillar_ruins",
        bank_zips: &["pillar_ruins"],
        frame_size: 768,
        transform_scale: 1.0,
        max_frames: 1,
        static_prop: true,
        on_ground: false,
        tone_ruins_magenta: true,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: PILLAR_RUINS_CLIPS,
    },
    ActorSpec {
        prefab: "pillar_cave",
        build_zip: "pillar_cave",
        bank_zips: &["pillar_cave"],
        frame_size: 768,
        transform_scale: 1.0,
        max_frames: 1,
        static_prop: true,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: PILLAR_CAVE_CLIPS,
    },
    ActorSpec {
        prefab: "pillar_cave_rock",
        build_zip: "pillar_cave_rock",
        bank_zips: &["pillar_cave_rock"],
        frame_size: 768,
        transform_scale: 1.0,
        max_frames: 1,
        static_prop: true,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: PILLAR_CAVE_CLIPS,
    },
    ActorSpec {
        prefab: "pillar_cave_flintless",
        build_zip: "pillar_cave_flintless",
        bank_zips: &["pillar_cave_flintless"],
        frame_size: 768,
        transform_scale: 1.0,
        max_frames: 1,
        static_prop: true,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: PILLAR_CAVE_CLIPS,
    },
    ActorSpec {
        prefab: "pillar_stalactite",
        build_zip: "pillar_stalactite",
        bank_zips: &["pillar_stalactite"],
        frame_size: 512,
        transform_scale: 1.0,
        max_frames: 1,
        static_prop: true,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: PILLAR_CAVE_CLIPS,
    },
    ActorSpec {
        prefab: "pillar_algae",
        build_zip: "pillar_algae",
        bank_zips: &["pillar_algae"],
        frame_size: 768,
        transform_scale: 1.0,
        max_frames: 1,
        static_prop: true,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: PILLAR_CAVE_CLIPS,
    },
    ActorSpec {
        prefab: "flower_cave",
        build_zip: "bulb_plant_single",
        bank_zips: &["bulb_plant_single"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 4,
        static_prop: true,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: FLOWER_CAVE_CLIPS,
    },
    ActorSpec {
        prefab: "flower_cave_double",
        build_zip: "bulb_plant_double",
        bank_zips: &["bulb_plant_double"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 4,
        static_prop: true,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: FLOWER_CAVE_CLIPS,
    },
    ActorSpec {
        prefab: "flower_cave_triple",
        build_zip: "bulb_plant_triple",
        bank_zips: &["bulb_plant_triple"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 4,
        static_prop: true,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: FLOWER_CAVE_CLIPS,
    },
    ActorSpec {
        prefab: "rock1",
        build_zip: "rock",
        bank_zips: &["rock"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 1,
        static_prop: true,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: ROCK_CLIPS,
    },
    ActorSpec {
        prefab: "rock2",
        build_zip: "rock2",
        bank_zips: &["rock2"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 1,
        static_prop: true,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: ROCK_CLIPS,
    },
    ActorSpec {
        prefab: "spiderden",
        build_zip: "spider_cocoon",
        bank_zips: &["spider_cocoon"],
        frame_size: 384,
        transform_scale: 1.0,
        max_frames: 6,
        static_prop: true,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &["bedazzled_flare"],
        clips: SPIDERDEN_CLIPS,
    },
    ActorSpec {
        prefab: "spiderhole",
        build_zip: "spider_mound",
        bank_zips: &["spider_mound"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 1,
        static_prop: true,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: SPIDERHOLE_CLIPS,
    },
    ActorSpec {
        prefab: "pighouse",
        build_zip: "pig_house",
        bank_zips: &["pig_house"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 6,
        static_prop: true,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: PIGHOUSE_CLIPS,
    },
    ActorSpec {
        prefab: "mermhouse",
        build_zip: "merm_house",
        bank_zips: &["merm_house"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 4,
        static_prop: true,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: MERMHOUSE_CLIPS,
    },
    ActorSpec {
        prefab: "rabbithouse",
        build_zip: "rabbit_house",
        bank_zips: &["rabbit_house"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 6,
        static_prop: true,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: PIGHOUSE_CLIPS,
    },
    ActorSpec {
        prefab: "beehive",
        build_zip: "beehive",
        bank_zips: &["beehive"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 4,
        static_prop: true,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: BEEHIVE_CLIPS,
    },
    ActorSpec {
        prefab: "wasphive",
        build_zip: "wasphive",
        bank_zips: &["wasphive"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 4,
        static_prop: true,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: BEEHIVE_CLIPS,
    },
    ActorSpec {
        prefab: "monkeybarrel",
        build_zip: "monkey_barrel",
        bank_zips: &["monkey_barrel"],
        frame_size: 256,
        transform_scale: 1.5,
        max_frames: 4,
        static_prop: true,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: MONKEYBARREL_CLIPS,
    },
    ActorSpec {
        prefab: "tallbirdnest",
        build_zip: "tallbird_egg",
        bank_zips: &["tallbird_egg"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 1,
        static_prop: true,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: TALLBIRDNEST_CLIPS,
    },
    ActorSpec {
        prefab: "slurtlehole",
        build_zip: "slurtle_mound",
        bank_zips: &["slurtle_mound"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 4,
        static_prop: true,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: SLURTLEHOLE_CLIPS,
    },
    ActorSpec {
        prefab: "fissure",
        build_zip: "nightmare_crack_upper",
        bank_zips: &["nightmare_crack_upper"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 6,
        static_prop: true,
        on_ground: false,
        tone_ruins_magenta: true,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: FISSURE_CLIPS,
    },
    ActorSpec {
        prefab: "fissure_lower",
        build_zip: "nightmare_crack_ruins",
        bank_zips: &["nightmare_crack_ruins"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 6,
        static_prop: true,
        on_ground: false,
        tone_ruins_magenta: true,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: FISSURE_CLIPS,
    },
    ActorSpec {
        prefab: "ancient_altar",
        build_zip: "crafting_table",
        bank_zips: &["crafting_table"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 4,
        static_prop: true,
        on_ground: false,
        tone_ruins_magenta: true,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: ANCIENT_ALTAR_CLIPS,
    },
    ActorSpec {
        prefab: "wall_ruins",
        build_zip: "wall_ruins",
        bank_zips: &["wall"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 1,
        static_prop: true,
        on_ground: false,
        tone_ruins_magenta: true,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: WALL_RUINS_CLIPS,
    },
    ActorSpec {
        prefab: "campfire",
        build_zip: "campfire",
        bank_zips: &["campfire"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 1,
        static_prop: true,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: CAMPFIRE_CLIPS,
    },
    ActorSpec {
        prefab: "evergreen",
        build_zip: "evergreen_new",
        bank_zips: &["evergreen_short_normal", "evergreen_tall_old"],
        frame_size: 384,
        transform_scale: 1.0,
        max_frames: 4,
        static_prop: true,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: EVERGREEN_CLIPS,
    },
    ActorSpec {
        prefab: "ruins_cavein_obstacle",
        build_zip: "rock_ruins",
        bank_zips: &["rock_ruins"],
        frame_size: 384,
        transform_scale: 1.0,
        max_frames: 10,
        static_prop: true,
        on_ground: false,
        tone_ruins_magenta: true,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: RUINS_CAVEIN_CLIPS,
    },
    ActorSpec {
        prefab: "cave_fern",
        build_zip: "cave_ferns",
        bank_zips: &["cave_ferns"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 1,
        static_prop: true,
        on_ground: false,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: CAVE_FERN_CLIPS,
    },
    // Authentic Klei ANIM_ORIENTATION.OnGround prefabs (ponds, lava pools, oasis, ground FX)
    ActorSpec {
        prefab: "pond",
        build_zip: "marsh_tile",
        bank_zips: &["marsh_tile"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 10,
        static_prop: true,
        on_ground: true,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: POND_CLIPS,
    },
    ActorSpec {
        prefab: "pond_mos",
        build_zip: "marsh_tile",
        bank_zips: &["marsh_tile"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 10,
        static_prop: true,
        on_ground: true,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: POND_MOS_CLIPS,
    },
    ActorSpec {
        prefab: "pond_cave",
        build_zip: "marsh_tile",
        bank_zips: &["marsh_tile"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 10,
        static_prop: true,
        on_ground: true,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: POND_CAVE_CLIPS,
    },
    ActorSpec {
        prefab: "lava_pond",
        build_zip: "lava_tile",
        bank_zips: &["lava_tile"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 10,
        static_prop: true,
        on_ground: true,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: LAVA_POND_CLIPS,
    },
    ActorSpec {
        prefab: "oasislake",
        build_zip: "oasis_tile",
        bank_zips: &["oasis_tile"],
        frame_size: 384,
        transform_scale: 1.0,
        max_frames: 10,
        static_prop: true,
        on_ground: true,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: OASISLAKE_CLIPS,
    },
    ActorSpec {
        prefab: "bishop_targeting_fx",
        build_zip: "bishop",
        bank_zips: &["bishop"],
        frame_size: 256,
        transform_scale: 1.0,
        max_frames: 10,
        static_prop: true,
        on_ground: true,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: BISHOP_TARGETING_FX_CLIPS,
    },
    ActorSpec {
        prefab: "bishop_charge2_fx",
        build_zip: "wx78_taser_blast_fx",
        bank_zips: &["wx78_taser_blast_fx"],
        frame_size: 256,
        transform_scale: 1.25,
        max_frames: 10,
        static_prop: true,
        on_ground: true,
        tone_ruins_magenta: false,
        wilson_rig: false,
        hide_layers: &[],
        hide_symbols: &[],
        clips: BISHOP_CHARGE2_FX_CLIPS,
    },
];

#[derive(Clone, Copy)]
struct GearSpec {
    prefab: &'static str,
    slot: &'static str,
    zip_stem: &'static str,
    symbol: &'static str,
    open_top: bool,
}

const fn gear_hand(prefab: &'static str, zip_stem: &'static str, symbol: &'static str) -> GearSpec {
    GearSpec {
        prefab,
        slot: "hands",
        zip_stem,
        symbol,
        open_top: false,
    }
}

const fn gear_head(prefab: &'static str, zip_stem: &'static str, open_top: bool) -> GearSpec {
    GearSpec {
        prefab,
        slot: "head",
        zip_stem,
        symbol: "swap_hat",
        open_top,
    }
}

const fn gear_body(prefab: &'static str, zip_stem: &'static str, symbol: &'static str) -> GearSpec {
    GearSpec {
        prefab,
        slot: "body",
        zip_stem,
        symbol,
        open_top: false,
    }
}

const GEAR_SPECS: &[GearSpec] = &[
    // Hands: weapons, lights, tools, umbrellas, staves
    gear_hand("hambat", "swap_ham_bat", "swap_ham_bat"),
    gear_hand("spear", "swap_spear", "swap_spear"),
    gear_hand("tentaclespike", "swap_spike", "swap_spike"),
    gear_hand("nightsword", "swap_nightmaresword", "swap_nightmaresword"),
    gear_hand("ruins_bat", "swap_ruins_bat", "swap_ruins_bat"),
    gear_hand("batbat", "swap_batbat", "swap_batbat"),
    gear_hand("glasscutter", "swap_glasscutter", "swap_glasscutter"),
    gear_hand("whip", "swap_whip", "swap_whip"),
    gear_hand("cane", "swap_cane", "swap_cane"),
    gear_hand("lantern", "swap_lantern", "swap_lantern"),
    gear_hand("torch", "swap_torch", "swap_torch"),
    gear_hand("lighter", "swap_lighter", "swap_lighter"),
    gear_hand("axe", "swap_axe", "swap_axe"),
    gear_hand("goldenaxe", "swap_goldenaxe", "swap_goldenaxe"),
    gear_hand("pickaxe", "swap_pickaxe", "swap_pickaxe"),
    gear_hand("goldenpickaxe", "swap_goldenpickaxe", "swap_goldenpickaxe"),
    gear_hand("shovel", "swap_shovel", "swap_shovel"),
    gear_hand("hammer", "swap_hammer", "swap_hammer"),
    gear_hand("pitchfork", "swap_pitchfork", "swap_pitchfork"),
    gear_hand("umbrella", "swap_umbrella", "swap_umbrella"),
    gear_hand("grass_umbrella", "swap_parasol", "swap_parasol"),
    gear_hand("icestaff", "swap_staffs", "swap_bluestaff"),
    gear_hand("firestaff", "swap_staffs", "swap_redstaff"),
    gear_hand("telestaff", "swap_staffs", "swap_purplestaff"),
    gear_hand("orangestaff", "swap_staffs", "swap_orangestaff"),
    gear_hand("greenstaff", "swap_staffs", "swap_greenstaff"),
    gear_hand("yellowstaff", "swap_staffs", "swap_yellowstaff"),
    gear_hand("opalstaff", "swap_staffs", "swap_opalstaff"),
    // Head: helmets & hats
    gear_head("footballhat", "hat_football", false),
    gear_head("minerhat", "hat_miner", false),
    gear_head("ruinshat", "hat_ruins", false),
    gear_head("tophat", "hat_top", false),
    gear_head("strawhat", "hat_straw", false),
    gear_head("beefalohat", "hat_beefalo", false),
    gear_head("winterhat", "hat_winter", false),
    gear_head("walrushat", "hat_walrus", false),
    gear_head("slurtlehat", "hat_slurtle", false),
    gear_head("hivehat", "hat_hive", false),
    gear_head("skeletonhat", "hat_skeleton", false),
    gear_head("molehat", "hat_mole", false),
    gear_head("eyemaskhat", "hat_eyemask", false),
    gear_head("dreadstonehat", "hat_dreadstone", false),
    gear_head("flowerhat", "hat_flower", true),
    gear_head("eyebrellahat", "hat_eyebrella", true),
    gear_head("rainhat", "hat_rain", false),
    gear_head("watermelonhat", "hat_watermelon", false),
    gear_head("icehat", "hat_ice", false),
    gear_head("deserthat", "hat_desert", false),
    // Body: armor, backpacks, amulets
    gear_body("armorwood", "armor_wood", "swap_body"),
    gear_body("armormarble", "armor_marble", "swap_body"),
    gear_body("armorruins", "armor_ruins", "swap_body"),
    gear_body("armor_slurper", "armor_slurper", "swap_body"),
    gear_body("armorgrass", "armor_grass", "swap_body"),
    gear_body("armor_sanity", "armor_sanity", "swap_body"),
    gear_body("armordragonfly", "torso_dragonfly", "swap_body"),
    gear_body("armorskeleton", "armor_skeleton", "swap_body"),
    gear_body("armordreadstone", "armor_dreadstone", "swap_body"),
    gear_body("backpack", "swap_backpack", "swap_body"),
    gear_body("piggyback", "swap_piggyback", "swap_body"),
    gear_body("krampus_sack", "swap_krampus_sack", "swap_body"),
    gear_body("icepack", "swap_icepack", "swap_body"),
    gear_body("amulet", "torso_amulets", "redamulet"),
    gear_body("blueamulet", "torso_amulets", "blueamulet"),
    gear_body("purpleamulet", "torso_amulets", "purpleamulet"),
    gear_body("orangeamulet", "torso_amulets", "orangeamulet"),
    gear_body("greenamulet", "torso_amulets", "greenamulet"),
    gear_body("yellowamulet", "torso_amulets", "yellowamulet"),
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

/// Klei canonical case-insensitive hash (matches `anim.bin` / `build.bin` symbol & layer hashes).
pub(crate) const fn klei_hash(name: &str) -> u32 {
    let bytes = name.as_bytes();
    let mut h: u32 = 0;
    let mut i = 0;
    while i < bytes.len() {
        let lower = bytes[i].to_ascii_lowercase();
        h = h.wrapping_mul(65_599).wrapping_add(lower as u32);
        i += 1;
    }
    h
}

// Klei symbol hashes
const H_SYM_SWAP_OBJECT: u32 = klei_hash("swap_object");
const H_SYM_SWAP_HAT: u32 = klei_hash("swap_hat");
const H_SYM_SWAP_BODY: u32 = klei_hash("swap_body");
const H_SYM_SWAP_BODY_TALL: u32 = klei_hash("swap_body_tall");
const H_SYM_BACKPACK: u32 = klei_hash("backpack");
const H_SYM_LANTERN_OVERLAY: u32 = klei_hash("lantern_overlay");
const H_SYM_TORSO: u32 = klei_hash("torso");
const H_SYM_HEADBASE: u32 = klei_hash("headbase");

// Klei layer-name hashes
const H_LAYER_ARM_CARRY: u32 = klei_hash("ARM_carry");
const H_LAYER_ARM_NORMAL: u32 = klei_hash("ARM_normal");
const H_LAYER_HAT: u32 = klei_hash("HAT");
const H_LAYER_HAIR_HAT: u32 = klei_hash("HAIR_HAT");
const H_LAYER_HEAD_HAT: u32 = klei_hash("HEAD_HAT");
const H_LAYER_HEAD_HAT_NOHELM: u32 = klei_hash("HEAD_HAT_NOHELM");
const H_LAYER_HEAD_HAT_HELM: u32 = klei_hash("HEAD_HAT_HELM");
const H_LAYER_LANTERN_OVERLAY: u32 = klei_hash("LANTERN_OVERLAY");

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

#[derive(Clone, Copy, PartialEq, Eq)]
enum LayerFilter {
    None,
    /// Wilson base sheet: hide equip-only layers + hide `ARM_carry` (unless carry-arm swing clip).
    WilsonBase { show_carry_arm: bool },
    /// Wilson carry sheet: hide equip-only layers + always show `ARM_carry` and hide `ARM_normal`.
    WilsonCarry,
}

fn is_wilson_equip_only_layer(layer_name_hash: u32, symbol_hash: u32) -> bool {
    matches!(
        layer_name_hash,
        H_LAYER_HAT
            | H_LAYER_HAIR_HAT
            | H_LAYER_HEAD_HAT
            | H_LAYER_HEAD_HAT_NOHELM
            | H_LAYER_HEAD_HAT_HELM
            | H_LAYER_LANTERN_OVERLAY
    ) || matches!(symbol_hash, H_SYM_LANTERN_OVERLAY | H_SYM_BACKPACK)
}

#[derive(Clone, Copy, Default)]
struct ActorHideRules<'a> {
    layers: &'a [u32],
    symbols: &'a [u32],
}

fn should_hide_layer(layer: &Layer, filter: LayerFilter, hide: ActorHideRules<'_>) -> bool {
    if hide.layers.contains(&layer.layer_name_hash) || hide.symbols.contains(&layer.symbol) {
        return true;
    }
    match filter {
        LayerFilter::None => false,
        LayerFilter::WilsonBase { show_carry_arm } => {
            if is_wilson_equip_only_layer(layer.layer_name_hash, layer.symbol) {
                return true;
            }
            if show_carry_arm {
                layer.layer_name_hash == H_LAYER_ARM_NORMAL
            } else {
                layer.layer_name_hash == H_LAYER_ARM_CARRY
            }
        }
        LayerFilter::WilsonCarry => {
            if is_wilson_equip_only_layer(layer.layer_name_hash, layer.symbol) {
                return true;
            }
            layer.layer_name_hash == H_LAYER_ARM_NORMAL
        }
    }
}

fn is_wilson_base_carry_clip(clip_name: &str) -> bool {
    matches!(
        clip_name,
        "atk" | "atk_pre" | "atk_lag" | "chop_loop" | "pickaxe_loop"
    )
}

/// Extracts `swap_object`, `swap_hat`, and `swap_body` (with `swap_body_tall` fallback) sockets
/// BEFORE layer-visibility filtering so worn gear transforms are always captured.
fn extract_frame_sockets(layers: &[Layer]) -> FrameSockets {
    // ANIM v4 layers are front-to-back (index 0 = frontmost, last = backmost).
    let torso_index = layers
        .iter()
        .position(|l| l.symbol == H_SYM_TORSO)
        .unwrap_or(layers.len());
    let headbase_index = layers
        .iter()
        .position(|l| l.symbol == H_SYM_HEADBASE)
        .unwrap_or(torso_index);

    let mut swap_object: Option<SocketPose> = None;
    let mut swap_hat: Option<SocketPose> = None;
    let mut swap_body: Option<SocketPose> = None;
    let mut swap_body_tall: Option<SocketPose> = None;

    for (idx, layer) in layers.iter().enumerate() {
        if swap_object.is_none() && layer.symbol == H_SYM_SWAP_OBJECT {
            swap_object = Some(SocketPose {
                m: layer.transform,
                frame: layer.frame,
                behind: idx > torso_index,
            });
        } else if swap_hat.is_none() && layer.symbol == H_SYM_SWAP_HAT {
            swap_hat = Some(SocketPose {
                m: layer.transform,
                frame: layer.frame,
                behind: idx > headbase_index,
            });
        } else if swap_body.is_none() && layer.symbol == H_SYM_SWAP_BODY {
            swap_body = Some(SocketPose {
                m: layer.transform,
                frame: layer.frame,
                behind: idx > torso_index,
            });
        } else if swap_body_tall.is_none() && layer.symbol == H_SYM_SWAP_BODY_TALL {
            swap_body_tall = Some(SocketPose {
                m: layer.transform,
                frame: layer.frame,
                behind: idx > torso_index,
            });
        }
    }

    FrameSockets {
        swap_object,
        swap_hat,
        swap_body: swap_body.or(swap_body_tall),
    }
}

#[derive(Clone, Debug)]
struct Layer {
    symbol: u32,
    frame: u32,
    layer_name_hash: u32,
    transform: [f32; 6],
}

#[derive(Clone, Debug)]
struct ParsedClip {
    name: String,
    facing: u8,
    fps: f32,
    frames: Vec<Vec<Layer>>,
}

/// Parses all clips from an `ANIM v4` binary buffer, preserving `layer_name_hash` (bytes `8..12`).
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
                let layer_name_hash = layer_data.read_u32::<Le>()?;
                let mut transform = [0.0f32; 6];
                for slot in &mut transform {
                    *slot = read_f32_finite(&mut layer_data)?;
                }
                take(&mut layer_data, 4)?; // z depth
                layers.push(Layer {
                    symbol,
                    frame,
                    layer_name_hash,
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

fn pick_clip_index(clips: &[ParsedClip], candidates: &[&str], facing: &str) -> Option<usize> {
    for &cand in candidates {
        let mut best: Option<(u8, usize)> = None;
        for (idx, clip) in clips.iter().enumerate() {
            if clip.name == cand && !clip.frames.is_empty() {
                if let Some(rank) = facing_match_rank(clip.facing, facing) {
                    if best.is_none_or(|(r, _)| rank < r) {
                        best = Some((rank, idx));
                    }
                }
            }
        }
        if let Some((_, found_idx)) = best {
            return Some(found_idx);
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
///
/// Strictly requires `p.frames.contains(&frame)` matching real Klei `BILD v6` semantics so
/// intentional blank gaps between symbol frame spans never resurrect an earlier frame's piece.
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
    let pos = bucket.partition_point(|&idx| build.pieces[idx].frames.start <= frame);
    let steps = (bucket.len().ilog2() as u64).max(1);
    charge(lookup_budget, steps, "pose piece search")?;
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
    }
    Ok(None)
}

fn transform_pose(
    build: &ParsedBuild<'_>,
    layers: &[Layer],
    filter: LayerFilter,
    hide: ActorHideRules<'_>,
) -> Result<Vec<Vertex>, KtexError> {
    let mut verts = Vec::new();
    let mut lookup_budget = MAX_LOOKUP_STEPS_PER_POSE;
    for layer in layers.iter().rev() {
        charge(&mut lookup_budget, 1, "pose layer")?;
        if should_hide_layer(layer, filter, hide) {
            continue;
        }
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

#[derive(Clone, Copy, Debug)]
struct SharedFrameFit {
    frame_w: u32,
    frame_h: u32,
    scale: f32,
    origin_x: f32,
    origin_y: f32,
    anchor_x: f32,
    anchor_y: f32,
}

/// Computes a uniform Klei-px -> cell-px projection across all sampled poses.
///
/// In Klei `ANIM v4`, world ground `(0, 0)` is ALREADY at `(origin_x, origin_y)` (`v.y = 0`),
/// so `anchor_x = origin_x / frame_w` and `anchor_y = origin_y / frame_h` place feet, shadows,
/// flying hover offsets, and ground holes accurately without heuristic foot clamping.
fn compute_shared_fit(
    poses: &[Vec<Vertex>],
    frame_w: u32,
    frame_h: u32,
) -> Result<SharedFrameFit, KtexError> {
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut any = false;

    for verts in poses {
        for v in verts {
            min_x = min_x.min(v.x);
            max_x = max_x.max(v.x);
            min_y = min_y.min(v.y);
            max_y = max_y.max(v.y);
            any = true;
        }
    }
    if !any {
        return Err(invalid("all sampled poses are empty"));
    }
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
    let origin_x = (((frame_w as f32) * 0.5 - mid_x * scale) * 1000.0).round() / 1000.0;
    let origin_y = (((frame_h as f32 - pad) - max_y * scale) * 1000.0).round() / 1000.0;
    let anchor_x = origin_x / (frame_w as f32);
    let anchor_y = origin_y / (frame_h as f32);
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

/// Computes game-accurate native DST billboard height in world units (`4.0u` per ground tile).
fn compute_world_height(fit: SharedFrameFit, transform_scale: f32) -> f32 {
    let raw = (fit.frame_h as f32 / (fit.scale * KLEI_ANIM_PX_PER_WORLD_UNIT)) * transform_scale;
    (raw.clamp(0.4, 24.0) * 1000.0).round() / 1000.0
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

#[derive(Clone, Copy)]
struct RasterProj {
    width: u32,
    height: u32,
    scale_x: f32,
    scale_y: f32,
    origin_x: f32,
    origin_y: f32,
}

fn rasterize_triangles_projected(
    verts: &[Vertex],
    proj: RasterProj,
    textures: &[RgbaImage],
    tone_ruins_magenta: bool,
) -> Result<Vec<u8>, KtexError> {
    let w = proj.width as usize;
    let h = proj.height as usize;
    let mut data = vec![0u8; w * h * 4];
    let mut work = MAX_RASTER_WORK_PER_FRAME;
    let project = |v: Vertex| Vertex {
        x: v.x * proj.scale_x + proj.origin_x,
        y: v.y * proj.scale_y + proj.origin_y,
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

fn rasterize_pose_into_cell(
    verts: &[Vertex],
    fit: SharedFrameFit,
    textures: &[RgbaImage],
    tone_ruins_magenta: bool,
) -> Result<Vec<u8>, KtexError> {
    rasterize_triangles_projected(
        verts,
        RasterProj {
            width: fit.frame_w,
            height: fit.frame_h,
            scale_x: fit.scale,
            scale_y: fit.scale,
            origin_x: fit.origin_x,
            origin_y: fit.origin_y,
        },
        textures,
        tone_ruins_magenta,
    )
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

fn decode_build_textures(
    zip: &mut ZipArchive<File>,
    pages: &[&str],
    budget: &mut ExtractionBudget,
) -> Result<Option<Vec<RgbaImage>>, KtexError> {
    let mut textures = Vec::with_capacity(pages.len());
    for page in pages {
        let Some(tex_bytes) = read_zip_entry_bounded(zip, page, budget)? else {
            return Ok(None);
        };
        let (hdr, _) = parse_ktex_header(&tex_bytes)?;
        let mip = usize::from(hdr.mips.len() > 1 && hdr.mips[0].width >= 1024);
        budget.pixels(hdr.mips[mip])?;
        textures.push(decode_ktex(&tex_bytes, mip)?);
    }
    Ok(Some(textures))
}

fn is_batch_budget_error(err: &KtexError) -> bool {
    matches!(
        err,
        KtexError::Malformed(msg)
            if msg.ends_with("budget exceeded")
                && !msg.contains("pose ")
                && !msg.contains("anim raster")
    )
}

fn render_poses_to_sheet(
    poses: &[Vec<Vertex>],
    fit: SharedFrameFit,
    cols: u32,
    rows: u32,
    textures: &[RgbaImage],
    tone_ruins_magenta: bool,
) -> Result<RgbaImage, KtexError> {
    let sheet_w = cols * fit.frame_w;
    let sheet_h = rows * fit.frame_h;

    let mut sheet_data = vec![0u8; (sheet_w as usize) * (sheet_h as usize) * 4];
    for (idx, pose_verts) in poses.iter().enumerate() {
        let cell = rasterize_pose_into_cell(pose_verts, fit, textures, tone_ruins_magenta)?;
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
    Ok(RgbaImage {
        width: sheet_w,
        height: sheet_h,
        data: sheet_data,
    })
}

/// Picks the largest multiple-of-8 cell size `<= preferred` (at least 64) such that
/// `total_frames` fits cleanly inside `MAX_SHEET_WIDTH x MAX_SHEET_HEIGHT` (`4096x4096`).
fn choose_cell_size(preferred: u32, total_frames: u32) -> u32 {
    let mut size = preferred.clamp(64, MAX_SHEET_WIDTH);
    size -= size % 8;
    while size > 64 {
        let cols = (MAX_SHEET_WIDTH / size).max(1);
        let max_rows = (MAX_SHEET_HEIGHT / size).max(1);
        if cols.saturating_mul(max_rows) >= total_frames.max(1) {
            return size;
        }
        size = size.saturating_sub(8);
    }
    64
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SheetLayout {
    cell_size: u32,
    cols: u32,
    rows: u32,
    cells_per_page: u32,
    page_count: u32,
}

/// Plans single-page or multi-page atlas layout (`<= 4096x4096` per page, `<= MAX_SHEET_PAGES`).
/// When `page_count > 1`, every page uses identical `(cols, rows)` so WebGL2 cell UV math is uniform.
fn plan_sheet_layout(preferred: u32, total_frames: u32, allow_multipage: bool) -> SheetLayout {
    let frames = total_frames.max(1);
    if !allow_multipage {
        let cell_size = choose_cell_size(preferred, frames);
        let max_cols = (MAX_SHEET_WIDTH / cell_size).max(1);
        let cols = frames.min(max_cols).max(1);
        let rows = frames.div_ceil(cols).max(1);
        return SheetLayout {
            cell_size,
            cols,
            rows,
            cells_per_page: cols * rows,
            page_count: 1,
        };
    }

    let mut size = preferred.clamp(64, MAX_SHEET_WIDTH);
    size -= size % 8;
    while size > 64 {
        let max_cols = (MAX_SHEET_WIDTH / size).max(1);
        let max_rows = (MAX_SHEET_HEIGHT / size).max(1);
        let cap_per_page = max_cols.saturating_mul(max_rows);
        if cap_per_page.saturating_mul(MAX_SHEET_PAGES) >= frames {
            let page_count = frames.div_ceil(cap_per_page).max(1);
            let (cols, rows) = if page_count == 1 {
                let c = frames.min(max_cols).max(1);
                (c, frames.div_ceil(c).max(1))
            } else {
                (max_cols, max_rows)
            };
            return SheetLayout {
                cell_size: size,
                cols,
                rows,
                cells_per_page: cols * rows,
                page_count,
            };
        }
        size = size.saturating_sub(8);
    }
    let max_cols = (MAX_SHEET_WIDTH / 64).max(1);
    let max_rows = (MAX_SHEET_HEIGHT / 64).max(1);
    let cap_per_page = max_cols * max_rows;
    let page_count = frames.div_ceil(cap_per_page).max(1);
    SheetLayout {
        cell_size: 64,
        cols: max_cols,
        rows: max_rows,
        cells_per_page: cap_per_page,
        page_count,
    }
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

    let Some(textures) = decode_build_textures(&mut build_zip, &build.pages, budget)? else {
        return Ok(None);
    };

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

    let target_facings: &[&str] = if spec.static_prop {
        &["down"]
    } else {
        &["down", "side", "up"]
    };

    // Safety cap at 64px cell density (4096 cells); final cell size is chosen adaptively after sampling
    // so every actor gets maximum sharpness up to `spec.frame_size` while staying <= 4096x4096.
    let max_total_cells = ((MAX_SHEET_WIDTH / 64) * (MAX_SHEET_HEIGHT / 64)) as usize;

    let hide_layer_hashes: Vec<u32> = spec.hide_layers.iter().map(|s| klei_hash(s)).collect();
    let hide_symbol_hashes: Vec<u32> = spec.hide_symbols.iter().map(|s| klei_hash(s)).collect();
    let hide_rules = ActorHideRules {
        layers: &hide_layer_hashes,
        symbols: &hide_symbol_hashes,
    };

    // Collect sampled poses, optional carry poses & sockets, and clip spans (deduplicating
    // identical source clips across facings/aliases so 0xFF clips aren't duplicated in PNG!).
    let mut base_poses: Vec<Vec<Vertex>> = Vec::new();
    let mut carry_poses: Vec<Vec<Vertex>> = Vec::new();
    let mut frame_sockets: Vec<FrameSockets> = Vec::new();
    let mut clips_by_facing: BTreeMap<String, BTreeMap<String, AnimClipSpan>> = BTreeMap::new();
    let mut facings_found: Vec<String> = Vec::new();
    let mut default_fps = 12.0f32;
    let mut sampled_clip_cache: HashMap<usize, (u32, u32, f32, u32)> = HashMap::new();

    for &facing in target_facings {
        let mut facing_clips: BTreeMap<String, AnimClipSpan> = BTreeMap::new();
        for cspec in spec.clips {
            let single = [cspec.name];
            let candidates = if cspec.candidates.is_empty() {
                &single[..]
            } else {
                cspec.candidates
            };
            let Some(clip_idx) = pick_clip_index(&all_clips, candidates, facing) else {
                continue;
            };
            let clip = &all_clips[clip_idx];
            let span = if let Some(&(start, count, fps, orig_frames)) =
                sampled_clip_cache.get(&clip_idx)
            {
                AnimClipSpan {
                    start,
                    count,
                    fps,
                    orig_frames,
                    looping: cspec.looping,
                }
            } else {
                let remaining_cells = max_total_cells.saturating_sub(base_poses.len());
                if remaining_cells == 0 {
                    continue;
                }
                let cap = spec.max_frames.min(remaining_cells);
                let indices = sample_indices(clip.frames.len(), cap);
                if indices.is_empty() {
                    continue;
                }
                let start = base_poses.len() as u32;
                let base_filter = if spec.wilson_rig {
                    LayerFilter::WilsonBase {
                        show_carry_arm: is_wilson_base_carry_clip(cspec.name)
                            || is_wilson_base_carry_clip(&clip.name),
                    }
                } else {
                    LayerFilter::None
                };
                let mut added = 0u32;
                for &idx in &indices {
                    let layers = &clip.frames[idx];
                    let verts = transform_pose(&build, layers, base_filter, hide_rules)?;
                    base_poses.push(verts);
                    if spec.wilson_rig {
                        let cverts =
                            transform_pose(&build, layers, LayerFilter::WilsonCarry, hide_rules)?;
                        carry_poses.push(cverts);
                        frame_sockets.push(extract_frame_sockets(layers));
                    }
                    added += 1;
                }
                let orig_frames = clip.frames.len() as u32;
                let sampled_fps = (clip.fps * (added as f32) / (orig_frames.max(1) as f32))
                    .clamp(2.0, 30.0);
                let rounded_fps = (sampled_fps * 10.0).round() / 10.0;
                sampled_clip_cache.insert(clip_idx, (start, added, rounded_fps, orig_frames));
                AnimClipSpan {
                    start,
                    count: added,
                    fps: rounded_fps,
                    orig_frames,
                    looping: cspec.looping,
                }
            };

            if (cspec.name == "idle" || cspec.aliases.contains(&"idle")) && facings_found.is_empty()
            {
                default_fps = span.fps;
            }
            facing_clips.insert(cspec.name.to_owned(), span.clone());
            for &alias in cspec.aliases {
                facing_clips.entry(alias.to_owned()).or_insert_with(|| span.clone());
            }
        }
        if !facing_clips.is_empty() {
            facings_found.push(facing.to_owned());
            clips_by_facing.insert(facing.to_owned(), facing_clips);
        }
    }

    if base_poses.is_empty() {
        return Ok(None);
    }

    let total_frames = base_poses.len() as u32;
    let allow_multipage = spec.frame_size >= MULTIPAGE_MIN_CELL_SIZE;
    let layout = plan_sheet_layout(spec.frame_size, total_frames, allow_multipage);

    // Compute one shared projection across base (+ carry if Wilson) so both sheets align identically!
    let fit = if spec.wilson_rig {
        let combined: Vec<Vec<Vertex>> = base_poses
            .iter()
            .chain(carry_poses.iter())
            .cloned()
            .collect();
        compute_shared_fit(&combined, layout.cell_size, layout.cell_size)?
    } else {
        compute_shared_fit(&base_poses, layout.cell_size, layout.cell_size)?
    };

    // Reserve the full pixel + sprite budget across all pages (and Wilson's carry sheet) upfront
    // BEFORE writing page 0, while still allocating/dropping only one page RGBA buffer at a time.
    let sheet_w = layout.cols * fit.frame_w;
    let sheet_h = layout.rows * fit.frame_h;
    let page_pixels = u64::from(sheet_w)
        .checked_mul(u64::from(sheet_h))
        .ok_or_else(|| invalid("anim sheet pixel count overflow"))?;
    let total_sheet_pages = u64::from(layout.page_count) + u64::from(spec.wilson_rig);
    let total_sheet_pixels = page_pixels
        .checked_mul(total_sheet_pages)
        .ok_or_else(|| invalid("anim sheet total pixel count overflow"))?;
    charge(
        &mut budget.crop_pixels,
        total_sheet_pixels,
        "anim sheet pixels",
    )?;
    charge(&mut budget.sprites, total_sheet_pages, "sprites")?;

    let (sheet_file, pages, cells_per_page) = if layout.page_count > 1 {
        let mut page_files = Vec::with_capacity(layout.page_count as usize);
        let cpp = layout.cells_per_page as usize;
        for page_idx in 0..layout.page_count {
            let start = (page_idx as usize) * cpp;
            let end = (start + cpp).min(base_poses.len());
            let page_img = render_poses_to_sheet(
                &base_poses[start..end],
                fit,
                layout.cols,
                layout.rows,
                &textures,
                spec.tone_ruins_magenta,
            )?;
            let png_name = format!("{}_p{page_idx}.png", spec.prefab);
            page_img.write_png(&gen_dir.join(&png_name))?;
            page_files.push(format!("{gen_name}/{png_name}"));
        }
        let first = page_files[0].clone();
        (first, Some(page_files), Some(layout.cells_per_page))
    } else {
        let sheet_img = render_poses_to_sheet(
            &base_poses,
            fit,
            layout.cols,
            layout.rows,
            &textures,
            spec.tone_ruins_magenta,
        )?;
        let png_name = format!("{}.png", spec.prefab);
        sheet_img.write_png(&gen_dir.join(&png_name))?;
        (format!("{gen_name}/{png_name}"), None, None)
    };

    let carry_sheet = if spec.wilson_rig {
        let carry_img = render_poses_to_sheet(
            &carry_poses,
            fit,
            layout.cols,
            layout.rows,
            &textures,
            spec.tone_ruins_magenta,
        )?;
        let carry_png_name = format!("{}_carry.png", spec.prefab);
        carry_img.write_png(&gen_dir.join(&carry_png_name))?;
        Some(format!("{gen_name}/{carry_png_name}"))
    } else {
        None
    };

    let world_height = compute_world_height(fit, spec.transform_scale);

    Ok(Some(AnimSheetEntry {
        prefab: spec.prefab.to_owned(),
        path: format!("anim_sheets/{sheet_file}"),
        sheet_file: Some(sheet_file),
        pages,
        cells_per_page,
        carry_sheet,
        frame_w: fit.frame_w,
        frame_h: fit.frame_h,
        cols: layout.cols,
        rows: layout.rows,
        total_frames,
        anchor_x: (fit.anchor_x * 1_000_000.0).round() / 1_000_000.0,
        anchor_y: (fit.anchor_y * 1_000_000.0).round() / 1_000_000.0,
        world_height,
        fps: (default_fps * 10.0).round() / 10.0,
        on_ground: spec.on_ground,
        fit: Some(SheetFitMeta {
            scale: (fit.scale * 10_000.0).round() / 10_000.0,
            origin_x: fit.origin_x,
            origin_y: fit.origin_y,
        }),
        facings: facings_found,
        clips: clips_by_facing,
        sockets: if spec.wilson_rig {
            Some(frame_sockets)
        } else {
            None
        },
    }))
}

struct RasterizedGearPiece {
    width: u32,
    height: u32,
    rgba: Vec<u8>,
    bbox: [f32; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PackedRect {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
}

/// Shelf-packs `(id, width, height)` rectangles into `<= max_dim x max_dim` with `gutter` px padding.
/// Returns `(atlas_w, atlas_h, placements)` where `placements[id]` is `Some(PackedRect)` if placed.
fn shelf_pack_rects(
    dims: &[(u32, u32)],
    max_dim: u32,
    gutter: u32,
) -> (u32, u32, Vec<Option<PackedRect>>) {
    let mut order: Vec<usize> = (0..dims.len()).collect();
    order.sort_by(|&a, &b| {
        dims[b]
            .1
            .cmp(&dims[a].1)
            .then_with(|| dims[b].0.cmp(&dims[a].0))
            .then_with(|| a.cmp(&b))
    });

    let mut placements = vec![None; dims.len()];
    let mut cur_x = gutter;
    let mut cur_y = gutter;
    let mut row_h = 0u32;
    let mut max_used_x = 0u32;

    for idx in order {
        let (w, h) = dims[idx];
        if w == 0 || h == 0 || w + gutter * 2 > max_dim || h + gutter * 2 > max_dim {
            continue;
        }
        if cur_x + w + gutter > max_dim {
            cur_x = gutter;
            cur_y = cur_y.saturating_add(row_h).saturating_add(gutter);
            row_h = 0;
        }
        if cur_y + h + gutter > max_dim {
            continue;
        }
        placements[idx] = Some(PackedRect {
            x: cur_x,
            y: cur_y,
            w,
            h,
        });
        cur_x += w + gutter;
        max_used_x = max_used_x.max(cur_x);
        row_h = row_h.max(h);
    }

    let atlas_w = max_used_x.clamp(1, max_dim);
    let atlas_h = cur_y.saturating_add(row_h).saturating_add(gutter).clamp(1, max_dim);
    (atlas_w, atlas_h, placements)
}

fn rasterize_gear_piece(
    build: &ParsedBuild<'_>,
    piece: &Piece,
    textures: &[RgbaImage],
    remaining_pixels: &mut u64,
) -> Result<Option<RasterizedGearPiece>, KtexError> {
    if piece.frames.is_empty() || piece.frames.start >= MAX_GEAR_FRAMES {
        return Ok(None);
    }
    let verts = &build.vertices[piece.vertices.clone()];
    if verts.is_empty() {
        return Ok(None);
    }
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for v in verts {
        min_x = min_x.min(v.x);
        max_x = max_x.max(v.x);
        min_y = min_y.min(v.y);
        max_y = max_y.max(v.y);
    }
    let span_x = (max_x - min_x).max(1.0);
    let span_y = (max_y - min_y).max(1.0);
    let mut scale = GEAR_RASTER_SCALE;
    let max_span = span_x.max(span_y);
    if max_span * scale > MAX_GEAR_SPRITE_DIM as f32 {
        scale = (MAX_GEAR_SPRITE_DIM as f32) / max_span;
    }
    let pw = (span_x * scale).ceil().max(4.0) as u32;
    let ph = (span_y * scale).ceil().max(4.0) as u32;
    let piece_pixels = u64::from(pw).saturating_mul(u64::from(ph));
    if piece_pixels > *remaining_pixels {
        return Ok(None);
    }
    *remaining_pixels -= piece_pixels;
    let sx = (pw as f32) / span_x;
    let sy = (ph as f32) / span_y;
    let rgba = rasterize_triangles_projected(
        verts,
        RasterProj {
            width: pw,
            height: ph,
            scale_x: sx,
            scale_y: sy,
            origin_x: -min_x * sx,
            origin_y: -min_y * sy,
        },
        textures,
        false,
    )?;
    let r2 = |v: f32| (v * 100.0).round() / 100.0;
    Ok(Some(RasterizedGearPiece {
        width: pw,
        height: ph,
        rgba,
        bbox: [r2(min_x), r2(min_y), r2(max_x), r2(max_y)],
    }))
}

struct PendingGearItem {
    prefab: &'static str,
    slot: &'static str,
    open_top: bool,
    /// Ordered unique `(frames_range, raster_idx)` pairs from `build.bin`.
    piece_refs: Vec<(Range<u32>, usize)>,
}

/// Extracts all available worn gear & held weapon sprites from local DST `anim/<stem>.zip`
/// archives into a shelf-packed RGBA `gear_atlas.png` (up to `2048x2048`, 2px gutter padding).
/// Missing optional gear zips are skipped gracefully without failing extraction.
fn extract_gear_atlas(
    anim_root: &Path,
    stage_dir: &Path,
    gen_name: &str,
    budget: &mut ExtractionBudget,
) -> Result<(Option<String>, BTreeMap<String, GearEntry>), KtexError> {
    // Group gear specs by `zip_stem` so multi-item zips (`swap_staffs`, `torso_amulets`) decode once.
    let mut by_zip: BTreeMap<&'static str, Vec<GearSpec>> = BTreeMap::new();
    for &spec in GEAR_SPECS {
        by_zip.entry(spec.zip_stem).or_default().push(spec);
    }

    let mut rasters: Vec<RasterizedGearPiece> = Vec::new();
    let mut pending_items: Vec<PendingGearItem> = Vec::new();
    let mut gear_raster_budget: u64 = MAX_GEAR_RASTER_PIXELS;

    for (zip_stem, specs) in by_zip {
        if gear_raster_budget == 0 {
            break;
        }
        let mut zip = match open_anim_zip(anim_root, zip_stem) {
            Ok(Some(z)) => z,
            Ok(None) | Err(KtexError::Malformed(_)) => continue,
            Err(e) => return Err(e),
        };
        let build_bytes = match read_zip_entry_bounded(&mut zip, "build.bin", budget) {
            Ok(Some(b)) => b,
            Ok(None) => continue,
            Err(e) if !is_batch_budget_error(&e) && matches!(e, KtexError::Malformed(_)) => {
                continue;
            }
            Err(e) => return Err(e),
        };
        let build = match parse_build_v6(&build_bytes) {
            Ok(b) if !b.pages.is_empty() => b,
            _ => continue,
        };
        let textures = match decode_build_textures(&mut zip, &build.pages, budget) {
            Ok(Some(t)) => t,
            Ok(None) => continue,
            Err(e) if !is_batch_budget_error(&e) && matches!(e, KtexError::Malformed(_)) => {
                continue;
            }
            Err(e) => return Err(e),
        };

        for spec in specs {
            let sym_hash = klei_hash(spec.symbol);
            let Some(bucket) = build.pieces_by_symbol.get(&sym_hash) else {
                continue;
            };
            let mut piece_refs = Vec::new();
            for &piece_idx in bucket {
                let piece = &build.pieces[piece_idx];
                if piece.frames.is_empty() || piece.frames.start >= MAX_GEAR_FRAMES {
                    continue;
                }
                if let Ok(Some(raster)) =
                    rasterize_gear_piece(&build, piece, &textures, &mut gear_raster_budget)
                {
                    let raster_idx = rasters.len();
                    rasters.push(raster);
                    piece_refs.push((piece.frames.clone(), raster_idx));
                }
            }
            if !piece_refs.is_empty() {
                pending_items.push(PendingGearItem {
                    prefab: spec.prefab,
                    slot: spec.slot,
                    open_top: spec.open_top,
                    piece_refs,
                });
            }
        }
    }

    if rasters.is_empty() {
        return Ok((None, BTreeMap::new()));
    }

    let dims: Vec<(u32, u32)> = rasters.iter().map(|r| (r.width, r.height)).collect();
    let (atlas_w, atlas_h, placements) = shelf_pack_rects(&dims, MAX_GEAR_ATLAS_DIM, GEAR_GUTTER_PX);
    if !placements.iter().any(Option::is_some) {
        return Ok((None, BTreeMap::new()));
    }

    charge(
        &mut budget.crop_pixels,
        u64::from(atlas_w) * u64::from(atlas_h),
        "gear atlas pixels",
    )?;
    charge(&mut budget.sprites, 1, "sprites")?;

    let mut atlas_data = vec![0u8; (atlas_w as usize) * (atlas_h as usize) * 4];
    for (idx, placement) in placements.iter().enumerate() {
        let Some(rect) = placement else { continue };
        let sprite = &rasters[idx];
        let sw = sprite.width as usize;
        let sh = sprite.height as usize;
        let aw = atlas_w as usize;
        for y in 0..sh {
            let src_off = y * sw * 4;
            let dst_off = (((rect.y as usize) + y) * aw + (rect.x as usize)) * 4;
            atlas_data[dst_off..dst_off + sw * 4]
                .copy_from_slice(&sprite.rgba[src_off..src_off + sw * 4]);
        }
    }

    let atlas_img = RgbaImage {
        width: atlas_w,
        height: atlas_h,
        data: atlas_data,
    };
    atlas_img.write_png(&stage_dir.join("gear_atlas.png"))?;

    let awf = atlas_w as f32;
    let ahf = atlas_h as f32;
    let r6 = |v: f32| (v * 1_000_000.0).round() / 1_000_000.0;
    let make_frame_entry = |raster_idx: usize| -> Option<GearFrameEntry> {
        let rect = placements[raster_idx]?;
        let bbox = rasters[raster_idx].bbox;
        Some(GearFrameEntry {
            uv: [
                r6(rect.x as f32 / awf),
                r6(rect.y as f32 / ahf),
                r6(rect.w as f32 / awf),
                r6(rect.h as f32 / ahf),
            ],
            bbox,
        })
    };

    let mut gear_map = BTreeMap::new();
    for item in pending_items {
        // Expand `BILD` frame ranges `(fnum..fnum+dur)` into direct-indexed `frames[0..max_end]`
        // (sharing the exact same packed atlas UV/bbox with zero duplicate atlas pixels).
        let max_end = item
            .piece_refs
            .iter()
            .filter(|(_, ridx)| placements[*ridx].is_some())
            .map(|(range, _)| range.end)
            .max()
            .unwrap_or(0)
            .min(MAX_GEAR_FRAMES);
        if max_end == 0 {
            continue;
        }
        let first_placed = item
            .piece_refs
            .iter()
            .find_map(|(_, ridx)| make_frame_entry(*ridx));
        let Some(fallback_entry) = first_placed else {
            continue;
        };

        let mut frames = Vec::with_capacity(max_end as usize);
        for f in 0..max_end {
            let exact = item
                .piece_refs
                .iter()
                .find(|(range, _)| range.contains(&f))
                .and_then(|(_, ridx)| make_frame_entry(*ridx));
            let resolved = exact.unwrap_or_else(|| {
                item.piece_refs
                    .iter()
                    .rev()
                    .find(|(range, _)| range.start <= f)
                    .and_then(|(_, ridx)| make_frame_entry(*ridx))
                    .unwrap_or(fallback_entry)
            });
            frames.push(resolved);
        }
        gear_map.insert(
            item.prefab.to_owned(),
            GearEntry {
                slot: item.slot.to_owned(),
                open_top: item.open_top,
                frames,
            },
        );
    }

    if gear_map.is_empty() {
        return Ok((None, BTreeMap::new()));
    }
    Ok((Some(format!("{gen_name}/gear_atlas.png")), gear_map))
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
/// sprite sheets + Wilson carry sheet + worn-gear sprite atlas into a hidden `.tmp-gen-...`
/// staging directory, renames it to `gen-...`, and commits atomically via a single rename of
/// `<out_dir>/anim_sheets/index.json`. Previously published `gen-*` directories are retained
/// non-destructively so concurrent readers using an earlier manifest never encounter 404s.
pub fn extract_anim_sheets(
    dst_data_dir: &Path,
    out_dir: &Path,
) -> Result<AnimSheetManifest, String> {
    extract_anim_sheets_with_hook(dst_data_dir, out_dir, |_| Ok(())).map_err(|e| e.to_string())
}

fn default_anim_sheets_budget() -> ExtractionBudget {
    ExtractionBudget {
        bytes: 2 * 1024 * 1024 * 1024,
        pixels: 1536 * 1024 * 1024,
        crop_pixels: 3072 * 1024 * 1024,
        sprites: 65_536,
        ..Default::default()
    }
}

fn extract_anim_sheets_with_hook(
    dst_data_dir: &Path,
    out_dir: &Path,
    before_publish: impl FnOnce(&Path) -> Result<(), KtexError>,
) -> Result<AnimSheetManifest, KtexError> {
    extract_anim_sheets_with_budget_and_hook(
        dst_data_dir,
        out_dir,
        default_anim_sheets_budget(),
        before_publish,
    )
}

fn extract_anim_sheets_with_budget_and_hook(
    dst_data_dir: &Path,
    out_dir: &Path,
    mut budget: ExtractionBudget,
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
        version: SCHEMA_VERSION,
        gear_atlas: None,
        gear: BTreeMap::new(),
        sheets: BTreeMap::new(),
    };

    if anim_root.is_dir() {
        for spec in ACTOR_SPECS {
            match extract_actor_sheet(&anim_root, &stage_dir, &gen_name, spec, &mut budget) {
                Ok(Some(entry)) => {
                    manifest.sheets.insert(entry.prefab.clone(), entry);
                }
                Ok(None) => {}
                Err(e) if !is_batch_budget_error(&e) && matches!(e, KtexError::Malformed(_)) => {
                    // Skip individual incompatible/partial archive cleanly without aborting the batch.
                }
                Err(e) => return Err(e),
            }
        }
        match extract_gear_atlas(&anim_root, &stage_dir, &gen_name, &mut budget) {
            Ok((atlas_rel, gear_map)) => {
                manifest.gear_atlas = atlas_rel;
                manifest.gear = gear_map;
            }
            Err(e) if !is_batch_budget_error(&e) && matches!(e, KtexError::Malformed(_)) => {}
            Err(e) => return Err(e),
        }
    }

    before_publish(&stage_dir)?;

    let mut gen_guard = if manifest.sheets.is_empty() && manifest.gear_atlas.is_none() {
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

    type TestPieceSpec = (u32, u32, f32, f32, f32, f32);
    type TestAnimLayer<'a> = (&'a str, u32, &'a str, [f32; 6]);
    type TestAnimClip<'a> = (&'a str, u8, f32, Vec<Vec<TestAnimLayer<'a>>>);

    /// Synthesizes a `BILD v6` with arbitrary `(symbol_name, frame, dur, min_x, min_y, max_x, max_y)` pieces.
    fn make_custom_bild(
        page_name: &str,
        pieces: &[(&str, u32, u32, f32, f32, f32, f32)],
    ) -> Vec<u8> {
        let mut grouped: BTreeMap<&str, Vec<TestPieceSpec>> = BTreeMap::new();
        for &(sym, f, d, x0, y0, x1, y1) in pieces {
            grouped.entry(sym).or_default().push((f, d, x0, y0, x1, y1));
        }

        let mut out = Vec::new();
        out.extend_from_slice(b"BILD\x06\0\0\0");
        out.extend_from_slice(&(grouped.len() as u32).to_le_bytes());
        out.extend_from_slice(&(pieces.len() as u32).to_le_bytes());
        push_str(&mut out, "synthetic");
        out.extend_from_slice(&1u32.to_le_bytes());
        push_str(&mut out, page_name);

        let mut all_verts = Vec::new();
        for (&sym, sym_pieces) in &grouped {
            out.extend_from_slice(&klei_hash(sym).to_le_bytes());
            out.extend_from_slice(&(sym_pieces.len() as u32).to_le_bytes());
            for &(f, d, x0, y0, x1, y1) in sym_pieces {
                out.extend_from_slice(&f.to_le_bytes());
                out.extend_from_slice(&d.to_le_bytes());
                out.extend_from_slice(&[0u8; 16]);
                let first = all_verts.len() as u32;
                out.extend_from_slice(&first.to_le_bytes());
                out.extend_from_slice(&6u32.to_le_bytes());
                all_verts.extend_from_slice(&[
                    (x0, y0, 0.0f32, 1.0f32),
                    (x1, y0, 1.0, 1.0),
                    (x1, y1, 1.0, 0.0),
                    (x0, y0, 0.0, 1.0),
                    (x1, y1, 1.0, 0.0),
                    (x0, y1, 0.0, 0.0),
                ]);
            }
        }
        out.extend_from_slice(&(all_verts.len() as u32).to_le_bytes());
        for (x, y, u, v) in all_verts {
            out.extend_from_slice(&x.to_le_bytes());
            out.extend_from_slice(&y.to_le_bytes());
            out.extend_from_slice(&0.0f32.to_le_bytes());
            out.extend_from_slice(&u.to_le_bytes());
            out.extend_from_slice(&v.to_le_bytes());
            out.extend_from_slice(&0.0f32.to_le_bytes());
        }
        out.extend_from_slice(&(grouped.len() as u32).to_le_bytes());
        for &sym in grouped.keys() {
            out.extend_from_slice(&klei_hash(sym).to_le_bytes());
            push_str(&mut out, sym);
        }
        out
    }

    /// Synthesizes a valid `BILD v6` with torso/headbase/arm + optional snow symbol.
    fn make_synthetic_bild(page_name: &str, include_snow: bool) -> Vec<u8> {
        let mut pieces = vec![
            ("torso", 0, 1, -30.0, -90.0, 30.0, 0.0),
            ("headbase", 0, 1, -25.0, -160.0, 25.0, -90.0),
            ("arm_lower", 0, 1, 20.0, -85.0, 50.0, -55.0),
        ];
        if include_snow {
            pieces.push(("snow", 0, 1, -120.0, -250.0, 120.0, -100.0));
        }
        make_custom_bild(page_name, &pieces)
    }

    /// Synthesizes a valid `ANIM v4` with explicit `(symbol, frame, layer_name, transform)` layers.
    fn make_custom_anim(clips: &[TestAnimClip<'_>]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"ANIM\x04\0\0\0");
        out.extend_from_slice(&[0u8; 12]);
        out.extend_from_slice(&(clips.len() as u32).to_le_bytes());
        for (cname, facing, fps, frames) in clips {
            push_str(&mut out, cname);
            out.push(*facing);
            out.extend_from_slice(&0xCAFEBABEu32.to_le_bytes());
            out.extend_from_slice(&fps.to_le_bytes());
            out.extend_from_slice(&(frames.len() as u32).to_le_bytes());
            for layers in frames {
                out.extend_from_slice(&[0u8; 16]);
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&(layers.len() as u32).to_le_bytes());
                for &(sym, fr, lname, m) in layers {
                    out.extend_from_slice(&klei_hash(sym).to_le_bytes());
                    out.extend_from_slice(&fr.to_le_bytes());
                    out.extend_from_slice(&klei_hash(lname).to_le_bytes());
                    for val in m {
                        out.extend_from_slice(&val.to_le_bytes());
                    }
                    out.extend_from_slice(&0.0f32.to_le_bytes());
                }
            }
        }
        out
    }

    fn make_synthetic_anim(clips: &[(&str, u8, f32, usize)], include_snow: bool) -> Vec<u8> {
        let mut built = Vec::new();
        for &(cname, facing, fps, nframes) in clips {
            let mut frames = Vec::new();
            for fi in 0..nframes {
                let tx = (fi as f32) * 3.0 - 6.0;
                let ty = -((fi % 2) as f32) * 4.0;
                let mut layers = Vec::new();
                if include_snow {
                    layers.push(("snow", 0, "snow", [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]));
                }
                layers.push(("swap_hat", 0, "HAT", [1.0, 0.0, 0.0, 1.0, tx, -120.0]));
                layers.push(("headbase", 0, "head", [1.0, 0.0, 0.0, 1.0, tx, ty]));
                layers.push(("swap_body", 0, "swap_body", [1.0, 0.0, 0.0, 1.0, tx, -45.0]));
                layers.push(("torso", 0, "torso", [1.0, 0.0, 0.0, 1.0, tx, ty]));
                layers.push(("arm_lower", 0, "ARM_normal", [1.0, 0.0, 0.0, 1.0, tx, ty]));
                layers.push(("arm_lower", 0, "ARM_carry", [1.0, 0.0, 0.0, 1.0, tx + 20.0, ty - 20.0]));
                layers.push(("swap_object", 1, "ARM_carry", [0.9, 0.1, -0.1, 0.9, 95.0, -100.0]));
                frames.push(layers);
            }
            built.push((cname, facing, fps, frames));
        }
        make_custom_anim(&built)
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
    fn extracts_synthetic_multi_facing_sprite_sheet_carry_sockets_and_gear() {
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
        // Add a weapon + hat + open-top hat to exercise GearAtlas packing too.
        let hambat_bild = make_custom_bild(
            "atlas-0.tex",
            &[("swap_ham_bat", 0, 3, -40.0, -180.0, 80.0, 60.0)],
        );
        let flowerhat_bild = make_custom_bild(
            "atlas-0.tex",
            &[
                ("swap_hat", 0, 1, -100.0, -200.0, 100.0, -20.0),
                ("swap_hat", 1, 1, -90.0, -200.0, 90.0, -20.0),
            ],
        );
        write_zip(
            &anim_dir.join("swap_ham_bat.zip"),
            &[("build.bin", &hambat_bild), ("atlas-0.tex", &ktex)],
        );
        write_zip(
            &anim_dir.join("hat_flower.zip"),
            &[("build.bin", &flowerhat_bild), ("atlas-0.tex", &ktex)],
        );

        let manifest = extract_anim_sheets(&dst_data, &out_dir).expect("extraction succeeds");
        assert_eq!(manifest.version, SCHEMA_VERSION);
        let wilson = manifest.sheets.get("wilson").expect("wilson sheet present");
        let sf = wilson.sheet_file.as_deref().expect("sheet_file set");
        assert!(sf.starts_with("gen-") && sf.ends_with("/wilson.png"));
        assert_eq!(wilson.path, format!("anim_sheets/{sf}"));
        let cs = wilson.carry_sheet.as_deref().expect("carry_sheet set");
        assert!(cs.starts_with("gen-") && cs.ends_with("/wilson_carry.png"));
        assert!(out_dir.join("anim_sheets").join(cs).is_file());
        assert_eq!(wilson.frame_w, 184);
        assert_eq!(wilson.frame_h, 184);
        assert_eq!(wilson.facings, vec!["down", "side", "up"]);
        // 3*4 (idle_loop) + 3*10 (run_loop capped at MAX_FRAMES_PER_CLIP=10) + 3*6 (atk) + 2 (0xFF corpse deduped) = 62
        assert_eq!(wilson.total_frames, 62);
        assert!(wilson.fit.is_some());
        let sockets = wilson.sockets.as_ref().expect("wilson sockets present");
        assert_eq!(sockets.len(), wilson.total_frames as usize);
        let s0 = &sockets[0];
        assert!(!s0.swap_hat.unwrap().behind);
        assert!(!s0.swap_body.unwrap().behind);
        assert!(s0.swap_object.unwrap().behind);
        assert_eq!(s0.swap_object.unwrap().frame, 1);

        // Verify canonical aliases + looping/orig_frames metadata
        let down_clips = wilson.clips.get("down").unwrap();
        assert_eq!(down_clips.get("idle"), down_clips.get("idle_loop"));
        assert_eq!(down_clips.get("run"), down_clips.get("run_loop"));
        assert_eq!(down_clips.get("run_loop").unwrap().orig_frames, 12);
        assert!(down_clips.get("run_loop").unwrap().looping);
        assert!(!down_clips.get("atk").unwrap().looping);

        // Verify GearAtlas output
        let gear_atlas_rel = manifest.gear_atlas.as_deref().expect("gear_atlas set");
        assert!(gear_atlas_rel.ends_with("/gear_atlas.png"));
        assert!(out_dir.join("anim_sheets").join(gear_atlas_rel).is_file());
        let hambat = manifest.gear.get("hambat").expect("hambat gear present");
        assert_eq!(hambat.slot, "hands");
        assert!(!hambat.open_top);
        assert_eq!(hambat.frames.len(), 3); // duration=3 expanded to indices 0,1,2
        assert_eq!(hambat.frames[0].bbox, [-40.0, -180.0, 80.0, 60.0]);
        let flowerhat = manifest.gear.get("flowerhat").expect("flowerhat gear present");
        assert_eq!(flowerhat.slot, "head");
        assert!(flowerhat.open_top);
        assert_eq!(flowerhat.frames.len(), 2);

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
    fn compute_shared_fit_uses_origin_y_ground_pivot_and_150px_world_height() {
        // Pose extending from head y=-300 to perspective ground base y=+100 (400px tall, ground at y=0).
        let poses = vec![vec![
            Vertex { x: -100.0, y: -300.0, u: 0.0, v: 0.0, page: 0 },
            Vertex { x: 100.0, y: -300.0, u: 1.0, v: 0.0, page: 0 },
            Vertex { x: 100.0, y: 100.0, u: 1.0, v: 1.0, page: 0 },
        ]];
        let fit = compute_shared_fit(&poses, 128, 128).unwrap();
        // avail_h = 120, span_y = 400 -> scale = 0.30
        assert!((fit.scale - 0.30).abs() < 1e-4, "scale={}", fit.scale);
        // origin_y = (128 - 4) - 100 * 0.30 = 94.0 -> anchor_y = 94.0 / 128.0 = 0.734375 (NOT clamped to 0.88!)
        assert!((fit.origin_y - 94.0).abs() < 1e-3, "origin_y={}", fit.origin_y);
        assert!(
            (fit.anchor_y - (94.0 / 128.0)).abs() < 1e-4,
            "anchor_y={}",
            fit.anchor_y
        );
        // anchor_x = origin_x / 128 = 0.5
        assert!((fit.anchor_x - 0.5).abs() < 1e-4, "anchor_x={}", fit.anchor_x);

        // Native DST world_height formula: (frame_h / (scale * 150.0)) * transform_scale
        let wh_1x = compute_world_height(fit, 1.0);
        let expected_1x = (128.0 / (0.30 * KLEI_ANIM_PX_PER_WORLD_UNIT) * 1000.0).round() / 1000.0;
        assert_eq!(wh_1x, expected_1x);
        let wh_rook = compute_world_height(fit, 0.66);
        let expected_rook =
            ((128.0 / (0.30 * KLEI_ANIM_PX_PER_WORLD_UNIT)) * 0.66 * 1000.0).round() / 1000.0;
        assert_eq!(wh_rook, expected_rook);
    }

    #[test]
    fn compute_shared_fit_keeps_anchor_exact_even_for_extreme_poses() {
        // Extreme hovering pose entirely above ground (`y in [-300, -120]`) AND shifted off-center (`x in [200, 320]`):
        // raw `origin_y / frame_h > 1.0` and `origin_x / frame_w < 0.0` (both outside old clamps).
        let hovering = vec![vec![
            Vertex { x: 200.0, y: -300.0, u: 0.0, v: 0.0, page: 0 },
            Vertex { x: 320.0, y: -300.0, u: 1.0, v: 0.0, page: 0 },
            Vertex { x: 320.0, y: -120.0, u: 1.0, v: 1.0, page: 0 },
        ]];
        let fit_hover = compute_shared_fit(&hovering, 128, 128).unwrap();
        assert!(fit_hover.anchor_y > 0.98, "expected hover anchor_y > 0.98, got {}", fit_hover.anchor_y);
        assert!((fit_hover.anchor_x - fit_hover.origin_x / 128.0).abs() < 1e-5);
        assert!((fit_hover.anchor_y - fit_hover.origin_y / 128.0).abs() < 1e-5);

        // Extreme submerged pose (`y in [50, 250]`): raw `origin_y / frame_h < 0.45`.
        let submerged = vec![vec![
            Vertex { x: -40.0, y: 50.0, u: 0.0, v: 0.0, page: 0 },
            Vertex { x: 40.0, y: 50.0, u: 1.0, v: 0.0, page: 0 },
            Vertex { x: 40.0, y: 250.0, u: 1.0, v: 1.0, page: 0 },
        ]];
        let fit_sub = compute_shared_fit(&submerged, 128, 128).unwrap();
        assert!(fit_sub.anchor_y < 0.45, "expected submerged anchor_y < 0.45, got {}", fit_sub.anchor_y);
        assert!((fit_sub.anchor_x - fit_sub.origin_x / 128.0).abs() < 1e-5);
        assert!((fit_sub.anchor_y - fit_sub.origin_y / 128.0).abs() < 1e-5);
    }

    #[test]
    fn rasterize_gear_piece_skips_out_of_range_frames_and_enforces_pixel_budget() {
        let bild_bytes = make_custom_bild(
            "atlas-0.tex",
            &[
                ("swap_hat", 0, 1, -100.0, -100.0, 100.0, 100.0), // 90x90 = 8100 px
                ("swap_hat", 1, 0, -100.0, -100.0, 100.0, 100.0), // duration == 0 -> empty range
                ("swap_hat", 64, 2, -100.0, -100.0, 100.0, 100.0), // start >= 64 -> skipped
            ],
        );
        let build = parse_build_v6(&bild_bytes).unwrap();
        let tex = decode_ktex(&make_synthetic_ktex([200, 150, 90, 255]), 0).unwrap();
        let textures = [tex];

        // Out-of-range (>= 64) and zero-duration pieces must skip without spending any pixel budget.
        let mut budget = 10_000u64;
        assert!(rasterize_gear_piece(&build, &build.pieces[1], &textures, &mut budget)
            .unwrap()
            .is_none());
        assert!(rasterize_gear_piece(&build, &build.pieces[2], &textures, &mut budget)
            .unwrap()
            .is_none());
        assert_eq!(budget, 10_000);

        // In-range piece consumes its exact rasterized pixels.
        let first = rasterize_gear_piece(&build, &build.pieces[0], &textures, &mut budget)
            .unwrap()
            .expect("first piece fits in 10_000 px budget");
        assert_eq!(budget, 10_000 - u64::from(first.width) * u64::from(first.height));

        // Second allocation exceeding remaining budget skips safely before allocating.
        let before = budget;
        assert!(rasterize_gear_piece(&build, &build.pieces[0], &textures, &mut budget)
            .unwrap()
            .is_none());
        assert_eq!(budget, before);
    }

    #[test]
    fn parses_layer_name_hash_and_computes_front_to_back_behind_flags() {
        let anim_bytes = make_custom_anim(&[(
            "test_clip",
            0x08,
            30.0,
            vec![vec![
                ("swap_hat", 2, "HAT", [1.0, 0.0, 0.0, 1.0, 5.0, -140.0]),
                ("headbase", 0, "head", [1.0, 0.0, 0.0, 1.0, 0.0, -120.0]),
                ("torso", 0, "torso", [1.0, 0.0, 0.0, 1.0, 0.0, -45.0]),
                ("swap_body_tall", 3, "swap_body_tall", [1.0, 0.0, 0.0, 1.0, 1.0, -44.0]),
                ("swap_object", 5, "ARM_carry", [0.5, -0.5, 0.5, 0.5, 80.0, -90.0]),
            ]],
        )]);
        let clips = parse_anim_v4(&anim_bytes).unwrap();
        assert_eq!(clips.len(), 1);
        let layers = &clips[0].frames[0];
        assert_eq!(layers[0].layer_name_hash, H_LAYER_HAT);
        assert_eq!(layers[4].layer_name_hash, H_LAYER_ARM_CARRY);

        // Visibility filter hides HAT on both base & carry, hides ARM_carry on base idle, shows on carry.
        let no_hide = ActorHideRules::default();
        assert!(should_hide_layer(
            &layers[0],
            LayerFilter::WilsonBase { show_carry_arm: false },
            no_hide
        ));
        assert!(should_hide_layer(&layers[0], LayerFilter::WilsonCarry, no_hide));
        assert!(should_hide_layer(
            &layers[4],
            LayerFilter::WilsonBase { show_carry_arm: false },
            no_hide
        ));
        assert!(!should_hide_layer(
            &layers[4],
            LayerFilter::WilsonBase { show_carry_arm: true },
            no_hide
        ));
        assert!(!should_hide_layer(&layers[4], LayerFilter::WilsonCarry, no_hide));

        // Socket extraction captures swap_hat (in front of headbase), swap_body_tall fallback (behind torso), swap_object (behind torso).
        let sock = extract_frame_sockets(layers);
        let hat = sock.swap_hat.unwrap();
        assert_eq!(hat.frame, 2);
        assert!(!hat.behind);
        let body = sock.swap_body.unwrap();
        assert_eq!(body.frame, 3);
        assert!(body.behind);
        let obj = sock.swap_object.unwrap();
        assert_eq!(obj.frame, 5);
        assert!(obj.behind);
        assert_eq!(obj.m, [0.5, -0.5, 0.5, 0.5, 80.0, -90.0]);
    }

    #[test]
    fn gear_atlas_shelf_packer_respects_gutter_and_serializes_cleanly() {
        let dims = vec![(100, 120), (80, 120), (60, 50), (2000, 100)];
        let (aw, ah, rects) = shelf_pack_rects(&dims, 2048, GEAR_GUTTER_PX);
        assert!(aw <= 2048 && ah <= 2048);
        let placed: Vec<PackedRect> = rects.into_iter().map(Option::unwrap).collect();
        // Verify no two placed rects overlap (including 2px gutter clearance!).
        for i in 0..placed.len() {
            for j in (i + 1)..placed.len() {
                let a = placed[i];
                let b = placed[j];
                let sep_x = a.x + a.w + GEAR_GUTTER_PX <= b.x || b.x + b.w + GEAR_GUTTER_PX <= a.x;
                let sep_y = a.y + a.h + GEAR_GUTTER_PX <= b.y || b.y + b.h + GEAR_GUTTER_PX <= a.y;
                assert!(sep_x || sep_y, "rects overlapped or violated gutter: {a:?} vs {b:?}");
            }
        }

        // Verify GearEntry serialization omits `open_top` when false and includes it when true.
        let closed = GearEntry {
            slot: "head".into(),
            open_top: false,
            frames: vec![GearFrameEntry {
                uv: [0.0, 0.0, 0.5, 0.5],
                bbox: [-50.0, -100.0, 50.0, 0.0],
            }],
        };
        let open = GearEntry {
            open_top: true,
            ..closed.clone()
        };
        let s_closed = serde_json::to_string(&closed).unwrap();
        let s_open = serde_json::to_string(&open).unwrap();
        assert!(!s_closed.contains("open_top"));
        assert!(s_open.contains("\"open_top\":true"));
        assert_eq!(serde_json::from_str::<GearEntry>(&s_closed).unwrap(), closed);
        assert_eq!(serde_json::from_str::<GearEntry>(&s_open).unwrap(), open);
    }

    #[test]
    fn choose_cell_size_maximizes_sharpness_within_4096_atlas() {
        assert_eq!(choose_cell_size(256, 2), 256);
        assert_eq!(choose_cell_size(256, 256), 256);
        // 270 frames (bearger): 256 fits 256, 240 fits 17*17=289 inside 4080x4080.
        assert_eq!(choose_cell_size(256, 270), 240);
        // 482 frames (minotaur/rook): 184 fits 22*22=484 inside 4048x4048.
        assert_eq!(choose_cell_size(256, 482), 184);
        // 451 frames (wilson): 184 fits 22*21=462 inside 4048x3864.
        assert_eq!(choose_cell_size(184, 451), 184);
        for &(pref, count) in &[(256, 2), (256, 270), (256, 482), (184, 451), (256, 1200)] {
            let sz = choose_cell_size(pref, count);
            let cols = (MAX_SHEET_WIDTH / sz).max(1);
            let rows = count.div_ceil(cols);
            assert!(cols * sz <= MAX_SHEET_WIDTH && rows * sz <= MAX_SHEET_HEIGHT);
        }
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
        assert_eq!(manifest.version, SCHEMA_VERSION);
        assert!(manifest.sheets.is_empty());
        assert!(manifest.gear.is_empty());
        assert!(manifest.gear_atlas.is_none());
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

        let mut saw_staged_png = false;
        let mid_err = extract_anim_sheets_with_hook(&dst_data, &out_dir, |stage_dir| {
            let staged_png = stage_dir.join("wilson.png");
            saw_staged_png = staged_png.is_file()
                && stage_dir
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with(".tmp-gen-"));
            Err(KtexError::Io(std::io::Error::other(
                "injected mid-staging failure",
            )))
        });
        assert!(mid_err.is_err());
        assert!(
            saw_staged_png,
            "expected staged .tmp-gen-*/wilson.png before failure"
        );
        assert_eq!(
            fs::read(out_dir.join("anim_sheets/index.json")).unwrap(),
            first_index_bytes
        );
        assert_eq!(fs::read(&first_png_path).unwrap(), first_png_bytes);
        let tmp_dirs: Vec<_> = fs::read_dir(out_dir.join("anim_sheets"))
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_str().is_some_and(|n| n.starts_with(".tmp-")))
            .collect();
        assert!(tmp_dirs.is_empty(), "leaked staging dirs: {tmp_dirs:?}");

        let second = extract_anim_sheets(&dst_data, &out_dir).expect("second extract ok");
        let second_entry = second.sheets.get("wilson").expect("wilson present");
        assert_ne!(first_entry.path, second_entry.path);
        assert!(out_dir.join(&second_entry.path).is_file());
        assert!(
            first_png_path.is_file(),
            "prior generation must be retained for concurrent readers"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn high_layer_and_piece_counts_respect_o1_index_and_lookup_budget() {
        let mut pieces = Vec::new();
        let mut pieces_by_symbol: HashMap<u32, Vec<usize>> = HashMap::new();
        for sym in 0..256u32 {
            for f in 0..32u32 {
                let idx = pieces.len();
                pieces.push(Piece {
                    symbol: sym,
                    frames: (f * 2)..(f * 2 + 1),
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

        let ok_layers: Vec<Layer> = (0..1000u32)
            .map(|i| Layer {
                symbol: i % 256,
                frame: i % 66,
                layer_name_hash: 0,
                transform: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            })
            .collect();
        assert!(transform_pose(&build, &ok_layers, LayerFilter::None, ActorHideRules::default()).is_ok());

        let huge_layers: Vec<Layer> = (0..4096u32)
            .map(|i| Layer {
                symbol: i % 256,
                frame: 1,
                layer_name_hash: 0,
                transform: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            })
            .collect();
        assert!(transform_pose(&build, &huge_layers, LayerFilter::None, ActorHideRules::default()).is_err());
    }

    #[test]
    fn find_piece_returns_none_in_blank_frame_gaps() {
        let bild_bytes = make_custom_bild(
            "atlas-0.tex",
            &[
                ("horn", 0, 5, -20.0, -40.0, 20.0, 0.0),   // frames 0..5
                ("horn", 10, 5, -25.0, -45.0, 25.0, 0.0),  // frames 10..15
            ],
        );
        let build = parse_build_v6(&bild_bytes).unwrap();
        let sym = klei_hash("horn");
        let mut budget = MAX_LOOKUP_STEPS_PER_POSE;

        assert_eq!(
            find_piece(&build, sym, 0, &mut budget).unwrap().map(|p| p.frames.clone()),
            Some(0..5)
        );
        assert_eq!(
            find_piece(&build, sym, 4, &mut budget).unwrap().map(|p| p.frames.clone()),
            Some(0..5)
        );
        // Intentional blank gap between 0..5 and 10..15 must return None (never resurrect 0..5!).
        assert!(find_piece(&build, sym, 5, &mut budget).unwrap().is_none());
        assert!(find_piece(&build, sym, 7, &mut budget).unwrap().is_none());
        assert!(find_piece(&build, sym, 9, &mut budget).unwrap().is_none());
        assert_eq!(
            find_piece(&build, sym, 10, &mut budget).unwrap().map(|p| p.frames.clone()),
            Some(10..15)
        );
        assert!(find_piece(&build, sym, 15, &mut budget).unwrap().is_none());
    }

    #[test]
    fn actor_hide_layers_and_hide_symbols_filter_matching_layers() {
        let bild_bytes = make_custom_bild(
            "atlas-0.tex",
            &[
                ("torso", 0, 1, -30.0, -90.0, 30.0, 0.0),
                ("beak_sym", 0, 1, -15.0, -140.0, 15.0, -110.0),
                ("bedazzled_flare", 0, 1, -50.0, -180.0, 50.0, -100.0),
            ],
        );
        let build = parse_build_v6(&bild_bytes).unwrap();
        let layers = vec![
            Layer {
                symbol: klei_hash("torso"),
                frame: 0,
                layer_name_hash: klei_hash("torso"),
                transform: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            },
            Layer {
                symbol: klei_hash("beak_sym"),
                frame: 0,
                layer_name_hash: klei_hash("BEAKFULL"),
                transform: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            },
            Layer {
                symbol: klei_hash("BEDAZZLED_FLARE"),
                frame: 0,
                layer_name_hash: klei_hash("flare_layer"),
                transform: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            },
        ];

        // No hide rules: all 3 pieces (3 * 6 = 18 vertices).
        let all = transform_pose(&build, &layers, LayerFilter::None, ActorHideRules::default())
            .unwrap();
        assert_eq!(all.len(), 18);

        // Hide layer "beakfull" (case-insensitive match against "BEAKFULL"): 2 pieces (12 vertices).
        let layer_hashes = [klei_hash("beakfull")];
        let hide_layer = transform_pose(
            &build,
            &layers,
            LayerFilter::None,
            ActorHideRules {
                layers: &layer_hashes,
                symbols: &[],
            },
        )
        .unwrap();
        assert_eq!(hide_layer.len(), 12);

        // Hide symbol "bedazzled_flare" (case-insensitive match): 2 pieces (12 vertices).
        let sym_hashes = [klei_hash("bedazzled_flare")];
        let hide_sym = transform_pose(
            &build,
            &layers,
            LayerFilter::None,
            ActorHideRules {
                layers: &[],
                symbols: &sym_hashes,
            },
        )
        .unwrap();
        assert_eq!(hide_sym.len(), 12);

        // Hide both: only "torso" remains (6 vertices).
        let hide_both = transform_pose(
            &build,
            &layers,
            LayerFilter::None,
            ActorHideRules {
                layers: &layer_hashes,
                symbols: &sym_hashes,
            },
        )
        .unwrap();
        assert_eq!(hide_both.len(), 6);
    }

    #[test]
    fn on_ground_serializes_conditionally_and_world_height_supports_tall_pillars() {
        // Tall pillar (~17.5u): must not be squashed to 14.0u, clamped only at 24.0u.
        let pillar_poses = vec![vec![
            Vertex { x: -350.0, y: -2400.0, u: 0.0, v: 0.0, page: 0 },
            Vertex { x: 350.0, y: -2400.0, u: 1.0, v: 0.0, page: 0 },
            Vertex { x: 350.0, y: 120.0, u: 1.0, v: 1.0, page: 0 },
        ]];
        let fit = compute_shared_fit(&pillar_poses, 768, 768).unwrap();
        let wh = compute_world_height(fit, 1.0);
        assert!(wh > 16.5 && wh < 18.0, "expected ~17.0u tall pillar, got {wh}");

        let base_entry = AnimSheetEntry {
            prefab: "pond".into(),
            path: "anim_sheets/gen-0/pond.png".into(),
            sheet_file: Some("gen-0/pond.png".into()),
            pages: None,
            cells_per_page: None,
            carry_sheet: None,
            frame_w: 256,
            frame_h: 256,
            cols: 1,
            rows: 1,
            total_frames: 1,
            anchor_x: 0.5,
            anchor_y: 0.5,
            world_height: 4.0,
            fps: 10.0,
            on_ground: false,
            fit: None,
            facings: vec!["down".into()],
            clips: BTreeMap::new(),
            sockets: None,
        };
        let s_false = serde_json::to_string(&base_entry).unwrap();
        assert!(!s_false.contains("on_ground"));
        let ground_entry = AnimSheetEntry {
            on_ground: true,
            ..base_entry
        };
        let s_true = serde_json::to_string(&ground_entry).unwrap();
        assert!(s_true.contains("\"on_ground\":true"));
        assert!(serde_json::from_str::<AnimSheetEntry>(&s_true).unwrap().on_ground);
        assert!(!serde_json::from_str::<AnimSheetEntry>(&s_false).unwrap().on_ground);
    }

    #[test]
    fn multipage_sheet_layout_and_extraction_emit_pages_and_new_caves_props() {
        // Verify layout math for Minotaur (482 frames @ 448 -> 6 pages of 9x9=81, 4032x4032).
        let mino = plan_sheet_layout(448, 482, true);
        assert_eq!(mino.cell_size, 448);
        assert_eq!((mino.cols, mino.rows, mino.cells_per_page, mino.page_count), (9, 9, 81, 6));
        assert!(mino.cols * mino.cell_size <= MAX_SHEET_WIDTH);
        assert!(mino.rows * mino.cell_size <= MAX_SHEET_HEIGHT);

        // Verify Deerclops (180 frames @ 384 -> 2 pages of 10x10=100, 3840x3840).
        let deer = plan_sheet_layout(384, 180, true);
        assert_eq!((deer.cell_size, deer.cols, deer.rows, deer.cells_per_page, deer.page_count), (384, 10, 10, 100, 2));

        // Single-page when frames <= cells_per_page even with multipage enabled.
        let small = plan_sheet_layout(448, 20, true);
        assert_eq!((small.cell_size, small.page_count), (448, 1));

        // End-to-end extraction of multi-page minotaur (90 frames -> 2 pages of 81),
        // ruins_cavein_obstacle (rock_ruins), and cave_fern (cave_ferns).
        let root = temp_dir("multipage-caves");
        let dst_data = root.join("dst_data");
        let anim_dir = dst_data.join("anim");
        let out_dir = root.join("out");
        std::fs::create_dir_all(&anim_dir).unwrap();

        let ktex = make_synthetic_ktex([180, 130, 95, 255]);
        let bild = make_synthetic_bild("atlas-0.tex", false);
        // 3 facings * 3 clips * 10 frames = 90 frames -> 2 pages at 448x448 (81 cells/page).
        let mino_anim = make_synthetic_anim(
            &[
                ("idle", 0x08, 30.0, 10),
                ("idle", 0x05, 30.0, 10),
                ("idle", 0x02, 30.0, 10),
                ("walk_loop", 0x08, 30.0, 10),
                ("walk_loop", 0x05, 30.0, 10),
                ("walk_loop", 0x02, 30.0, 10),
                ("atk", 0x08, 30.0, 10),
                ("atk", 0x05, 30.0, 10),
                ("atk", 0x02, 30.0, 10),
            ],
            false,
        );
        let rock_anim = make_synthetic_anim(
            &[
                ("full1", 0xFF, 30.0, 2),
                ("full2", 0xFF, 30.0, 2),
                ("fall1", 0xFF, 30.0, 2),
                ("break_big", 0xFF, 30.0, 4),
                ("break_small", 0xFF, 30.0, 4),
            ],
            false,
        );
        let fern_anim = make_synthetic_anim(
            &[("f1", 0xFF, 30.0, 1), ("f2", 0xFF, 30.0, 1), ("f10", 0xFF, 30.0, 1)],
            false,
        );

        write_zip(
            &anim_dir.join("rook_rhino.zip"),
            &[("build.bin", &bild), ("atlas-0.tex", &ktex)],
        );
        write_zip(&anim_dir.join("rook.zip"), &[("anim.bin", &mino_anim)]);
        write_zip(
            &anim_dir.join("rock_ruins.zip"),
            &[("build.bin", &bild), ("anim.bin", &rock_anim), ("atlas-0.tex", &ktex)],
        );
        write_zip(
            &anim_dir.join("cave_ferns.zip"),
            &[("build.bin", &bild), ("anim.bin", &fern_anim), ("atlas-0.tex", &ktex)],
        );

        let manifest = extract_anim_sheets(&dst_data, &out_dir).expect("multipage extract ok");
        assert_eq!(manifest.version, SCHEMA_VERSION);

        let m = manifest.sheets.get("minotaur").expect("minotaur present");
        assert_eq!((m.frame_w, m.frame_h, m.cols, m.rows, m.total_frames), (448, 448, 9, 9, 90));
        assert_eq!(m.cells_per_page, Some(81));
        let pages = m.pages.as_ref().expect("multipage pages list");
        assert_eq!(pages.len(), 2);
        assert!(pages[0].ends_with("/minotaur_p0.png"));
        assert!(pages[1].ends_with("/minotaur_p1.png"));
        assert_eq!(m.sheet_file.as_deref(), Some(pages[0].as_str()));
        assert_eq!(m.path, format!("anim_sheets/{}", pages[0]));
        for p in pages {
            let png_bytes = fs::read(out_dir.join("anim_sheets").join(p)).unwrap();
            let decoder = png::Decoder::new(Cursor::new(png_bytes));
            let reader = decoder.read_info().unwrap();
            let info = reader.info();
            assert_eq!((info.width, info.height), (4032, 4032));
        }

        let obs = manifest
            .sheets
            .get("ruins_cavein_obstacle")
            .expect("ruins_cavein_obstacle present");
        assert!(obs.pages.is_none());
        assert!(obs.cells_per_page.is_none());
        let obs_down = obs.clips.get("down").unwrap();
        assert!(obs_down.contains_key("idle"));
        assert!(obs_down.contains_key("full1"));
        assert!(obs_down.contains_key("fall1"));
        assert!(obs_down.contains_key("break_big"));
        assert!(obs_down.contains_key("break_small"));

        let fern = manifest.sheets.get("cave_fern").expect("cave_fern present");
        let fern_down = fern.clips.get("down").unwrap();
        assert!(fern_down.contains_key("idle"));
        assert!(fern_down.contains_key("f1"));
        assert!(fern_down.contains_key("f10"));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn multipage_budget_exhaustion_aborts_before_page_zero_and_preserves_prior_index() {
        let root = temp_dir("multipage-budget-abort");
        let dst_data = root.join("dst_data");
        let anim_dir = dst_data.join("anim");
        let out_dir = root.join("out");
        std::fs::create_dir_all(&anim_dir).unwrap();

        let ktex = make_synthetic_ktex([180, 130, 95, 255]);
        let bild = make_synthetic_bild("atlas-0.tex", false);
        // 90 frames -> 2 pages of 4032x4032 (16,257,024 px each; 32,514,048 px total).
        let mino_anim = make_synthetic_anim(
            &[
                ("idle", 0x08, 30.0, 10),
                ("idle", 0x05, 30.0, 10),
                ("idle", 0x02, 30.0, 10),
                ("walk_loop", 0x08, 30.0, 10),
                ("walk_loop", 0x05, 30.0, 10),
                ("walk_loop", 0x02, 30.0, 10),
                ("atk", 0x08, 30.0, 10),
                ("atk", 0x05, 30.0, 10),
                ("atk", 0x02, 30.0, 10),
            ],
            false,
        );
        write_zip(
            &anim_dir.join("rook_rhino.zip"),
            &[("build.bin", &bild), ("atlas-0.tex", &ktex)],
        );
        write_zip(&anim_dir.join("rook.zip"), &[("anim.bin", &mino_anim)]);

        // Initial extraction succeeds and establishes a valid published index.json.
        let initial = extract_anim_sheets(&dst_data, &out_dir).expect("initial extract ok");
        assert!(initial.sheets.contains_key("minotaur"));
        let prior_index = fs::read(out_dir.join("anim_sheets/index.json")).unwrap();
        let prior_gen_dirs: Vec<_> = fs::read_dir(out_dir.join("anim_sheets"))
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_str().is_some_and(|n| n.starts_with("gen-")))
            .collect();
        assert_eq!(prior_gen_dirs.len(), 1);

        // Second extraction has enough crop_pixels for 1 page (~16.3M) but NOT 2 pages (~32.5M).
        // Must fail loudly BEFORE writing page 0, clean up `.tmp-gen-*`, and preserve prior index.json.
        let tight_budget = ExtractionBudget {
            crop_pixels: 20_000_000,
            ..default_anim_sheets_budget()
        };
        let mut hook_called = false;
        let err = extract_anim_sheets_with_budget_and_hook(
            &dst_data,
            &out_dir,
            tight_budget,
            |_| {
                hook_called = true;
                Ok(())
            },
        )
        .expect_err("must fail on multi-page budget exhaustion");
        assert!(is_batch_budget_error(&err), "expected budget error, got {err}");
        assert!(!hook_called, "must abort before publish hook");
        assert_eq!(
            fs::read(out_dir.join("anim_sheets/index.json")).unwrap(),
            prior_index,
            "prior index.json must remain byte-for-byte intact"
        );
        let remaining_entries: Vec<String> = fs::read_dir(out_dir.join("anim_sheets"))
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert!(
            !remaining_entries.iter().any(|n| n.starts_with(".tmp-")),
            "failed staging dir must be cleaned up: {remaining_entries:?}"
        );
        let gen_count = remaining_entries
            .iter()
            .filter(|n| n.starts_with("gen-"))
            .count();
        assert_eq!(gen_count, 1, "no partial new generation dir may be published");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn gear_budget_exhaustion_aborts_cleanly_and_preserves_prior_index() {
        let root = temp_dir("gear-budget-abort");
        let dst_data = root.join("dst_data");
        let anim_dir = dst_data.join("anim");
        let out_dir = root.join("out");
        std::fs::create_dir_all(&anim_dir).unwrap();

        let ktex = make_synthetic_ktex([220, 180, 90, 255]); // 4x4 = 16 pixels
        let hambat_bild = make_custom_bild(
            "atlas-0.tex",
            &[("swap_ham_bat", 0, 1, -40.0, -180.0, 80.0, 60.0)],
        );
        write_zip(
            &anim_dir.join("swap_ham_bat.zip"),
            &[("build.bin", &hambat_bild), ("atlas-0.tex", &ktex)],
        );

        let initial = extract_anim_sheets(&dst_data, &out_dir).expect("initial gear extract ok");
        assert!(initial.gear.contains_key("hambat"));
        let prior_index = fs::read(out_dir.join("anim_sheets/index.json")).unwrap();

        // 1. Exhaust `bytes` during `read_zip_entry_bounded("build.bin")` in `extract_gear_atlas`.
        let tight_bytes = ExtractionBudget {
            bytes: 16,
            ..default_anim_sheets_budget()
        };
        let err_bytes =
            extract_anim_sheets_with_budget_and_hook(&dst_data, &out_dir, tight_bytes, |_| Ok(()))
                .expect_err("must propagate gear bytes budget exhaustion");
        assert!(is_batch_budget_error(&err_bytes), "unexpected err: {err_bytes}");
        assert_eq!(fs::read(out_dir.join("anim_sheets/index.json")).unwrap(), prior_index);

        // 2. Exhaust `pixels` during `decode_build_textures` in `extract_gear_atlas`.
        let tight_pixels = ExtractionBudget {
            pixels: 8, // ktex is 4x4 = 16 pixels
            ..default_anim_sheets_budget()
        };
        let err_pixels =
            extract_anim_sheets_with_budget_and_hook(&dst_data, &out_dir, tight_pixels, |_| Ok(()))
                .expect_err("must propagate gear pixels budget exhaustion");
        assert!(is_batch_budget_error(&err_pixels), "unexpected err: {err_pixels}");
        assert_eq!(fs::read(out_dir.join("anim_sheets/index.json")).unwrap(), prior_index);

        let remaining_entries: Vec<String> = fs::read_dir(out_dir.join("anim_sheets"))
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert!(!remaining_entries.iter().any(|n| n.starts_with(".tmp-")));
        assert_eq!(
            remaining_entries.iter().filter(|n| n.starts_with("gen-")).count(),
            1
        );

        let _ = std::fs::remove_dir_all(&root);
    }
}
