//! Zero-dependency local HTTP/1.1 replay viewer server (`std::net::TcpListener`).
//!
//! Security guarantees (`ARCHITECTURE_SPEC.md` §5.8):
//! - Binds strictly to `127.0.0.1:<port>`.
//! - Rejects any non-loopback `Host` header (`403 Forbidden`) to prevent DNS rebinding.
//! - Sandboxes `/assets/<path>` with percent-decode validation, traversal rejection,
//!   and canonical symlink containment checks.
//! - Bounds header reads before allocation (`MAX_HEADER_BYTES = 16 KiB`), enforces an
//!   absolute per-request header deadline, caps concurrent connections (`MAX_CONCURRENT_CONNECTIONS`),
//!   and caps keep-alive reuse (`MAX_KEEPALIVE_REQUESTS`).

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::{BufRead, BufReader, Cursor, ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, UNIX_EPOCH};

use dst_replay::{
    compare_frames, diff_replays, resolve_candidate_index, DiffOpts, DivergenceReport, ReplayError,
    ReplayReader, MAX_TOTAL_FRAMES,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::ktex::AssetManifest;

const INDEX_HTML: &str = include_str!("web/index.html");
const CINEMATIC_HTML: &str = include_str!("web/cinematic.html");
pub const MAX_HEADER_BYTES: usize = 16 * 1024;
pub const MAX_CONCURRENT_CONNECTIONS: usize = 64;
pub const MAX_KEEPALIVE_REQUESTS: usize = 256;
pub const DEFAULT_REQUEST_DEADLINE: Duration = Duration::from_secs(5);
const VIEWER_VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Debug, Error)]
pub enum ViewerError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("replay error: {0}")]
    Replay(#[from] dst_replay::ReplayError),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

#[derive(Clone, Debug)]
pub struct ViewerConfig {
    pub replay_path: PathBuf,
    pub diff_path: Option<PathBuf>,
    pub port: u16,
    pub assets_dir: Option<PathBuf>,
}

#[derive(Clone, Debug, Serialize)]
struct DivergenceSummary {
    first_divergence_tick: Option<u32>,
    reason: String,
    max_player_pos_err: f32,
    max_mob_pos_err: f32,
    anim_mismatch_count: u32,
    hp_mismatch_count: u32,
    unmatched_entity_count: u64,
    invalid_entity_count: u64,
    coverage_mismatch: bool,
    partial_comparison: bool,
    diagnostics_truncated: bool,
    matched_drifts_truncated: bool,
    ticks_compared: u32,
}

impl From<&DivergenceReport> for DivergenceSummary {
    fn from(r: &DivergenceReport) -> Self {
        Self {
            first_divergence_tick: r.first_divergence_tick,
            reason: r.reason.clone(),
            max_player_pos_err: r.max_player_pos_err,
            max_mob_pos_err: r.max_mob_pos_err,
            anim_mismatch_count: r.anim_mismatch_count,
            hp_mismatch_count: r.hp_mismatch_count,
            unmatched_entity_count: r.unmatched_entity_count,
            invalid_entity_count: r.invalid_entity_count,
            coverage_mismatch: r.coverage_mismatch,
            partial_comparison: r.partial_comparison,
            diagnostics_truncated: r.diagnostics_truncated,
            matched_drifts_truncated: r.matched_drifts_truncated,
            ticks_compared: r.ticks_compared,
        }
    }
}

#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RlTelemetryHeader {
    pub recording_id: Option<String>,
    pub schema: String,
    pub version: Option<u32>,
    pub ticks_per_step: Option<u32>,
    pub scenario: Option<String>,
    pub checkpoint_step: Option<u64>,
    pub tick_rate_hz: f64,
    pub rtt_ms: Option<f64>,
    pub obs_delay_ticks: Option<u32>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum VerbMask {
    Bits(u64),
    Slots(Vec<u8>),
    Enabled(Vec<bool>),
}

#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RlTaskTelemetry {
    pub mode: Option<u8>,
    pub waypoint_active: Option<bool>,
    pub dx: Option<f32>,
    pub dz: Option<f32>,
    pub dist: Option<f32>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RlTelemetryStep {
    pub tick: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decision_tick: Option<u32>,
    pub step: u64,
    pub reward: f64,
    pub cum_reward: f64,
    pub value: Option<f64>,
    pub entropy: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub p_win: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub p_death_5s: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected_dmg_5s: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub task: Option<RlTaskTelemetry>,
    pub darkness_ticks: Option<u32>,
    pub vis_radius: Option<f32>,
    pub in_light: Option<bool>,
    pub light_val: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verb_mask: Option<VerbMask>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub legal_counts: Option<Vec<u32>>,
    pub has_nightvision: bool,
    pub in_storm_without_vision: bool,
    pub move_dir: u8,
    #[serde(alias = "verb_id")]
    pub verb: u8,
    pub arg1: Option<u8>,
    pub arg2: Option<u8>,
    pub clr8: Vec<f32>,
    pub light8: Vec<f32>,
    pub web8: Vec<f32>,
    pub rtt_ms: Option<f64>,
    pub obs_delay_ticks: Option<u32>,
    pub charlie_timer_ticks: Option<u32>,
    pub obs_x: Option<f32>,
    pub obs_z: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pending_rpcs: Option<Vec<PendingRpc>>,
    pub recipes: Vec<Recipe>,
    pub entities_obs: Vec<EntityObservation>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PendingRpc {
    pub eta_ticks: Option<u32>,
    pub eta_ms: Option<f64>,
    pub deliver_tick: Option<u32>,
    #[serde(flatten)]
    pub fields: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Recipe {
    pub slot: Option<u8>,
    pub prefab: Option<String>,
    pub name: String,
    pub can_build: bool,
    pub knows: bool,
    pub pending_inv_gate: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct EntityObservation {
    pub slot: Option<u8>,
    pub guid: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefab: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dist: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub is_hostile: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub can_primary_or_secondary: Option<bool>,
    pub effect_radius: Option<f32>,
    pub is_aggroed: Option<bool>,
    #[serde(default)]
    pub is_designated_target: bool,
    pub anim_progress: Option<f32>,
    pub dx: Option<f32>,
    pub dz: Option<f32>,
}

#[derive(Default)]
pub(crate) struct Telemetry {
    pub(crate) header: Option<RlTelemetryHeader>,
    pub(crate) steps: BTreeMap<u32, RlTelemetryStep>,
}

pub(crate) struct CanonicalTelemetry {
    pub(crate) telemetry: Telemetry,
    pub(crate) header_json: Option<serde_json::Value>,
    pub(crate) rows_json: BTreeMap<u32, serde_json::Value>,
}

fn invalid(msg: impl Into<String>) -> ViewerError {
    std::io::Error::new(ErrorKind::InvalidData, msg.into()).into()
}

fn is_safe_sidecar_filename(name: &str) -> bool {
    if name.is_empty()
        || name.contains(['/', '\\', ':'])
        || name == "."
        || name == ".."
        || name.contains("..")
    {
        return false;
    }
    let p = Path::new(name);
    if p.file_name() != Some(p.as_os_str()) {
        return false;
    }
    name.ends_with(".rl.jsonl.zst")
        || name.ends_with(".rl.jsonl.gz")
        || name.ends_with(".rl.jsonl")
}

fn check_regular_sidecar(p: &Path) -> Result<Option<PathBuf>, ViewerError> {
    match p.symlink_metadata() {
        Ok(m) if m.is_file() => Ok(Some(p.to_path_buf())),
        Ok(_) => Err(invalid("telemetry must be a regular file, not a symlink")),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}

pub(crate) fn sidecar(path: &Path, meta_sidecar: Option<&str>) -> Result<Option<PathBuf>, ViewerError> {
    if let Some(rel) = meta_sidecar {
        if is_safe_sidecar_filename(rel) {
            let candidate = path
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .join(rel);
            if let Some(found) = check_regular_sidecar(&candidate)? {
                return Ok(Some(found));
            }
        }
    }
    for ext in ["rl.jsonl.zst", "rl.jsonl.gz", "rl.jsonl"] {
        let candidate = path.with_extension(ext);
        if let Some(found) = check_regular_sidecar(&candidate)? {
            return Ok(Some(found));
        }
    }
    Ok(None)
}

pub(crate) const MAX_SIDECAR: u64 = 64 * 1024 * 1024;
const MAX_ROW: u64 = 256 * 1024;
const MAX_STEPS: usize = 100_000;
const MAX_ASSET: u64 = 16 * 1024 * 1024;

fn open_telemetry_stream(path: &Path, format_hint: Option<&str>) -> Result<Box<dyn Read>, ViewerError> {
    let file = fs::File::open(path)?;
    if file.metadata()?.len() > MAX_SIDECAR {
        return Err(invalid("telemetry exceeds 64 MiB"));
    }
    let ext = format_hint
        .map(str::to_ascii_lowercase)
        .or_else(|| {
            path.extension()
                .and_then(|e| e.to_str())
                .map(str::to_ascii_lowercase)
        });
    let boxed: Box<dyn Read> = match ext.as_deref() {
        Some("zst") => Box::new(zstd::stream::read::Decoder::new(file)?),
        Some("gz") => Box::new(flate2::read::MultiGzDecoder::new(file)),
        _ => Box::new(file),
    };
    Ok(boxed)
}

/// Hydrates compact Telemetry v2 rows by projecting nested `action`/`policy`/`rays`/`vision`/`masks`
/// fields back to top-level keys expected by `RlTelemetryStep` and `index.html`, without clobbering
/// any explicit top-level fields from legacy v1 rows.
pub(crate) fn hydrate_telemetry_row(row: &mut serde_json::Value) {
    let Some(obj) = row.as_object_mut() else {
        return;
    };
    let groups: &[(&str, &[&str])] = &[
        ("action", &["move_dir", "verb", "arg1", "arg2"]),
        (
            "policy",
            &[
                "reward",
                "cum_reward",
                "value",
                "entropy",
                "p_win",
                "p_death_5s",
                "expected_dmg_5s",
            ],
        ),
        ("rays", &["clr8", "light8", "web8"]),
        (
            "vision",
            &[
                "in_light",
                "light_val",
                "vis_radius",
                "darkness_ticks",
                "has_nightvision",
            ],
        ),
        ("masks", &["move_mask", "verb_mask", "legal_counts"]),
    ];
    let mut additions: Vec<(String, serde_json::Value)> = Vec::new();
    for (section, keys) in groups {
        if let Some(sub) = obj.get(*section).and_then(|v| v.as_object()) {
            for key in *keys {
                let missing_or_null = obj.get(*key).is_none_or(|v| v.is_null());
                if missing_or_null {
                    if let Some(val) = sub.get(*key) {
                        if !val.is_null() {
                            additions.push(((*key).to_string(), val.clone()));
                        }
                    }
                }
            }
        }
    }
    for (k, v) in additions {
        obj.insert(k, v);
    }
}

fn read_asset(path: &Path) -> std::io::Result<Vec<u8>> {
    let file = fs::File::open(path)?;
    let size = file.metadata()?.len();
    let too_large = || std::io::Error::new(ErrorKind::InvalidData, "asset exceeds 16 MiB");
    if size > MAX_ASSET {
        return Err(too_large());
    }
    let mut body = Vec::with_capacity(size as usize);
    file.take(MAX_ASSET + 1).read_to_end(&mut body)?;
    if body.len() as u64 > MAX_ASSET {
        return Err(too_large());
    }
    Ok(body)
}

impl Telemetry {
    /// Loads a telemetry file and returns both the parsed [`Telemetry`] AND the exact
    /// canonical hydrated JSON representation of the header and every step (used by
    /// `compact` to verify 100% lossless record-by-record equality before deleting raw files).
    pub(crate) fn load_file_canonical(
        path: &Path,
        recording_id: Option<&str>,
        format_hint: Option<&str>,
    ) -> Result<CanonicalTelemetry, ViewerError> {
        let mut out = Self::default();
        let mut raw_header: Option<serde_json::Value> = None;
        let mut canonical_rows: BTreeMap<u32, serde_json::Value> = BTreeMap::new();
        let stream = open_telemetry_stream(path, format_hint)?;
        let mut reader = BufReader::new(stream.take(MAX_SIDECAR + 1));
        let mut line = String::new();
        let mut bytes = 0u64;
        let mut last_recipes: Vec<Recipe> = Vec::new();
        let mut last_recipes_json: Option<serde_json::Value> = None;
        let mut version: u32 = 1;
        for i in 0.. {
            line.clear();
            let n = (&mut reader).take(MAX_ROW + 1).read_line(&mut line)? as u64;
            if n == 0 {
                break;
            }
            bytes += n;
            if bytes > MAX_SIDECAR {
                return Err(invalid("telemetry exceeds 64 MiB"));
            }
            if n > MAX_ROW {
                return Err(invalid("telemetry line exceeds 256 KiB"));
            }
            if line.trim().is_empty() {
                continue;
            }
            if out.steps.len() >= MAX_STEPS {
                return Err(invalid("too many telemetry steps"));
            }
            let err = |e: serde_json::Error| invalid(format!("telemetry line {}: {e}", i + 1));
            let mut row: serde_json::Value = serde_json::from_str(&line).map_err(err)?;
            let kind = row
                .get("type")
                .or_else(|| row.get("kind"))
                .and_then(|v| v.as_str());
            if kind == Some("header") && out.steps.is_empty() && out.header.is_none() {
                raw_header = Some(row.clone());
                let hdr: RlTelemetryHeader = serde_json::from_value(row).map_err(err)?;
                version = hdr.version.unwrap_or(1);
                out.header = Some(hdr);
            } else {
                if row.get("tick").is_none() {
                    return Err(invalid(format!("telemetry line {} missing tick", i + 1)));
                }
                // Handle `recipes` explicitly before typed deserialization so explicit
                // `"recipes": null` never fails serde `Vec<Recipe>` deserialization, and
                // delta carry-forward is strictly gated to Telemetry v2+ (`version >= 2`).
                let mut has_recipes_array = false;
                if let Some(obj) = row.as_object_mut() {
                    match obj.get("recipes") {
                        Some(v) if v.is_array() => {
                            has_recipes_array = true;
                            last_recipes_json = Some(v.clone());
                        }
                        Some(v) if v.is_null() => {
                            obj.remove("recipes");
                        }
                        _ => {}
                    }
                }
                hydrate_telemetry_row(&mut row);
                if !has_recipes_array {
                    if let Some(obj) = row.as_object_mut() {
                        if version >= 2 {
                            let carried = last_recipes_json
                                .clone()
                                .unwrap_or_else(|| serde_json::Value::Array(Vec::new()));
                            obj.insert("recipes".to_string(), carried);
                        } else {
                            obj.insert("recipes".to_string(), serde_json::Value::Array(Vec::new()));
                        }
                    }
                }
                let canonical_row = row.clone();
                let mut step: RlTelemetryStep = serde_json::from_value(row).map_err(err)?;
                if has_recipes_array {
                    last_recipes = step.recipes.clone();
                } else if version >= 2 {
                    step.recipes = last_recipes.clone();
                } else {
                    step.recipes.clear();
                }
                let tick = step.tick;
                if out.steps.insert(tick, step).is_some() {
                    return Err(invalid(format!(
                        "duplicate telemetry tick at line {}",
                        i + 1
                    )));
                }
                canonical_rows.insert(tick, canonical_row);
            }
        }
        if out.header.as_ref().is_some_and(|h| {
            h.schema == "dst_native_v1_telemetry"
                && h.recording_id.as_deref().is_none_or(str::is_empty)
        }) {
            return Err(invalid("missing native telemetry recording_id"));
        }
        if out.header.as_ref().and_then(|h| h.recording_id.as_deref()) != recording_id {
            return Err(invalid("telemetry recording_id does not match replay"));
        }
        Ok(CanonicalTelemetry {
            telemetry: out,
            header_json: raw_header,
            rows_json: canonical_rows,
        })
    }

    pub(crate) fn load_file(
        path: &Path,
        recording_id: Option<&str>,
        format_hint: Option<&str>,
    ) -> Result<Self, ViewerError> {
        Ok(Self::load_file_canonical(path, recording_id, format_hint)?.telemetry)
    }

    fn load(
        replay: Option<&Path>,
        explicit: Option<PathBuf>,
        recording_id: Option<&str>,
        meta_sidecar: Option<&str>,
    ) -> Result<Self, ViewerError> {
        let path = match (explicit, replay) {
            (Some(p), _) => p,
            (_, Some(p)) if p.extension().is_some_and(|e| e == "dstreplay") => {
                let Some(path) = sidecar(p, meta_sidecar)? else {
                    return Ok(Self::default());
                };
                path
            }
            _ => return Ok(Self::default()),
        };
        Self::load_file(&path, recording_id, None)
    }

    // Reconstruct an observation outline from recorded coordinates when available, or from the
    // actual decision tick minus obs_delay_ticks.
    fn delayed_position(
        &self,
        replay: &mut ReplayReader,
        tick: u32,
    ) -> Result<Option<[f32; 2]>, ReplayError> {
        let Some(step) = self.at(tick) else {
            return Ok(None);
        };
        let Some(delay) = step
            .obs_delay_ticks
            .or_else(|| self.header.as_ref()?.obs_delay_ticks)
        else {
            return Ok(None);
        };
        if delay == 0 {
            return Ok(None);
        }
        if let (Some(x), Some(z)) = (step.obs_x, step.obs_z) {
            if x.is_finite() && z.is_finite() {
                return Ok(Some([x, z]));
            }
        }
        let anchor_tick = step.decision_tick.unwrap_or(step.tick);
        let Some(target) = anchor_tick.checked_sub(delay) else {
            return Ok(None);
        };
        if replay.tick_range().is_none_or(|(start, _)| target < start) {
            return Ok(None);
        }
        let sample = replay.frame_at(target)?;
        Ok(sample.player.as_ref().map(|p| [p.pos.x, p.pos.z]))
    }

    fn restore_slots(
        &self,
        replay: &mut ReplayReader,
        frame: &mut Arc<dst_replay::ReplayFrame>,
    ) -> Result<(), ReplayError> {
        let Some(step) = self.at(frame.tick) else {
            return Ok(());
        };
        if !frame.entities.iter().any(|e| e.slot.is_none()) {
            return Ok(());
        }
        // Prefer GUID-keyed slots directly from the covering telemetry row (works even when the
        // decision tick precedes replay recording start, e.g. tick 0 vs tick 1).
        let mut slots: HashMap<dst_core::Guid, u8> = step
            .entities_obs
            .iter()
            .filter_map(|o| {
                let guid = u32::try_from(o.guid?).ok()?;
                Some((dst_core::Guid(guid), o.slot?))
            })
            .collect();
        if slots.is_empty()
            && step.tick != frame.tick
            && replay
                .tick_range()
                .is_some_and(|(start, end)| step.tick >= start && step.tick <= end)
        {
            let decision = replay.frame_at(step.tick)?;
            if decision.tick == step.tick {
                slots = decision
                    .entities
                    .iter()
                    .filter_map(|e| Some((e.guid, e.slot?)))
                    .collect();
            }
        }
        if !slots.is_empty() {
            for e in &mut Arc::make_mut(frame).entities {
                e.slot = e.slot.or_else(|| slots.get(&e.guid).copied());
            }
        }
        Ok(())
    }

    fn at(&self, tick: u32) -> Option<&RlTelemetryStep> {
        self.steps.range(..=tick).next_back().map(|(_, s)| s)
    }
}

fn gallery_path(root: &Path, name: &str) -> Result<PathBuf, ViewerError> {
    let path = Path::new(name);
    if name.contains(['/', '\\', ':'])
        || path.file_name() != Some(path.as_os_str())
        || !path.extension().is_some_and(|e| e == "dstreplay")
    {
        return Err(invalid("expected a .dstreplay filename"));
    }
    let file = root.join(name);
    if !file.symlink_metadata()?.is_file() || file.canonicalize()?.parent() != Some(root) {
        return Err(invalid("replay outside gallery or not a regular file"));
    }
    Ok(file)
}

fn gallery_files(root: &Path) -> Result<Vec<String>, ViewerError> {
    let mut files = Vec::new();
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        if entry.file_type()?.is_file()
            && entry.path().extension().is_some_and(|e| e == "dstreplay")
        {
            files.push(
                entry
                    .file_name()
                    .into_string()
                    .map_err(|_| invalid("non-UTF8 replay filename"))?,
            );
        }
    }
    files.sort();
    Ok(files)
}

fn gallery_list(root: &Path) -> Result<Vec<serde_json::Value>, ViewerError> {
    gallery_files(root)?
        .into_iter()
        .map(|name| {
            let path = gallery_path(root, &name)?;
            let reader = ReplayReader::open_any(&path)?;
            let m = reader.meta();
            Ok(serde_json::json!({
                "filename": name, "scenario": m.scenario_id, "shard": m.shard,
                "policy": m.policy_name, "checkpoint_step": m.checkpoint_step,
                "ticks": reader.total_ticks(), "outcome": m.outcome, "pass": m.pass,
                "source": m.effective_source(),
                "eval_metrics": m.eval_metrics,
                "has_telemetry": sidecar(&path, m.telemetry_sidecar.as_deref())?.is_some()
            }))
        })
        .collect()
}

fn session_nonce() -> u64 {
    use std::sync::{atomic::AtomicU64, OnceLock};
    static START: OnceLock<u64> = OnceLock::new();
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let base = START.get_or_init(|| {
        let nanos = UNIX_EPOCH.elapsed().unwrap_or_default().as_nanos() as u64;
        nanos ^ (u64::from(std::process::id()) << 32)
    });
    base.wrapping_add(NEXT.fetch_add(1, Ordering::Relaxed))
}

struct ViewerState {
    session: u64,
    revision: u64,
    root: Option<PathBuf>,
    telemetry: Telemetry,
    diff_telemetry: Telemetry,
    primary: ReplayReader,
    /// Pre-indexed primary frame ticks (`index -> tick`) for O(log N) sample-index resolution
    /// matching `diff_replays` index pairing identically.
    primary_ticks: Vec<u32>,
    diff: Option<ReplayReader>,
    /// Pre-indexed candidate `sim_t` values (`index -> sim_t`) for exact shared
    /// alignment between `divergence_summary` and `/api/frame`.
    diff_sim_times: Vec<f64>,
    replay_path: Option<PathBuf>,
    diff_path: Option<PathBuf>,
    assets_dir: Option<PathBuf>,
    divergence_summary: Option<DivergenceSummary>,
    diff_opts: DiffOpts,
}

impl ViewerState {
    fn selection_id(&self) -> String {
        format!("{:016x}-{}", self.session, self.revision)
    }

    fn gallery(
        root: PathBuf,
        name: &str,
        candidate: Option<&str>,
        assets: Option<PathBuf>,
    ) -> Result<Self, ViewerError> {
        let path = gallery_path(&root, name)?;
        let diff = candidate.map(|n| gallery_path(&root, n)).transpose()?;
        let mut st = Self::prepare(
            ReplayReader::open_any(&path)?,
            diff.as_deref().map(ReplayReader::open_any).transpose()?,
            assets,
            Some(path),
            diff,
            None,
        )?;
        st.root = Some(root);
        Ok(st)
    }

    fn prepare(
        mut primary: ReplayReader,
        mut diff: Option<ReplayReader>,
        assets_dir: Option<PathBuf>,
        replay_path: Option<PathBuf>,
        diff_path: Option<PathBuf>,
        explicit: Option<PathBuf>,
    ) -> Result<Self, ViewerError> {
        let pn = primary.total_ticks();
        if pn > MAX_TOTAL_FRAMES {
            return Err(ViewerError::Replay(ReplayError::Malformed(format!(
                "primary total_ticks {pn} exceeds MAX_TOTAL_FRAMES {MAX_TOTAL_FRAMES}"
            ))));
        }
        let mut primary_ticks = Vec::new();
        primary_ticks.try_reserve_exact(pn as usize).map_err(|_| {
            ViewerError::Replay(ReplayError::Malformed(format!(
                "failed to reserve primary_ticks for {pn} frames"
            )))
        })?;
        for i in 0..pn {
            let f = primary.frame_by_index(i)?;
            primary_ticks.push(f.tick);
        }

        let mut diff_opts = DiffOpts::default();
        let mut diff_sim_times = Vec::new();
        if let Some(d) = diff.as_mut() {
            let dn = d.total_ticks();
            if dn > MAX_TOTAL_FRAMES {
                return Err(ViewerError::Replay(ReplayError::Malformed(format!(
                    "candidate total_ticks {dn} exceeds MAX_TOTAL_FRAMES {MAX_TOTAL_FRAMES}"
                ))));
            }
            if primary.meta().is_live_trace != d.meta().is_live_trace
                || primary.meta().tick_rate_hz != d.meta().tick_rate_hz
                || primary.tick_range() != d.tick_range()
            {
                diff_opts.align_by_sim_t = true;
            }
            diff_sim_times.try_reserve_exact(dn as usize).map_err(|_| {
                ViewerError::Replay(ReplayError::Malformed(format!(
                    "failed to reserve diff_sim_times for {dn} frames"
                )))
            })?;
            for i in 0..dn {
                // Fail loudly on any corrupt candidate frame instead of silently shifting indices!
                let f = d.frame_by_index(i)?;
                diff_sim_times.push(f.sim_t);
            }
        }
        let divergence_summary = if let Some(d) = diff.as_mut() {
            let rep = diff_replays(&mut primary, d, diff_opts.clone())?;
            Some(DivergenceSummary::from(&rep))
        } else {
            None
        };

        Ok(Self {
            session: session_nonce(),
            revision: 1,
            root: None,
            telemetry: Telemetry::load(
                replay_path.as_deref(),
                explicit,
                primary.meta().recording_id.as_deref(),
                primary.meta().telemetry_sidecar.as_deref(),
            )?,
            diff_telemetry: Telemetry::load(
                diff_path.as_deref(),
                None,
                diff.as_ref().and_then(|r| r.meta().recording_id.as_deref()),
                diff.as_ref()
                    .and_then(|r| r.meta().telemetry_sidecar.as_deref()),
            )?,
            primary,
            primary_ticks,
            diff,
            diff_sim_times,
            replay_path,
            diff_path,
            assets_dir,
            divergence_summary,
            diff_opts,
        })
    }
}

fn assets_available(dir: Option<&Path>) -> bool {
    dir.and_then(|d| resolve_sandboxed_asset(d, "manifest.json").ok())
        .and_then(|path| read_asset(&path).ok())
        .and_then(|bytes| serde_json::from_slice::<AssetManifest>(&bytes).ok())
        .is_some_and(|m| m.available && m.has_assets())
}

/// Validates that an HTTP `Host` header refers strictly to loopback (`127.0.0.1`, `localhost`, or `[::1]`).
pub fn is_loopback_host(host: &str) -> bool {
    let h = host.trim();
    if h.is_empty() {
        return false;
    }
    if let Some(rest) = h.strip_prefix('[') {
        let Some(end) = rest.find(']') else {
            return false;
        };
        let ip = &rest[..end];
        let tail = &rest[end + 1..];
        if !ip.eq_ignore_ascii_case("::1") {
            return false;
        }
        return tail.is_empty()
            || tail
                .strip_prefix(':')
                .is_some_and(|p| !p.is_empty() && p.parse::<u16>().is_ok());
    }
    let (name, port) = match h.rsplit_once(':') {
        Some((n, p)) if !n.contains(':') => (n, Some(p)),
        _ => (h, None),
    };
    if let Some(p) = port {
        if p.is_empty() || p.parse::<u16>().is_err() {
            return false;
        }
    }
    name.eq_ignore_ascii_case("127.0.0.1") || name.eq_ignore_ascii_case("localhost")
}

#[derive(Debug, PartialEq, Eq)]
pub enum AssetPathError {
    Forbidden,
    NotFound,
}

fn percent_decode(input: &str) -> Result<String, AssetPathError> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return Err(AssetPathError::Forbidden);
            }
            let hex =
                std::str::from_utf8(&bytes[i + 1..i + 3]).map_err(|_| AssetPathError::Forbidden)?;
            let val = u8::from_str_radix(hex, 16).map_err(|_| AssetPathError::Forbidden)?;
            if val == 0 {
                return Err(AssetPathError::Forbidden);
            }
            out.push(val);
            i += 3;
        } else {
            if bytes[i] == 0 {
                return Err(AssetPathError::Forbidden);
            }
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).map_err(|_| AssetPathError::Forbidden)
}

/// Resolves a URL-relative path under `/assets/` strictly inside `assets_dir`.
/// Rejects path traversal (`..`, encoded `%2e%2e`, backslashes, absolute paths, NULs, symlink escapes).
pub fn resolve_sandboxed_asset(
    assets_dir: &Path,
    rel_url_path: &str,
) -> Result<PathBuf, AssetPathError> {
    let decoded = percent_decode(rel_url_path)?;
    if decoded.is_empty()
        || decoded.starts_with('/')
        || decoded.starts_with('\\')
        || decoded.contains('\\')
        || decoded.contains(':')
        || decoded.bytes().any(|b| b < 0x20)
    {
        return Err(AssetPathError::Forbidden);
    }

    let rel = Path::new(&decoded);
    for comp in rel.components() {
        match comp {
            Component::Normal(_) => {}
            Component::ParentDir
            | Component::RootDir
            | Component::Prefix(_)
            | Component::CurDir => return Err(AssetPathError::Forbidden),
        }
    }

    let canon_root = fs::canonicalize(assets_dir).map_err(|_| AssetPathError::NotFound)?;
    let joined = canon_root.join(rel);
    match joined.symlink_metadata() {
        Ok(m) if m.is_file() && !m.file_type().is_symlink() => (),
        Err(e) if e.kind() == ErrorKind::NotFound => return Err(AssetPathError::NotFound),
        _ => return Err(AssetPathError::Forbidden),
    }
    let canon_target = match fs::canonicalize(&joined) {
        Ok(p) => p,
        Err(e) if e.kind() == ErrorKind::NotFound => return Err(AssetPathError::NotFound),
        Err(_) => return Err(AssetPathError::Forbidden),
    };
    if !canon_target.starts_with(&canon_root) || !canon_target.is_file() {
        return Err(AssetPathError::Forbidden);
    }
    Ok(canon_target)
}

fn content_type_for_path(p: &Path) -> &'static str {
    match p
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("png") => "image/png",
        Some("webp") => "image/webp",
        Some("jpg") | Some("jpeg") => "image/jpeg",
        Some("svg") => "image/svg+xml",
        Some("json") => "application/json; charset=utf-8",
        Some("css") => "text/css; charset=utf-8",
        Some("js") => "application/javascript; charset=utf-8",
        _ => "application/octet-stream",
    }
}

fn file_mtime_ms(path: Option<&PathBuf>) -> Option<u64> {
    let meta = fs::metadata(path?).ok()?;
    let modified = meta.modified().ok()?;
    let dur = modified.duration_since(UNIX_EPOCH).ok()?;
    Some(dur.as_millis() as u64)
}

fn parse_query_params(query: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (k, v) = match pair.split_once('=') {
            Some((k, v)) => (k, v),
            None => (pair, ""),
        };
        if let (Ok(dk), Ok(dv)) = (percent_decode(k), percent_decode(v)) {
            map.insert(dk, dv);
        }
    }
    map
}

fn u64_slice_to_hex(words: &[u64]) -> Vec<String> {
    words.iter().map(|w| format!("0x{w:016x}")).collect()
}

struct HttpResponse {
    status: u16,
    reason: &'static str,
    content_type: &'static str,
    cache_control: &'static str,
    body: Vec<u8>,
}

impl HttpResponse {
    fn ok_json<T: Serialize>(val: &T) -> Self {
        match serde_json::to_vec(val) {
            Ok(body) => Self {
                status: 200,
                reason: "OK",
                content_type: "application/json; charset=utf-8",
                cache_control: "no-cache",
                body,
            },
            Err(e) => Self::error(500, "Internal Server Error", &format!("json error: {e}")),
        }
    }

    fn error(status: u16, reason: &'static str, msg: &str) -> Self {
        let body = serde_json::json!({ "error": msg }).to_string().into_bytes();
        Self {
            status,
            reason,
            content_type: "application/json; charset=utf-8",
            cache_control: "no-store",
            body,
        }
    }

    fn write_to<W: Write>(&self, stream: &mut W, keep_alive: bool) -> std::io::Result<()> {
        self.write_to_method(stream, keep_alive, false)
    }

    fn write_to_method<W: Write>(
        &self,
        stream: &mut W,
        keep_alive: bool,
        suppress_body: bool,
    ) -> std::io::Result<()> {
        let conn = if keep_alive { "keep-alive" } else { "close" };
        let csp = if self.content_type.starts_with("text/html") {
            "Content-Security-Policy: default-src 'self'; img-src 'self' data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'\r\n"
        } else {
            ""
        };
        let header = format!(
            "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: {}\r\nX-Content-Type-Options: nosniff\r\n{csp}Connection: {}\r\n\r\n",
            self.status,
            self.reason,
            self.content_type,
            self.body.len(),
            self.cache_control,
            conn
        );
        stream.write_all(header.as_bytes())?;
        if !suppress_body {
            stream.write_all(&self.body)?;
        }
        stream.flush()
    }
}

const MAX_BATCH_FRAMES: usize = 64;
const MAX_BATCH_BYTES: usize = 4 * 1024 * 1024;

fn build_frame_payload(
    st: &mut ViewerState,
    tick: u32,
    diff_tick_param: Option<u32>,
    diff_offset_ms_param: Option<f64>,
    diff_offset_ticks_param: Option<i64>,
) -> Result<serde_json::Value, HttpResponse> {
    let t0 = Instant::now();
    let mut frame = st
        .primary
        .frame_at(tick)
        .map_err(|e| HttpResponse::error(404, "Not Found", &e.to_string()))?;
    let cumulative_tile_deltas = st.primary.tile_overrides_at(frame.tick).map_err(|e| {
        HttpResponse::error(
            500,
            "Internal Server Error",
            &format!("primary terrain reconstruction error: {e}"),
        )
    })?;

    let primary_idx = st
        .primary_ticks
        .binary_search(&frame.tick)
        .unwrap_or_else(|ins| ins.saturating_sub(1));

    let mut frame_diff_opts = st.diff_opts.clone();
    let explicit_diff_tick = diff_tick_param.is_some();
    let use_sim_t = !explicit_diff_tick
        && (diff_offset_ms_param.is_some()
            || (diff_offset_ticks_param.is_none() && frame_diff_opts.align_by_sim_t));
    let diff_align_mode = if explicit_diff_tick {
        "explicit_tick"
    } else if use_sim_t {
        "sim_t"
    } else {
        "index"
    };

    let mut diff_frame = None;
    let mut diff_cumulative_tile_deltas = Vec::new();
    if let Some(diff_r) = st.diff.as_mut() {
        let candidate_res = if explicit_diff_tick {
            frame_diff_opts.align_by_sim_t = false;
            let target_t = diff_tick_param.unwrap();
            let clamped = if let Some((lo, hi)) = diff_r.tick_range() {
                target_t.clamp(lo, hi)
            } else {
                target_t
            };
            Some(diff_r.frame_at(clamped))
        } else {
            if use_sim_t {
                let offset_secs = diff_offset_ms_param
                    .map(|ms| ms / 1000.0)
                    .unwrap_or(frame_diff_opts.time_offset_secs);
                frame_diff_opts.align_by_sim_t = true;
                frame_diff_opts.time_offset_secs = offset_secs;
            } else {
                frame_diff_opts.align_by_sim_t = false;
            }
            let cand_total = st.diff_sim_times.len();
            let idx_off = diff_offset_ticks_param.unwrap_or(0);
            let matched_idx = resolve_candidate_index(
                primary_idx,
                frame.sim_t,
                &st.diff_sim_times,
                cand_total,
                &frame_diff_opts,
                idx_off,
            );
            matched_idx.map(|ci| diff_r.frame_by_index(ci as u32))
        };

        if let Some(res) = candidate_res {
            match res {
                Ok(df) => {
                    let d_tiles = diff_r.tile_overrides_at(df.tick).map_err(|e| {
                        HttpResponse::error(
                            500,
                            "Internal Server Error",
                            &format!("candidate terrain reconstruction error: {e}"),
                        )
                    })?;
                    diff_cumulative_tile_deltas = d_tiles;
                    diff_frame = Some(df);
                }
                Err(e) => {
                    return Err(HttpResponse::error(
                        500,
                        "Internal Server Error",
                        &format!("candidate frame decode error: {e}"),
                    ));
                }
            }
        }
    }

    let delta = diff_frame
        .as_ref()
        .map(|df| compare_frames(&frame, df, &frame_diff_opts));
    let ViewerState {
        primary,
        diff,
        telemetry,
        diff_telemetry,
        ..
    } = &mut *st;
    telemetry
        .restore_slots(primary, &mut frame)
        .and_then(|_| {
            if let (Some(reader), Some(candidate)) = (diff.as_mut(), diff_frame.as_mut()) {
                diff_telemetry.restore_slots(reader, candidate)?;
            }
            Ok(())
        })
        .map_err(|e| HttpResponse::error(500, "Internal Server Error", &e.to_string()))?;
    let delayed = telemetry.delayed_position(primary, frame.tick);
    let diff_delayed = match (diff, diff_frame.as_ref()) {
        (Some(reader), Some(candidate)) => {
            diff_telemetry.delayed_position(reader, candidate.tick)
        }
        _ => Ok(None),
    };
    let (delayed, diff_delayed) = match (delayed, diff_delayed) {
        (Ok(a), Ok(b)) => (a, b),
        (Err(e), _) | (_, Err(e)) => {
            return Err(HttpResponse::error(
                500,
                "Internal Server Error",
                &e.to_string(),
            ));
        }
    };
    let server_us = t0.elapsed().as_micros() as u64;
    Ok(serde_json::json!({
        "selection_id": st.selection_id(),
        "tick": frame.tick,
        "sim_t": frame.sim_t,
        "diff_tick": diff_frame.as_ref().map(|df| df.tick),
        "diff_sim_t": diff_frame.as_ref().map(|df| df.sim_t),
        "diff_align_mode": diff_align_mode,
        "cumulative_tile_deltas": cumulative_tile_deltas,
        "diff_cumulative_tile_deltas": diff_cumulative_tile_deltas,
        "frame": frame.as_ref(),
        "delayed_position": delayed,
        "diff_delayed_position": diff_delayed,
        "rl_telemetry": st.telemetry.at(frame.tick),
        "diff_rl_telemetry": diff_frame.as_ref().and_then(|f| st.diff_telemetry.at(f.tick)),
        "diff_frame": diff_frame.as_deref(),
        "delta": delta,
        "server_us": server_us,
    }))
}

fn handle_request(
    method: &str,
    target: &str,
    headers: &HashMap<String, String>,
    state: &Arc<Mutex<ViewerState>>,
) -> HttpResponse {
    // Enforce strict loopback Host header.
    match headers.get("host") {
        Some(h) if is_loopback_host(h) => {}
        _ => {
            return HttpResponse::error(
                403,
                "Forbidden",
                "non-loopback or missing Host header rejected",
            );
        }
    }

    let (path, query) = match target.split_once('?') {
        Some((p, q)) => (p, q),
        None => (target, ""),
    };
    let params = parse_query_params(query);

    // Check and read under one guard so a concurrent selection cannot slip between them.
    macro_rules! selected {
        () => {{
            let st = state.lock().unwrap();
            if let Some(id) = params.get("selection_id") {
                if id != &st.selection_id() {
                    return HttpResponse {
                        status: 409,
                        reason: "Conflict",
                        cache_control: "no-store",
                        ..HttpResponse::ok_json(&serde_json::json!({"error":"selection_changed","selection_id":st.selection_id()}))
                    };
                }
            }
            st
        }};
    }

    if method == "POST" && path == "/api/select" {
        if headers
            .get("origin")
            .is_none_or(|o| !o.eq_ignore_ascii_case(&format!("http://{}", headers["host"])))
            || headers
                .get("sec-fetch-site")
                .is_some_and(|s| s != "same-origin")
        {
            return HttpResponse::error(403, "Forbidden", "same-origin requests only");
        }
        if params.len() != query.split('&').count()
            || params
                .keys()
                .any(|k| k != "primary" && k != "diff" && k != "selection_id")
        {
            return HttpResponse::error(
                400,
                "Bad Request",
                "expected primary and optional diff filenames",
            );
        }
        if headers.contains_key("transfer-encoding")
            || headers.get("content-length").is_some_and(|v| v != "0")
        {
            return HttpResponse::error(
                400,
                "Bad Request",
                "selection takes query parameters only",
            );
        }
        let (root, assets) = {
            let st = state.lock().unwrap();
            (st.root.clone(), st.assets_dir.clone())
        };
        let Some(root) = root else {
            return HttpResponse::error(403, "Forbidden", "gallery disabled");
        };
        let Some(name) = params.get("primary") else {
            return HttpResponse::error(400, "Bad Request", "missing primary");
        };
        match ViewerState::gallery(root, name, params.get("diff").map(String::as_str), assets) {
            Ok(mut next) => {
                let mut st = selected!();
                next.session = st.session;
                next.revision = st.revision + 1;
                *st = next;
                return HttpResponse::ok_json(
                    &serde_json::json!({"primary":name,"selection_id":st.selection_id()}),
                );
            }
            Err(e) => return HttpResponse::error(400, "Bad Request", &e.to_string()),
        }
    }
    if method != "GET" && method != "HEAD" {
        return HttpResponse::error(405, "Method Not Allowed", "only GET/HEAD supported");
    }

    let resp = match path {
        "/" | "/index.html" => HttpResponse {
            status: 200,
            reason: "OK",
            content_type: "text/html; charset=utf-8",
            cache_control: "no-cache",
            body: INDEX_HTML.as_bytes().to_vec(),
        },

        "/cinematic" | "/cinematic.html" => HttpResponse {
            status: 200,
            reason: "OK",
            content_type: "text/html; charset=utf-8",
            cache_control: "no-cache",
            body: CINEMATIC_HTML.as_bytes().to_vec(),
        },

        "/api/replays" => {
            let st = selected!();
            let root = st.root.clone();
            let selection_id = st.selection_id();
            drop(st);
            match root.as_deref().map(gallery_list).transpose() {
                Ok(list) => HttpResponse::ok_json(
                    &serde_json::json!({"selection_id":selection_id,"replays":list.unwrap_or_default()}),
                ),
                Err(e) => HttpResponse::error(500, "Internal Server Error", &e.to_string()),
            }
        }
        "/api/telemetry_summary" | "/api/summary" => {
            let st = selected!();
            let rows: Vec<_> = st
                .telemetry
                .steps
                .values()
                .map(|s| {
                    let mut row = serde_json::json!({
                        "tick":s.tick,"step":s.step,"reward":s.reward,"cum_reward":s.cum_reward,
                        "value":s.value,"entropy":s.entropy,"darkness_ticks":s.darkness_ticks,
                        "pending_rpc_cnt":s.pending_rpcs.as_ref().map(Vec::len),"verb":s.verb,"move_dir":s.move_dir
                    });
                    if let Some(obj) = row.as_object_mut() {
                        if let Some(v) = s.p_win {
                            obj.insert("p_win".into(), serde_json::json!(v));
                        }
                        if let Some(v) = s.p_death_5s {
                            obj.insert("p_death_5s".into(), serde_json::json!(v));
                        }
                        if let Some(v) = s.expected_dmg_5s {
                            obj.insert("expected_dmg_5s".into(), serde_json::json!(v));
                        }
                    }
                    row
                })
                .collect();
            HttpResponse::ok_json(
                &serde_json::json!({"selection_id":st.selection_id(),"rows":rows}),
            )
        }
        "/api/meta" => {
            let dir = state.lock().unwrap().assets_dir.clone();
            let available = assets_available(dir.as_deref());
            let st = selected!();
            let sw = st.primary.static_world();
            let payload = serde_json::json!({
                "selection_id":st.selection_id(),
                "meta": st.primary.meta(),
                "filename":st.replay_path.as_deref().and_then(Path::file_name).and_then(|p|p.to_str()),
                "gallery": st.root.is_some(),
                "telemetry_header":st.telemetry.header,
                "total_ticks": st.primary.total_ticks(),
                "tick_range": st.primary.tick_range(),
                "width": sw.width,
                "height": sw.height,
                "tile_scale": sw.tile_scale,
                "has_arena_grid": sw.arena_grid.is_some(),
                "has_diff": st.diff.is_some(),
                "diff_align_by_sim_t": st.diff_opts.align_by_sim_t,
                "diff_meta": st.diff.as_ref().map(|d| d.meta()),
                "diff_total_ticks": st.diff.as_ref().map(|d| d.total_ticks()),
                "diff_tick_range": st.diff.as_ref().and_then(|d| d.tick_range()),
                "divergence_summary": st.divergence_summary,
                "assets_available": available,
            });
            HttpResponse::ok_json(&payload)
        }

        "/api/terrain" => {
            let st = selected!();
            let (sw, meta) = if params.get("diff").is_some_and(|v| v == "1") {
                let Some(diff) = &st.diff else {
                    return HttpResponse::error(404, "Not Found", "no candidate selected");
                };
                (diff.static_world(), diff.meta())
            } else {
                (st.primary.static_world(), st.primary.meta())
            };
            let requested_tick: Option<u32> = match params.get("tick") {
                Some(s) => match s.parse::<u32>() {
                    Ok(v) => Some(v),
                    Err(_) => return HttpResponse::error(400, "Bad Request", "invalid 'tick'"),
                },
                None => None,
            };
            let active_seg = requested_tick.and_then(|tk| meta.terrain_segment_at(tk));
            let arena_grid_json = sw.arena_grid.as_ref().map(|ag| {
                serde_json::json!({
                    "size_u": ag.size_u,
                    "grid_res": ag.grid_res,
                    "origin_x": ag.origin_x,
                    "origin_z": ag.origin_z,
                    "passable_grid": u64_slice_to_hex(&ag.passable_grid),
                    "road_grid": u64_slice_to_hex(&ag.road_grid),
                    "web_grid": u64_slice_to_hex(&ag.web_grid),
                })
            });
            let segments_summary: Vec<_> = meta
                .terrain_segments
                .iter()
                .map(|seg| {
                    serde_json::json!({
                        "start_tick": seg.start_tick,
                        "shard": seg.shard,
                        "world_id": seg.world_id,
                        "width": seg.width,
                        "height": seg.height,
                        "tile_scale": seg.tile_scale,
                        "origin_x": seg.origin_x,
                        "origin_z": seg.origin_z,
                    })
                })
                .collect();
            let (width, height, tile_scale, origin_x, origin_z, tiles, shard, seg_start_tick) =
                if let Some(seg) = active_seg {
                    (
                        seg.width,
                        seg.height,
                        seg.tile_scale,
                        seg.origin_x,
                        seg.origin_z,
                        &seg.tiles,
                        seg.shard,
                        Some(seg.start_tick),
                    )
                } else {
                    (
                        sw.width,
                        sw.height,
                        sw.tile_scale,
                        meta.tile_origin.map(|o| o[0]),
                        meta.tile_origin.map(|o| o[1]),
                        &sw.tiles,
                        meta.shard,
                        None,
                    )
                };
            let payload = serde_json::json!({
                "width": width,
                "height": height,
                "tile_scale": tile_scale,
                "origin_x": origin_x,
                "origin_z": origin_z,
                "shard": shard,
                "segment_start_tick": seg_start_tick,
                "segments": segments_summary,
                "tiles": tiles,
                "arena_grid": arena_grid_json,
                "roads": sw.roads,
                "topology": sw.topology,
                "initial_fog_bitset_hex": u64_slice_to_hex(&sw.initial_fog_bitset),
                "static_obstacles": sw.static_obstacles,
                "static_lights": sw.static_lights,
                "static_webs": sw.static_webs,
            });
            HttpResponse::ok_json(&payload)
        }

        "/api/frame" => {
            let mut st = selected!();
            let tick: u32 = match params.get("tick").and_then(|s| s.parse::<u32>().ok()) {
                Some(t) => t,
                None => return HttpResponse::error(400, "Bad Request", "missing/invalid 'tick'"),
            };
            let diff_tick_param: Option<u32> = match params.get("diff_tick") {
                Some(s) => match s.parse::<u32>() {
                    Ok(v) => Some(v),
                    Err(_) => {
                        return HttpResponse::error(400, "Bad Request", "invalid 'diff_tick'")
                    }
                },
                None => None,
            };
            let diff_offset_ms_param: Option<f64> = match params.get("diff_offset_ms") {
                Some(s) => match s.parse::<f64>() {
                    Ok(v) if v.is_finite() => Some(v),
                    _ => {
                        return HttpResponse::error(400, "Bad Request", "invalid 'diff_offset_ms'")
                    }
                },
                None => None,
            };
            let diff_offset_ticks_param: Option<i64> = match params.get("diff_offset_ticks") {
                Some(s) => match s.parse::<i64>() {
                    Ok(v) => Some(v),
                    Err(_) => {
                        return HttpResponse::error(
                            400,
                            "Bad Request",
                            "invalid 'diff_offset_ticks'",
                        )
                    }
                },
                None => None,
            };
            match build_frame_payload(
                &mut st,
                tick,
                diff_tick_param,
                diff_offset_ms_param,
                diff_offset_ticks_param,
            ) {
                Ok(payload) => HttpResponse::ok_json(&payload),
                Err(resp) => resp,
            }
        }

        "/api/frames" => {
            let mut st = selected!();
            let from_tick: u32 = match params.get("from").and_then(|s| s.parse::<u32>().ok()) {
                Some(t) => t,
                None => return HttpResponse::error(400, "Bad Request", "missing/invalid 'from'"),
            };
            let count: usize = match params.get("count") {
                Some(s) => match s.parse::<usize>() {
                    Ok(v) if (1..=MAX_BATCH_FRAMES).contains(&v) => v,
                    _ => {
                        return HttpResponse::error(
                            400,
                            "Bad Request",
                            "invalid 'count' (expected 1..=64)",
                        )
                    }
                },
                None => 32,
            };
            let diff_offset_ms_param: Option<f64> = match params.get("diff_offset_ms") {
                Some(s) => match s.parse::<f64>() {
                    Ok(v) if v.is_finite() => Some(v),
                    _ => {
                        return HttpResponse::error(400, "Bad Request", "invalid 'diff_offset_ms'")
                    }
                },
                None => None,
            };
            let diff_offset_ticks_param: Option<i64> = match params.get("diff_offset_ticks") {
                Some(s) => match s.parse::<i64>() {
                    Ok(v) => Some(v),
                    Err(_) => {
                        return HttpResponse::error(
                            400,
                            "Bad Request",
                            "invalid 'diff_offset_ticks'",
                        )
                    }
                },
                None => None,
            };
            // F-002: Preserve ReplayReader::frame_at(from_tick) latest-at-or-before semantics
            // when from_tick falls inside a sparse gap between recorded ticks.
            let start_idx = match st.primary_ticks.binary_search(&from_tick) {
                Ok(i) => i,
                Err(0) => 0,
                Err(ins) if ins <= st.primary_ticks.len() => ins - 1,
                Err(_) => st.primary_ticks.len(),
            };
            if st.primary_ticks.is_empty() || from_tick > *st.primary_ticks.last().unwrap() {
                return HttpResponse::error(404, "Not Found", "no frames at or after 'from'");
            }
            let max_end = (start_idx + count).min(st.primary_ticks.len());
            let candidate_ticks: Vec<u32> = st.primary_ticks[start_idx..max_end].to_vec();
            if candidate_ticks.is_empty() {
                return HttpResponse::error(404, "Not Found", "no frames at or after 'from'");
            }
            // F-003: Serialize frames incrementally under an aggregate byte budget without
            // holding all decoded JSON trees in memory simultaneously.
            let sel_json = serde_json::to_string(&st.selection_id()).unwrap_or_else(|_| "null".into());
            let mut body = Vec::with_capacity(64 * 1024);
            body.extend_from_slice(b"{\"selection_id\":");
            body.extend_from_slice(sel_json.as_bytes());
            body.extend_from_slice(b",\"frames\":[");
            let mut emitted: usize = 0;
            for tick in &candidate_ticks {
                let frame_json = match build_frame_payload(
                    &mut st,
                    *tick,
                    None,
                    diff_offset_ms_param,
                    diff_offset_ticks_param,
                ) {
                    Ok(payload) => serde_json::to_vec(&payload).unwrap_or_else(|_| b"{}".to_vec()),
                    Err(resp) => return resp,
                };
                if emitted > 0 && body.len() + frame_json.len() + 64 > MAX_BATCH_BYTES {
                    break;
                }
                if emitted > 0 {
                    body.push(b',');
                }
                body.extend_from_slice(&frame_json);
                emitted += 1;
            }
            let next_idx = start_idx + emitted;
            let next_from = st.primary_ticks.get(next_idx).copied();
            let has_more = next_from.is_some();
            body.extend_from_slice(b"],\"has_more\":");
            body.extend_from_slice(if has_more { b"true" } else { b"false" });
            body.extend_from_slice(b",\"next_from\":");
            match next_from {
                Some(nt) => body.extend_from_slice(nt.to_string().as_bytes()),
                None => body.extend_from_slice(b"null"),
            }
            body.push(b'}');
            HttpResponse {
                status: 200,
                reason: "OK",
                content_type: "application/json; charset=utf-8",
                cache_control: "no-store",
                body,
            }
        }

        "/api/fog" => {
            let tick: u32 = match params.get("tick").and_then(|s| s.parse::<u32>().ok()) {
                Some(t) => t,
                None => return HttpResponse::error(400, "Bad Request", "missing/invalid 'tick'"),
            };
            let mut st = selected!();
            let w = st.primary.static_world().width;
            let h = st.primary.static_world().height;
            match st.primary.fog_at(tick) {
                Ok(fog) => {
                    let seeable_count: u32 = fog.iter().map(|word| word.count_ones()).sum();
                    let payload = serde_json::json!({
                        "tick": tick,
                        "width": w,
                        "height": h,
                        "seeable_count": seeable_count,
                        "bitset_hex": u64_slice_to_hex(&fog),
                    });
                    HttpResponse::ok_json(&payload)
                }
                Err(e) => HttpResponse::error(404, "Not Found", &e.to_string()),
            }
        }

        "/api/events" => {
            let mut st = selected!();
            let (def_from, def_to) = st.primary.tick_range().unwrap_or((0, 0));
            let from = params
                .get("from")
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(def_from);
            let to = params
                .get("to")
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(def_to);
            match st.primary.events_in_range(from, to) {
                Ok(events) => {
                    let payload = serde_json::json!({
                        "from": from,
                        "to": to,
                        "events": events,
                    });
                    HttpResponse::ok_json(&payload)
                }
                Err(e) => HttpResponse::error(500, "Internal Server Error", &e.to_string()),
            }
        }

        "/api/map_overlay" => {
            let tick: u32 = match params.get("tick").and_then(|s| s.parse::<u32>().ok()) {
                Some(t) => t,
                None => return HttpResponse::error(400, "Bad Request", "missing/invalid 'tick'"),
            };
            let target = params.get("target").map(String::as_str);
            let mut st = selected!();
            match st.primary.map_overlay_with_tick_at(tick, target) {
                Ok(res) => {
                    let (source_tick, overlay) = match res {
                        Some((st_tick, ov)) => (Some(st_tick), Some(ov)),
                        None => (None, None),
                    };
                    let payload = serde_json::json!({
                        "tick": tick,
                        "source_tick": source_tick,
                        "target": target.unwrap_or(""),
                        "overlay": overlay,
                    });
                    HttpResponse::ok_json(&payload)
                }
                Err(e) => HttpResponse::error(500, "Internal Server Error", &e.to_string()),
            }
        }

        "/api/assets/manifest" => {
            let assets = state.lock().unwrap().assets_dir.clone();
            if let Some(dir) = assets {
                let mpath = match resolve_sandboxed_asset(&dir, "manifest.json") {
                    Ok(path) => path,
                    Err(AssetPathError::Forbidden) => {
                        return HttpResponse::error(403, "Forbidden", "invalid manifest")
                    }
                    Err(AssetPathError::NotFound) => {
                        return HttpResponse::ok_json(&AssetManifest::default())
                    }
                };
                match read_asset(&mpath) {
                    Err(e) if e.kind() == ErrorKind::InvalidData => {
                        return HttpResponse::error(400, "Bad Request", &e.to_string())
                    }
                    Err(_) => (),
                    Ok(bytes) => {
                        if let Ok(mut manifest) = serde_json::from_slice::<AssetManifest>(&bytes) {
                            manifest.available &= manifest.has_assets();
                            return HttpResponse::ok_json(&manifest);
                        }
                    }
                }
            }
            HttpResponse::ok_json(&AssetManifest::default())
        }

        "/api/version" => {
            let st = selected!();
            let (replay, diff, assets, ticks) = (
                st.replay_path.clone(),
                st.diff_path.clone(),
                st.assets_dir.clone(),
                st.primary.total_ticks(),
            );
            drop(st);
            let payload = serde_json::json!({
                "version": VIEWER_VERSION,
                "replay_mtime_ms": file_mtime_ms(replay.as_ref()),
                "diff_mtime_ms": file_mtime_ms(diff.as_ref()),
                "total_ticks": ticks,
                "assets_available": assets_available(assets.as_deref()),
            });
            HttpResponse::ok_json(&payload)
        }

        p if p.starts_with("/assets/") => {
            let rel = &p["/assets/".len()..];
            let assets_dir = {
                let st = state.lock().unwrap();
                st.assets_dir.clone()
            };
            let Some(dir) = assets_dir else {
                return HttpResponse::error(404, "Not Found", "assets directory not configured");
            };
            match resolve_sandboxed_asset(&dir, rel) {
                Ok(full_path) => match read_asset(&full_path) {
                    Ok(body) => HttpResponse {
                        status: 200,
                        reason: "OK",
                        content_type: content_type_for_path(&full_path),
                        cache_control: "public, max-age=3600",
                        body,
                    },
                    Err(e) if e.kind() == ErrorKind::InvalidData => {
                        HttpResponse::error(400, "Bad Request", &e.to_string())
                    }
                    Err(_) => HttpResponse::error(404, "Not Found", "asset unreadable"),
                },
                Err(AssetPathError::Forbidden) => {
                    HttpResponse::error(403, "Forbidden", "invalid or traversing asset path")
                }
                Err(AssetPathError::NotFound) => {
                    HttpResponse::error(404, "Not Found", "asset not found")
                }
            }
        }

        _ => HttpResponse::error(404, "Not Found", "unknown endpoint"),
    };
    resp
}

#[derive(Debug, PartialEq, Eq)]
enum LineReadOutcome {
    Eof,
    Line(String),
    TooLarge,
    Timeout,
    IoError,
}

/// Reads a single `\n`-terminated UTF-8 line from `reader` WITHOUT ever buffering more than
/// `max_bytes` bytes (prevents OOM on unterminated multi-gigabyte request lines) while
/// enforcing an absolute `deadline`.
fn read_bounded_line<R: Read>(
    reader: &mut BufReader<R>,
    max_bytes: usize,
    deadline: Option<Instant>,
    mut set_timeout: impl FnMut(Duration),
) -> LineReadOutcome {
    let mut buf = Vec::new();
    loop {
        if let Some(dl) = deadline {
            let now = Instant::now();
            if now >= dl {
                return LineReadOutcome::Timeout;
            }
            set_timeout(dl.saturating_duration_since(now));
        }

        let avail = match reader.fill_buf() {
            Ok(b) => b,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) if e.kind() == ErrorKind::TimedOut || e.kind() == ErrorKind::WouldBlock => {
                return LineReadOutcome::Timeout;
            }
            Err(_) => return LineReadOutcome::IoError,
        };
        if avail.is_empty() {
            if buf.is_empty() {
                return LineReadOutcome::Eof;
            }
            return match String::from_utf8(buf) {
                Ok(s) => LineReadOutcome::Line(s),
                Err(_) => LineReadOutcome::IoError,
            };
        }

        let remaining = max_bytes.saturating_sub(buf.len());
        if let Some(nl_pos) = avail.iter().position(|&b| b == b'\n') {
            let take = nl_pos + 1;
            if take > remaining {
                return LineReadOutcome::TooLarge;
            }
            buf.extend_from_slice(&avail[..take]);
            reader.consume(take);
            return match String::from_utf8(buf) {
                Ok(s) => LineReadOutcome::Line(s),
                Err(_) => LineReadOutcome::IoError,
            };
        } else {
            if avail.len() > remaining {
                return LineReadOutcome::TooLarge;
            }
            buf.extend_from_slice(avail);
            let consumed = avail.len();
            reader.consume(consumed);
            if buf.len() >= max_bytes {
                return LineReadOutcome::TooLarge;
            }
        }
    }
}

fn serve_http_io<R: Read, W: Write>(
    stream_read: R,
    write_stream: &mut W,
    state: &Arc<Mutex<ViewerState>>,
    request_deadline: Option<Duration>,
    mut set_read_timeout: impl FnMut(Duration),
) {
    let mut reader = BufReader::with_capacity(4096, stream_read);
    let mut requests_served = 0usize;

    loop {
        let deadline = request_deadline.map(|d| Instant::now() + d);
        let mut remaining_budget = MAX_HEADER_BYTES;

        let req_line = match read_bounded_line(
            &mut reader,
            remaining_budget,
            deadline,
            &mut set_read_timeout,
        ) {
            LineReadOutcome::Eof | LineReadOutcome::IoError => break,
            LineReadOutcome::Timeout => {
                if requests_served == 0 {
                    let _ = HttpResponse::error(
                        408,
                        "Request Timeout",
                        "request header deadline exceeded",
                    )
                    .write_to(write_stream, false);
                }
                break;
            }
            LineReadOutcome::TooLarge => {
                let _ = HttpResponse::error(414, "URI Too Long", "request line exceeds 16 KiB")
                    .write_to(write_stream, false);
                break;
            }
            LineReadOutcome::Line(s) => s,
        };
        remaining_budget = remaining_budget.saturating_sub(req_line.len());

        let line_trim = req_line.trim_end_matches(['\r', '\n']);
        if line_trim.is_empty() {
            continue;
        }
        let mut parts = line_trim.split_whitespace();
        let (Some(method), Some(target), Some(version)) =
            (parts.next(), parts.next(), parts.next())
        else {
            let _ = HttpResponse::error(400, "Bad Request", "malformed HTTP request line")
                .write_to(write_stream, false);
            break;
        };

        let mut headers = HashMap::new();
        let mut abort = false;
        loop {
            match read_bounded_line(
                &mut reader,
                remaining_budget,
                deadline,
                &mut set_read_timeout,
            ) {
                LineReadOutcome::Eof | LineReadOutcome::IoError => {
                    abort = true;
                    break;
                }
                LineReadOutcome::Timeout => {
                    let _ = HttpResponse::error(
                        408,
                        "Request Timeout",
                        "request header deadline exceeded",
                    )
                    .write_to_method(write_stream, false, method == "HEAD");
                    return;
                }
                LineReadOutcome::TooLarge => {
                    let _ = HttpResponse::error(
                        431,
                        "Request Header Fields Too Large",
                        "headers exceed 16 KiB",
                    )
                    .write_to_method(write_stream, false, method == "HEAD");
                    return;
                }
                LineReadOutcome::Line(hline) => {
                    remaining_budget = remaining_budget.saturating_sub(hline.len());
                    let trimmed = hline.trim_end_matches(['\r', '\n']);
                    if trimmed.is_empty() {
                        break;
                    }
                    if let Some((k, v)) = trimmed.split_once(':') {
                        let key = k.trim().to_ascii_lowercase();
                        if matches!(
                            key.as_str(),
                            "host" | "origin" | "sec-fetch-site" | "content-length"
                        ) && headers.contains_key(&key)
                        {
                            let _ = HttpResponse::error(
                                400,
                                "Bad Request",
                                "duplicate security header",
                            )
                            .write_to_method(write_stream, false, method == "HEAD");
                            return;
                        }
                        headers.insert(key, v.trim().to_string());
                    }
                }
            }
        }
        if abort {
            break;
        }

        requests_served += 1;
        let client_keep_alive = if version.eq_ignore_ascii_case("HTTP/1.1") {
            !headers
                .get("connection")
                .is_some_and(|c| c.to_ascii_lowercase().contains("close"))
        } else {
            headers
                .get("connection")
                .is_some_and(|c| c.to_ascii_lowercase().contains("keep-alive"))
        };
        let keep_alive =
            method != "POST" && client_keep_alive && requests_served < MAX_KEEPALIVE_REQUESTS;

        let resp = handle_request(method, target, &headers, state);
        if resp
            .write_to_method(write_stream, keep_alive, method == "HEAD")
            .is_err()
            || !keep_alive
        {
            break;
        }
    }
}

/// RAII guard decrementing the active connection counter on exit or panic.
struct ConnectionGuard {
    active: Arc<AtomicUsize>,
}

impl Drop for ConnectionGuard {
    fn drop(&mut self) {
        self.active.fetch_sub(1, Ordering::AcqRel);
    }
}

fn try_acquire_connection(active: &Arc<AtomicUsize>, max_conns: usize) -> Option<ConnectionGuard> {
    let mut cur = active.load(Ordering::Acquire);
    loop {
        if cur >= max_conns {
            return None;
        }
        match active.compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => {
                return Some(ConnectionGuard {
                    active: Arc::clone(active),
                })
            }
            Err(observed) => cur = observed,
        }
    }
}

fn accept_or_reject(
    mut stream: TcpStream,
    state: &Arc<Mutex<ViewerState>>,
    active_conns: &Arc<AtomicUsize>,
    max_conns: usize,
    request_deadline: Duration,
) {
    let Some(guard) = try_acquire_connection(active_conns, max_conns) else {
        let _ = stream.set_nonblocking(false);
        let _ = stream.set_write_timeout(Some(Duration::from_secs(1)));
        let _ = HttpResponse::error(503, "Service Unavailable", "connection limit reached")
            .write_to(&mut stream, false);
        return;
    };
    let st = Arc::clone(state);
    thread::spawn(move || {
        let _guard = guard;
        serve_connection(stream, st, request_deadline);
    });
}

fn serve_connection(stream: TcpStream, state: Arc<Mutex<ViewerState>>, request_deadline: Duration) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(request_deadline));
    let _ = stream.set_write_timeout(Some(request_deadline));
    let _ = stream.set_nodelay(true);

    let Ok(mut write_stream) = stream.try_clone() else {
        return;
    };
    let Ok(timeout_handle) = stream.try_clone() else {
        return;
    };
    serve_http_io(
        stream,
        &mut write_stream,
        &state,
        Some(request_deadline),
        |rem| {
            let clamped = rem.max(Duration::from_millis(1));
            let _ = timeout_handle.set_read_timeout(Some(clamped));
        },
    );
}

/// Running background handle returned by [`ViewerServer::spawn`].
pub struct ViewerHandle {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl ViewerHandle {
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn shutdown(mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

impl Drop for ViewerHandle {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

/// Loopback-only zero-dependency HTTP/1.1 replay viewer server.
pub struct ViewerServer {
    listener: TcpListener,
    addr: SocketAddr,
    state: Arc<Mutex<ViewerState>>,
    active_conns: Arc<AtomicUsize>,
    max_conns: usize,
    request_deadline: Duration,
}

impl ViewerServer {
    /// Loads replay (and optional diff replay) from disk and binds strictly to `127.0.0.1:<port>`.
    pub fn bind(cfg: ViewerConfig) -> Result<Self, ViewerError> {
        Self::bind_with_telemetry(cfg, None)
    }

    pub fn bind_gallery(
        root: PathBuf,
        port: u16,
        assets: Option<PathBuf>,
    ) -> Result<Self, ViewerError> {
        let root = root.canonicalize()?;
        let names = gallery_files(&root)?;
        let first = names
            .first()
            .ok_or_else(|| invalid("gallery has no .dstreplay files"))?;
        Self::listen(ViewerState::gallery(root, first, None, assets)?, port)
    }

    pub fn bind_with_telemetry(
        cfg: ViewerConfig,
        explicit: Option<PathBuf>,
    ) -> Result<Self, ViewerError> {
        let primary = ReplayReader::open_any(&cfg.replay_path)?;
        let diff = match &cfg.diff_path {
            Some(p) => Some(ReplayReader::open_any(p)?),
            None => None,
        };
        Self::listen(
            ViewerState::prepare(
                primary,
                diff,
                cfg.assets_dir,
                Some(cfg.replay_path),
                cfg.diff_path,
                explicit,
            )?,
            cfg.port,
        )
    }

    /// Binds strictly to `127.0.0.1:<port>` using already-opened [`ReplayReader`] instances.
    pub fn from_readers(
        primary: ReplayReader,
        diff: Option<ReplayReader>,
        port: u16,
        assets_dir: Option<PathBuf>,
        replay_path: Option<PathBuf>,
        diff_path: Option<PathBuf>,
    ) -> Result<Self, ViewerError> {
        let st = ViewerState::prepare(primary, diff, assets_dir, replay_path, diff_path, None)?;
        Self::listen(st, port)
    }

    fn listen(st: ViewerState, port: u16) -> Result<Self, ViewerError> {
        let bind_addr = SocketAddr::from(([127, 0, 0, 1], port));
        let listener = TcpListener::bind(bind_addr)?;
        let addr = listener.local_addr()?;

        let state = Arc::new(Mutex::new(st));
        Ok(Self {
            listener,
            addr,
            state,
            active_conns: Arc::new(AtomicUsize::new(0)),
            max_conns: MAX_CONCURRENT_CONNECTIONS,
            request_deadline: DEFAULT_REQUEST_DEADLINE,
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    /// Overrides the per-request header deadline (primarily for slow-client testing).
    pub fn with_request_deadline(mut self, deadline: Duration) -> Self {
        self.request_deadline = deadline;
        self
    }

    /// Overrides the concurrent connection cap (primarily for backpressure testing).
    pub fn with_max_connections(mut self, max_conns: usize) -> Self {
        self.max_conns = max_conns.max(1);
        self
    }

    /// Executes one or more raw HTTP/1.1 requests through the exact server parser, security
    /// filters, router, and response serializer without requiring an OS loopback socket connect.
    pub fn dispatch_raw_http(&self, raw_request: &[u8]) -> Vec<u8> {
        self.dispatch_raw_http_reader(Cursor::new(raw_request), Some(self.request_deadline))
    }

    /// Executes raw HTTP/1.1 traffic from an arbitrary [`Read`] source with an explicit header deadline.
    pub fn dispatch_raw_http_reader<R: Read>(
        &self,
        reader: R,
        deadline: Option<Duration>,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        serve_http_io(reader, &mut out, &self.state, deadline, |_| {});
        out
    }

    /// Runs the blocking HTTP accept loop on the current thread (used by `dst-viewer serve`).
    pub fn run_blocking(self) -> Result<(), ViewerError> {
        for incoming in self.listener.incoming() {
            match incoming {
                Ok(stream) => accept_or_reject(
                    stream,
                    &self.state,
                    &self.active_conns,
                    self.max_conns,
                    self.request_deadline,
                ),
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(ViewerError::Io(e)),
            }
        }
        Ok(())
    }

    /// Spawns the HTTP server on a background thread with non-blocking shutdown polling.
    pub fn spawn(self) -> Result<ViewerHandle, ViewerError> {
        let addr = self.addr;
        self.listener.set_nonblocking(true)?;
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let listener = self.listener;
        let state = self.state;
        let active_conns = self.active_conns;
        let max_conns = self.max_conns;
        let request_deadline = self.request_deadline;
        let join = thread::spawn(move || {
            while !stop_bg.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        accept_or_reject(stream, &state, &active_conns, max_conns, request_deadline)
                    }
                    Err(e) if e.kind() == ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }
        });
        Ok(ViewerHandle {
            addr,
            stop,
            join: Some(join),
        })
    }
}
