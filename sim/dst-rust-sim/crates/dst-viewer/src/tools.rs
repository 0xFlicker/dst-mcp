//! CLI conversion and lossless telemetry compaction tools for `dst-viewer`:
//! - `convert`: converts live Steam DST `.jsonl` (or `.jsonl.gz`/`.jsonl.zst`) traces into
//!   canonical zstd-3 `DSTRPL01` v2 `.dstreplay` files (plus companion `.rl.jsonl.zst` when RL
//!   policy predictions are present) with atomic pair publication and strict 64 MiB decompressed cap.
//! - `compact`: strictly losslessly compacts uncompressed `.rl.jsonl` sidecars in a directory tree
//!   to verified Telemetry v2 `.rl.jsonl.zst` with full record-by-record hydrated equality checks
//!   before optional deletion of the raw file.

use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use dst_core::klei_hash;
use dst_replay::{canonical_jsonl_frame_records, import_legacy_str, ReplayReader, ReplayWriter};
use serde_json::{json, Value};

use crate::server::{Telemetry, ViewerError, MAX_SIDECAR};

/// Consistent 64 MiB decompressed cap across telemetry sidecars and trace conversion.
pub const MAX_CONVERT_DECOMPRESSED_BYTES: u64 = MAX_SIDECAR;

#[derive(Clone, Debug)]
pub struct ConvertReport {
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub total_ticks: u32,
    pub sidecar_path: Option<PathBuf>,
    pub sidecar_bytes: Option<u64>,
}

#[derive(Clone, Debug)]
pub struct CompactFileReport {
    pub raw_path: PathBuf,
    pub zst_path: PathBuf,
    pub raw_bytes: u64,
    pub zst_bytes: u64,
    pub steps: usize,
    pub deleted_raw: bool,
}

#[derive(Clone, Debug, Default)]
pub struct CompactDirReport {
    pub files: Vec<CompactFileReport>,
    pub total_raw_bytes: u64,
    pub total_zst_bytes: u64,
}

fn invalid_data(msg: impl Into<String>) -> ViewerError {
    io::Error::new(io::ErrorKind::InvalidData, msg.into()).into()
}

/// RAII guard that removes a staged/temporary path on drop unless disarmed or persisted.
pub(crate) struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn path(&self) -> &Path {
        self.path.as_deref().expect("TempFileGuard active path")
    }

    fn persist(mut self, dest: &Path) -> io::Result<()> {
        let src = self.path.take().expect("TempFileGuard active path");
        if let Err(e) = fs::rename(&src, dest) {
            let _ = fs::remove_file(&src);
            return Err(e);
        }
        Ok(())
    }

    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(p) = self.path.take() {
            let _ = fs::remove_file(p);
        }
    }
}

fn temp_sibling(target: &Path, tag: &str) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let seq = NEXT.fetch_add(1, Ordering::Relaxed);
    let parent = target.parent().unwrap_or_else(|| Path::new("."));
    let base = target
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("replay");
    parent.join(format!(
        ".{base}.{tag}.{}.{nanos}.{seq}.tmp",
        std::process::id()
    ))
}

fn read_trace_text(path: &Path) -> Result<(String, u64), ViewerError> {
    let file = fs::File::open(path)?;
    let input_bytes = file.metadata()?.len();
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    if !matches!(ext.as_deref(), Some("zst" | "gz")) && input_bytes > MAX_CONVERT_DECOMPRESSED_BYTES {
        return Err(invalid_data(format!(
            "input trace exceeds {} MiB decompressed cap",
            MAX_CONVERT_DECOMPRESSED_BYTES / (1024 * 1024)
        )));
    }
    let stream: Box<dyn Read> = match ext.as_deref() {
        Some("zst") => Box::new(zstd::stream::read::Decoder::new(file)?),
        Some("gz") => Box::new(flate2::read::MultiGzDecoder::new(file)),
        _ => Box::new(file),
    };
    let mut reader = BufReader::new(stream.take(MAX_CONVERT_DECOMPRESSED_BYTES + 1));
    let mut out = String::new();
    let mut line = String::new();
    let mut total_bytes = 0u64;
    loop {
        line.clear();
        let n = reader.read_line(&mut line)? as u64;
        if n == 0 {
            break;
        }
        total_bytes += n;
        if total_bytes > MAX_CONVERT_DECOMPRESSED_BYTES {
            return Err(invalid_data(format!(
                "input trace exceeds {} MiB decompressed cap",
                MAX_CONVERT_DECOMPRESSED_BYTES / (1024 * 1024)
            )));
        }
        out.push_str(&line);
    }
    Ok((out, input_bytes))
}

fn stem_without_compression(path: &Path) -> String {
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("converted");
    for suffix in [
        ".jsonl.zst",
        ".jsonl.gz",
        ".json.zst",
        ".json.gz",
        ".jsonl",
        ".json",
    ] {
        if let Some(stripped) = name.strip_suffix(suffix) {
            if !stripped.is_empty() {
                return stripped.to_string();
            }
        }
    }
    path.file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("converted")
        .to_string()
}

/// Strictly lossless v2 compaction:
/// - Removes top-level duplicate keys ONLY when an identical non-null value exists inside the
///   canonical nested object (`action`, `policy`, `rays`, `vision`, `masks`).
/// - Version-aware delta-encoding of `recipes`: for v1 sources (`source_version < 2`), omitted or
///   `null` `recipes` mean `[]` (never carry forward!), so transitioning from non-empty `[A]` to
///   omitted/`null` explicitly emits `"recipes": []` in v2!
/// - NEVER drops `entities_obs` fields and NEVER rounds or truncates any float!
fn compact_step_object_lossless(
    row: &mut Value,
    first: bool,
    source_version: u32,
    prev_recipes: &mut Option<Value>,
) {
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
    let mut keys_to_remove: Vec<&'static str> = Vec::new();
    for (section, keys) in groups {
        if let Some(sub) = obj.get(*section).and_then(|v| v.as_object()) {
            for key in *keys {
                if let (Some(top_v), Some(sub_v)) = (obj.get(*key), sub.get(*key)) {
                    if !top_v.is_null() && top_v == sub_v {
                        keys_to_remove.push(*key);
                    }
                }
            }
        }
    }
    for k in keys_to_remove {
        obj.remove(k);
    }

    let effective_recipes: Value = match obj.get("recipes") {
        Some(v) if v.is_array() => v.clone(),
        _ if source_version < 2 => Value::Array(Vec::new()),
        _ => prev_recipes
            .clone()
            .unwrap_or_else(|| Value::Array(Vec::new())),
    };
    if !first && prev_recipes.as_ref() == Some(&effective_recipes) {
        obj.remove("recipes");
    } else {
        obj.insert("recipes".to_string(), effective_recipes.clone());
        *prev_recipes = Some(effective_recipes);
    }
}

/// Extracts compact Telemetry v2 step records from a live JSONL trace if RL policy predictions
/// are present on trace rows (`policy`, or `resp`/`action` carrying probabilities/value/entropy).
/// Uses [`canonical_jsonl_frame_records`] so envelope unwrapping and tick resolution match
/// `import_legacy_str` identically!
fn extract_rl_predictions(text: &str) -> Result<Vec<Value>, ViewerError> {
    let canonical = match canonical_jsonl_frame_records(text) {
        Ok(rows) => rows,
        Err(_) => return Ok(Vec::new()),
    };
    let mut steps = Vec::new();
    let mut step_idx = 0u64;
    let mut prev_recipes: Option<Value> = None;

    for (tick, val) in canonical {
        let policy_obj = val.get("policy").filter(|v| v.is_object());
        let resp_obj = val
            .get("resp")
            .or_else(|| val.get("action"))
            .filter(|v| v.is_object());
        let resp_has_rl = resp_obj.is_some_and(|r| {
            r.get("move_probs").is_some()
                || r.get("verb_probs").is_some()
                || r.get("value").is_some()
                || r.get("entropy").is_some()
                || r.get("p_win").is_some()
        });
        if policy_obj.is_none() && !resp_has_rl {
            continue;
        }

        let act_src = val.get("action").or(resp_obj).filter(|v| v.is_object());
        let move_dir = act_src
            .and_then(|a| a.get("move_dir").or_else(|| a.get("move")))
            .and_then(Value::as_u64)
            .unwrap_or(0) as u8;
        let verb = act_src
            .and_then(|a| a.get("verb").or_else(|| a.get("verb_id")))
            .and_then(Value::as_u64)
            .unwrap_or(0) as u8;
        let arg1 = act_src
            .and_then(|a| a.get("arg1"))
            .and_then(Value::as_u64)
            .map(|v| v as u8);
        let arg2 = act_src
            .and_then(|a| a.get("arg2"))
            .and_then(Value::as_u64)
            .map(|v| v as u8);

        let pol_src = policy_obj.or(resp_obj).unwrap();
        let mut policy = serde_json::Map::new();
        for key in [
            "reward",
            "cum_reward",
            "value",
            "entropy",
            "log_prob",
            "move_probs",
            "verb_probs",
            "p_win",
            "p_death_5s",
            "expected_dmg_5s",
        ] {
            if let Some(v) = pol_src.get(key).or_else(|| val.get(key)) {
                if !v.is_null() {
                    policy.insert(key.to_string(), v.clone());
                }
            }
        }
        policy
            .entry("reward".to_string())
            .or_insert_with(|| json!(0.0));
        policy
            .entry("cum_reward".to_string())
            .or_insert_with(|| json!(0.0));

        let mut action = json!({ "move_dir": move_dir, "verb": verb });
        if let Some(a1) = arg1 {
            action["arg1"] = json!(a1);
        }
        if let Some(a2) = arg2 {
            action["arg2"] = json!(a2);
        }

        let mut row = json!({
            "type": "step",
            "tick": tick,
            "step": step_idx,
            "action": action,
            "policy": Value::Object(policy),
        });
        for passthrough in [
            "task",
            "rays",
            "vision",
            "masks",
            "recipes",
            "entities_obs",
            "pending_rpcs",
        ] {
            if let Some(v) = val.get(passthrough) {
                row[passthrough] = v.clone();
            }
        }
        compact_step_object_lossless(&mut row, step_idx == 0, 2, &mut prev_recipes);
        steps.push(row);
        step_idx += 1;
    }
    Ok(steps)
}

fn content_tagged_sidecar_path(output: &Path, payload_bytes: &[u8], salt: u32) -> PathBuf {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in payload_bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    if salt != 0 {
        for &b in b":salt:" {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        for &b in &salt.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    let tag = format!("{:08x}", (h ^ (h >> 32)) as u32 ^ klei_hash("dst_tel"));
    output.with_extension(format!("{tag}.rl.jsonl.zst"))
}

/// Returns `true` ONLY when `path` is a regular non-symlink file whose exact bytes equal
/// `expected_bytes`. Prevents silent reuse of corrupted files, symlinks, or 32-bit hash collisions.
fn existing_sidecar_matches_exact(path: &Path, expected_bytes: &[u8]) -> bool {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return false;
    };
    if !meta.is_file() || meta.len() != expected_bytes.len() as u64 {
        return false;
    }
    let Ok(file) = fs::File::open(path) else {
        return false;
    };
    let mut buf = Vec::with_capacity(expected_bytes.len());
    if file
        .take(expected_bytes.len() as u64 + 1)
        .read_to_end(&mut buf)
        .is_err()
    {
        return false;
    }
    fs::symlink_metadata(path).is_ok_and(|m| m.is_file()) && buf == expected_bytes
}

/// Picks a converter-owned `<stem>.<8hex>.rl.jsonl.zst` path before embedding `telemetry_sidecar`
/// in `.dstreplay` metadata. Reuses an existing file ONLY if it is a regular non-symlink file
/// matching `payload_bytes` byte-for-byte; otherwise advances a deterministic salt to a fresh
/// non-colliding 8-hex filename.
fn resolve_sidecar_destination(
    output: &Path,
    payload_bytes: &[u8],
) -> Result<(PathBuf, bool), ViewerError> {
    for salt in 0u32..1024 {
        let cand = content_tagged_sidecar_path(output, payload_bytes, salt);
        match fs::symlink_metadata(&cand) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                return Ok((cand, false));
            }
            Err(_) => continue,
            Ok(_) => {
                if existing_sidecar_matches_exact(&cand, payload_bytes) {
                    return Ok((cand, true));
                }
            }
        }
    }
    Err(invalid_data(
        "could not allocate non-colliding telemetry sidecar filename",
    ))
}

/// Creates `sc_dest` exclusively via POSIX `O_CREAT | O_EXCL` (`create_new(true)`), writing and
/// fsyncing `encoded_bytes` without ever overwriting an existing file or symlink.
/// Once written and synced, the immutable content-addressed sidecar is immediately disarmed so
/// neither this invocation nor a later rollback can ever unlink a visible published sidecar.
pub(crate) fn create_sidecar_exclusive(
    sc_dest: &Path,
    encoded_bytes: &[u8],
) -> Result<(), ViewerError> {
    match fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(sc_dest)
    {
        Ok(mut f) => {
            let mut guard = TempFileGuard::new(sc_dest.to_path_buf());
            f.write_all(encoded_bytes)?;
            guard.disarm();
            f.sync_all()?;
            Ok(())
        }
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
            if !existing_sidecar_matches_exact(sc_dest, encoded_bytes) {
                return Err(invalid_data(format!(
                    "destination sidecar '{}' appeared with differing bytes during conversion",
                    sc_dest.display()
                )));
            }
            Ok(())
        }
        Err(e) => Err(e.into()),
    }
}

/// Publishes a staged sidecar exclusively without clobbering any existing file or symlink:
/// prefers atomic `hard_link` + temp unlink, falling back to `create_new(true)` (`O_CREAT|O_EXCL`)
/// on filesystems that disallow hard links. Never performs a replacing rename, and never deletes
/// the verified sidecar once visible at its final immutable path.
fn publish_sidecar_exclusive(
    tmp_side: TempFileGuard,
    sc_dest: &Path,
    encoded_bytes: &[u8],
) -> Result<(), ViewerError> {
    match fs::hard_link(tmp_side.path(), sc_dest) {
        Ok(()) => {
            drop(tmp_side);
            Ok(())
        }
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
            if !existing_sidecar_matches_exact(sc_dest, encoded_bytes) {
                return Err(invalid_data(format!(
                    "destination sidecar '{}' appeared with differing bytes during conversion",
                    sc_dest.display()
                )));
            }
            drop(tmp_side);
            Ok(())
        }
        Err(_) => {
            create_sidecar_exclusive(sc_dest, encoded_bytes)?;
            drop(tmp_side);
            Ok(())
        }
    }
}

/// Converts a live DST `.jsonl` (or `.jsonl.gz`/`.jsonl.zst` / legacy `.json`) trace into a
/// canonical zstd-3 `DSTRPL01` v2 `.dstreplay` file (and writes a companion `.rl.jsonl.zst`
/// sidecar if RL policy predictions are present in the trace).
///
/// Atomic pair publication:
/// - If a companion sidecar is emitted, it is published under an immutable content-tagged filename
///   (`<stem>.<hash8>.rl.jsonl.zst`) referenced by `meta.telemetry_sidecar` and retained
///   non-destructively once visible so concurrent writers and open readers never lose a sidecar.
/// - `<out>.dstreplay` is atomically renamed as the single commit point; on any error all
///   `.tmp.*` staging files are cleaned up via RAII guards while verified published sidecars
///   remain immutable.
pub fn convert_trace_to_dstreplay(
    input: &Path,
    output: &Path,
) -> Result<ConvertReport, ViewerError> {
    let (text, input_bytes) = read_trace_text(input)?;
    let label_hint = stem_without_compression(input);
    let mut reader = import_legacy_str(&text, &label_hint)?;

    let mut meta = reader.meta().clone();
    if meta.source.as_deref().is_none_or(str::is_empty) {
        meta.source = Some(meta.effective_source().to_owned());
    }
    let static_world = reader.static_world().clone();
    let total_ticks = reader.total_ticks();

    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    let rl_steps = extract_rl_predictions(&text)?;
    let mut staged_sidecar: Option<(TempFileGuard, PathBuf, Vec<u8>, bool)> = None;

    if !rl_steps.is_empty() {
        if meta.recording_id.as_deref().is_none_or(str::is_empty) {
            meta.recording_id = Some(format!("converted-{label_hint}"));
        }
        let tmp_side = TempFileGuard::new(temp_sibling(output, "convert_tel"));
        let mut encoded_bytes = Vec::new();
        {
            let mut enc = zstd::stream::write::Encoder::new(&mut encoded_bytes, 3)?;
            let header = json!({
                "type": "header",
                "schema": "dst_native_v1_telemetry",
                "version": 2,
                "recording_id": meta.recording_id,
                "scenario": meta.scenario_id,
                "tick_rate_hz": meta.tick_rate_hz,
            });
            writeln!(enc, "{header}")?;
            for row in &rl_steps {
                writeln!(enc, "{row}")?;
            }
            enc.finish()?;
        }
        fs::write(tmp_side.path(), &encoded_bytes)?;
        let verified =
            Telemetry::load_file(tmp_side.path(), meta.recording_id.as_deref(), Some("zst"))?;
        if verified.steps.len() != rl_steps.len() {
            return Err(invalid_data(
                "converted telemetry sidecar step count mismatch",
            ));
        }
        let (sc_dest, reuse_existing) = resolve_sidecar_destination(output, &encoded_bytes)?;
        meta.telemetry_sidecar = sc_dest
            .file_name()
            .and_then(|s| s.to_str())
            .map(str::to_owned);
        staged_sidecar = Some((tmp_side, sc_dest, encoded_bytes, reuse_existing));
    }

    let tmp_replay = TempFileGuard::new(temp_sibling(output, "convert"));
    {
        let mut writer = ReplayWriter::create(tmp_replay.path(), meta.clone(), static_world)?;
        for idx in 0..total_ticks {
            let frame = reader.frame_by_index(idx)?;
            writer.push_frame(&frame)?;
        }
        writer.finish()?;
        let mut verify = ReplayReader::open(tmp_replay.path())?;
        if verify.total_ticks() != total_ticks {
            return Err(invalid_data(format!(
                "converted tick count mismatch: expected {total_ticks}, got {}",
                verify.total_ticks()
            )));
        }
        if total_ticks > 0 {
            let _ = verify.frame_by_index(0)?;
            let _ = verify.frame_by_index(total_ticks - 1)?;
        }
    }

    // Publish verified immutable content-tagged sidecar first (without clobbering any prior
    // sidecar and without post-publish deletion on rollback), then atomically commit `.dstreplay`.
    let mut sidecar_path_out = None;
    let mut sidecar_bytes_out = None;
    if let Some((tmp_side, sc_dest, encoded_bytes, reuse_existing)) = staged_sidecar {
        let sc_len = encoded_bytes.len() as u64;
        if reuse_existing {
            // Re-verify byte-exact regular file right before committing so a race cannot serve stale bytes.
            if !existing_sidecar_matches_exact(&sc_dest, &encoded_bytes) {
                return Err(invalid_data(format!(
                    "existing sidecar '{}' changed during conversion",
                    sc_dest.display()
                )));
            }
            drop(tmp_side);
        } else {
            publish_sidecar_exclusive(tmp_side, &sc_dest, &encoded_bytes)?;
        }
        sidecar_path_out = Some(sc_dest);
        sidecar_bytes_out = Some(sc_len);
    }

    // Single atomic commit point for the replay pair. All `.tmp.*` staging files clean up via
    // RAII; verified content-addressed sidecars remain immutable once published.
    tmp_replay.persist(output)?;

    let output_bytes = fs::metadata(output)?.len();
    Ok(ConvertReport {
        input_bytes,
        output_bytes,
        total_ticks,
        sidecar_path: sidecar_path_out,
        sidecar_bytes: sidecar_bytes_out,
    })
}

fn headers_losslessly_equivalent(orig: Option<&Value>, reloaded: Option<&Value>) -> bool {
    match (orig, reloaded) {
        (None, None) => true,
        (Some(a), Some(b)) => {
            let mut ca = a.clone();
            let mut cb = b.clone();
            if let Some(oa) = ca.as_object_mut() {
                oa.remove("version");
            }
            if let Some(ob) = cb.as_object_mut() {
                ob.remove("version");
            }
            ca == cb
        }
        _ => false,
    }
}

/// Strictly lossless atomic compaction of a single uncompressed `.rl.jsonl` sidecar into a
/// verified Telemetry v2 `.rl.jsonl.zst` file (zstd level 3), optionally deleting the raw file
/// ONLY AFTER full record-by-record hydrated equality verification succeeds.
pub fn compact_telemetry_file(
    raw_path: &Path,
    delete_raw: bool,
) -> Result<CompactFileReport, ViewerError> {
    compact_telemetry_file_internal(raw_path, delete_raw, |_| Ok(()))
}

pub(crate) fn compact_telemetry_file_internal(
    raw_path: &Path,
    delete_raw: bool,
    after_write_hook: impl FnOnce(&Path) -> io::Result<()>,
) -> Result<CompactFileReport, ViewerError> {
    let name = raw_path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| invalid_data("non-UTF8 telemetry filename"))?;
    if !name.ends_with(".rl.jsonl") {
        return Err(invalid_data(format!(
            "expected a .rl.jsonl file, got {name}"
        )));
    }
    let meta_fs = raw_path.symlink_metadata()?;
    if !meta_fs.is_file() {
        return Err(invalid_data("telemetry path must be a regular file"));
    }
    let raw_bytes = meta_fs.len();
    if raw_bytes > MAX_SIDECAR {
        return Err(invalid_data("telemetry exceeds 64 MiB"));
    }

    // Parse the original sidecar through the authoritative viewer loader so we can verify
    // 100% lossless record-by-record hydrated JSON equality after compaction.
    let raw_recording_id = {
        let f = fs::File::open(raw_path)?;
        let mut first_line = String::new();
        let mut br = BufReader::new(f);
        let _ = br.read_line(&mut first_line)?;
        serde_json::from_str::<Value>(&first_line)
            .ok()
            .filter(|v| v.get("type").and_then(Value::as_str) == Some("header"))
            .and_then(|v| {
                v.get("recording_id")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            })
    };
    let orig =
        Telemetry::load_file_canonical(raw_path, raw_recording_id.as_deref(), Some("jsonl"))?;

    let zst_path = raw_path.with_extension("jsonl.zst");
    let tmp_zst = TempFileGuard::new(temp_sibling(&zst_path, "compact"));

    let steps = {
        let in_file = fs::File::open(raw_path)?;
        let reader = BufReader::new(in_file);
        let out_file = fs::File::create(tmp_zst.path())?;
        let mut enc = zstd::stream::write::Encoder::new(io::BufWriter::new(out_file), 3)?;
        let mut prev_recipes: Option<Value> = None;
        let mut step_count = 0usize;
        let mut source_version: u32 = 1;

        for (idx, line_res) in reader.lines().enumerate() {
            let line = line_res?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let mut row: Value = serde_json::from_str(trimmed).map_err(|e| {
                invalid_data(format!("{}: line {}: {e}", raw_path.display(), idx + 1))
            })?;
            let kind = row
                .get("type")
                .or_else(|| row.get("kind"))
                .and_then(Value::as_str);
            if kind == Some("header") && step_count == 0 {
                source_version = row
                    .get("version")
                    .and_then(Value::as_u64)
                    .and_then(|v| u32::try_from(v).ok())
                    .unwrap_or(1);
                if let Some(obj) = row.as_object_mut() {
                    obj.insert("version".to_string(), json!(2));
                }
            } else {
                compact_step_object_lossless(
                    &mut row,
                    step_count == 0,
                    source_version,
                    &mut prev_recipes,
                );
                step_count += 1;
            }
            serde_json::to_writer(&mut enc, &row)?;
            enc.write_all(b"\n")?;
        }
        let mut inner = enc.finish()?;
        inner.flush()?;
        drop(inner);

        after_write_hook(tmp_zst.path())?;

        // Full lossless record-by-record hydrated equality verification BEFORE publish/delete.
        let reloaded = Telemetry::load_file_canonical(
            tmp_zst.path(),
            raw_recording_id.as_deref(),
            Some("zst"),
        )?;
        if !headers_losslessly_equivalent(orig.header_json.as_ref(), reloaded.header_json.as_ref()) {
            return Err(invalid_data(
                "lossless verification failed: compacted header differs from raw header",
            ));
        }
        if reloaded.telemetry.steps.len() != orig.telemetry.steps.len()
            || reloaded.rows_json.len() != orig.rows_json.len()
        {
            return Err(invalid_data(format!(
                "lossless verification failed: step count mismatch raw={} vs zst={}",
                orig.rows_json.len(),
                reloaded.rows_json.len()
            )));
        }
        for (tick, orig_row) in &orig.rows_json {
            let got_row = reloaded.rows_json.get(tick).ok_or_else(|| {
                invalid_data(format!(
                    "lossless verification failed: missing tick {tick}"
                ))
            })?;
            if got_row != orig_row {
                return Err(invalid_data(format!(
                    "lossless verification failed: hydrated row mismatch at tick {tick}"
                )));
            }
        }
        step_count
    };

    tmp_zst.persist(&zst_path)?;
    let zst_bytes = fs::metadata(&zst_path)?.len();
    let mut deleted_raw = false;
    if delete_raw {
        fs::remove_file(raw_path)?;
        deleted_raw = true;
    }

    Ok(CompactFileReport {
        raw_path: raw_path.to_path_buf(),
        zst_path,
        raw_bytes,
        zst_bytes,
        steps,
        deleted_raw,
    })
}

fn collect_raw_telemetry_files(dir: &Path, out: &mut Vec<PathBuf>) -> io::Result<()> {
    let mut entries: Vec<_> = fs::read_dir(dir)?.collect::<Result<Vec<_>, _>>()?;
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let ft = entry.file_type()?;
        if ft.is_symlink() {
            continue;
        }
        let path = entry.path();
        if ft.is_dir() {
            collect_raw_telemetry_files(&path, out)?;
        } else if ft.is_file()
            && path
                .file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| n.ends_with(".rl.jsonl"))
        {
            out.push(path);
        }
    }
    Ok(())
}

/// Recursively compacts all regular `*.rl.jsonl` files inside `dir` to lossless v2 `*.rl.jsonl.zst`.
pub fn compact_telemetry_dir(
    dir: &Path,
    delete_raw: bool,
) -> Result<CompactDirReport, ViewerError> {
    if !dir.is_dir() {
        return Err(invalid_data(format!(
            "compact directory does not exist: {}",
            dir.display()
        )));
    }
    let mut raw_files = Vec::new();
    collect_raw_telemetry_files(dir, &mut raw_files)?;
    let mut report = CompactDirReport::default();
    for raw in raw_files {
        let file_rep = compact_telemetry_file(&raw, delete_raw)?;
        report.total_raw_bytes += file_rep.raw_bytes;
        report.total_zst_bytes += file_rep.zst_bytes;
        report.files.push(file_rep);
    }
    Ok(report)
}
