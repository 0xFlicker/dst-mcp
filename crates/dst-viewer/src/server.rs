//! Zero-dependency local HTTP/1.1 replay viewer server (`std::net::TcpListener`).
//!
//! Security guarantees (`ARCHITECTURE_SPEC.md` §5.8):
//! - Binds strictly to `127.0.0.1:<port>`.
//! - Rejects any non-loopback `Host` header (`403 Forbidden`) to prevent DNS rebinding.
//! - Sandboxes `/assets/<path>` with percent-decode validation, traversal rejection,
//!   and canonical symlink containment checks.

use std::collections::HashMap;
use std::fs;
use std::io::{BufRead, BufReader, Cursor, ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, UNIX_EPOCH};

use dst_replay::{compare_frames, diff_replays, DiffOpts, DivergenceReport, ReplayReader};
use serde::Serialize;
use thiserror::Error;

use crate::ktex::AssetManifest;

const INDEX_HTML: &str = include_str!("web/index.html");
const MAX_HEADER_BYTES: usize = 16 * 1024;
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
            ticks_compared: r.ticks_compared,
        }
    }
}

struct ViewerState {
    primary: ReplayReader,
    diff: Option<ReplayReader>,
    replay_path: Option<PathBuf>,
    diff_path: Option<PathBuf>,
    assets_dir: Option<PathBuf>,
    divergence_summary: Option<DivergenceSummary>,
    diff_opts: DiffOpts,
}

impl ViewerState {
    fn assets_available(&self) -> bool {
        self.assets_dir
            .as_ref()
            .is_some_and(|d| d.join("manifest.json").is_file())
    }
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
            let hex = std::str::from_utf8(&bytes[i + 1..i + 3])
                .map_err(|_| AssetPathError::Forbidden)?;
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
        let conn = if keep_alive { "keep-alive" } else { "close" };
        let header = format!(
            "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: {}\r\nX-Content-Type-Options: nosniff\r\nConnection: {}\r\n\r\n",
            self.status,
            self.reason,
            self.content_type,
            self.body.len(),
            self.cache_control,
            conn
        );
        stream.write_all(header.as_bytes())?;
        stream.write_all(&self.body)?;
        stream.flush()
    }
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

    if method != "GET" && method != "HEAD" {
        return HttpResponse::error(405, "Method Not Allowed", "only GET/HEAD supported");
    }

    let (path, query) = match target.split_once('?') {
        Some((p, q)) => (p, q),
        None => (target, ""),
    };
    let params = parse_query_params(query);

    let mut resp = match path {
        "/" | "/index.html" => HttpResponse {
            status: 200,
            reason: "OK",
            content_type: "text/html; charset=utf-8",
            cache_control: "no-cache",
            body: INDEX_HTML.as_bytes().to_vec(),
        },

        "/api/meta" => {
            let st = state.lock().unwrap();
            let sw = st.primary.static_world();
            let payload = serde_json::json!({
                "meta": st.primary.meta(),
                "total_ticks": st.primary.total_ticks(),
                "tick_range": st.primary.tick_range(),
                "width": sw.width,
                "height": sw.height,
                "tile_scale": sw.tile_scale,
                "has_arena_grid": sw.arena_grid.is_some(),
                "has_diff": st.diff.is_some(),
                "diff_meta": st.diff.as_ref().map(|d| d.meta()),
                "diff_total_ticks": st.diff.as_ref().map(|d| d.total_ticks()),
                "diff_tick_range": st.diff.as_ref().and_then(|d| d.tick_range()),
                "divergence_summary": st.divergence_summary,
                "assets_available": st.assets_available(),
            });
            HttpResponse::ok_json(&payload)
        }

        "/api/terrain" => {
            let st = state.lock().unwrap();
            let sw = st.primary.static_world();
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
            let payload = serde_json::json!({
                "width": sw.width,
                "height": sw.height,
                "tile_scale": sw.tile_scale,
                "tiles": sw.tiles,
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

            let t0 = Instant::now();
            let mut st = state.lock().unwrap();
            let frame = match st.primary.frame_at(tick) {
                Ok(f) => f,
                Err(e) => return HttpResponse::error(404, "Not Found", &e.to_string()),
            };
            let diff_opts = st.diff_opts.clone();
            let diff_frame = if let Some(diff_r) = st.diff.as_mut() {
                let target_t = diff_tick_param.unwrap_or(tick);
                let clamped = if let Some((lo, hi)) = diff_r.tick_range() {
                    target_t.clamp(lo, hi)
                } else {
                    target_t
                };
                diff_r.frame_at(clamped).ok()
            } else {
                None
            };
            let delta = diff_frame
                .as_ref()
                .map(|df| compare_frames(&frame, df, &diff_opts));
            let server_us = t0.elapsed().as_micros() as u64;
            let payload = serde_json::json!({
                "tick": frame.tick,
                "frame": frame.as_ref(),
                "diff_frame": diff_frame.as_deref(),
                "delta": delta,
                "server_us": server_us,
            });
            HttpResponse::ok_json(&payload)
        }

        "/api/fog" => {
            let tick: u32 = match params.get("tick").and_then(|s| s.parse::<u32>().ok()) {
                Some(t) => t,
                None => return HttpResponse::error(400, "Bad Request", "missing/invalid 'tick'"),
            };
            let mut st = state.lock().unwrap();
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
            let mut st = state.lock().unwrap();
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
            let mut st = state.lock().unwrap();
            match st.primary.map_overlay_at(tick, target) {
                Ok(overlay) => {
                    let payload = serde_json::json!({
                        "tick": tick,
                        "target": target.unwrap_or(""),
                        "overlay": overlay,
                    });
                    HttpResponse::ok_json(&payload)
                }
                Err(e) => HttpResponse::error(500, "Internal Server Error", &e.to_string()),
            }
        }

        "/api/assets/manifest" => {
            let st = state.lock().unwrap();
            if let Some(dir) = &st.assets_dir {
                let mpath = dir.join("manifest.json");
                if let Ok(bytes) = fs::read(&mpath) {
                    if let Ok(mut manifest) = serde_json::from_slice::<AssetManifest>(&bytes) {
                        manifest.available = true;
                        return HttpResponse::ok_json(&manifest);
                    }
                }
            }
            HttpResponse::ok_json(&AssetManifest::default())
        }

        "/api/version" => {
            let st = state.lock().unwrap();
            let payload = serde_json::json!({
                "version": VIEWER_VERSION,
                "replay_mtime_ms": file_mtime_ms(st.replay_path.as_ref()),
                "diff_mtime_ms": file_mtime_ms(st.diff_path.as_ref()),
                "total_ticks": st.primary.total_ticks(),
                "assets_available": st.assets_available(),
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
                Ok(full_path) => match fs::read(&full_path) {
                    Ok(body) => HttpResponse {
                        status: 200,
                        reason: "OK",
                        content_type: content_type_for_path(&full_path),
                        cache_control: "public, max-age=3600",
                        body,
                    },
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

    if method == "HEAD" {
        resp.body.clear();
    }
    resp
}

fn serve_http_io<R: Read, W: Write>(
    stream_read: R,
    write_stream: &mut W,
    state: &Arc<Mutex<ViewerState>>,
) {
    let mut reader = BufReader::new(stream_read);

    loop {
        let mut req_line = String::new();
        match reader.read_line(&mut req_line) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        if req_line.len() > MAX_HEADER_BYTES {
            let _ = HttpResponse::error(414, "URI Too Long", "request line too large")
                .write_to(write_stream, false);
            break;
        }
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
        let mut total_bytes = req_line.len();
        let mut header_err = false;
        loop {
            let mut hline = String::new();
            match reader.read_line(&mut hline) {
                Ok(0) | Err(_) => {
                    header_err = true;
                    break;
                }
                Ok(n) => total_bytes += n,
            }
            if total_bytes > MAX_HEADER_BYTES {
                let _ = HttpResponse::error(
                    431,
                    "Request Header Fields Too Large",
                    "headers > 16KiB",
                )
                .write_to(write_stream, false);
                return;
            }
            let trimmed = hline.trim_end_matches(['\r', '\n']);
            if trimmed.is_empty() {
                break;
            }
            if let Some((k, v)) = trimmed.split_once(':') {
                headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
            }
        }
        if header_err {
            break;
        }

        let keep_alive = if version.eq_ignore_ascii_case("HTTP/1.1") {
            !headers
                .get("connection")
                .is_some_and(|c| c.to_ascii_lowercase().contains("close"))
        } else {
            headers
                .get("connection")
                .is_some_and(|c| c.to_ascii_lowercase().contains("keep-alive"))
        };

        let resp = handle_request(method, target, &headers, state);
        if resp.write_to(write_stream, keep_alive).is_err() || !keep_alive {
            break;
        }
    }
}

fn serve_connection(stream: TcpStream, state: Arc<Mutex<ViewerState>>) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_nodelay(true);

    let Ok(mut write_stream) = stream.try_clone() else {
        return;
    };
    serve_http_io(stream, &mut write_stream, &state);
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
}

impl ViewerServer {
    /// Loads replay (and optional diff replay) from disk and binds strictly to `127.0.0.1:<port>`.
    pub fn bind(cfg: ViewerConfig) -> Result<Self, ViewerError> {
        let primary = ReplayReader::open_any(&cfg.replay_path)?;
        let diff = match &cfg.diff_path {
            Some(p) => Some(ReplayReader::open_any(p)?),
            None => None,
        };
        Self::from_readers(
            primary,
            diff,
            cfg.port,
            cfg.assets_dir,
            Some(cfg.replay_path),
            cfg.diff_path,
        )
    }

    /// Binds strictly to `127.0.0.1:<port>` using already-opened [`ReplayReader`] instances.
    pub fn from_readers(
        mut primary: ReplayReader,
        mut diff: Option<ReplayReader>,
        port: u16,
        assets_dir: Option<PathBuf>,
        replay_path: Option<PathBuf>,
        diff_path: Option<PathBuf>,
    ) -> Result<Self, ViewerError> {
        let mut diff_opts = DiffOpts::default();
        if let Some(d) = diff.as_ref() {
            if primary.meta().is_live_trace != d.meta().is_live_trace {
                diff_opts.align_by_sim_t = true;
            }
        }
        let divergence_summary = if let Some(d) = diff.as_mut() {
            diff_replays(&mut primary, d, diff_opts.clone())
                .ok()
                .map(|r| DivergenceSummary::from(&r))
        } else {
            None
        };

        let bind_addr = SocketAddr::from(([127, 0, 0, 1], port));
        let listener = TcpListener::bind(bind_addr)?;
        let addr = listener.local_addr()?;

        let state = Arc::new(Mutex::new(ViewerState {
            primary,
            diff,
            replay_path,
            diff_path,
            assets_dir,
            divergence_summary,
            diff_opts,
        }));

        Ok(Self {
            listener,
            addr,
            state,
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    /// Executes one or more raw HTTP/1.1 requests through the exact server parser, security
    /// filters, router, and response serializer without requiring an OS loopback socket connect.
    pub fn dispatch_raw_http(&self, raw_request: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        serve_http_io(Cursor::new(raw_request), &mut out, &self.state);
        out
    }

    /// Runs the blocking HTTP accept loop on the current thread (used by `dst-viewer serve`).
    pub fn run_blocking(self) -> Result<(), ViewerError> {
        for incoming in self.listener.incoming() {
            match incoming {
                Ok(stream) => {
                    let st = Arc::clone(&self.state);
                    thread::spawn(move || serve_connection(stream, st));
                }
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
        let join = thread::spawn(move || {
            while !stop_bg.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let st = Arc::clone(&state);
                        thread::spawn(move || serve_connection(stream, st));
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
