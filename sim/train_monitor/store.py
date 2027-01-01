"""MLflow Tracking + Model Registry System of Record & live fleet store for dst-mcp."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import struct
import threading
import time
from typing import Any, Iterator, Mapping, Sequence
from urllib.parse import unquote, urlparse
import zlib

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from mlflow.entities import Metric, Param, RunStatus, RunTag
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from mlflow.utils.validation import _validate_metric_name

from . import ALLOWED_MODEL_ALIASES, MAX_ARTIFACT_BYTES, MAX_GIT_DIFF_BYTES
from .lineage import compute_anomalies, sha256_file

SCALAR_METRIC_KEYS = (
    "actor_lr", "critic_lr", "ent_verb_coef", "ent_move_coef", "ent_arg_coef",
    "actor_loss", "critic_loss", "aux_loss", "risk_loss",
    "approx_kl", "last_kl", "clip_frac",
    "ent_verb", "ent_move", "ent_arg",
    "risk_p_win", "risk_p_death_5s", "risk_exp_dmg_5s",
    "samples_per_second", "reward_sum", "episodes", "minibatches",
    "t_rollout", "t_update", "t_fwd", "t_step", "t_reset", "t_critic", "t_eval",
    "standoff",
)

RESERVED_TAG_PREFIXES = ("dst.", "mlflow.")
ALLOWED_HEARTBEAT_STATUSES = frozenset({"running", "finished", "failed", "stopped"})
_IMMUTABLE_CKPT_RE = re.compile(r"^(?:best-)?step-(\d+)-([0-9a-fA-F]{8,})\.pt$")
_REGISTERED_CKPT_RE = re.compile(r"^step-(\d+)-([0-9a-fA-F]{8,})\.pt$")


def _family_from_shard(shard: str | None) -> str:
    s = str(shard or "").strip().lower()
    if s in ("overworld", "ow"):
        return "ow"
    if s in ("caves", "cv"):
        return "cv"
    if s in ("ag", "guardian", "ancient_guardian"):
        return "ag"
    return "other"


def _extract_segment_scenarios(seg: Mapping[str, Any]) -> set[str]:
    names: set[str] = set()
    for key in ("pool_options", "eval_pool_options"):
        opts = seg.get(key)
        if not isinstance(opts, Mapping):
            continue
        for mix_key in ("scenario_mix", "lane_scenarios"):
            mix = opts.get(mix_key)
            if isinstance(mix, str):
                for part in mix.split(","):
                    cleaned = part.strip().lower()
                    if cleaned:
                        names.add(cleaned)
            elif isinstance(mix, Mapping):
                for k in mix.keys():
                    cleaned = str(k).strip().lower()
                    if cleaned:
                        names.add(cleaned)
            elif isinstance(mix, (list, tuple, set)):
                for item in mix:
                    if isinstance(item, str) and item.strip():
                        names.add(item.strip().lower())
    return names


def _non_guardian_family(shard: str | None, scenarios: set[str]) -> str:
    """Resolve non-Guardian family (`'ow'`, `'cv'`, or `'other'`) when non-AG scenarios exist.

    Never returns `'ag'` even when `shard` is `'ag'`/`'guardian'`/`'ancient_guardian'`.
    """
    other = {n for n in scenarios if n != "ancient_guardian"}
    has_cv = any(n.startswith("cv_") or n == "caves_survival" for n in other)
    has_ow = any(n.startswith("ow_") or n in ("overworld_survival", "spider_combat") for n in other)
    if has_ow and not has_cv:
        return "ow"
    if has_cv and not has_ow:
        return "cv"
    shard_fam = _family_from_shard(shard)
    if shard_fam in ("ow", "cv"):
        return shard_fam
    if has_cv or "ancient_guardian" in scenarios or shard_fam == "ag":
        return "cv"
    return "other"


def _classify_run_family(
    *,
    shard: str | None,
    experiment: str | None,
    segments: Sequence[Mapping[str, Any]],
    latest_eval: Mapping[str, Any] | None,
    latest_metric: Mapping[str, Any] | None,
    tags: Mapping[str, Any],
) -> tuple[str, bool]:
    """Derive authoritative `(run_family, is_guardian)` from recorded scenario/eval/shard metadata.

    `run_family` is one of `'ow'`, `'cv'`, `'ag'`, or `'other'`, and strictly enforces the
    invariant `is_guardian == (run_family == 'ag')`.
    `'ag'` is assigned ONLY when aggregated observed scenario evidence across segment
    `pool_options`/`eval_pool_options`, latest eval `tiers`/`episodes`, and latest metric
    `scenario_weights`/`ema` is non-empty and exclusively `'ancient_guardian'` (zero
    contradictory non-Guardian scenarios across any evidence source), OR when no scenario
    evidence has been recorded yet and explicit metadata (`dst.run_family`, `dst.family`,
    `shard`, or `experiment`) identifies a Guardian-only run.
    """
    observed: set[str] = set()
    for seg in segments:
        if isinstance(seg, Mapping):
            observed.update(_extract_segment_scenarios(seg))

    if isinstance(latest_eval, Mapping):
        tiers = latest_eval.get("tiers")
        if isinstance(tiers, Mapping):
            for k in tiers.keys():
                s = str(k).strip().lower()
                if s:
                    observed.add(s)
        episodes = latest_eval.get("episodes")
        if isinstance(episodes, list):
            for ep in episodes:
                if isinstance(ep, Mapping) and ep.get("scenario"):
                    s = str(ep["scenario"]).strip().lower()
                    if s:
                        observed.add(s)

    if isinstance(latest_metric, Mapping):
        for mk in ("scenario_weights", "ema"):
            obj = latest_metric.get(mk)
            if isinstance(obj, Mapping):
                for k in obj.keys():
                    s = str(k).strip().lower()
                    if s:
                        observed.add(s)

    if observed:
        if observed == {"ancient_guardian"}:
            return "ag", True
        return _non_guardian_family(shard, observed), False

    for tk in ("dst.run_family", "dst.family"):
        tv = str(tags.get(tk) or "").strip().lower()
        if tv in ("ag", "guardian", "ancient_guardian"):
            return "ag", True
        if tv in ("ow", "overworld"):
            return "ow", False
        if tv in ("cv", "caves"):
            return "cv", False
    shard_low = str(shard or "").strip().lower()
    if shard_low in ("ag", "guardian", "ancient_guardian"):
        return "ag", True
    exp_low = str(experiment or "").strip().lower()
    if exp_low in ("ag", "guardian", "ancient-guardian", "ancient_guardian"):
        return "ag", True
    fam = _family_from_shard(shard)
    return fam, (fam == "ag")


def _normalize_behavior_text(text: str | None) -> str | None:
    """Canonicalize behavior report text so trailing newline differences never cause digest conflicts."""
    if text is None:
        return None
    return str(text).rstrip("\r\n")


def _verify_immutable_ckpt_identity(
    safe_path: Path,
    actual_sha: str,
    *,
    expected_step: int | None = None,
) -> tuple[int, str]:
    """Parse an immutable/registered checkpoint filename and verify its encoded step and SHA-256 prefix."""
    m = _IMMUTABLE_CKPT_RE.match(safe_path.name)
    if m is None and len(safe_path.parts) == 3 and safe_path.parts[1] == "registered":
        m = _REGISTERED_CKPT_RE.match(safe_path.name)
    if m is None:
        raise ValueError(
            f"model registration requires an immutable best-step-<step>-<sha>.pt checkpoint, got {safe_path.as_posix()!r}"
        )
    parsed_step = int(m.group(1))
    parsed_hex = m.group(2).lower()
    if not actual_sha.lower().startswith(parsed_hex):
        raise ValueError(
            f"checkpoint digest mismatch for {safe_path.as_posix()!r}: expected prefix {parsed_hex}, got {actual_sha[:16]}"
        )
    if expected_step is not None and parsed_step != int(expected_step):
        raise ValueError(
            f"checkpoint step mismatch for {safe_path.as_posix()!r}: encoded step {parsed_step} != eval step {expected_step}"
        )
    return parsed_step, parsed_hex


def _safe_rel_path(rel_path: str) -> Path:
    """Validate strictly relative artifact path with no traversal or absolute roots."""
    if not rel_path or rel_path.startswith("/") or "\\" in rel_path or "\x00" in rel_path:
        raise ValueError(f"invalid relative artifact path: {rel_path!r}")
    p = Path(rel_path)
    if p.is_absolute() or any(part in ("", ".", "..") for part in p.parts):
        raise ValueError(f"unsafe relative artifact path: {rel_path!r}")
    return p


TELEMETRY_SUFFIXES = (".rl.jsonl.zst", ".rl.jsonl.gz", ".rl.jsonl")
_DSTRPL_MAGIC = b"DSTRPL01"
_DSTRPL_HEADER_SIZE = 64
_DSTRPL_MAX_META_BYTES = 32 * 1024 * 1024


def is_telemetry_filename(name: str) -> bool:
    return any(name.endswith(sfx) for sfx in TELEMETRY_SUFFIXES)


def _is_safe_sidecar_filename(name: str) -> bool:
    if not name or "/" in name or "\\" in name or ":" in name or ".." in name or name in (".", ".."):
        return False
    return Path(name).name == name and is_telemetry_filename(name)


def telemetry_suffix_of(path: Path | str) -> str:
    name = path.name if isinstance(path, Path) else str(path)
    for sfx in TELEMETRY_SUFFIXES:
        if name.endswith(sfx):
            return sfx
    raise ValueError(f"not a telemetry sidecar filename: {name!r}")


def read_dstreplay_telemetry_sidecar(replay_path: Path) -> str | None:
    """Safely extract `meta.telemetry_sidecar` from a canonical `DSTRPL01` v2 header without external deps."""
    try:
        with replay_path.open("rb") as f:
            hdr = f.read(_DSTRPL_HEADER_SIZE)
            if len(hdr) < _DSTRPL_HEADER_SIZE or hdr[:8] != _DSTRPL_MAGIC:
                return None
            version = struct.unpack_from("<H", hdr, 8)[0]
            if version != 2:
                return None
            meta_offset = struct.unpack_from("<Q", hdr, 56)[0]
            f.seek(0, os.SEEK_END)
            file_len = f.tell()
            if meta_offset < _DSTRPL_HEADER_SIZE or meta_offset + 8 > file_len:
                return None
            f.seek(meta_offset)
            meta_len, meta_crc = struct.unpack("<II", f.read(8))
            if meta_len == 0 or meta_len > _DSTRPL_MAX_META_BYTES or meta_offset + 8 + meta_len > file_len:
                return None
            meta_bytes = f.read(meta_len)
            if len(meta_bytes) != meta_len or (zlib.crc32(meta_bytes) & 0xFFFFFFFF) != meta_crc:
                return None
        meta = json.loads(meta_bytes.decode("utf-8"))
        if not isinstance(meta, dict):
            return None
        sidecar = meta.get("telemetry_sidecar")
        if isinstance(sidecar, str) and _is_safe_sidecar_filename(sidecar):
            return sidecar
    except (OSError, ValueError, struct.error, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return None


def find_telemetry_sidecar(replay_path: Path) -> Path | None:
    """Return the highest-priority existing telemetry sidecar beside a `.dstreplay` file.

    Honors a validated `meta.telemetry_sidecar` (including content-hashed `<stem>.<hash8>.rl.jsonl.zst`
    emitted by `dst-viewer convert`) before falling back to `<stem>.rl.jsonl[.zst|.gz]`.
    """
    meta_sidecar = read_dstreplay_telemetry_sidecar(replay_path)
    if meta_sidecar is not None:
        cand = replay_path.parent / meta_sidecar
        if not cand.is_symlink() and cand.is_file():
            return cand
    for sfx in TELEMETRY_SUFFIXES:
        cand = replay_path.with_suffix(sfx)
        if not cand.is_symlink() and cand.is_file():
            return cand
    return None


def _validate_upload_artifact_path(rel_path: str, *, allow_hub_namespaces: bool = False) -> Path:
    """Allow caller artifact uploads ONLY inside checkpoints/*.pt or replays/**.{dstreplay,rl.jsonl[.zst|.gz]}.

    Hub-owned namespaces (`checkpoints/registered/*` and `replays/_generated/*`) are blocked for remote uploads.
    """
    p = _safe_rel_path(rel_path)
    if len(p.parts) < 2:
        raise ValueError(f"artifact path must be inside checkpoints/ or replays/: {rel_path!r}")
    top = p.parts[0]
    if top == "checkpoints":
        if allow_hub_namespaces and len(p.parts) == 3 and p.parts[1] == "registered" and p.suffix == ".pt":
            return p
        if len(p.parts) != 2 or p.suffix != ".pt":
            raise ValueError(f"checkpoint uploads must be checkpoints/<name>.pt: {rel_path!r}")
        return p
    if top == "replays":
        if not allow_hub_namespaces and p.parts[1] == "_generated":
            raise ValueError(f"replays/_generated/ is reserved for hub-owned replay workers: {rel_path!r}")
        if p.name.endswith(".dstreplay") or is_telemetry_filename(p.name):
            return p
        raise ValueError(f"replay uploads must end with .dstreplay or .rl.jsonl[.zst|.gz]: {rel_path!r}")
    raise ValueError(f"unsupported upload namespace {top!r} (allowed: checkpoints, replays)")


def _artifact_dir_from_uri(uri: str) -> Path:
    parsed = urlparse(uri)
    if parsed.scheme == "file":
        return Path(unquote(parsed.path))
    return Path(uri)


def _sanitize_mlflow_metric_name(name: str) -> str:
    return "".join(ch if (ch.isalnum() or ch in ("_", "-", ".", "/", " ")) else "_" for ch in name)


def _sanitize_model_name(name: str) -> str:
    return "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in name)


def _is_finite_number(v: Any) -> bool:
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return False
    try:
        return math.isfinite(float(v))
    except (OverflowError, TypeError, ValueError):
        return False


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _append_jsonl(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _canonical_event_id(payload: Mapping[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:20]


class MonitorStore:
    """Thread-safe MLflow + O(1) indexed store for training campaigns, evals, models, and replays."""

    def __init__(self, root_dir: str | Path):
        self.root = Path(root_dir).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "mlflow.db"
        self.artifacts_root = self.root / "artifacts"
        self.artifacts_root.mkdir(parents=True, exist_ok=True)
        self._trusted_dirs_path = self.root / "trusted_local_dirs.json"
        self.tracking_uri = f"sqlite:///{self.db_path}"
        self.client = MlflowClient(tracking_uri=self.tracking_uri, registry_uri=self.tracking_uri)
        self._enable_wal()
        self._lock = threading.RLock()
        self._heartbeats: dict[str, dict[str, Any]] = {}
        self._run_states: dict[str, dict[str, Any]] = {}
        self._trusted_local_dirs: dict[str, str] = self._load_trusted_dirs()
        self._run_key_index: dict[tuple[str, str], str] = {}
        self._metric_steps: dict[str, set[int]] = {}
        self._latest_metric: dict[str, dict[str, Any]] = {}
        self._subscribers: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = set()
        self._hydrate_indexes()

    def _iter_experiments(self) -> Iterator[Any]:
        token: str | None = None
        while True:
            page = self.client.search_experiments(max_results=500, page_token=token)
            for exp in page:
                yield exp
            token = getattr(page, "token", None)
            if not token:
                break

    def _iter_runs(self, exp_id: str, **kwargs: Any) -> Iterator[Any]:
        token: str | None = None
        while True:
            page = self.client.search_runs([exp_id], max_results=500, page_token=token, **kwargs)
            for run in page:
                yield run
            token = getattr(page, "token", None)
            if not token:
                break

    def _iter_model_versions(self, filter_string: str) -> Iterator[Any]:
        token: str | None = None
        while True:
            page = self.client.search_model_versions(filter_string, max_results=200, page_token=token)
            for mv in page:
                yield mv
            token = getattr(page, "token", None)
            if not token:
                break

    def _load_run_state_locked(self, run_id: str, art: Path) -> dict[str, Any]:
        st = self._run_states.get(run_id)
        if st is not None:
            return st
        p = art / "monitor" / "run_state.json"
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    st = {
                        "active_segment_id": data.get("active_segment_id"),
                        "terminated_segments": list(data.get("terminated_segments") or []),
                        "superseded_segments": list(data.get("superseded_segments") or []),
                    }
                    self._run_states[run_id] = st
                    return st
            except (OSError, json.JSONDecodeError):
                pass
        st = {"active_segment_id": None, "terminated_segments": [], "superseded_segments": []}
        self._run_states[run_id] = st
        return st

    def _save_run_state_locked(self, run_id: str, art: Path, state: dict[str, Any]) -> None:
        self._run_states[run_id] = state
        _atomic_write_text(art / "monitor" / "run_state.json", json.dumps(state, sort_keys=True) + "\n")

    def _reactivate_mlflow_run_locked(self, run_id: str) -> None:
        run = self.client.get_run(run_id)
        if run.info.status != "RUNNING":
            self.client._tracking_client.store.update_run_info(
                run_id,
                run_status=RunStatus.RUNNING,
                end_time=None,
                run_name=None,
            )

    def _enable_wal(self) -> None:
        try:
            self.client.search_experiments(max_results=1)
        except Exception:
            pass
        if self.db_path.is_file():
            with sqlite3.connect(str(self.db_path)) as conn:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")

    def _load_trusted_dirs(self) -> dict[str, str]:
        if not self._trusted_dirs_path.is_file():
            return {}
        try:
            data = json.loads(self._trusted_dirs_path.read_text(encoding="utf-8"))
            return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def set_trusted_local_dir(self, run_id: str, local_dir: Path) -> None:
        """Record a hub-authorized local checkpoint directory (never writable via remote tags)."""
        resolved = str(Path(local_dir).expanduser().resolve())
        with self._lock:
            self._trusted_local_dirs[run_id] = resolved
            _atomic_write_text(self._trusted_dirs_path, json.dumps(self._trusted_local_dirs, indent=2) + "\n")

    def _contained_artifact_dir(self, uri: str) -> Path:
        art = _artifact_dir_from_uri(uri).resolve()
        if art != self.artifacts_root and self.artifacts_root not in art.parents:
            raise ValueError(f"run artifact directory escapes configured root: {art}")
        return art

    def _hydrate_indexes(self) -> None:
        for exp in self._iter_experiments():
            for run in self._iter_runs(exp.experiment_id):
                rid = run.info.run_id
                rkey = run.data.tags.get("dst.run_key")
                if rkey:
                    self._run_key_index[(exp.experiment_id, rkey)] = rid
                try:
                    art = self._contained_artifact_dir(run.info.artifact_uri)
                except ValueError:
                    continue
                hb_file = art / "monitor" / "heartbeat.json"
                if hb_file.is_file():
                    try:
                        self._heartbeats[rid] = json.loads(hb_file.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        pass
                lm_file = art / "monitor" / "latest_metric.json"
                if lm_file.is_file():
                    try:
                        self._latest_metric[rid] = json.loads(lm_file.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        pass
                self._load_run_state_locked(rid, art)

    def _ensure_step_index_locked(self, run_id: str, art: Path) -> set[int]:
        steps = self._metric_steps.get(run_id)
        if steps is not None:
            return steps
        rows = _read_jsonl(art / "monitor" / "metrics_cache.jsonl")
        steps = {int(r["steps"]) for r in rows if isinstance(r.get("steps"), (int, float))}
        self._metric_steps[run_id] = steps
        if rows:
            best_row = max(rows, key=lambda r: int(r.get("steps", 0)))
            cur = self._latest_metric.get(run_id)
            if cur is None or int(best_row.get("steps", 0)) > int(cur.get("steps", 0)):
                self._latest_metric[run_id] = best_row
        return steps

    def subscribe(self, loop: asyncio.AbstractEventLoop) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=256)
        with self._lock:
            self._subscribers.add((loop, q))
        return q

    def unsubscribe(self, loop: asyncio.AbstractEventLoop, q: asyncio.Queue) -> None:
        with self._lock:
            self._subscribers.discard((loop, q))

    def publish_event(self, event_type: str, data: Mapping[str, Any]) -> None:
        payload = {"type": event_type, "ts": time.time(), "data": dict(data)}
        with self._lock:
            subs = list(self._subscribers)
        for loop, q in subs:
            if loop.is_closed():
                continue

            def _put(queue=q, item=payload):
                if queue.full():
                    try:
                        queue.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    queue.put_nowait(item)
                except asyncio.QueueFull:
                    pass

            try:
                loop.call_soon_threadsafe(_put)
            except RuntimeError:
                pass

    def get_or_create_experiment(self, name: str) -> str:
        exp_name = (name or "default").strip() or "default"
        if len(exp_name) > 128 or "\x00" in exp_name:
            raise ValueError(f"invalid experiment name: {name!r}")
        with self._lock:
            existing = self.client.get_experiment_by_name(exp_name)
            if existing is not None:
                # Enforce containment even for pre-existing experiments.
                self._contained_artifact_dir(existing.artifact_location)
                return existing.experiment_id
            # Opaque single-component directory prevents any path traversal from experiment names.
            opaque = "exp_" + hashlib.sha256(exp_name.encode("utf-8")).hexdigest()[:16]
            exp_art = (self.artifacts_root / opaque).resolve()
            exp_art.mkdir(parents=True, exist_ok=True)
            return self.client.create_experiment(exp_name, artifact_location=exp_art.as_uri())

    def upsert_run(
        self,
        *,
        experiment: str,
        run_key: str,
        run_name: str | None = None,
        shard: str | None = None,
        stage: str | None = None,
        params: Mapping[str, Any] | None = None,
        tags: Mapping[str, Any] | None = None,
        allow_reserved_tags: bool = False,
    ) -> dict[str, Any]:
        """Idempotently find or create one continuous MLflow run per (experiment, run_key)."""
        if not run_key or not run_key.strip() or len(run_key.strip()) > 160 or "\x00" in run_key:
            raise ValueError("run_key must be 1..=160 printable characters")
        run_key = run_key.strip()
        with self._lock:
            exp_id = self.get_or_create_experiment(experiment)
            # Lossless exact-identity lookup with full pagination (never treats transient MLflow error as missing).
            existing_id = self._run_key_index.get((exp_id, run_key))
            run = None
            if existing_id:
                try:
                    cand = self.client.get_run(existing_id)
                    if cand.data.tags.get("dst.run_key") == run_key:
                        run = cand
                except MlflowException as exc:
                    if getattr(exc, "error_code", None) != "RESOURCE_DOES_NOT_EXIST":
                        raise
            if run is None:
                for cand in self._iter_runs(exp_id):
                    if cand.data.tags.get("dst.run_key") == run_key:
                        run = cand
                        self._run_key_index[(exp_id, run_key)] = cand.info.run_id
                        break

            if run is not None:
                run_id = run.info.run_id
                created = False
            else:
                init_tags = {"dst.run_key": run_key}
                if shard:
                    init_tags["dst.shard"] = str(shard)
                if stage:
                    init_tags["dst.stage"] = str(stage)
                run = self.client.create_run(exp_id, run_name=run_name or run_key, tags=init_tags)
                run_id = run.info.run_id
                self._run_key_index[(exp_id, run_key)] = run_id
                created = True

            existing_params = set(run.data.params.keys())
            new_params: list[Param] = []
            for k, v in (params or {}).items():
                if v is None or k in existing_params:
                    continue
                sval = json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else str(v)
                if len(sval) > 500:
                    sval = sval[:497] + "..."
                new_params.append(Param(str(k)[:250], sval))

            tag_objs: list[RunTag] = []
            if shard:
                tag_objs.append(RunTag("dst.shard", str(shard)))
            if stage:
                tag_objs.append(RunTag("dst.stage", str(stage)))
            for k, v in (tags or {}).items():
                if v is None:
                    continue
                sk = str(k)
                # Prevent remote callers from overwriting reserved campaign/trust tags.
                if not allow_reserved_tags and sk.startswith(RESERVED_TAG_PREFIXES):
                    continue
                sval = json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else str(v)
                tag_objs.append(RunTag(sk[:250], sval[:4990]))

            if new_params or tag_objs:
                self.client.log_batch(run_id, params=new_params, tags=tag_objs)

            art_dir = self._contained_artifact_dir(run.info.artifact_uri)
            (art_dir / "monitor").mkdir(parents=True, exist_ok=True)
            res = {"run_id": run_id, "experiment_id": exp_id, "run_key": run_key, "created": created}
        self.publish_event("run_upserted", res)
        return res

    def run_artifact_dir(self, run_id: str) -> Path:
        run = self.client.get_run(run_id)
        art = self._contained_artifact_dir(run.info.artifact_uri)
        art.mkdir(parents=True, exist_ok=True)
        return art

    def record_segment(
        self,
        run_id: str,
        segment: Mapping[str, Any],
        *,
        git_diff: str | None = None,
    ) -> dict[str, Any]:
        """Idempotently append an immutable revision segment (deduplicated by segment_id)."""
        with self._lock:
            art = self.run_artifact_dir(run_id)
            seg_path = art / "monitor" / "revision_segments.jsonl"
            existing = _read_jsonl(seg_path)
            record = dict(segment)
            record.pop("git_diff", None)
            seg_id = str(record.get("segment_id") or _canonical_event_id({
                "start_step": record.get("start_step", 0),
                "start_update": record.get("start_update", 0),
                "git_sha": record.get("git_sha"),
                "hostname": record.get("hostname"),
                "host_type": record.get("host_type"),
                "luajit_mode": record.get("luajit_mode"),
                "provenance": record.get("provenance"),
                "note": record.get("note"),
            }))
            for i, prev in enumerate(existing):
                if prev.get("segment_id") == seg_id:
                    # F-038: Enrich previously missing dataset provenance on repeat backfill; reject conflicts.
                    incoming_digests = record.get("dataset_digests") or {}
                    prev_digests = dict(prev.get("dataset_digests") or {})
                    enriched_keys: dict[str, Any] = {}
                    for dk, dv in incoming_digests.items():
                        if dv is None or dv == "":
                            continue
                        cur_v = prev_digests.get(dk)
                        if cur_v is not None and cur_v != "" and cur_v != dv:
                            raise ValueError(f"conflicting dataset provenance for {dk}: existing={cur_v!r} vs incoming={dv!r}")
                        if cur_v != dv:
                            prev_digests[dk] = dv
                            enriched_keys[dk] = dv
                    if enriched_keys:
                        updated_prev = dict(prev)
                        updated_prev["dataset_digests"] = prev_digests
                        existing[i] = updated_prev
                        # F-039: Derive each run-wide dataset tag from the newest segment that has a known value for that key.
                        tag_updates: list[RunTag] = []
                        for dk in ("train_bin_sha256", "val_bin_sha256", "scripts_zip_sha256", "dst_build", "obs_schema"):
                            if dk not in enriched_keys:
                                continue
                            newest_val = None
                            for seg_item in reversed(existing):
                                v = (seg_item.get("dataset_digests") or {}).get(dk)
                                if v is not None and v != "":
                                    newest_val = v
                                    break
                            if newest_val is not None:
                                tag_updates.append(RunTag(f"dst.data.{dk}", str(newest_val)))
                        if tag_updates:
                            self.client.log_batch(run_id, tags=tag_updates)
                        _atomic_write_text(seg_path, "".join(json.dumps(r, allow_nan=False) + "\n" for r in existing))
                        return updated_prev
                    return prev

            seg_idx = len(existing)
            record.setdefault("ts", time.time())
            record["segment_id"] = seg_id
            record["segment_idx"] = seg_idx

            if git_diff:
                raw_bytes = git_diff.encode("utf-8", errors="replace")
                if len(raw_bytes) > MAX_GIT_DIFF_BYTES:
                    git_diff = raw_bytes[:MAX_GIT_DIFF_BYTES].decode("utf-8", errors="ignore") + "\n... [truncated]\n"
                    record["git_diff_truncated"] = True
                diff_rel = f"monitor/segment_{seg_idx:03d}.diff"
                _atomic_write_text(art / diff_rel, git_diff)
                record["git_diff_artifact"] = diff_rel

            tags = [
                RunTag("dst.segment_count", str(seg_idx + 1)),
                RunTag("dst.latest_segment_step", str(record.get("start_step", 0))),
            ]
            if record.get("git_sha"):
                tags.append(RunTag("dst.latest_git_sha", str(record["git_sha"])))
                tags.append(RunTag("dst.latest_git_short_sha", str(record["git_sha"])[:7]))
                if seg_idx == 0:
                    tags.append(RunTag("mlflow.source.git.commit", str(record["git_sha"])))
            if record.get("host_type"):
                tags.append(RunTag("dst.host_type", str(record["host_type"])))
            if record.get("hostname"):
                tags.append(RunTag("dst.hostname", str(record["hostname"])))
            if record.get("parent_run_id"):
                tags.append(RunTag("dst.parent_run_id", str(record["parent_run_id"])))
            if record.get("parent_checkpoint_sha256"):
                tags.append(RunTag("dst.parent_checkpoint_sha256", str(record["parent_checkpoint_sha256"])))
            digests = record.get("dataset_digests") or {}
            for dk in ("train_bin_sha256", "val_bin_sha256", "scripts_zip_sha256", "dst_build", "obs_schema"):
                if digests.get(dk):
                    tags.append(RunTag(f"dst.data.{dk}", str(digests[dk])))
            # Commit MLflow tags BEFORE appending to durable segment log.
            self.client.log_batch(run_id, tags=tags)
            _append_jsonl(seg_path, record)
            # Legitimate live resume segment takes authoritative ownership, marks any prior active
            # segment superseded, reactivates a previously terminated MLflow run, and reconciles heartbeat status.
            if record.get("provenance", "live") != "backfilled":
                rstate = self._load_run_state_locked(run_id, art)
                if seg_id not in rstate["terminated_segments"] and seg_id not in rstate["superseded_segments"]:
                    prev_active = rstate.get("active_segment_id")
                    if prev_active and prev_active != seg_id and prev_active not in rstate["superseded_segments"]:
                        rstate["superseded_segments"].append(prev_active)
                    rstate["active_segment_id"] = seg_id
                    self._save_run_state_locked(run_id, art, rstate)
                    self._reactivate_mlflow_run_locked(run_id)
                    prev_hb = self._heartbeats.get(run_id)
                    if prev_hb and prev_hb.get("status") in ("finished", "failed", "stopped"):
                        resumed_hb = {
                            **prev_hb,
                            "ts": time.time(),
                            "status": "running",
                            "segment_id": seg_id,
                            "hostname": record.get("hostname") or prev_hb.get("hostname", ""),
                            "host_type": record.get("host_type") or prev_hb.get("host_type", "unknown"),
                        }
                        self._heartbeats[run_id] = resumed_hb
                        _atomic_write_text(art / "monitor" / "heartbeat.json", json.dumps(resumed_hb, allow_nan=False) + "\n")

        self.publish_event("segment", {"run_id": run_id, "segment": record})
        return record

    def _validate_metric_row(self, raw: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(raw, Mapping):
            raise ValueError("metric row must be an object")
        row = dict(raw)
        steps_val = row.get("steps")
        if (
            isinstance(steps_val, bool)
            or not isinstance(steps_val, (int, float))
            or not math.isfinite(steps_val)
            or steps_val < 0
            or (isinstance(steps_val, float) and not steps_val.is_integer())
        ):
            raise ValueError(f"metric row requires non-negative integer steps, got {steps_val!r}")
        row["steps"] = int(steps_val)
        if "update" in row:
            upd_val = row["update"]
            if (
                upd_val is None
                or isinstance(upd_val, bool)
                or not isinstance(upd_val, (int, float))
                or not math.isfinite(upd_val)
                or upd_val < 0
                or (isinstance(upd_val, float) and not upd_val.is_integer())
            ):
                raise ValueError(f"metric row update must be a non-negative integer, got {upd_val!r}")
            row["update"] = int(upd_val)
        for vkey in ("spammed_verbs", "buried_verbs"):
            v = row.get(vkey)
            if v is not None:
                if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
                    raise ValueError(f"metric row {vkey} must be a list of strings")
        return row

    def record_metrics(self, run_id: str, rows: list[Mapping[str, Any]]) -> int:
        """Validate and record update metrics into MLflow FIRST; keep durable latest progress monotonic by step."""
        if not rows:
            return 0
        validated = [self._validate_metric_row(r) for r in rows]
        with self._lock:
            art = self.run_artifact_dir(run_id)
            committed_steps = self._ensure_step_index_locked(run_id, art)
            pending_rows: list[dict[str, Any]] = []
            seen_batch: set[int] = set()
            ml_metrics: list[Metric] = []

            for row in validated:
                step = int(row["steps"])
                if step in committed_steps or step in seen_batch:
                    continue
                seen_batch.add(step)
                ts_val = row.get("ts")
                ts_sec = float(ts_val) if _is_finite_number(ts_val) else time.time()
                ts_ms = int(ts_sec * 1000)
                row["ts"] = ts_sec
                pending_rows.append(row)

                for key in SCALAR_METRIC_KEYS:
                    val = row.get(key)
                    if _is_finite_number(val):
                        ml_metrics.append(Metric(key, float(val), ts_ms, step))
                if isinstance(row.get("early_stop"), bool):
                    ml_metrics.append(Metric("early_stop", 1.0 if row["early_stop"] else 0.0, ts_ms, step))
                # Validation scalars are logged authoritatively in record_eval (single source of truth).
                ema = row.get("ema")
                if isinstance(ema, Mapping):
                    for sname, sstats in ema.items():
                        if isinstance(sstats, Mapping) and _is_finite_number(sstats.get("win")):
                            ml_metrics.append(
                                Metric(_sanitize_mlflow_metric_name(f"ema_win/{sname}"),
                                       float(sstats["win"]), ts_ms, step)
                            )

            lm_file = art / "monitor" / "latest_metric.json"
            disk_latest: dict[str, Any] | None = None
            if lm_file.is_file():
                try:
                    disk_latest = json.loads(lm_file.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    disk_latest = None
            cur_latest = self._latest_metric.get(run_id) or disk_latest

            if not pending_rows:
                # F-034: Reconcile durable latest_metric.json on duplicate retry if a previous write failed.
                candidates = list(validated)
                if isinstance(cur_latest, dict) and isinstance(cur_latest.get("steps"), (int, float)):
                    candidates.append(cur_latest)
                highest = max(candidates, key=lambda r: int(r.get("steps", 0)))
                disk_step = int(disk_latest.get("steps", -1)) if isinstance(disk_latest, dict) and isinstance(disk_latest.get("steps"), (int, float)) else -1
                if int(highest["steps"]) > disk_step:
                    _atomic_write_text(lm_file, json.dumps(highest, allow_nan=False) + "\n")
                    self._latest_metric[run_id] = highest
                return 0

            # Determine the highest-step metric across existing + incoming rows so late/backfill batches never regress progress.
            candidates = list(pending_rows)
            if isinstance(cur_latest, dict) and isinstance(cur_latest.get("steps"), (int, float)):
                candidates.append(cur_latest)
            highest_row = max(candidates, key=lambda r: int(r.get("steps", 0)))

            # 1. Write all MLflow batches + highest-step summary tags FIRST so failures remain safely retryable.
            for idx in range(0, len(ml_metrics), 900):
                self.client.log_batch(run_id, metrics=ml_metrics[idx:idx + 900])

            tags = [RunTag("dst.latest_step", str(int(highest_row["steps"])))]
            if highest_row.get("update") is not None:
                tags.append(RunTag("dst.latest_update", str(int(highest_row["update"]))))
            if _is_finite_number(highest_row.get("samples_per_second")):
                tags.append(RunTag("dst.latest_sps", f"{float(highest_row['samples_per_second']):.1f}"))
            self.client.log_batch(run_id, tags=tags)

            # 2. Only AFTER MLflow accepts all writes, append to cache and advance committed_steps AND
            #    in-memory _latest_metric after EACH appended row so partial-batch failures cannot regress progress.
            cache_path = art / "monitor" / "metrics_cache.jsonl"
            for row in pending_rows:
                _append_jsonl(cache_path, row)
                committed_steps.add(int(row["steps"]))
                cur_m = self._latest_metric.get(run_id)
                if cur_m is None or int(row["steps"]) >= int(cur_m.get("steps", -1)):
                    self._latest_metric[run_id] = row
            self._latest_metric[run_id] = highest_row
            _atomic_write_text(lm_file, json.dumps(highest_row, allow_nan=False) + "\n")
            added = len(pending_rows)

        self.publish_event("metrics", {"run_id": run_id, "added": added, "latest": highest_row})
        return added

    def _pin_registered_checkpoint_locked(
        self,
        art: Path,
        *,
        step: int,
        src_rel: str,
        expected_sha: str,
    ) -> str:
        """Copy an immutable snapshot into hub-owned write-once checkpoints/registered/ for Model Registry."""
        safe_src = _validate_upload_artifact_path(src_rel, allow_hub_namespaces=True)
        _verify_immutable_ckpt_identity(safe_src, expected_sha, expected_step=step)
        src_abs = (art / safe_src).resolve()
        if art not in src_abs.parents or not src_abs.is_file():
            raise ValueError(f"checkpoint artifact missing: {src_rel!r}")
        reg_rel = f"checkpoints/registered/step-{int(step):09d}-{expected_sha[:16]}.pt"
        reg_abs = (art / reg_rel).resolve()
        if art not in reg_abs.parents:
            raise ValueError("registered checkpoint escapes artifact root")
        reg_abs.parent.mkdir(parents=True, exist_ok=True)
        if reg_abs.is_file():
            if sha256_file(reg_abs, use_cache=False) != expected_sha:
                raise ValueError(f"conflicting bytes at registered checkpoint {reg_rel!r}")
            return reg_rel
        tmp = reg_abs.with_suffix(".pt.tmp")
        shutil.copy2(src_abs, tmp)
        if sha256_file(tmp, use_cache=False) != expected_sha:
            tmp.unlink(missing_ok=True)
            raise ValueError(f"checkpoint bytes changed during registration copy: {src_rel!r}")
        tmp.replace(reg_abs)
        return reg_rel

    def _validate_eval_report(self, report: Any) -> dict[str, Any]:
        """Validate evaluation report structure, scalar types, MLflow metric names & finite JSON BEFORE persistence."""
        if not isinstance(report, Mapping):
            raise ValueError("evaluation report must be a JSON object")
        for obj_key in ("overall", "tiers", "standoff"):
            val = report.get(obj_key)
            if val is not None and not isinstance(val, Mapping):
                raise ValueError(f"evaluation report {obj_key!r} must be an object")
        ov = report.get("overall")
        if isinstance(ov, Mapping):
            for num_k in (
                "win_rate", "avg_return", "death_rate", "avg_dmg_taken",
                "avg_hits_taken", "avg_steps", "action_ok_rate",
                "nonfinite_observations", "illegal_action_attempts",
            ):
                if num_k in ov and not _is_finite_number(ov[num_k]):
                    raise ValueError(f"evaluation report overall.{num_k} must be a finite number, got {ov[num_k]!r}")
        tiers = report.get("tiers")
        if isinstance(tiers, Mapping):
            for tname, tval in tiers.items():
                if not isinstance(tname, str) or not tname.strip() or not isinstance(tval, Mapping):
                    raise ValueError(f"evaluation report tier {tname!r} must be a non-empty name mapping to an object")
                for prefix in ("tier_win/", "tier_hits/"):
                    mname = _sanitize_mlflow_metric_name(f"{prefix}{tname}")
                    if len(mname) > 250:
                        raise ValueError(f"evaluation report tier metric name exceeds 250 chars: {tname!r}")
                    try:
                        _validate_metric_name(mname)
                    except MlflowException as exc:
                        raise ValueError(f"invalid MLflow metric name derived from tier {tname!r}: {exc}") from exc
                for tnum_k in ("win_rate", "avg_hits_taken", "avg_dmg_taken", "avg_return"):
                    if tnum_k in tval and not _is_finite_number(tval[tnum_k]):
                        raise ValueError(f"evaluation report tier {tname!r}.{tnum_k} must be a finite number")
        st = report.get("standoff")
        if isinstance(st, Mapping):
            for sk in ("passed", "total"):
                if sk in st and not _is_finite_number(st[sk]):
                    raise ValueError(f"evaluation report standoff.{sk} must be a finite number")
        for list_key in ("buried_verbs", "spammed_verbs"):
            val = report.get(list_key)
            if val is not None and (not isinstance(val, list) or not all(isinstance(x, str) for x in val)):
                raise ValueError(f"evaluation report {list_key!r} must be a list of strings")
        try:
            json.dumps(report, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"evaluation report is not strict finite JSON: {exc}") from exc
        return dict(report)

    def record_eval(
        self,
        run_id: str,
        *,
        step: int,
        update: int | None,
        report: Mapping[str, Any],
        behavior_text: str | None = None,
        is_best: bool = False,
        checkpoint_relpath: str | None = None,
        register_model: bool = True,
    ) -> dict[str, Any]:
        """Idempotently persist eval report + single-path validation metrics + immutable Model Version."""
        step = int(step)
        if step < 0:
            raise ValueError("eval step must be non-negative")
        # F-040: Validate full report structure BEFORE touching disk, meta.json, or MLflow!
        report = self._validate_eval_report(report)
        with self._lock:
            run = self.client.get_run(run_id)
            art = self._contained_artifact_dir(run.info.artifact_uri)
            idx_path = art / "monitor" / "evals_index.jsonl"
            existing_rows = _read_jsonl(idx_path)
            prev = next((r for r in existing_rows if int(r.get("step", -1)) == step), None)

            verified_ckpt_rel: str | None = None
            verified_ckpt_sha: str | None = None
            if checkpoint_relpath:
                safe_ckpt = _validate_upload_artifact_path(checkpoint_relpath, allow_hub_namespaces=True)
                if safe_ckpt.parts[0] != "checkpoints":
                    raise ValueError(f"checkpoint_relpath must be inside checkpoints/: {checkpoint_relpath!r}")
                ckpt_abs = (art / safe_ckpt).resolve()
                if art not in ckpt_abs.parents or not ckpt_abs.is_file():
                    raise ValueError(f"checkpoint artifact does not exist: {checkpoint_relpath!r}")
                verified_ckpt_rel = safe_ckpt.as_posix()
                verified_ckpt_sha = sha256_file(ckpt_abs, use_cache=False)
                if not verified_ckpt_sha:
                    raise ValueError(f"cannot hash checkpoint artifact: {checkpoint_relpath!r}")
                # F-037: Validate immutable digest-matching & step-matching checkpoint identity UNCONDITIONALLY!
                _verify_immutable_ckpt_identity(safe_ckpt, verified_ckpt_sha, expected_step=step)

            norm_behavior = _normalize_behavior_text(behavior_text)
            # Canonical digest covers the COMPLETE immutable evaluation content with canonical behavior_text.
            report_digest = _canonical_event_id({
                "step": step,
                "update": update,
                "report": report,
                "behavior_text": norm_behavior,
                "is_best": bool(is_best),
            })

            # Preserve existing verified checkpoint/model bindings when a repeat import supplies no replacement.
            eff_ckpt_rel = verified_ckpt_rel
            eff_ckpt_sha = verified_ckpt_sha
            existing_mv = None
            if prev is not None:
                prev_r_digest = prev.get("report_digest") or prev.get("eval_digest")
                if prev_r_digest != report_digest:
                    raise ValueError(f"conflicting evaluation report already recorded for step {step}")
                if eff_ckpt_rel is None and prev.get("checkpoint_relpath"):
                    eff_ckpt_rel = prev.get("checkpoint_relpath")
                    eff_ckpt_sha = prev.get("checkpoint_sha256")
                    existing_mv = prev.get("model_version")
                elif eff_ckpt_sha and prev.get("checkpoint_sha256") and eff_ckpt_sha != prev.get("checkpoint_sha256"):
                    raise ValueError(f"conflicting checkpoint SHA already bound for step {step}")
                else:
                    existing_mv = prev.get("model_version")
                    if eff_ckpt_sha and eff_ckpt_sha == prev.get("checkpoint_sha256") and prev.get("checkpoint_relpath"):
                        eff_ckpt_rel = prev.get("checkpoint_relpath")

            eval_dir = art / "evals" / f"eval-{step:09d}"
            eval_dir.mkdir(parents=True, exist_ok=True)
            meta_path = eval_dir / "meta.json"
            meta: dict[str, Any] = {}
            if meta_path.is_file():
                # F-012 / F-032: Never swallow OSError or corrupt JSON on existing meta.json; enforce persisted report_digest immediately!
                raw_meta = meta_path.read_text(encoding="utf-8")
                try:
                    parsed_meta = json.loads(raw_meta)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"corrupt evaluation metadata at {meta_path.name}: {exc}") from exc
                if not isinstance(parsed_meta, dict) or not parsed_meta.get("report_digest"):
                    raise ValueError(f"invalid evaluation metadata structure at {meta_path.name}")
                if parsed_meta["report_digest"] != report_digest:
                    raise ValueError(f"conflicting evaluation report already persisted for step {step}")
                meta = parsed_meta

            # Deduplicate only when report, checkpoint binding, metrics, AND requested registration are all satisfied.
            needs_registration = bool(is_best and register_model and eff_ckpt_rel and eff_ckpt_sha and existing_mv is None)
            if (
                prev is not None
                and meta.get("report_digest") == report_digest
                and meta.get("metrics_logged") is True
                and not needs_registration
                and prev.get("checkpoint_sha256") == eff_ckpt_sha
            ):
                return {"run_id": run_id, "eval": prev, "model_version": existing_mv, "deduplicated": True}

            ts_ms = int(meta.get("ts_ms") or int(time.time() * 1000))
            if not meta:
                _atomic_write_text(eval_dir / "report.json", json.dumps(report, indent=2, allow_nan=False) + "\n")
                if norm_behavior is not None:
                    _atomic_write_text(eval_dir / "behavior.txt", norm_behavior + "\n")
                meta = {"report_digest": report_digest, "ts_ms": ts_ms, "metrics_logged": False}
                _atomic_write_text(meta_path, json.dumps(meta, sort_keys=True) + "\n")

            tiers = report.get("tiers") or {}
            tier_total = len(tiers)
            tier_passed = sum(1 for t in tiers.values() if isinstance(t, Mapping) and t.get("passed"))
            ov = report.get("overall") or {}

            if not meta.get("metrics_logged"):
                ml_metrics: list[Metric] = [
                    Metric("val/tier_passed", float(tier_passed), ts_ms, step),
                    Metric("val/tier_total", float(tier_total), ts_ms, step),
                ]
                for vk in ("win_rate", "avg_return", "death_rate", "avg_dmg_taken",
                           "avg_hits_taken", "avg_steps", "action_ok_rate"):
                    if _is_finite_number(ov.get(vk)):
                        ml_metrics.append(Metric(f"val/{vk}", float(ov[vk]), ts_ms, step))
                for sname, st in tiers.items():
                    if isinstance(st, Mapping):
                        if _is_finite_number(st.get("win_rate")):
                            ml_metrics.append(Metric(_sanitize_mlflow_metric_name(f"tier_win/{sname}"),
                                                     float(st["win_rate"]), ts_ms, step))
                        if _is_finite_number(st.get("avg_hits_taken")):
                            ml_metrics.append(Metric(_sanitize_mlflow_metric_name(f"tier_hits/{sname}"),
                                                     float(st["avg_hits_taken"]), ts_ms, step))
                for idx in range(0, len(ml_metrics), 900):
                    self.client.log_batch(run_id, metrics=ml_metrics[idx:idx + 900])
                meta["metrics_logged"] = True
                _atomic_write_text(meta_path, json.dumps(meta, sort_keys=True) + "\n")

            entry = {
                "step": step,
                "update": update,
                "ts": ts_ms / 1000.0,
                "report_digest": report_digest,
                "eval_digest": _canonical_event_id({
                    "report_digest": report_digest,
                    "checkpoint_sha256": eff_ckpt_sha,
                }),
                "is_best": bool(is_best),
                "passed": bool(report.get("passed")),
                "tier_passed": tier_passed,
                "tier_total": tier_total,
                "overall": dict(ov),
                "buried_verbs": list(report.get("buried_verbs") or []),
                "spammed_verbs": list(report.get("spammed_verbs") or []),
                "standoff": (report.get("standoff") or {}).get("passed"),
                "checkpoint_relpath": eff_ckpt_rel,
                "checkpoint_sha256": eff_ckpt_sha,
            }
            if existing_mv is not None:
                entry["model_version"] = existing_mv

            model_version_info = existing_mv
            if needs_registration and eff_ckpt_rel and eff_ckpt_sha:
                reg_ckpt_rel = self._pin_registered_checkpoint_locked(
                    art, step=step, src_rel=eff_ckpt_rel, expected_sha=eff_ckpt_sha
                )
                model_version_info = self._register_best_version_idempotent(
                    run,
                    step=step,
                    update=update,
                    entry=entry,
                    checkpoint_relpath=reg_ckpt_rel,
                    checkpoint_sha256=eff_ckpt_sha,
                )
                entry["checkpoint_relpath"] = reg_ckpt_rel
                entry["model_version"] = model_version_info
                tags = [
                    RunTag("dst.best_step", str(step)),
                    RunTag("dst.best_win_rate", f"{float(ov.get('win_rate', 0.0)):.4f}"),
                    RunTag("dst.best_avg_hits", f"{float(ov.get('avg_hits_taken', 0.0)):.2f}"),
                    RunTag("dst.best_tier_pass", f"{tier_passed}/{tier_total}"),
                    RunTag("dst.best_model_name", model_version_info["model_name"]),
                    RunTag("dst.best_model_version", str(model_version_info["version"])),
                ]
                self.client.log_batch(run_id, tags=tags)

            updated = [r for r in existing_rows if int(r.get("step", -1)) != step]
            updated.append(entry)
            updated.sort(key=lambda r: int(r.get("step", 0)))
            _atomic_write_text(idx_path, "".join(json.dumps(r, allow_nan=False) + "\n" for r in updated))

        payload = {"run_id": run_id, "eval": entry, "model_version": model_version_info}
        self.publish_event("eval", payload)
        return payload

    def _register_best_version_idempotent(
        self,
        run: Any,
        *,
        step: int,
        update: int | None,
        entry: Mapping[str, Any],
        checkpoint_relpath: str,
        checkpoint_sha256: str,
    ) -> dict[str, Any]:
        tags = run.data.tags
        shard = tags.get("dst.shard") or "overworld"
        stage = tags.get("dst.stage") or "full"
        model_name = _sanitize_model_name(f"dst-{shard}-{stage}")
        try:
            self.client.get_registered_model(model_name)
        except MlflowException:
            self.client.create_registered_model(model_name)

        # Deduplicate against ALL existing versions (paginated) for (run_id, step, checkpoint_sha256).
        for prev in self._iter_model_versions(f"name='{model_name}'"):
            ptags = prev.tags or {}
            if (
                prev.run_id == run.info.run_id
                and ptags.get("dst.step") == str(step)
                and ptags.get("dst.checkpoint_sha256") == checkpoint_sha256
            ):
                return {"model_name": model_name, "version": str(prev.version), "source": prev.source, "tags": dict(ptags)}

        art_uri = run.info.artifact_uri.rstrip("/")
        source = f"{art_uri}/{checkpoint_relpath}"
        ov = entry.get("overall") or {}
        mv_tags = {
            "dst.run_key": tags.get("dst.run_key", run.info.run_name or run.info.run_id),
            "dst.step": str(step),
            "dst.update": str(update if update is not None else ""),
            "dst.win_rate": f"{float(ov.get('win_rate', 0.0)):.4f}",
            "dst.avg_return": f"{float(ov.get('avg_return', 0.0)):.3f}",
            "dst.avg_hits": f"{float(ov.get('avg_hits_taken', 0.0)):.2f}",
            "dst.avg_dmg": f"{float(ov.get('avg_dmg_taken', 0.0)):.2f}",
            "dst.tier_pass": f"{entry['tier_passed']}/{entry['tier_total']}",
            "dst.standoff": str(entry.get("standoff", "")),
            "dst.git_sha": tags.get("dst.latest_git_sha", ""),
            "dst.checkpoint_relpath": checkpoint_relpath,
            "dst.checkpoint_sha256": checkpoint_sha256,
        }
        mv = self.client.create_model_version(
            name=model_name,
            source=source,
            run_id=run.info.run_id,
            tags=mv_tags,
            description=f"{mv_tags['dst.run_key']} @ step {step:,} ({mv_tags['dst.tier_pass']} tiers, win={float(ov.get('win_rate', 0))*100:.1f}%)",
        )
        return {"model_name": model_name, "version": str(mv.version), "source": source, "tags": mv_tags}

    def promote_model_alias(self, model_name: str, version: str, alias: str) -> dict[str, Any]:
        if alias not in ALLOWED_MODEL_ALIASES:
            raise ValueError(f"alias must be one of {sorted(ALLOWED_MODEL_ALIASES)}, got {alias!r}")
        with self._lock:
            self.client.set_registered_model_alias(model_name, alias, str(version))
        res = {"model_name": model_name, "version": str(version), "alias": alias}
        self.publish_event("model_promoted", res)
        return res

    def record_heartbeat(self, run_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        # Default to "running" ONLY when "status" key is absent; reject explicit empty/null/unknown statuses.
        raw_status = payload["status"] if "status" in payload else "running"
        if not isinstance(raw_status, str) or raw_status not in ALLOWED_HEARTBEAT_STATUSES:
            raise ValueError(f"unsupported heartbeat status {raw_status!r}; expected one of {sorted(ALLOWED_HEARTBEAT_STATUSES)}")
        hb_status = raw_status
        with self._lock:
            hb = dict(payload)
            hb["status"] = hb_status
            hb["ts"] = float(hb.get("ts") or time.time())
            art = self.run_artifact_dir(run_id)
            rstate = self._load_run_state_locked(run_id, art)
            prev = self._heartbeats.get(run_id)
            hb_seg = hb.get("segment_id")
            active_seg = rstate.get("active_segment_id")

            # F-033: Once a live segment owns the run, reject EVERY heartbeat (running or terminal)
            # whose segment_id differs from active_seg — including omitted segment_id (None)!
            if active_seg and hb_seg != active_seg:
                if hb_status in ("finished", "failed", "stopped") and hb_seg and hb_seg not in rstate["terminated_segments"]:
                    rstate["terminated_segments"].append(hb_seg)
                    self._save_run_state_locked(run_id, art, rstate)
                return prev or hb

            if hb_status == "running":
                if hb_seg and (hb_seg in rstate["terminated_segments"] or hb_seg in rstate["superseded_segments"]):
                    return prev or hb
                if (
                    not hb_seg
                    and prev
                    and prev.get("status") in ("finished", "failed", "stopped")
                    and hb["ts"] <= float(prev.get("ts", 0.0)) + 5.0
                ):
                    return prev
                if not active_seg and hb_seg:
                    rstate["active_segment_id"] = hb_seg
                    self._save_run_state_locked(run_id, art, rstate)
                self._reactivate_mlflow_run_locked(run_id)
                self._heartbeats[run_id] = hb
                _atomic_write_text(art / "monitor" / "heartbeat.json", json.dumps(hb, allow_nan=False) + "\n")
            else:
                if hb_seg and hb_seg in rstate["superseded_segments"]:
                    if hb_seg not in rstate["terminated_segments"]:
                        rstate["terminated_segments"].append(hb_seg)
                        self._save_run_state_locked(run_id, art, rstate)
                    return prev or hb

                # F-005: Propagate MLflow set_terminated failures so transient DB errors return 503 and retry!
                ml_status = {"finished": "FINISHED", "failed": "FAILED", "stopped": "KILLED"}[hb_status]
                self.client.set_terminated(run_id, status=ml_status)
                if hb_seg and hb_seg not in rstate["terminated_segments"]:
                    rstate["terminated_segments"].append(hb_seg)
                    self._save_run_state_locked(run_id, art, rstate)
                self._heartbeats[run_id] = hb
                _atomic_write_text(art / "monitor" / "heartbeat.json", json.dumps(hb, allow_nan=False) + "\n")
        self.publish_event("heartbeat", {"run_id": run_id, "heartbeat": hb})
        return hb

    def store_artifact(
        self,
        run_id: str,
        rel_path: str,
        data: bytes,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Store an uploaded checkpoint or replay safely inside a run's MLflow artifact directory."""
        if len(data) > MAX_ARTIFACT_BYTES:
            raise ValueError(f"artifact exceeds {MAX_ARTIFACT_BYTES} byte limit ({len(data)} bytes)")
        safe = _validate_upload_artifact_path(rel_path, allow_hub_namespaces=False)
        incoming_sha = hashlib.sha256(data).hexdigest()
        # F-037: Verify digest-shaped immutable checkpoint filenames actually match the uploaded bytes!
        if safe.parts[0] == "checkpoints" and _IMMUTABLE_CKPT_RE.match(safe.name):
            _verify_immutable_ckpt_identity(safe, incoming_sha)
        with self._lock:
            art = self.run_artifact_dir(run_id).resolve()
            dest = (art / safe).resolve()
            if art not in dest.parents:
                raise ValueError(f"artifact path escapes run root: {rel_path!r}")
            # Immutable digest-named checkpoints are write-once (identical re-upload is idempotent; conflict is rejected).
            if safe.parts[0] == "checkpoints" and _IMMUTABLE_CKPT_RE.match(safe.name) and dest.is_file():
                existing_sha = sha256_file(dest, use_cache=False)
                if existing_sha == incoming_sha:
                    return {
                        "run_id": run_id,
                        "rel_path": safe.as_posix(),
                        "bytes": len(data),
                        "sha256": incoming_sha,
                        "ts": time.time(),
                        "deduplicated": True,
                    }
                raise ValueError(f"conflicting overwrite of immutable checkpoint {rel_path!r}")

            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".tmp")
            tmp.write_bytes(data)
            tmp.replace(dest)

            info: dict[str, Any] = {
                "run_id": run_id,
                "rel_path": safe.as_posix(),
                "bytes": len(data),
                "sha256": incoming_sha,
                "ts": time.time(),
            }
            if safe.name.endswith(".dstreplay"):
                self._index_replay_locked(run_id, art, safe, metadata or {})
            elif safe.name.startswith("step-") and safe.suffix == ".pt":
                self._prune_intermediate_checkpoints_locked(art)
        self.publish_event("artifact", info)
        return info

    def register_local_replay(
        self,
        run_id: str,
        replay_path: Path,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            art = self.run_artifact_dir(run_id).resolve()
            resolved = replay_path.resolve()
            if art not in resolved.parents:
                raise ValueError("replay file must reside inside the run's artifact directory")
            rel = resolved.relative_to(art)
            _validate_upload_artifact_path(rel.as_posix(), allow_hub_namespaces=True)
            entry = self._index_replay_locked(run_id, art, rel, metadata or {})
        self.publish_event("replay_ready", {"run_id": run_id, "replay": entry})
        return entry

    def _index_replay_locked(
        self,
        run_id: str,
        art: Path,
        rel_path: Path,
        metadata: Mapping[str, Any],
    ) -> dict[str, Any]:
        idx_path = art / "monitor" / "replays_index.jsonl"
        found_sidecar = find_telemetry_sidecar(art / rel_path)
        telemetry_relpath = found_sidecar.relative_to(art).as_posix() if found_sidecar is not None else None
        stem = rel_path.stem
        scenario = metadata.get("scenario")
        seed = metadata.get("seed")
        if scenario is None and "-" in stem:
            parts = stem.rsplit("-", 1)
            if parts[1].isdigit():
                scenario, seed = parts[0], int(parts[1])
        entry = {
            "id": f"{run_id}:{rel_path.as_posix()}",
            "run_id": run_id,
            "rel_path": rel_path.as_posix(),
            "telemetry_relpath": telemetry_relpath,
            "filename": rel_path.name,
            "scenario": str(scenario or stem),
            "seed": int(seed) if seed is not None else None,
            "checkpoint": metadata.get("checkpoint"),
            "checkpoint_sha256": metadata.get("checkpoint_sha256"),
            "step": metadata.get("step"),
            "max_steps": metadata.get("max_steps"),
            "shard": metadata.get("shard"),
            "outcome": metadata.get("outcome"),
            "return": metadata.get("return"),
            "steps": metadata.get("steps"),
            "reason": str(metadata.get("reason", "recorded")),
            "ts": time.time(),
        }
        rows = [r for r in _read_jsonl(idx_path) if r.get("rel_path") != entry["rel_path"]]
        rows.append(entry)
        _atomic_write_text(idx_path, "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
        return entry

    def _prune_intermediate_checkpoints_locked(self, art: Path, keep_recent: int = 2) -> list[str]:
        ckpt_dir = art / "checkpoints"
        if not ckpt_dir.is_dir():
            return []
        protected = {
            str(e.get("checkpoint_relpath"))
            for e in _read_jsonl(art / "monitor" / "evals_index.jsonl")
            if e.get("checkpoint_relpath")
        }
        inter = sorted(ckpt_dir.glob("step-*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
        removed: list[str] = []
        for stale in inter[keep_recent:]:
            rel = stale.relative_to(art).as_posix()
            if rel in protected:
                continue
            try:
                stale.unlink()
                removed.append(stale.name)
            except OSError:
                pass
        return removed

    # ----- Read APIs for Dashboard (O(1) per run in list_runs) -----

    def list_runs(self) -> list[dict[str, Any]]:
        now = time.time()
        with self._lock:
            out: list[dict[str, Any]] = []
            for exp in self._iter_experiments():
                for run in self._iter_runs(exp.experiment_id, order_by=["attributes.start_time DESC"]):
                    rid = run.info.run_id
                    try:
                        art = self._contained_artifact_dir(run.info.artifact_uri)
                    except ValueError:
                        continue
                    try:
                        latest_m = self._latest_metric.get(rid)
                        if latest_m is None:
                            lm_file = art / "monitor" / "latest_metric.json"
                            if lm_file.is_file():
                                try:
                                    latest_m = json.loads(lm_file.read_text(encoding="utf-8"))
                                    self._latest_metric[rid] = latest_m
                                except (OSError, json.JSONDecodeError):
                                    latest_m = None
                        evals = _read_jsonl(art / "monitor" / "evals_index.jsonl")
                        latest_e = evals[-1] if evals else None
                        best_e = max(
                            (e for e in evals if e.get("is_best")),
                            key=lambda e: int(e.get("step", 0)),
                            default=latest_e,
                        )
                        segments = _read_jsonl(art / "monitor" / "revision_segments.jsonl")
                        replays = _read_jsonl(art / "monitor" / "replays_index.jsonl")
                        hb = self._heartbeats.get(rid)
                        tags = run.data.tags
                        params = run.data.params

                        status = run.info.status.lower()
                        if hb and hb.get("status"):
                            hb_status = str(hb["status"])
                            if hb_status == "running" and (now - float(hb.get("ts", 0))) > 300:
                                status = "stalled"
                            else:
                                status = hb_status
                        elif status == "running" and latest_m and (now - float(latest_m.get("ts", 0))) > 600:
                            status = "idle"

                        # Derive report path strictly from integer step (never trusting stored path strings).
                        latest_eval_full = None
                        if latest_e and isinstance(latest_e.get("step"), int):
                            ep = (art / "evals" / f"eval-{int(latest_e['step']):09d}" / "report.json").resolve()
                            if art in ep.parents and ep.is_file():
                                try:
                                    latest_eval_full = json.loads(ep.read_text(encoding="utf-8"))
                                except (OSError, json.JSONDecodeError):
                                    pass

                        alerts = compute_anomalies(latest_m, latest_eval_full, hb, now=now)
                        total_steps = None
                        if hb and hb.get("total_steps"):
                            total_steps = int(hb["total_steps"])
                        elif params.get("total_steps") and str(params["total_steps"]).isdigit():
                            total_steps = int(params["total_steps"])

                        shard_val = tags.get("dst.shard") or (latest_m or {}).get("shard") or "overworld"
                        run_family, is_guardian = _classify_run_family(
                            shard=shard_val,
                            experiment=exp.name,
                            segments=segments,
                            latest_eval=latest_eval_full,
                            latest_metric=latest_m,
                            tags=tags,
                        )

                        out.append({
                            "run_id": rid,
                            "experiment": exp.name,
                            "run_key": tags.get("dst.run_key") or run.info.run_name or rid,
                            "run_name": run.info.run_name or rid,
                            "status": status,
                            "shard": shard_val,
                            "stage": tags.get("dst.stage") or "full",
                            "run_family": run_family,
                            "is_guardian": is_guardian,
                            "host_type": (hb or {}).get("host_type") or tags.get("dst.host_type") or "unknown",
                            "hostname": (hb or {}).get("hostname") or tags.get("dst.hostname") or "",
                            "git_short_sha": tags.get("dst.latest_git_short_sha") or "",
                            "git_sha": tags.get("dst.latest_git_sha") or "",
                            "start_time": run.info.start_time,
                            "steps": int((latest_m or {}).get("steps", 0)),
                            "total_steps": total_steps,
                            "update": int((latest_m or {}).get("update", 0)),
                            "samples_per_second": (latest_m or {}).get("samples_per_second"),
                            "t_rollout": (latest_m or {}).get("t_rollout"),
                            "t_update": (latest_m or {}).get("t_update"),
                            "t_eval": (latest_m or {}).get("t_eval"),
                            "best_win_rate": ((best_e or {}).get("overall") or {}).get("win_rate"),
                            "best_avg_hits": ((best_e or {}).get("overall") or {}).get("avg_hits_taken"),
                            "best_avg_return": ((best_e or {}).get("overall") or {}).get("avg_return"),
                            "best_tier_passed": (best_e or {}).get("tier_passed"),
                            "best_tier_total": (best_e or {}).get("tier_total"),
                            "latest_win_rate": ((latest_e or {}).get("overall") or {}).get("win_rate"),
                            "segment_count": len(segments),
                            "eval_count": len(evals),
                            "replay_count": len(replays),
                            "heartbeat": hb,
                            "alerts": alerts,
                            "params": params,
                            "tags": tags,
                        })
                    except Exception:
                        continue
            out.sort(key=lambda r: (r["status"] != "running", -(r["start_time"] or 0)))
            return out

    def list_checkpoints(self, run_id: str) -> list[dict[str, Any]]:
        """Return ordered selectable checkpoint options for a run (resolvable by resolve_checkpoint_file)."""
        def _eval_win_rate(ev: Mapping[str, Any]) -> float | None:
            ov = ev.get("overall")
            if isinstance(ov, Mapping) and _is_finite_number(ov.get("win_rate")):
                return float(ov["win_rate"])
            if _is_finite_number(ev.get("win_rate")):
                return float(ev["win_rate"])
            return None

        def _eval_meta_text(ev: Mapping[str, Any]) -> str:
            parts: list[str] = []
            step = ev.get("step")
            if isinstance(step, int) and not isinstance(step, bool):
                parts.append(f"step {step:,}")
            win = _eval_win_rate(ev)
            if win is not None:
                parts.append(f"{win * 100:.1f}% win")
            return " · ".join(parts)

        with self._lock:
            run = self.client.get_run(run_id)
            art = self._contained_artifact_dir(run.info.artifact_uri).resolve()
            evals = _read_jsonl(art / "monitor" / "evals_index.jsonl")
            eval_by_rel: dict[str, dict[str, Any]] = {}
            best_evals_by_sha: dict[str, dict[str, Any]] = {}
            any_evals_by_sha: dict[str, dict[str, Any]] = {}
            for ev in evals:
                rel = ev.get("checkpoint_relpath")
                if isinstance(rel, str) and rel:
                    eval_by_rel[rel] = ev
                ev_sha = ev.get("checkpoint_sha256")
                if isinstance(ev_sha, str) and ev_sha:
                    prev_any = any_evals_by_sha.get(ev_sha)
                    if prev_any is None or int(ev.get("step", 0)) >= int(prev_any.get("step", 0)):
                        any_evals_by_sha[ev_sha] = ev
                if ev.get("is_best") and isinstance(ev_sha, str) and ev_sha:
                    prev_ev = best_evals_by_sha.get(ev_sha)
                    if prev_ev is None or int(ev.get("step", 0)) >= int(prev_ev.get("step", 0)):
                        best_evals_by_sha[ev_sha] = ev

            options: list[dict[str, Any]] = []
            seen: set[str] = set()

            def _add(value: str, label: str, kind: str) -> None:
                if value in seen:
                    return
                seen.add(value)
                options.append({"value": value, "label": label, "kind": kind})

            # 1. Canonical shortcuts if resolvable
            for alias_name, kind in (("best.pt", "best"), ("latest.pt", "latest")):
                try:
                    resolved_alias = self.resolve_checkpoint_file(run_id, alias_name)
                except (FileNotFoundError, ValueError, OSError, RuntimeError):
                    continue
                label = alias_name
                resolved_sha = sha256_file(resolved_alias, use_cache=False)
                matched_ev = (
                    best_evals_by_sha.get(resolved_sha)
                    if alias_name == "best.pt"
                    else any_evals_by_sha.get(resolved_sha)
                ) if resolved_sha else None
                if matched_ev is not None:
                    meta = _eval_meta_text(matched_ev)
                    if meta:
                        label = f"{alias_name} ({meta})"
                _add(alias_name, label, kind)

            # 2. Versioned/immutable checkpoints inside run artifacts (newest first)
            ckpt_dir = art / "checkpoints"
            if ckpt_dir.is_dir():
                rel_entries: list[tuple[str, Path]] = []
                for p in ckpt_dir.rglob("*.pt"):
                    try:
                        rp = p.resolve()
                    except (OSError, RuntimeError):
                        continue
                    if not rp.is_file() or art not in rp.parents:
                        continue
                    rel = p.relative_to(art).as_posix()
                    try:
                        _validate_upload_artifact_path(rel, allow_hub_namespaces=True)
                    except ValueError:
                        continue
                    rel_entries.append((rel, rp))
                for rel, rp in sorted(rel_entries, key=lambda item: item[0], reverse=True):
                    if rel in ("checkpoints/best.pt", "checkpoints/latest.pt"):
                        continue
                    short = rel[len("checkpoints/"):] if rel.startswith("checkpoints/") else rel
                    ev = eval_by_rel.get(rel)
                    meta = ""
                    if ev is not None:
                        ev_sha = ev.get("checkpoint_sha256")
                        if not ev_sha or sha256_file(rp) == ev_sha:
                            meta = _eval_meta_text(ev)
                    label = f"{short} ({meta})" if meta else short
                    _add(rel, label, "artifact")

            # 3. Additional flat .pt files in trusted local import dir (never remote tags)
            trusted = self._trusted_local_dirs.get(run_id)
            if trusted:
                try:
                    base = Path(trusted).resolve()
                except (OSError, RuntimeError):
                    base = None
                if base is not None and base.is_dir():
                    for p in sorted(base.glob("*.pt"), reverse=True):
                        try:
                            r = p.resolve()
                        except (OSError, RuntimeError):
                            continue
                        if not r.is_file() or base not in r.parents:
                            continue
                        if p.name in ("best.pt", "latest.pt"):
                            continue
                        if "/" in p.name or "\\" in p.name or p.name in (".", "..") or ".." in p.name:
                            continue
                        ref = f"local/{p.name}"
                        _add(ref, f"{p.name} (local)", "local")

            return options

    def get_run_detail(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            run = self.client.get_run(run_id)
            exp = self.client.get_experiment(run.info.experiment_id)
            art = self._contained_artifact_dir(run.info.artifact_uri)
            segments = _read_jsonl(art / "monitor" / "revision_segments.jsonl")
            evals = _read_jsonl(art / "monitor" / "evals_index.jsonl")
            replays = _read_jsonl(art / "monitor" / "replays_index.jsonl")
            ckpts = sorted(
                p.relative_to(art).as_posix()
                for p in (art / "checkpoints").rglob("*.pt")
            ) if (art / "checkpoints").is_dir() else []
            ckpt_options = self.list_checkpoints(run_id)
            return {
                "run_id": run_id,
                "experiment": exp.name,
                "run_key": run.data.tags.get("dst.run_key") or run.info.run_name or run_id,
                "run_name": run.info.run_name or run_id,
                "status": run.info.status.lower(),
                "params": run.data.params,
                "tags": run.data.tags,
                "segments": segments,
                "evals": evals,
                "replays": replays,
                "checkpoints": ckpts,
                "checkpoint_options": ckpt_options,
                "heartbeat": self._heartbeats.get(run_id),
            }

    def get_run_metrics(self, run_id: str) -> list[dict[str, Any]]:
        art = self.run_artifact_dir(run_id)
        return _read_jsonl(art / "monitor" / "metrics_cache.jsonl")

    def get_eval_report(self, run_id: str, step: int) -> dict[str, Any]:
        step = int(step)
        if step < 0:
            raise ValueError("eval step must be non-negative")
        art = self.run_artifact_dir(run_id).resolve()
        p = (art / "evals" / f"eval-{step:09d}" / "report.json").resolve()
        if art not in p.parents or not p.is_file():
            raise FileNotFoundError(f"eval report not found for run={run_id} step={step}")
        return json.loads(p.read_text(encoding="utf-8"))

    def get_segment_diff(self, run_id: str, segment_idx: int) -> str:
        segment_idx = int(segment_idx)
        if segment_idx < 0:
            raise ValueError("segment_idx must be non-negative")
        art = self.run_artifact_dir(run_id).resolve()
        p = (art / "monitor" / f"segment_{segment_idx:03d}.diff").resolve()
        if art not in p.parents or not p.is_file():
            return ""
        return p.read_text(encoding="utf-8")

    def list_replays(self, run_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            out: list[dict[str, Any]] = []
            if run_id is not None:
                art = self.run_artifact_dir(run_id)
                out.extend(_read_jsonl(art / "monitor" / "replays_index.jsonl"))
            else:
                for exp in self._iter_experiments():
                    for run in self._iter_runs(exp.experiment_id):
                        try:
                            art = self._contained_artifact_dir(run.info.artifact_uri)
                        except ValueError:
                            continue
                        rkey = run.data.tags.get("dst.run_key") or run.info.run_name or run.info.run_id
                        for item in _read_jsonl(art / "monitor" / "replays_index.jsonl"):
                            item = dict(item)
                            item["run_key"] = rkey
                            out.append(item)
            out.sort(key=lambda r: -float(r.get("ts", 0.0)))
            return out

    def resolve_replay_file(self, run_id: str, rel_path: str) -> Path:
        safe = _validate_upload_artifact_path(rel_path, allow_hub_namespaces=True)
        if safe.parts[0] != "replays" or not safe.name.endswith(".dstreplay"):
            raise ValueError(f"invalid replay path: {rel_path!r}")
        art = self.run_artifact_dir(run_id).resolve()
        dest = (art / safe).resolve()
        if art not in dest.parents or not dest.is_file():
            raise FileNotFoundError(f"replay not found: {run_id}:{rel_path}")
        return dest

    def resolve_checkpoint_file(self, run_id: str, checkpoint_ref: str) -> Path:
        """Resolve checkpoint strictly from validated run artifacts or hub-owned trusted local imports."""
        art = self.run_artifact_dir(run_id).resolve()
        if checkpoint_ref.startswith("local/"):
            name = checkpoint_ref[len("local/"):]
            if not name.endswith(".pt") or "/" in name or "\\" in name or name in (".", "..") or ".." in name:
                raise ValueError(f"invalid local checkpoint_ref: {checkpoint_ref!r}")
            with self._lock:
                trusted = self._trusted_local_dirs.get(run_id)
            if trusted:
                try:
                    base = Path(trusted).resolve()
                except (OSError, RuntimeError):
                    base = None
                if base is not None:
                    try:
                        cand = (base / name).resolve()
                    except (OSError, RuntimeError):
                        cand = None
                    if cand is not None and base in cand.parents and cand.is_file():
                        return cand
            raise FileNotFoundError(f"checkpoint {checkpoint_ref!r} not found for run {run_id}")
        if checkpoint_ref in ("best", "best.pt"):
            # Prefer checkpoints/best.pt, else most recent immutable checkpoints/best-step-*.pt.
            candidates = [art / "checkpoints" / "best.pt"]
            if (art / "checkpoints").is_dir():
                candidates.extend(sorted((art / "checkpoints").glob("best-step-*.pt"), reverse=True))
                if (art / "checkpoints" / "registered").is_dir():
                    candidates.extend(sorted((art / "checkpoints" / "registered").glob("step-*.pt"), reverse=True))
        elif checkpoint_ref in ("latest", "latest.pt"):
            candidates = [art / "checkpoints" / "latest.pt"]
        else:
            safe = _validate_upload_artifact_path(checkpoint_ref, allow_hub_namespaces=True)
            if safe.parts[0] != "checkpoints":
                raise ValueError(f"checkpoint_ref must be inside checkpoints/: {checkpoint_ref!r}")
            candidates = [art / safe]
        for c in candidates:
            try:
                r = c.resolve()
            except (OSError, RuntimeError):
                continue
            if art in r.parents and r.is_file():
                return r
        # Hub-owned trusted local import directory (never settable from remote ingest tags!).
        with self._lock:
            trusted = self._trusted_local_dirs.get(run_id)
        if trusted:
            try:
                base = Path(trusted).resolve()
            except (OSError, RuntimeError):
                base = None
            name = "best.pt" if checkpoint_ref in ("best", "best.pt") else (
                "latest.pt" if checkpoint_ref in ("latest", "latest.pt") else Path(checkpoint_ref).name
            )
            if base is not None and name.endswith(".pt") and "/" not in name and "\\" not in name:
                try:
                    cand = (base / name).resolve()
                except (OSError, RuntimeError):
                    cand = None
                if cand is not None and base in cand.parents and cand.is_file():
                    return cand
        raise FileNotFoundError(f"checkpoint {checkpoint_ref!r} not found for run {run_id}")

    def list_models(self) -> list[dict[str, Any]]:
        with self._lock:
            models = []
            token: str | None = None
            while True:
                page = self.client.search_registered_models(max_results=100, page_token=token)
                for rm in page:
                    versions = list(self._iter_model_versions(f"name='{rm.name}'"))
                    aliases_by_ver: dict[str, list[str]] = {}
                    for alias, ver in (rm.aliases or {}).items():
                        aliases_by_ver.setdefault(str(ver), []).append(alias)
                    ver_list = []
                    for v in sorted(versions, key=lambda mv: int(mv.version), reverse=True):
                        ver_list.append({
                            "version": str(v.version),
                            "run_id": v.run_id,
                            "source": v.source,
                            "status": v.status,
                            "description": v.description or "",
                            "tags": dict(v.tags or {}),
                            "aliases": sorted(aliases_by_ver.get(str(v.version), [])),
                            "creation_timestamp": v.creation_timestamp,
                        })
                    models.append({
                        "name": rm.name,
                        "aliases": {str(k): str(v) for k, v in (rm.aliases or {}).items()},
                        "versions": ver_list,
                    })
                token = getattr(page, "token", None)
                if not token:
                    break
            return models
