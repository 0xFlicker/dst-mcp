"""Stdlib-only non-blocking training reporter with campaign-bound spool & dead-letter isolation."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Mapping
import urllib.error
import urllib.request
import uuid

from .lineage import (
    capture_dataset_digests,
    capture_git_lineage,
    sample_host_health,
    sanitize_cli_args,
    select_milestone_replay_targets,
    sha256_file,
)

TELEMETRY_SUFFIXES = (".rl.jsonl.zst", ".rl.jsonl.gz", ".rl.jsonl")


def find_telemetry_sidecar(replay_path: Path) -> Path | None:
    for sfx in TELEMETRY_SUFFIXES:
        cand = replay_path.with_suffix(sfx)
        if cand.is_file():
            return cand
    return None

PERMANENT_HTTP_CODES = frozenset({400, 404, 413, 422})


class PermanentRejectError(Exception):
    """Raised when the ingest hub permanently rejects a malformed/invalid payload."""

    def __init__(self, status: int, detail: str):
        super().__init__(f"HTTP {status}: {detail}")
        self.status = status
        self.detail = detail


class _MalformedSpoolError(Exception):
    """Raised when a local spool record fails schema validation and must be quarantined."""


def _validate_spool_item(item: Any) -> Mapping[str, Any]:
    """Validate complete local spool record schema before dispatch so bad records never deadlock delivery."""
    if not isinstance(item, Mapping):
        raise _MalformedSpoolError("spool record must be a JSON object")
    kind = item.get("kind")
    if kind not in ("init", "metrics", "eval", "heartbeat", "artifact_file"):
        raise _MalformedSpoolError(f"unsupported spool kind: {kind!r}")
    campaign = item.get("campaign")
    if not isinstance(campaign, Mapping) or not campaign.get("experiment") or not campaign.get("run_key"):
        raise _MalformedSpoolError("spool record missing valid campaign.experiment/run_key")
    if kind == "init":
        if not isinstance(item.get("segment"), Mapping):
            raise _MalformedSpoolError("init record missing segment object")
    elif kind == "metrics":
        if not isinstance(item.get("row"), Mapping):
            raise _MalformedSpoolError("metrics record missing row object")
    elif kind == "eval":
        if not isinstance(item.get("step"), int) or isinstance(item.get("step"), bool) or not isinstance(item.get("report"), Mapping):
            raise _MalformedSpoolError("eval record missing integer step or report object")
    elif kind == "heartbeat":
        if not isinstance(item.get("heartbeat"), Mapping):
            raise _MalformedSpoolError("heartbeat record missing heartbeat object")
    elif kind == "artifact_file":
        if not isinstance(item.get("rel_path"), str) or not isinstance(item.get("local_path"), str):
            raise _MalformedSpoolError("artifact_file record missing rel_path/local_path")
    # F-014: Reject nested NaN/Infinity (e.g. 1e400) before dispatch so outbound JSON serialization never loops.
    try:
        json.dumps(item, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise _MalformedSpoolError(f"non-serializable or non-finite JSON payload: {exc}") from exc
    return item


def _post_json(
    url: str,
    token: str | None,
    payload: Mapping[str, Any],
    *,
    timeout: float = 15.0,
) -> dict[str, Any]:
    body = json.dumps(payload, allow_nan=False).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            return json.loads(raw.decode("utf-8")) if raw else {}
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:400]
        except Exception:
            pass
        if exc.code in PERMANENT_HTTP_CODES:
            raise PermanentRejectError(exc.code, detail) from exc
        raise


def _post_binary(
    url: str,
    token: str | None,
    data: bytes,
    *,
    extra_headers: Mapping[str, str] | None = None,
    timeout: float = 60.0,
) -> dict[str, Any]:
    headers = {"Content-Type": "application/octet-stream", "Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            return json.loads(raw.decode("utf-8")) if raw else {}
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:400]
        except Exception:
            pass
        if exc.code in PERMANENT_HTTP_CODES:
            raise PermanentRejectError(exc.code, detail) from exc
        raise


class TrainingReporter:
    """Async background reporter isolated from PPO training control flow.

    - Never leaks credentials into CLI args, spool, or segments.
    - Snapshots `best.pt` into immutable step-addressed files before enqueueing upload or replays.
    - Embeds campaign identity on every spool record so restarts with a different run_key never cross-contaminate.
    - Moves expensive git/hash/host probes off the training thread and isolates all I/O failures.
    - Stops periodic heartbeats and drains replays before sending the terminal heartbeat.
    """

    def __init__(
        self,
        *,
        tracker_url: str,
        token: str | None,
        out_dir: Path,
        experiment: str,
        run_key: str,
        run_name: str | None = None,
        shard: str = "overworld",
        stage: str = "full",
        total_steps: int = 0,
        params: Mapping[str, Any] | None = None,
        pool_options: Mapping[str, Any] | None = None,
        eval_pool_options: Mapping[str, Any] | None = None,
        cli_args: list[str] | None = None,
        start_step: int = 0,
        start_update: int = 0,
        parent_run_id: str | None = None,
        parent_checkpoint: Path | None = None,
        parent_checkpoint_sha256: str | None = None,
        auto_milestone_replays: bool = True,
        heartbeat_interval: float = 15.0,
    ):
        self.base_url = tracker_url.rstrip("/")
        self.token = token
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._snap_dir = self.out_dir / ".tracker_snapshots"
        self.experiment = experiment
        self.run_key = run_key
        self.run_name = run_name or run_key
        self.shard = shard
        self.stage = stage
        self.total_steps = int(total_steps)
        self.params = dict(params or {})
        self.pool_options = dict(pool_options or {})
        self.eval_pool_options = dict(eval_pool_options or {})
        self.auto_milestone_replays = bool(auto_milestone_replays)
        self.heartbeat_interval = max(2.0, float(heartbeat_interval))
        self._campaign = {
            "experiment": self.experiment,
            "run_key": self.run_key,
            "run_name": self.run_name,
            "shard": self.shard,
            "stage": self.stage,
        }
        self._sanitized_cli = sanitize_cli_args(cli_args if cli_args is not None else sys.argv[1:])
        self._start_step = int(start_step)
        self._start_update = int(start_update)
        self._parent_run_id = parent_run_id
        self._parent_checkpoint = Path(parent_checkpoint) if parent_checkpoint else None
        self._parent_checkpoint_sha256 = parent_checkpoint_sha256
        self._segment_id = uuid.uuid4().hex[:16]

        self._spool_path = self.out_dir / "tracker_spool.jsonl"
        self._cursor_path = self.out_dir / "tracker_spool.cursor"
        self._deadletter_path = self.out_dir / "tracker_deadletter.jsonl"
        self._replay_pending_path = self.out_dir / "tracker_replay_pending.jsonl"
        self._spool_lock = threading.Lock()
        self._replay_file_lock = threading.Lock()
        self._mem_queue: queue.Queue = queue.Queue(maxsize=4096)
        self._wake = threading.Event()
        self._init_done = threading.Event()
        self._hb_stop = threading.Event()
        self._replay_stop = threading.Event()
        self._stop = threading.Event()
        self._state_lock = threading.Lock()
        self._run_ids: dict[tuple[str, str], str] = {}
        self._steps = int(start_step)
        self._update = int(start_update)
        self._last_sps: float | None = None
        self._consecutive_failures = 0
        self.rejected_count = 0
        self.failed_count = 0
        self.last_error: str | None = None
        self._replay_queue: queue.Queue = queue.Queue(maxsize=32)

        self._writer = threading.Thread(target=self._writer_and_sender_loop, name="dst-tracker-sender", daemon=True)
        self._hb_thread = threading.Thread(target=self._heartbeat_loop, name="dst-tracker-hb", daemon=True)
        self._replay_thread = threading.Thread(target=self._replay_loop, name="dst-tracker-replays", daemon=True)
        self._writer.start()
        self._hb_thread.start()
        self._replay_thread.start()

    @classmethod
    def from_env(
        cls,
        *,
        tracker_url: str | None = None,
        token: str | None = None,
        **kwargs: Any,
    ) -> "TrainingReporter | None":
        url = tracker_url or os.environ.get("DST_TRACKER_URL")
        if not url:
            return None
        tok = token if token is not None else os.environ.get("DST_TRACKER_TOKEN")
        try:
            return cls(tracker_url=url, token=tok, **kwargs)
        except Exception:
            return None

    def _record_error(self, msg: str) -> None:
        self.failed_count += 1
        self.last_error = msg

    def _enqueue_mem(self, item: Mapping[str, Any]) -> None:
        enriched = dict(item)
        enriched.setdefault("campaign", dict(self._campaign))
        try:
            self._mem_queue.put_nowait(enriched)
            self._wake.set()
        except queue.Full:
            self._record_error("in-memory reporter queue full; dropped item")

    def _flush_mem_to_spool(self) -> None:
        batch: list[str] = []
        while True:
            try:
                item = self._mem_queue.get_nowait()
                batch.append(json.dumps(item, allow_nan=False) + "\n")
            except queue.Empty:
                break
            except Exception as exc:
                self._record_error(f"serialize error: {exc}")
        if not batch:
            return
        try:
            with self._spool_lock:
                with self._spool_path.open("a", encoding="utf-8") as f:
                    f.writelines(batch)
                    f.flush()
        except OSError as exc:
            self._record_error(f"spool write error: {exc}")

    def _append_spool_durable(self, item: Mapping[str, Any]) -> bool:
        """Append a single record directly to tracker_spool.jsonl (safe even after sender thread exits)."""
        enriched = dict(item)
        enriched.setdefault("campaign", dict(self._campaign))
        try:
            line = json.dumps(enriched, allow_nan=False) + "\n"
            with self._spool_lock:
                with self._spool_path.open("a", encoding="utf-8") as f:
                    f.write(line)
                    f.flush()
                    os.fsync(f.fileno())
            self._wake.set()
            return True
        except (OSError, TypeError, ValueError) as exc:
            self._record_error(f"durable spool write error: {exc}")
            return False

    def _repair_truncated_spool_tail_locked(self) -> None:
        """Isolate any partial/unterminated trailing line left by a prior crash BEFORE appending new records."""
        if not self._spool_path.is_file():
            return
        try:
            data = self._spool_path.read_bytes()
        except OSError:
            return
        if not data or data.endswith(b"\n"):
            return
        last_nl = data.rfind(b"\n")
        good_end = last_nl + 1 if last_nl >= 0 else 0
        tail = data[good_end:]
        if not self._write_deadletter("truncated_tail_on_startup", tail.decode("utf-8", errors="replace")):
            return
        try:
            with self._spool_path.open("r+b") as f:
                f.truncate(good_end)
                f.flush()
                os.fsync(f.fileno())
            if self._read_cursor() > good_end:
                self._write_cursor(good_end)
        except OSError as exc:
            self._record_error(f"spool tail repair failed: {exc}")

    def _write_deadletter(self, reason: str, raw_record: Any) -> bool:
        self.rejected_count += 1
        try:
            with self._deadletter_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"ts": time.time(), "reason": reason, "record": raw_record}, default=str) + "\n")
                f.flush()
                os.fsync(f.fileno())
            return True
        except OSError as exc:
            self._record_error(f"deadletter write error: {exc}")
            return False

    def _persist_replay_job(self, job: Mapping[str, Any]) -> None:
        try:
            with self._replay_file_lock:
                with self._replay_pending_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(dict(job), allow_nan=False) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
        except OSError as exc:
            self._record_error(f"persist replay job failed: {exc}")

    def _update_or_remove_persisted_replay_job(self, job_id: str, replacement: Mapping[str, Any] | None) -> None:
        try:
            with self._replay_file_lock:
                if not self._replay_pending_path.is_file():
                    return
                kept: list[str] = []
                for line in self._replay_pending_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                        if rec.get("job_id") == job_id:
                            if replacement is not None:
                                kept.append(json.dumps(dict(replacement), allow_nan=False))
                        else:
                            kept.append(line)
                    except json.JSONDecodeError:
                        continue
                tmp = self._replay_pending_path.with_suffix(".jsonl.tmp")
                with tmp.open("w", encoding="utf-8") as f:
                    f.write("\n".join(kept) + ("\n" if kept else ""))
                    f.flush()
                    os.fsync(f.fileno())
                tmp.replace(self._replay_pending_path)
        except OSError as exc:
            self._record_error(f"update pending replay job failed: {exc}")

    def _load_persisted_replay_jobs(self) -> list[dict[str, Any]]:
        try:
            with self._replay_file_lock:
                if not self._replay_pending_path.is_file():
                    return []
                out: list[dict[str, Any]] = []
                for line in self._replay_pending_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                        if isinstance(rec, dict) and rec.get("job_id"):
                            out.append(rec)
                    except json.JSONDecodeError:
                        continue
                return out
        except OSError:
            return []

    def _snapshot_checkpoint(self, src: Path, step: int, prefix: str = "best-step") -> tuple[Path, str] | None:
        """Create an immutable step-addressed snapshot before PPO can overwrite latest/best."""
        if not src.is_file():
            self._record_error(f"milestone checkpoint missing: {src}")
            return None
        try:
            self._snap_dir.mkdir(parents=True, exist_ok=True)
            digest = sha256_file(src)
            if not digest:
                return None
            dest = self._snap_dir / f"{prefix}-{step:09d}-{digest[:8]}.pt"
            if not dest.is_file():
                tmp = dest.with_suffix(".pt.tmp")
                shutil.copy2(src, tmp)
                tmp.replace(dest)
            return dest, digest
        except OSError as exc:
            self._record_error(f"checkpoint snapshot failed: {exc}")
            return None

    def log_update(self, metrics: Mapping[str, Any]) -> None:
        try:
            with self._state_lock:
                self._steps = int(metrics.get("steps", self._steps))
                self._update = int(metrics.get("update", self._update))
                if isinstance(metrics.get("samples_per_second"), (int, float)):
                    self._last_sps = float(metrics["samples_per_second"])
            row = dict(metrics)
            row.setdefault("ts", time.time())
            self._enqueue_mem({"kind": "metrics", "row": row})
        except Exception as exc:
            self._record_error(f"log_update failed: {exc}")

    def log_eval(
        self,
        *,
        step: int,
        update: int,
        report: Mapping[str, Any],
        behavior_text: str | None,
        is_best: bool,
        best_checkpoint: Path | None = None,
        latest_checkpoint: Path | None = None,
    ) -> None:
        try:
            ckpt_rel = None
            snap_path = None
            if is_best and best_checkpoint is not None:
                snap = self._snapshot_checkpoint(Path(best_checkpoint), int(step), prefix="best-step")
                if snap is not None:
                    snap_path, digest = snap
                    ckpt_rel = f"checkpoints/best-step-{int(step):09d}-{digest[:8]}.pt"
                    self._enqueue_mem({
                        "kind": "artifact_file",
                        "rel_path": ckpt_rel,
                        "local_path": str(snap_path.resolve()),
                        "also_alias_rel": ["checkpoints/best.pt", "checkpoints/latest.pt"],
                    })
            elif latest_checkpoint is not None:
                snap = self._snapshot_checkpoint(Path(latest_checkpoint), int(step), prefix="step")
                if snap is not None:
                    snap_path, digest = snap
                    ckpt_rel = f"checkpoints/step-{int(step):09d}-{digest[:8]}.pt"
                    self._enqueue_mem({
                        "kind": "artifact_file",
                        "rel_path": ckpt_rel,
                        "local_path": str(snap_path.resolve()),
                        "also_alias_rel": "checkpoints/latest.pt",
                    })
            self._enqueue_mem({
                "kind": "eval",
                "step": int(step),
                "update": int(update),
                "report": dict(report),
                "behavior_text": behavior_text,
                "is_best": bool(is_best),
                "checkpoint_relpath": ckpt_rel,
                "register_model": bool(is_best and ckpt_rel is not None),
            })
            if is_best and self.auto_milestone_replays and snap_path is not None:
                targets = select_milestone_replay_targets(report, max_fail=3, max_pass=2)
                if targets:
                    # Persist the validation settings with each seed so a pending
                    # recording cannot inherit a later training segment's limits.
                    horizons = {(ep["scenario"], ep["seed"]): ep.get("horizon_steps")
                                for ep in report.get("episodes", [])}
                    opts = self.eval_pool_options
                    mean = opts.get("rtt_mean_ms")
                    jitter = opts.get("rtt_jitter_ms")
                    if mean is not None and jitter is None:
                        jitter = 0.0  # PoolOptions::latency with an explicit mean
                    for target in targets:
                        horizon = horizons.get((target["scenario"], target["seed"]))
                        target["recording"] = {
                            "max_steps": horizon or self.params.get("eval_steps") or opts.get("max_episode_steps"),
                            "rtt_mean_ms": mean,
                            "rtt_jitter_ms": jitter,
                        }
                    job = {
                        "job_id": uuid.uuid4().hex[:12],
                        "step": int(step),
                        "ckpt_snap": str(snap_path.resolve()),
                        "targets": targets,
                        "campaign": dict(self._campaign),
                    }
                    self._persist_replay_job(job)
                    try:
                        self._replay_queue.put_nowait(job)
                    except queue.Full:
                        self._record_error("milestone replay queue full; retained in tracker_replay_pending.jsonl")
        except Exception as exc:
            self._record_error(f"log_eval failed: {exc}")

    def finish(
        self,
        status: str = "finished",
        *,
        flush_timeout: float = 10.0,
        replay_drain_timeout: float = 20.0,
    ) -> None:
        """Stop heartbeats, durably flush pending & terminal events, drain replays, and drain spool."""
        try:
            # 1. Stop periodic heartbeat thread FIRST so no late "running" beat races terminal status.
            self._hb_stop.set()
            self._hb_thread.join(timeout=2.0)

            # 2. Drain queued/in-flight milestone replay jobs (bounded). Unfinished jobs stay in tracker_replay_pending.jsonl.
            self._replay_stop.set()
            self._replay_thread.join(timeout=max(0.1, replay_drain_timeout))

            # 2b. Ensure initial segment record has been written to spool BEFORE appending terminal heartbeat.
            self._init_done.wait(timeout=3.0)

            # 3. Flush all in-memory items + terminal heartbeat DIRECTLY to disk BEFORE network drain
            #    so even a blocked artifact upload cannot lose terminal or metric records in memory.
            self._flush_mem_to_spool()
            with self._state_lock:
                steps, update, sps = self._steps, self._update, self._last_sps
            hb = sample_host_health(
                steps=steps, total_steps=self.total_steps, update=update,
                samples_per_second=sps, status=status,
            )
            hb["segment_id"] = self._segment_id
            self._append_spool_durable({"kind": "heartbeat", "heartbeat": hb})

            # 4. If hub is already known offline, exit quickly without stalling trainer shutdown.
            effective_wait = 0.5 if self._consecutive_failures > 0 else max(0.5, flush_timeout)
            deadline = time.monotonic() + effective_wait
            while time.monotonic() < deadline:
                if self._mem_queue.empty() and self._is_spool_drained():
                    break
                if self._consecutive_failures >= 2:
                    break
                self._wake.set()
                time.sleep(0.05)

            self._stop.set()
            self._wake.set()
            self._writer.join(timeout=2.0)
            # Final defensive flush in case anything arrived right before stop.
            self._flush_mem_to_spool()
        except Exception as exc:
            self._record_error(f"finish failed: {exc}")

    def _read_cursor(self) -> int:
        if not self._cursor_path.is_file():
            return 0
        try:
            return int(self._cursor_path.read_text(encoding="utf-8").strip() or "0")
        except (OSError, ValueError):
            return 0

    def _write_cursor(self, offset: int) -> None:
        tmp = self._cursor_path.with_suffix(".cursor.tmp")
        tmp.write_text(str(offset), encoding="utf-8")
        tmp.replace(self._cursor_path)

    def _is_spool_drained(self) -> bool:
        try:
            with self._spool_lock:
                if not self._spool_path.is_file():
                    return True
                return self._read_cursor() >= self._spool_path.stat().st_size
        except OSError:
            return True

    def _resolve_run_id(self, campaign: Mapping[str, Any]) -> str:
        exp = str(campaign.get("experiment") or self.experiment)
        rkey = str(campaign.get("run_key") or self.run_key)
        cache_key = (exp, rkey)
        existing = self._run_ids.get(cache_key)
        if existing:
            return existing
        resp = _post_json(
            f"{self.base_url}/ingest/v1/runs/upsert",
            self.token,
            {
                "experiment": exp,
                "run_key": rkey,
                "run_name": campaign.get("run_name") or rkey,
                "shard": campaign.get("shard") or self.shard,
                "stage": campaign.get("stage") or self.stage,
                "params": self.params if cache_key == (self.experiment, self.run_key) else {},
                "tags": {},
            },
        )
        rid = str(resp["run_id"])
        self._run_ids[cache_key] = rid
        return rid

    def _build_initial_segment_item(self) -> dict[str, Any]:
        # Expensive git/SHA-256/host probes run on the background thread, NEVER on the PPO thread.
        git_info = capture_git_lineage()
        digests = capture_dataset_digests(self.pool_options, self.eval_pool_options)
        parent_sha = self._parent_checkpoint_sha256 or (
            sha256_file(self._parent_checkpoint, use_cache=False) if self._parent_checkpoint else None
        )
        if (
            self._parent_checkpoint is not None
            and self._parent_checkpoint.name.startswith("resume-parent-")
            and self._parent_checkpoint.parent == self._snap_dir
        ):
            try:
                self._parent_checkpoint.unlink(missing_ok=True)
            except OSError:
                pass
        host_probe = sample_host_health(
            steps=self._start_step, total_steps=self.total_steps, update=self._start_update
        )
        return {
            "kind": "init",
            "campaign": dict(self._campaign),
            "params": self.params,
            "segment": {
                "segment_id": self._segment_id,
                "start_step": self._start_step,
                "start_update": self._start_update,
                "git_sha": git_info["git_sha"],
                "git_branch": git_info["git_branch"],
                "git_dirty": git_info["git_dirty"],
                "git_diff": git_info["git_diff"],
                "hostname": host_probe["hostname"],
                "host_type": host_probe["host_type"],
                "gpu_name": host_probe.get("gpu_name"),
                "luajit_mode": os.environ.get("DST_RL_LUAJIT_MODE", "tuned"),
                "cli_args": self._sanitized_cli,
                "pool_options": self.pool_options,
                "eval_pool_options": self.eval_pool_options,
                "parent_run_id": self._parent_run_id,
                "parent_checkpoint_sha256": parent_sha,
                "dataset_digests": digests,
                "provenance": "live",
            },
        }

    def _dispatch_item(self, item: Mapping[str, Any]) -> None:
        kind = item["kind"]
        campaign = item.get("campaign") or self._campaign
        if kind == "init":
            exp = str(campaign["experiment"])
            rkey = str(campaign["run_key"])
            resp = _post_json(
                f"{self.base_url}/ingest/v1/runs/upsert",
                self.token,
                {
                    "experiment": exp,
                    "run_key": rkey,
                    "run_name": campaign.get("run_name") or rkey,
                    "shard": campaign.get("shard"),
                    "stage": campaign.get("stage"),
                    "params": item.get("params") or {},
                    "tags": {},
                },
            )
            rid = str(resp["run_id"])
            self._run_ids[(exp, rkey)] = rid
            _post_json(
                f"{self.base_url}/ingest/v1/runs/{rid}/segment",
                self.token,
                {"segment": dict(item["segment"])},
            )
            return

        run_id = self._resolve_run_id(campaign)
        if kind == "metrics":
            _post_json(
                f"{self.base_url}/ingest/v1/runs/{run_id}/metrics",
                self.token,
                {"rows": [item["row"]]},
            )
        elif kind == "eval":
            _post_json(
                f"{self.base_url}/ingest/v1/runs/{run_id}/eval",
                self.token,
                {
                    "step": item["step"],
                    "update": item.get("update"),
                    "report": item["report"],
                    "behavior_text": item.get("behavior_text"),
                    "is_best": item.get("is_best", False),
                    "checkpoint_relpath": item.get("checkpoint_relpath"),
                    "register_model": item.get("register_model", True),
                },
                timeout=30.0,
            )
        elif kind == "heartbeat":
            _post_json(
                f"{self.base_url}/ingest/v1/runs/{run_id}/heartbeat",
                self.token,
                {"heartbeat": item["heartbeat"]},
            )
        elif kind == "artifact_file":
            p = Path(item["local_path"])
            if not p.is_file():
                raise PermanentRejectError(404, f"local snapshot missing: {p}")
            data = p.read_bytes()
            meta = item.get("metadata") or {}
            hdrs = {
                "X-Artifact-Path": item["rel_path"],
                "X-Artifact-Meta-B64": base64.b64encode(json.dumps(meta).encode("utf-8")).decode("ascii"),
            }
            _post_binary(f"{self.base_url}/ingest/v1/runs/{run_id}/artifact", self.token, data, extra_headers=hdrs)
            alias_rel = item.get("also_alias_rel")
            aliases = alias_rel if isinstance(alias_rel, (list, tuple)) else ([alias_rel] if alias_rel else [])
            for a_rel in aliases:
                if a_rel:
                    hdrs["X-Artifact-Path"] = a_rel
                    _post_binary(f"{self.base_url}/ingest/v1/runs/{run_id}/artifact", self.token, data, extra_headers=hdrs)

    def _writer_and_sender_loop(self) -> None:
        # Repair any truncated trailing spool line from a previous crash BEFORE appending init.
        with self._spool_lock:
            self._repair_truncated_spool_tail_locked()
        # Enqueue init segment asynchronously on startup.
        try:
            init_item = self._build_initial_segment_item()
            with self._spool_lock:
                with self._spool_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(init_item, allow_nan=False) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
        except Exception as exc:
            self._record_error(f"init segment failed: {exc}")
        finally:
            self._init_done.set()

        backoff = 1.0
        while not self._stop.is_set() or not self._mem_queue.empty() or not self._is_spool_drained():
            self._flush_mem_to_spool()
            sent_any = False
            while True:
                self._flush_mem_to_spool()
                try:
                    with self._spool_lock:
                        if not self._spool_path.is_file():
                            break
                        cursor = self._read_cursor()
                        size = self._spool_path.stat().st_size
                        if cursor >= size:
                            break
                        with self._spool_path.open("rb") as f:
                            f.seek(cursor)
                            raw_line = f.readline()
                            next_cursor = f.tell()
                except OSError as exc:
                    self._record_error(f"spool read error: {exc}")
                    break

                if not raw_line:
                    break
                # Incomplete trailing line (no newline yet): pause unless stopping.
                if not raw_line.endswith(b"\n"):
                    if next_cursor < size:
                        if self._write_deadletter("truncated_midfile_line", raw_line.decode("utf-8", errors="replace")):
                            with self._spool_lock:
                                self._write_cursor(next_cursor)
                        continue
                    if self._stop.is_set():
                        if self._write_deadletter("truncated_tail_line", raw_line.decode("utf-8", errors="replace")):
                            with self._spool_lock:
                                self._write_cursor(next_cursor)
                    break

                try:
                    item = _validate_spool_item(json.loads(raw_line.decode("utf-8")))
                except (UnicodeDecodeError, json.JSONDecodeError, _MalformedSpoolError) as exc:
                    if self._write_deadletter(f"malformed_record: {exc}", raw_line.decode("utf-8", errors="replace")):
                        with self._spool_lock:
                            self._write_cursor(next_cursor)
                    continue

                try:
                    self._dispatch_item(item)
                    with self._spool_lock:
                        self._write_cursor(next_cursor)
                    backoff = 1.0
                    self._consecutive_failures = 0
                    sent_any = True
                except PermanentRejectError as exc:
                    # Permanently rejected record: durably quarantine & advance so spool never deadlocks.
                    if self._write_deadletter(str(exc), item):
                        with self._spool_lock:
                            self._write_cursor(next_cursor)
                    continue
                except Exception as exc:
                    self._consecutive_failures += 1
                    self._record_error(f"dispatch transient error: {exc}")
                    if self._stop.is_set():
                        return
                    self._wake.wait(timeout=backoff)
                    self._wake.clear()
                    backoff = min(30.0, backoff * 2.0)
                    break

            if self._stop.is_set() and self._mem_queue.empty() and (self._is_spool_drained() or self._consecutive_failures > 0):
                break
            if not sent_any:
                self._wake.wait(timeout=0.5)
                self._wake.clear()

    def _heartbeat_loop(self) -> None:
        while not self._hb_stop.wait(timeout=self.heartbeat_interval):
            try:
                rid = self._run_ids.get((self.experiment, self.run_key))
                if not rid or self._hb_stop.is_set():
                    continue
                with self._state_lock:
                    steps, update, sps = self._steps, self._update, self._last_sps
                hb = sample_host_health(
                    steps=steps, total_steps=self.total_steps, update=update,
                    samples_per_second=sps, status="running",
                )
                hb["segment_id"] = self._segment_id
                if self._hb_stop.is_set():
                    break
                _post_json(
                    f"{self.base_url}/ingest/v1/runs/{rid}/heartbeat",
                    self.token,
                    {"heartbeat": hb},
                    timeout=5.0,
                )
            except Exception:
                pass

    def _replay_loop(self) -> None:
        scripts = self.eval_pool_options.get("scripts_zip") or self.pool_options.get("scripts_zip")
        if not scripts:
            return
        data_dir = self.eval_pool_options.get("data_dir") or self.pool_options.get("data_dir")
        arena_bank = self.eval_pool_options.get("arena_bank_path") or self.pool_options.get("arena_bank_path")
        # Recover any unfinished replay jobs persisted from a prior interrupted run.
        if self.auto_milestone_replays:
            for recovered in self._load_persisted_replay_jobs():
                try:
                    self._replay_queue.put_nowait(recovered)
                except queue.Full:
                    break

        while not self._replay_stop.is_set() or not self._replay_queue.empty():
            try:
                job = self._replay_queue.get(timeout=0.5)
            except queue.Empty:
                if self._replay_stop.is_set():
                    break
                continue
            try:
                job_id = str(job.get("job_id") or "")
                step = int(job["step"])
                ckpt_snap = Path(job["ckpt_snap"])
                targets = list(job.get("targets") or [])
                campaign = dict(job.get("campaign") or self._campaign)
                ckpt_sha = sha256_file(ckpt_snap, use_cache=False) or ""
                if not ckpt_snap.is_file() or not ckpt_sha:
                    if self._write_deadletter("milestone_replay_missing_checkpoint", job):
                        self._update_or_remove_persisted_replay_job(job_id, None)
                    continue
                out_replays = self.out_dir / "replays" / f"step-{step:09d}-{ckpt_sha[:8]}"
                out_replays.mkdir(parents=True, exist_ok=True)
                remaining_targets: list[dict[str, Any]] = []
                for tgt in targets:
                    tgt_rec = dict(tgt)
                    attempts = int(tgt_rec.get("attempts", 0))
                    scen, seed = tgt_rec["scenario"], int(tgt_rec["seed"])
                    recording = tgt_rec.get("recording")
                    rpath = out_replays / f"{scen}-{seed}.dstreplay"
                    vpath = out_replays / f"{scen}-{seed}.verified.json"

                    def _has_verified_marker(rp: Path, vp: Path) -> Path | None:
                        try:
                            sp = find_telemetry_sidecar(rp)
                            if sp is None or not (rp.is_file() and sp.is_file() and vp.is_file()):
                                return None
                            marker = json.loads(vp.read_text(encoding="utf-8"))
                            if not isinstance(marker, dict):
                                return None
                            r_sha = sha256_file(rp, use_cache=False)
                            s_sha = sha256_file(sp, use_cache=False)
                            if (
                                r_sha and s_sha
                                and marker.get("replay_sha256") == r_sha
                                and marker.get("rl_sha256") == s_sha
                                and marker.get("recording") == recording
                            ):
                                return sp
                            return None
                        except (OSError, json.JSONDecodeError, TypeError, ValueError):
                            return None

                    fail_reason: str | None = None
                    # Reuse an existing pair ONLY when a previous rc==0 run wrote a digest-verified marker
                    # (so outputs from a failed record_replay verification can never be published on retry).
                    spath = _has_verified_marker(rpath, vpath)
                    if spath is None:
                        for leftover in (rpath, vpath, *(rpath.with_suffix(s) for s in TELEMETRY_SUFFIXES)):
                            if leftover.is_file():
                                try:
                                    leftover.unlink()
                                except OSError:
                                    pass
                        cmd = [
                            sys.executable, "-m", "sim.native_train.record_replay",
                            "--checkpoint", str(ckpt_snap),
                            "--scenarios", scen,
                            "--seed", str(seed),
                            "--out-dir", str(out_replays),
                            "--scripts-zip", str(scripts),
                            "--device", "cpu",
                        ]
                        for key in ("max_steps", "rtt_mean_ms", "rtt_jitter_ms"):
                            value = (recording or {}).get(key)
                            if value is not None:
                                cmd.extend(["--" + key.replace("_", "-"), str(value)])
                        if data_dir:
                            cmd.extend(["--data-dir", str(data_dir)])
                        if arena_bank:
                            cmd.extend(["--arena-bank", str(arena_bank)])
                        try:
                            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
                            if proc.returncode != 0:
                                fail_reason = f"record_replay rc={proc.returncode}"
                        except (OSError, subprocess.SubprocessError) as exc:
                            fail_reason = f"record_replay error: {exc}"
                        if fail_reason is None:
                            try:
                                spath = find_telemetry_sidecar(rpath)
                                r_sha = sha256_file(rpath, use_cache=False) if rpath.is_file() else None
                                s_sha = sha256_file(spath, use_cache=False) if spath is not None else None
                                if not (r_sha and s_sha and spath is not None and rpath.stat().st_size >= 8 and spath.stat().st_size > 0):
                                    fail_reason = f"record_replay missing valid output pair for {scen}-{seed}"
                                else:
                                    tmp_v = vpath.with_suffix(".verified.json.tmp")
                                    with tmp_v.open("w", encoding="utf-8") as vf:
                                        marker = {"replay_sha256": r_sha, "rl_sha256": s_sha, "recording": recording}
                                        vf.write(json.dumps(marker) + "\n")
                                        vf.flush()
                                        os.fsync(vf.fileno())
                                    tmp_v.replace(vpath)
                            except OSError as exc:
                                fail_reason = f"verification marker write error: {exc}"
                        if fail_reason is not None:
                            # Clean unverified files produced by a failed recorder or marker failure immediately.
                            for bad in (rpath, vpath, vpath.with_suffix(".verified.json.tmp"), *(rpath.with_suffix(s) for s in TELEMETRY_SUFFIXES)):
                                try:
                                    bad.unlink(missing_ok=True)
                                except OSError:
                                    pass

                    if fail_reason is None and spath is not None:
                        meta = {
                            "scenario": scen, "seed": seed, "step": step,
                            "checkpoint": ckpt_snap.name, "checkpoint_sha256": ckpt_sha,
                            "reason": tgt_rec.get("reason", "milestone"),
                        }
                        subdir = f"replays/step-{step:09d}-{ckpt_sha[:8]}"
                        ok_s = self._append_spool_durable({
                            "kind": "artifact_file",
                            "campaign": campaign,
                            "rel_path": f"{subdir}/{spath.name}",
                            "local_path": str(spath.resolve()),
                            "metadata": meta,
                        })
                        ok_r = ok_s and self._append_spool_durable({
                            "kind": "artifact_file",
                            "campaign": campaign,
                            "rel_path": f"{subdir}/{rpath.name}",
                            "local_path": str(rpath.resolve()),
                            "metadata": meta,
                        })
                        if not ok_r:
                            fail_reason = "durable spool append failed for milestone replay"

                    if fail_reason is not None:
                        tgt_rec["attempts"] = attempts + 1
                        tgt_rec["last_error"] = fail_reason
                        if tgt_rec["attempts"] >= 3:
                            if not self._write_deadletter(
                                f"milestone_replay_exhausted: {fail_reason}",
                                {"job_id": job_id, "target": tgt_rec},
                            ):
                                # Retain pending target if deadletter itself could not be durably written.
                                remaining_targets.append(tgt_rec)
                        else:
                            remaining_targets.append(tgt_rec)

                if remaining_targets:
                    updated_job = {**job, "targets": remaining_targets}
                    self._update_or_remove_persisted_replay_job(job_id, updated_job)
                    # Schedule bounded in-process retry if reporter is still active and targets remain under retry budget.
                    if not self._replay_stop.is_set() and any(int(t.get("attempts", 0)) < 3 for t in remaining_targets):
                        if not self._replay_stop.wait(timeout=1.0):
                            try:
                                self._replay_queue.put_nowait(updated_job)
                            except queue.Full:
                                pass
                else:
                    self._update_or_remove_persisted_replay_job(job_id, None)
            except Exception as exc:
                self._record_error(f"replay worker job error: {exc}")
