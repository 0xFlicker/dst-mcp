"""Stdlib-only non-blocking training reporter with disk-backed retry spool for Mac, WSL2, and Colab."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
from typing import Any, Mapping
import urllib.error
import urllib.request

from .lineage import (
    capture_dataset_digests,
    capture_git_lineage,
    sample_host_health,
    select_milestone_replay_targets,
)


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
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        return json.loads(raw.decode("utf-8")) if raw else {}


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
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        return json.loads(raw.decode("utf-8")) if raw else {}


class TrainingReporter:
    """Async background reporter that never stalls PPO training when the hub is unreachable."""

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
        auto_milestone_replays: bool = True,
        heartbeat_interval: float = 15.0,
    ):
        self.base_url = tracker_url.rstrip("/")
        self.token = token
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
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

        self._spool_path = self.out_dir / "tracker_spool.jsonl"
        self._cursor_path = self.out_dir / "tracker_spool.cursor"
        self._spool_lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._state_lock = threading.Lock()
        self._run_id: str | None = None
        self._steps = int(start_step)
        self._update = int(start_update)
        self._last_sps: float | None = None
        self._replay_queue: queue.Queue = queue.Queue(maxsize=4)

        # Enqueue campaign upsert + immutable revision segment immediately (disk-spooled).
        git_info = capture_git_lineage()
        digests = capture_dataset_digests(self.pool_options, self.eval_pool_options)
        from .lineage import sha256_file

        parent_sha = sha256_file(parent_checkpoint) if parent_checkpoint else None
        host_probe = sample_host_health(steps=start_step, total_steps=self.total_steps, update=start_update)
        self._enqueue({
            "kind": "init",
            "experiment": self.experiment,
            "run_key": self.run_key,
            "run_name": self.run_name,
            "shard": self.shard,
            "stage": self.stage,
            "params": self.params,
            "tags": {"dst.local_out_dir": str(self.out_dir.resolve())},
            "segment": {
                "start_step": int(start_step),
                "start_update": int(start_update),
                "git_sha": git_info["git_sha"],
                "git_branch": git_info["git_branch"],
                "git_dirty": git_info["git_dirty"],
                "git_diff": git_info["git_diff"],
                "hostname": host_probe["hostname"],
                "host_type": host_probe["host_type"],
                "gpu_name": host_probe.get("gpu_name"),
                "luajit_mode": os.environ.get("DST_RL_LUAJIT_MODE", "tuned"),
                "cli_args": cli_args or sys.argv[1:],
                "pool_options": self.pool_options,
                "eval_pool_options": self.eval_pool_options,
                "parent_run_id": parent_run_id,
                "parent_checkpoint_sha256": parent_sha,
                "dataset_digests": digests,
            },
        })

        self._sender = threading.Thread(target=self._sender_loop, name="dst-tracker-sender", daemon=True)
        self._hb_thread = threading.Thread(target=self._heartbeat_loop, name="dst-tracker-hb", daemon=True)
        self._replay_thread = threading.Thread(target=self._replay_loop, name="dst-tracker-replays", daemon=True)
        self._sender.start()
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
        return cls(tracker_url=url, token=tok, **kwargs)

    def _enqueue(self, item: Mapping[str, Any]) -> None:
        line = json.dumps(item, allow_nan=False) + "\n"
        with self._spool_lock:
            with self._spool_path.open("a", encoding="utf-8") as f:
                f.write(line)
        self._wake.set()

    def log_update(self, metrics: Mapping[str, Any]) -> None:
        with self._state_lock:
            self._steps = int(metrics.get("steps", self._steps))
            self._update = int(metrics.get("update", self._update))
            if isinstance(metrics.get("samples_per_second"), (int, float)):
                self._last_sps = float(metrics["samples_per_second"])
        row = dict(metrics)
        row.setdefault("ts", time.time())
        self._enqueue({"kind": "metrics", "row": row})

    def log_eval(
        self,
        *,
        step: int,
        update: int,
        report: Mapping[str, Any],
        behavior_text: str | None,
        is_best: bool,
        best_checkpoint: Path | None = None,
    ) -> None:
        ckpt_rel = f"checkpoints/best-step-{step:09d}.pt" if (is_best and best_checkpoint and best_checkpoint.is_file()) else None
        if ckpt_rel and best_checkpoint is not None:
            self._enqueue({
                "kind": "artifact_file",
                "rel_path": ckpt_rel,
                "local_path": str(best_checkpoint.resolve()),
                "also_alias_rel": "checkpoints/best.pt",
            })
        self._enqueue({
            "kind": "eval",
            "step": int(step),
            "update": int(update),
            "report": dict(report),
            "behavior_text": behavior_text,
            "is_best": bool(is_best),
            "checkpoint_relpath": ckpt_rel,
        })
        if is_best and self.auto_milestone_replays and best_checkpoint is not None and best_checkpoint.is_file():
            targets = select_milestone_replay_targets(report, max_fail=3, max_pass=2)
            if targets:
                try:
                    self._replay_queue.put_nowait((int(step), Path(best_checkpoint), targets))
                except queue.Full:
                    pass

    def finish(self, status: str = "finished", *, flush_timeout: float = 10.0) -> None:
        with self._state_lock:
            steps, update, sps = self._steps, self._update, self._last_sps
        hb = sample_host_health(
            steps=steps, total_steps=self.total_steps, update=update,
            samples_per_second=sps, status=status,
        )
        self._enqueue({"kind": "heartbeat", "heartbeat": hb})
        deadline = time.monotonic() + max(0.5, flush_timeout)
        while time.monotonic() < deadline:
            if self._is_spool_drained():
                break
            self._wake.set()
            time.sleep(0.1)
        self._stop.set()
        self._wake.set()
        self._sender.join(timeout=2.0)

    def _read_cursor(self) -> int:
        if not self._cursor_path.is_file():
            return 0
        try:
            return int(self._cursor_path.read_text(encoding="utf-8").strip() or "0")
        except (OSError, ValueError):
            return 0

    def _write_cursor(self, offset: int) -> None:
        self._cursor_path.write_text(str(offset), encoding="utf-8")

    def _is_spool_drained(self) -> bool:
        with self._spool_lock:
            if not self._spool_path.is_file():
                return True
            return self._read_cursor() >= self._spool_path.stat().st_size

    def _ensure_run_id(self) -> str:
        if self._run_id:
            return self._run_id
        resp = _post_json(
            f"{self.base_url}/ingest/v1/runs/upsert",
            self.token,
            {
                "experiment": self.experiment,
                "run_key": self.run_key,
                "run_name": self.run_name,
                "shard": self.shard,
                "stage": self.stage,
                "params": self.params,
                "tags": {"dst.local_out_dir": str(self.out_dir.resolve())},
            },
        )
        self._run_id = str(resp["run_id"])
        return self._run_id

    def _dispatch_item(self, item: Mapping[str, Any]) -> None:
        kind = item["kind"]
        if kind == "init":
            resp = _post_json(
                f"{self.base_url}/ingest/v1/runs/upsert",
                self.token,
                {
                    "experiment": item["experiment"],
                    "run_key": item["run_key"],
                    "run_name": item["run_name"],
                    "shard": item["shard"],
                    "stage": item["stage"],
                    "params": item.get("params") or {},
                    "tags": item.get("tags") or {},
                },
            )
            self._run_id = str(resp["run_id"])
            seg = dict(item["segment"])
            _post_json(
                f"{self.base_url}/ingest/v1/runs/{self._run_id}/segment",
                self.token,
                {"segment": seg},
            )
            return

        run_id = self._ensure_run_id()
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
                return
            data = p.read_bytes()
            meta = item.get("metadata") or {}
            hdrs = {
                "X-Artifact-Path": item["rel_path"],
                "X-Artifact-Meta-B64": base64.b64encode(json.dumps(meta).encode("utf-8")).decode("ascii"),
            }
            _post_binary(f"{self.base_url}/ingest/v1/runs/{run_id}/artifact", self.token, data, extra_headers=hdrs)
            alias_rel = item.get("also_alias_rel")
            if alias_rel:
                hdrs["X-Artifact-Path"] = alias_rel
                _post_binary(f"{self.base_url}/ingest/v1/runs/{run_id}/artifact", self.token, data, extra_headers=hdrs)

    def _sender_loop(self) -> None:
        backoff = 1.0
        while not self._stop.is_set() or not self._is_spool_drained():
            self._wake.wait(timeout=1.0)
            self._wake.clear()
            while True:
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
                if not raw_line:
                    break
                try:
                    item = json.loads(raw_line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    with self._spool_lock:
                        self._write_cursor(next_cursor)
                    continue
                try:
                    self._dispatch_item(item)
                    with self._spool_lock:
                        self._write_cursor(next_cursor)
                    backoff = 1.0
                except (OSError, urllib.error.URLError, ValueError, KeyError):
                    if self._stop.is_set():
                        return
                    time.sleep(backoff)
                    backoff = min(30.0, backoff * 2.0)
                    break

    def _heartbeat_loop(self) -> None:
        while not self._stop.wait(timeout=self.heartbeat_interval):
            try:
                run_id = self._run_id
                if not run_id:
                    continue
                with self._state_lock:
                    steps, update, sps = self._steps, self._update, self._last_sps
                hb = sample_host_health(
                    steps=steps, total_steps=self.total_steps, update=update,
                    samples_per_second=sps, status="running",
                )
                _post_json(
                    f"{self.base_url}/ingest/v1/runs/{run_id}/heartbeat",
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
        while not self._stop.is_set():
            try:
                step, ckpt, targets = self._replay_queue.get(timeout=1.0)
            except queue.Empty:
                continue
            out_replays = self.out_dir / "replays" / f"step-{step:09d}"
            out_replays.mkdir(parents=True, exist_ok=True)
            for tgt in targets:
                if self._stop.is_set():
                    break
                scen, seed = tgt["scenario"], int(tgt["seed"])
                cmd = [
                    sys.executable, "-m", "sim.native_train.record_replay",
                    "--checkpoint", str(ckpt),
                    "--scenarios", scen,
                    "--seed", str(seed),
                    "--out-dir", str(out_replays),
                    "--scripts-zip", str(scripts),
                    "--device", "cpu",
                ]
                if data_dir:
                    cmd.extend(["--data-dir", str(data_dir)])
                if arena_bank:
                    cmd.extend(["--arena-bank", str(arena_bank)])
                try:
                    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
                except (OSError, subprocess.SubprocessError):
                    continue
                if proc.returncode != 0:
                    continue
                rpath = out_replays / f"{scen}-{seed}.dstreplay"
                spath = out_replays / f"{scen}-{seed}.rl.jsonl"
                meta = {"scenario": scen, "seed": seed, "step": step, "checkpoint": ckpt.name, "reason": tgt.get("reason", "milestone")}
                if spath.is_file():
                    self._enqueue({
                        "kind": "artifact_file",
                        "rel_path": f"replays/step-{step:09d}/{spath.name}",
                        "local_path": str(spath.resolve()),
                        "metadata": meta,
                    })
                if rpath.is_file():
                    self._enqueue({
                        "kind": "artifact_file",
                        "rel_path": f"replays/step-{step:09d}/{rpath.name}",
                        "local_path": str(rpath.resolve()),
                        "metadata": meta,
                    })
