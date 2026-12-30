"""Managed loopback dst-viewer subprocess + bounded on-demand replay & diff recording jobs."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.parse import urlencode
import uuid

import httpx

from . import DEFAULT_VIEWER_PORT
from .lineage import sha256_file
from .store import MonitorStore

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VIEWER_BIN = REPO_ROOT / "sim" / "dst-rust-sim" / "target" / "release" / "dst-viewer"


def _safe_stage_stem(run_id: str, rel_path: str) -> str:
    digest = hashlib.sha256(f"{run_id}:{rel_path}".encode("utf-8")).hexdigest()[:12]
    stem = Path(rel_path).stem
    clean = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in stem)[:48]
    return f"{clean}_{digest}"


def _is_valid_replay_pair(replay_path: Path) -> bool:
    if not replay_path.is_file() or replay_path.stat().st_size < 8:
        return False
    try:
        with replay_path.open("rb") as f:
            if f.read(8) != b"DSTRPL01":
                return False
    except OSError:
        return False
    sidecar = replay_path.with_suffix(".rl.jsonl")
    return sidecar.is_file() and sidecar.stat().st_size > 0


class ViewerProxyManager:
    """Own a loopback-only dst-viewer gallery subprocess and stage/select replays safely."""

    def __init__(
        self,
        *,
        stage_dir: Path,
        port: int = DEFAULT_VIEWER_PORT,
        viewer_bin: Path | None = None,
        assets_dir: Path | None = None,
    ):
        self.stage_dir = Path(stage_dir).expanduser().resolve()
        self.stage_dir.mkdir(parents=True, exist_ok=True)
        self.port = int(port)
        self.viewer_bin = Path(viewer_bin) if viewer_bin else DEFAULT_VIEWER_BIN
        self.assets_dir = Path(assets_dir).expanduser().resolve() if assets_dir else None
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._lock = threading.RLock()
        self._proc: subprocess.Popen | None = None
        self._active_primary: str | None = None
        self._active_diff: str | None = None
        self._selection_id: str | None = None

    def is_available(self) -> bool:
        return self.viewer_bin.is_file()

    def ensure_started(self) -> bool:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return True
            if not self.viewer_bin.is_file():
                return False
            cmd = [
                str(self.viewer_bin),
                "serve",
                "--dir",
                str(self.stage_dir),
                "--port",
                str(self.port),
            ]
            if self.assets_dir and self.assets_dir.is_dir():
                cmd.extend(["--assets-dir", str(self.assets_dir)])
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if self._proc.poll() is not None:
                    self._proc = None
                    return False
                try:
                    r = httpx.get(
                        f"{self.base_url}/api/version",
                        headers={"Host": f"127.0.0.1:{self.port}"},
                        timeout=0.5,
                    )
                    if r.status_code == 200:
                        return True
                except httpx.HTTPError:
                    time.sleep(0.1)
            return False

    def stop(self) -> None:
        with self._lock:
            proc, self._proc = self._proc, None
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

    def _stage_file_pair(self, src_replay: Path, stem: str) -> str:
        """Copy/hard-link a regular .dstreplay (+ optional .rl.jsonl) into stage_dir."""
        dst_replay = self.stage_dir / f"{stem}.dstreplay"
        if not dst_replay.is_file():
            try:
                os.link(src_replay, dst_replay)
            except OSError:
                shutil.copy2(src_replay, dst_replay)
        src_tel = src_replay.with_suffix(".rl.jsonl")
        if src_tel.is_file():
            dst_tel = self.stage_dir / f"{stem}.rl.jsonl"
            if not dst_tel.is_file():
                try:
                    os.link(src_tel, dst_tel)
                except OSError:
                    shutil.copy2(src_tel, dst_tel)
        return dst_replay.name

    def stage_and_select(
        self,
        store: MonitorStore,
        *,
        primary_run_id: str,
        primary_rel_path: str,
        diff_run_id: str | None = None,
        diff_rel_path: str | None = None,
    ) -> dict[str, Any]:
        primary_src = store.resolve_replay_file(primary_run_id, primary_rel_path)
        primary_name = self._stage_file_pair(primary_src, _safe_stage_stem(primary_run_id, primary_rel_path))
        diff_name = None
        if diff_run_id and diff_rel_path:
            diff_src = store.resolve_replay_file(diff_run_id, diff_rel_path)
            diff_name = self._stage_file_pair(diff_src, _safe_stage_stem(diff_run_id, diff_rel_path))

        if not self.ensure_started():
            raise RuntimeError(f"dst-viewer binary unavailable or failed to start ({self.viewer_bin})")

        with self._lock:
            host = f"127.0.0.1:{self.port}"
            rep_resp = httpx.get(f"{self.base_url}/api/replays", headers={"Host": host}, timeout=3.0)
            rep_resp.raise_for_status()
            sel_id = rep_resp.json().get("selection_id")
            q: dict[str, str] = {"primary": primary_name}
            if diff_name:
                q["diff"] = diff_name
            if sel_id:
                q["selection_id"] = str(sel_id)
            sel_resp = httpx.post(
                f"{self.base_url}/api/select?{urlencode(q)}",
                headers={
                    "Host": host,
                    "Origin": f"http://{host}",
                    "Sec-Fetch-Site": "same-origin",
                    "Content-Length": "0",
                },
                timeout=5.0,
            )
            if sel_resp.status_code != 200:
                raise RuntimeError(f"dst-viewer /api/select failed ({sel_resp.status_code}): {sel_resp.text}")
            body = sel_resp.json()
            self._active_primary = primary_name
            self._active_diff = diff_name
            self._selection_id = body.get("selection_id")
            return {
                "primary": primary_name,
                "diff": diff_name,
                "selection_id": self._selection_id,
                "viewer_url": "/viewer",
            }

    def status(self) -> dict[str, Any]:
        with self._lock:
            running = self._proc is not None and self._proc.poll() is None
            return {
                "available": self.is_available(),
                "running": running,
                "port": self.port,
                "has_assets": bool(self.assets_dir and self.assets_dir.is_dir()),
                "active_primary": self._active_primary,
                "active_diff": self._active_diff,
            }


class ReplayJobManager:
    """Bounded background worker pool for on-demand single & diff replay recording."""

    def __init__(
        self,
        store: MonitorStore,
        *,
        scripts_zip: Path | None = None,
        data_dir: Path | None = None,
        val_bank: Path | None = None,
        max_workers: int = 2,
    ):
        self.store = store
        self.scripts_zip = Path(scripts_zip).expanduser().resolve() if scripts_zip else (REPO_ROOT / ".local" / "scripts.zip")
        self.data_dir = Path(data_dir).expanduser().resolve() if data_dir else None
        self.val_bank = Path(val_bank).expanduser().resolve() if val_bank else (REPO_ROOT / ".local" / "combat_arenas" / "val.bin")
        self._pool = ThreadPoolExecutor(max_workers=max(1, max_workers), thread_name_prefix="dst-replay-job")
        self._lock = threading.RLock()
        self._jobs: dict[str, dict[str, Any]] = {}

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: -j["created_ts"])[:50]

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job else None

    def _update_job(self, job_id: str, **fields: Any) -> dict[str, Any]:
        with self._lock:
            job = self._jobs[job_id]
            job.update(fields)
            job["updated_ts"] = time.time()
            snap = dict(job)
        self.store.publish_event("replay_job", snap)
        return snap

    def _cache_dir_name(
        self,
        *,
        ckpt_sha: str,
        max_steps: int,
        shard: str | None,
        with_critic: bool,
    ) -> str:
        # Content-addressed key covers weights SHA-256 and every parameter that changes output.
        params_key = json.dumps({
            "ckpt_sha": ckpt_sha,
            "max_steps": int(max_steps),
            "shard": shard or "auto",
            "with_critic": bool(with_critic),
            "val_bank": sha256_file(self.val_bank) if self.val_bank and self.val_bank.is_file() else None,
            "scripts": sha256_file(self.scripts_zip) if self.scripts_zip.is_file() else None,
        }, sort_keys=True)
        digest = hashlib.sha256(params_key.encode("utf-8")).hexdigest()[:12]
        return f"ondemand-{ckpt_sha[:10]}-{digest}"

    def _record_one(
        self,
        *,
        run_id: str,
        checkpoint_ref: str,
        scenario: str,
        seed: int,
        max_steps: int,
        shard: str | None = None,
        with_critic: bool = True,
    ) -> dict[str, Any]:
        ckpt = self.store.resolve_checkpoint_file(run_id, checkpoint_ref)
        ckpt_sha = sha256_file(ckpt)
        if not ckpt_sha:
            raise FileNotFoundError(f"cannot hash checkpoint {ckpt}")
        if not self.scripts_zip.is_file():
            raise FileNotFoundError(f"scripts.zip not found at {self.scripts_zip}")
        art = self.store.run_artifact_dir(run_id)
        cache_dir = self._cache_dir_name(
            ckpt_sha=ckpt_sha, max_steps=max_steps, shard=shard, with_critic=with_critic
        )
        out_dir = art / "replays" / cache_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        expected = out_dir / f"{scenario}-{seed}.dstreplay"
        base_meta = {
            "scenario": scenario,
            "seed": seed,
            "checkpoint": ckpt.name,
            "checkpoint_sha256": ckpt_sha,
            "max_steps": int(max_steps),
            "shard": shard,
            "reason": "on_demand",
        }
        # Reuse only when BOTH replay header and sidecar exist under the exact content-addressed key.
        if _is_valid_replay_pair(expected):
            return self.store.register_local_replay(run_id, expected, metadata=base_meta)

        # Clean any partial/corrupt leftovers from an aborted recording under this cache key.
        for leftover in (expected, expected.with_suffix(".rl.jsonl")):
            if leftover.is_file():
                leftover.unlink()

        cmd = [
            sys.executable,
            "-m",
            "sim.native_train.record_replay",
            "--checkpoint",
            str(ckpt),
            "--scenarios",
            scenario,
            "--seed",
            str(seed),
            "--max-steps",
            str(max_steps),
            "--out-dir",
            str(out_dir),
            "--scripts-zip",
            str(self.scripts_zip),
            "--device",
            "cpu",
        ]
        if shard:
            cmd.extend(["--shard", shard])
        if self.data_dir and self.data_dir.is_dir():
            cmd.extend(["--data-dir", str(self.data_dir)])
        if self.val_bank and self.val_bank.is_file():
            cmd.extend(["--arena-bank", str(self.val_bank)])
        if with_critic:
            cmd.append("--critic")

        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=240, check=False)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()[-800:]
            raise RuntimeError(f"record_replay failed (rc={proc.returncode}): {err}")
        parsed = {}
        for line in reversed(proc.stdout.splitlines()):
            line = line.strip()
            if line.startswith("{"):
                try:
                    parsed = json.loads(line)
                    break
                except json.JSONDecodeError:
                    pass
        if not _is_valid_replay_pair(expected):
            raise RuntimeError(f"record_replay succeeded but valid pair {expected.name} missing")
        return self.store.register_local_replay(
            run_id,
            expected,
            metadata={
                **base_meta,
                "outcome": parsed.get("outcome"),
                "return": parsed.get("return"),
                "steps": parsed.get("steps"),
            },
        )

    def submit_record(
        self,
        *,
        run_id: str,
        checkpoint_ref: str = "best.pt",
        scenario: str,
        seed: int = 1000000,
        max_steps: int = 675,
        shard: str | None = None,
    ) -> dict[str, Any]:
        self.store.resolve_checkpoint_file(run_id, checkpoint_ref)
        job_id = uuid.uuid4().hex[:12]
        job = {
            "job_id": job_id,
            "kind": "record",
            "status": "queued",
            "run_id": run_id,
            "checkpoint": checkpoint_ref,
            "scenario": scenario,
            "seed": int(seed),
            "max_steps": int(max_steps),
            "created_ts": time.time(),
            "updated_ts": time.time(),
            "result": None,
            "error": None,
        }
        with self._lock:
            self._jobs[job_id] = job

        def _work():
            self._update_job(job_id, status="running")
            try:
                entry = self._record_one(
                    run_id=run_id,
                    checkpoint_ref=checkpoint_ref,
                    scenario=scenario,
                    seed=int(seed),
                    max_steps=int(max_steps),
                    shard=shard,
                )
                self._update_job(job_id, status="completed", result={"primary": entry})
            except Exception as exc:
                self._update_job(job_id, status="failed", error=str(exc))

        self._pool.submit(_work)
        self.store.publish_event("replay_job", dict(job))
        return dict(job)

    def submit_diff(
        self,
        *,
        primary_run_id: str,
        primary_checkpoint: str,
        diff_run_id: str,
        diff_checkpoint: str,
        scenario: str,
        seed: int = 1000000,
        max_steps: int = 675,
        shard: str | None = None,
    ) -> dict[str, Any]:
        self.store.resolve_checkpoint_file(primary_run_id, primary_checkpoint)
        self.store.resolve_checkpoint_file(diff_run_id, diff_checkpoint)
        job_id = uuid.uuid4().hex[:12]
        job = {
            "job_id": job_id,
            "kind": "diff",
            "status": "queued",
            "primary_run_id": primary_run_id,
            "primary_checkpoint": primary_checkpoint,
            "diff_run_id": diff_run_id,
            "diff_checkpoint": diff_checkpoint,
            "scenario": scenario,
            "seed": int(seed),
            "max_steps": int(max_steps),
            "created_ts": time.time(),
            "updated_ts": time.time(),
            "result": None,
            "error": None,
        }
        with self._lock:
            self._jobs[job_id] = job

        def _work():
            self._update_job(job_id, status="running")
            try:
                primary = self._record_one(
                    run_id=primary_run_id,
                    checkpoint_ref=primary_checkpoint,
                    scenario=scenario,
                    seed=int(seed),
                    max_steps=int(max_steps),
                    shard=shard,
                )
                diff = self._record_one(
                    run_id=diff_run_id,
                    checkpoint_ref=diff_checkpoint,
                    scenario=scenario,
                    seed=int(seed),
                    max_steps=int(max_steps),
                    shard=shard,
                )
                self._update_job(job_id, status="completed", result={"primary": primary, "diff": diff})
            except Exception as exc:
                self._update_job(job_id, status="failed", error=str(exc))

        self._pool.submit(_work)
        self.store.publish_event("replay_job", dict(job))
        return dict(job)
