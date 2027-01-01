"""Managed loopback dst-viewer subprocess + bounded on-demand replay & diff recording jobs."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
from urllib.parse import urlencode
import uuid

import httpx

from . import DEFAULT_VIEWER_PORT
from .lineage import sha256_file
from .store import (
    MonitorStore,
    TELEMETRY_SUFFIXES,
    find_telemetry_sidecar,
    telemetry_suffix_of,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VIEWER_BIN = REPO_ROOT / "sim" / "dst-rust-sim" / "target" / "release" / "dst-viewer"
_SCENARIO_TOKEN_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


def _allowed_scenarios() -> frozenset[str]:
    from sim.native_train.env import ALL_REAL_LUA_SCENARIOS

    return frozenset(ALL_REAL_LUA_SCENARIOS)


def validate_scenario_name(scenario: str) -> str:
    """Strictly validate a single supported scenario name before queueing or touching the filesystem."""
    if not isinstance(scenario, str):
        raise ValueError("scenario must be a string")
    s = scenario.strip()
    if not s or not _SCENARIO_TOKEN_RE.match(s) or ".." in s or s in (".", ".."):
        raise ValueError(f"invalid scenario name: {scenario!r}")
    if s not in _allowed_scenarios():
        raise ValueError(f"unsupported scenario name: {s!r}")
    return s


def _safe_stage_stem(run_id: str, rel_path: str, pair_digest: str) -> str:
    digest = hashlib.sha256(f"{run_id}:{rel_path}:{pair_digest}".encode("utf-8")).hexdigest()[:12]
    stem = Path(rel_path).stem
    clean = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in stem)[:40]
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
    sidecar = find_telemetry_sidecar(replay_path)
    return sidecar is not None and sidecar.stat().st_size > 0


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

    def _stage_file_pair(self, src_replay: Path, run_id: str, rel_path: str) -> str:
        """Copy source pair to private temp files first, hash those exact bytes, then atomically publish."""
        with self._lock:
            token = uuid.uuid4().hex[:12]
            tmp_rep = self.stage_dir / f".stage_{token}.dstreplay.tmp"
            tmp_tel = self.stage_dir / f".stage_{token}.telemetry.tmp"
            has_tel = False
            tel_suffix = ".rl.jsonl"
            try:
                shutil.copy2(src_replay, tmp_rep)
                rep_sha = sha256_file(tmp_rep, use_cache=False)
                if not rep_sha:
                    raise RuntimeError(f"failed to hash staged replay copy for {rel_path!r}")
                src_tel = find_telemetry_sidecar(src_replay)
                tel_sha = ""
                if src_tel is not None:
                    tel_suffix = telemetry_suffix_of(src_tel)
                    shutil.copy2(src_tel, tmp_tel)
                    tel_sha = sha256_file(tmp_tel, use_cache=False)
                    if not tel_sha:
                        raise RuntimeError(f"failed to hash staged telemetry copy for {rel_path!r}")
                    has_tel = True
                stem = _safe_stage_stem(run_id, rel_path, f"{rep_sha}:{tel_sha}")
                dst_replay = self.stage_dir / f"{stem}.dstreplay"
                dst_tel = self.stage_dir / f"{stem}{tel_suffix}"
                if has_tel:
                    tmp_tel.replace(dst_tel)
                tmp_rep.replace(dst_replay)
                return dst_replay.name
            finally:
                tmp_rep.unlink(missing_ok=True)
                tmp_tel.unlink(missing_ok=True)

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
        primary_name = self._stage_file_pair(primary_src, primary_run_id, primary_rel_path)
        diff_name = None
        if diff_run_id and diff_rel_path:
            diff_src = store.resolve_replay_file(diff_run_id, diff_rel_path)
            diff_name = self._stage_file_pair(diff_src, diff_run_id, diff_rel_path)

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
        guardian_val_bank: Path | None = None,
        max_workers: int = 2,
    ):
        self.store = store
        self.scripts_zip = Path(scripts_zip).expanduser().resolve() if scripts_zip else (REPO_ROOT / ".local" / "scripts.zip")
        self.data_dir = Path(data_dir).expanduser().resolve() if data_dir else None
        self.val_bank = Path(val_bank).expanduser().resolve() if val_bank else (REPO_ROOT / ".local" / "combat_arenas" / "val.bin")
        self.guardian_val_bank = (guardian_val_bank or REPO_ROOT / ".local" / "guardian" / "val.json").expanduser().resolve()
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

    def _bank_for(self, scenario: str) -> Path:
        if scenario == "ancient_guardian":
            from sim.native_train.env import check_guardian_bank
            check_guardian_bank(self.guardian_val_bank, "val")
            return self.guardian_val_bank
        return self.val_bank

    def _cache_identity(
        self,
        *,
        ckpt_sha: str,
        max_steps: int,
        shard: str | None,
        with_critic: bool,
        bank: Path,
    ) -> dict[str, Any]:
        return {
            "ckpt_sha": ckpt_sha,
            "max_steps": int(max_steps),
            "shard": shard or "auto",
            "with_critic": bool(with_critic),
            "val_bank": sha256_file(bank, use_cache=False) if bank.is_file() else None,
            "scripts": sha256_file(self.scripts_zip, use_cache=False) if self.scripts_zip.is_file() else None,
        }

    def _cache_dir_from_identity(self, ckpt_sha: str, identity: dict[str, Any]) -> str:
        params_key = json.dumps(identity, sort_keys=True)
        digest = hashlib.sha256(params_key.encode("utf-8")).hexdigest()[:12]
        return f"ondemand-{ckpt_sha[:10]}-{digest}"

    def _cache_dir_name(
        self,
        *,
        ckpt_sha: str,
        max_steps: int,
        shard: str | None,
        with_critic: bool,
        scenario: str,
    ) -> str:
        # Content-addressed key covers weights SHA-256 and every parameter that changes output.
        identity = self._cache_identity(ckpt_sha=ckpt_sha, max_steps=max_steps, shard=shard,
                                        with_critic=with_critic, bank=self._bank_for(scenario))
        return self._cache_dir_from_identity(ckpt_sha, identity)

    def _cache_meta_matches(self, expected: Path, identity: dict[str, Any]) -> bool:
        meta_path = expected.with_suffix(".meta.json")
        if not meta_path.is_file() or not _is_valid_replay_pair(expected):
            return False
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        if meta.get("identity") != identity:
            return False
        rep_sha = sha256_file(expected, use_cache=False)
        sidecar = find_telemetry_sidecar(expected)
        tel_sha = sha256_file(sidecar, use_cache=False) if sidecar is not None else None
        return bool(rep_sha and tel_sha and meta.get("replay_sha256") == rep_sha and meta.get("rl_sha256") == tel_sha)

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
        scenario = validate_scenario_name(scenario)
        ckpt_src = self.store.resolve_checkpoint_file(run_id, checkpoint_ref)
        if not self.scripts_zip.is_file():
            raise FileNotFoundError(f"scripts.zip not found at {self.scripts_zip}")
        bank = self._bank_for(scenario)
        art = self.store.run_artifact_dir(run_id)

        # Pin the exact checkpoint bytes BEFORE hashing or spawning the recorder so best.pt replacement cannot race.
        with tempfile.TemporaryDirectory(prefix="dst_pin_") as tmp_dir:
            pinned_ckpt = Path(tmp_dir) / "pinned.pt"
            shutil.copy2(ckpt_src, pinned_ckpt)
            ckpt_sha = sha256_file(pinned_ckpt, use_cache=False)
            if not ckpt_sha:
                raise FileNotFoundError(f"cannot hash pinned checkpoint {ckpt_src}")

            identity = self._cache_identity(
                ckpt_sha=ckpt_sha, max_steps=max_steps, shard=shard, with_critic=with_critic, bank=bank
            )
            cache_dir = self._cache_dir_from_identity(ckpt_sha, identity)
            # Hub-owned reserved generated namespace (blocked from remote generic artifact uploads).
            out_dir = (art / "replays" / "_generated" / cache_dir).resolve()
            if art.resolve() not in out_dir.parents:
                raise ValueError(f"generated replay dir escapes artifact root: {out_dir}")
            out_dir.mkdir(parents=True, exist_ok=True)
            expected = (out_dir / f"{scenario}-{int(seed)}.dstreplay").resolve()
            if expected.parent != out_dir:
                raise ValueError(f"replay output escapes cache dir: {expected}")

            base_meta = {
                "scenario": scenario,
                "seed": int(seed),
                "checkpoint": ckpt_src.name,
                "checkpoint_sha256": ckpt_sha,
                "max_steps": int(max_steps),
                "shard": shard,
                "reason": "on_demand",
            }
            if self._cache_meta_matches(expected, identity):
                return self.store.register_local_replay(run_id, expected, metadata=base_meta)

            # Clean only verified worker-owned leftovers strictly inside out_dir.
            leftovers = [expected, expected.with_suffix(".meta.json"), *(expected.with_suffix(s) for s in TELEMETRY_SUFFIXES)]
            for leftover in leftovers:
                resolved_l = leftover.resolve()
                if resolved_l.parent == out_dir and resolved_l.is_file():
                    resolved_l.unlink()

            cmd = [
                sys.executable,
                "-m",
                "sim.native_train.record_replay",
                "--checkpoint",
                str(pinned_ckpt),
                "--scenarios",
                scenario,
                "--seed",
                str(int(seed)),
                "--max-steps",
                str(int(max_steps)),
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
            if bank.is_file():
                cmd.extend(["--arena-bank", str(bank)])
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

            sidecar = find_telemetry_sidecar(expected)
            meta_doc = {
                "identity": identity,
                "replay_sha256": sha256_file(expected, use_cache=False),
                "rl_sha256": sha256_file(sidecar, use_cache=False) if sidecar is not None else None,
                "ts": time.time(),
            }
            meta_tmp = expected.with_suffix(".meta.json.tmp")
            meta_tmp.write_text(json.dumps(meta_doc, sort_keys=True) + "\n", encoding="utf-8")
            meta_tmp.replace(expected.with_suffix(".meta.json"))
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
        scenario = validate_scenario_name(scenario)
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
        scenario = validate_scenario_name(scenario)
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
