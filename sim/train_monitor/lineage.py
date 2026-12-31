"""Stdlib-only lineage capture, host GPU/RAM telemetry, anomaly detection, and milestone replay selection."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import platform
import re
import shutil
import socket
import subprocess
import time
from typing import Any, Mapping, Sequence

from . import MAX_GIT_DIFF_BYTES

_SHA_CACHE: dict[tuple[str, int, int], str] = {}
DST_BUILD_ID = "768999"
OBS_SCHEMA_LABEL = "dst_native_v1.2"
_SECRET_FLAG_RE = re.compile(
    r"^--?(?:[a-z0-9_-]*(?:token|secret|password|passwd|apikey|api-key|auth|key)[a-z0-9_-]*|tracker-t[a-z0-9_-]*)$",
    re.I,
)


def sanitize_cli_args(argv: Sequence[str]) -> list[str]:
    """Strip credential-bearing CLI flags (both `--flag val` and `--flag=val`) before logging."""
    out: list[str] = []
    skip_next = False
    for arg in argv:
        s = str(arg)
        if skip_next:
            out.append("[REDACTED]")
            skip_next = False
            continue
        if "=" in s and s.startswith("-"):
            flag, _ = s.split("=", 1)
            if _SECRET_FLAG_RE.match(flag):
                out.append(f"{flag}=[REDACTED]")
                continue
        if _SECRET_FLAG_RE.match(s):
            out.append(s)
            skip_next = True
            continue
        out.append(s)
    return out


def classify_stage(
    explicit_stage: str | None = None,
    scenario_names: Sequence[str] | None = None,
    run_name: str | None = None,
) -> str:
    """Classify curriculum stage consistently across PPO and backfill (never mislabeling `full` as `stage_a`)."""
    if explicit_stage in ("stage_a", "stage_b", "full"):
        return explicit_stage
    names = tuple(scenario_names or ())
    if names:
        has_s1 = any("_s1_" in str(n) for n in names)
        has_s2 = any("_s2_" in str(n) for n in names)
        if has_s1 and has_s2:
            return "full"
        if has_s1:
            return "stage_a"
        if has_s2:
            return "stage_b"
    if run_name:
        low = run_name.lower()
        has_a = "stage_a" in low or "_s1_" in low
        has_b = "stage_b" in low or "_s2_" in low
        if has_a and has_b:
            return "full"
        if has_a:
            return "stage_a"
        if has_b:
            return "stage_b"
    return "full"


def sha256_file(path: str | Path | None, *, use_cache: bool = True) -> str | None:
    """Compute SHA-256 hex digest of a file (optionally cached by resolved path, size, mtime_ns)."""
    if not path:
        return None
    p = Path(path).expanduser()
    if not p.is_file():
        return None
    key: tuple[str, int, int] | None = None
    if use_cache:
        try:
            st = p.stat()
            key = (str(p.resolve()), st.st_size, st.st_mtime_ns)
            cached = _SHA_CACHE.get(key)
            if cached is not None:
                return cached
        except OSError:
            return None
    h = hashlib.sha256()
    try:
        with p.open("rb") as f:
            while chunk := f.read(1024 * 1024):
                h.update(chunk)
    except OSError:
        return None
    digest = h.hexdigest()
    if use_cache and key is not None:
        _SHA_CACHE[key] = digest
    return digest


def _run_git(repo_root: Path, *args: str, timeout: float = 4.0) -> str | None:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


def capture_git_lineage(repo_root: str | Path | None = None) -> dict[str, Any]:
    """Capture commit SHA, branch, dirty flag, and bounded dirty diff patch."""
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
    sha = (_run_git(root, "rev-parse", "HEAD") or "").strip() or None
    short_sha = sha[:7] if sha else None
    branch = (_run_git(root, "rev-parse", "--abbrev-ref", "HEAD") or "").strip() or None
    status = _run_git(root, "status", "--porcelain")
    dirty = bool(status and status.strip())
    diff_text = None
    diff_truncated = False
    if dirty:
        raw = _run_git(root, "diff", "HEAD") or ""
        raw_bytes = raw.encode("utf-8", errors="replace")
        if len(raw_bytes) > MAX_GIT_DIFF_BYTES:
            diff_text = raw_bytes[:MAX_GIT_DIFF_BYTES].decode("utf-8", errors="ignore") + "\n... [truncated]\n"
            diff_truncated = True
        elif raw:
            diff_text = raw
    return {
        "git_sha": sha,
        "git_short_sha": short_sha,
        "git_branch": branch,
        "git_dirty": dirty,
        "git_diff": diff_text,
        "git_diff_truncated": diff_truncated,
    }


def capture_dataset_digests(
    pool_options: Mapping[str, Any] | None = None,
    eval_pool_options: Mapping[str, Any] | None = None,
    *,
    include_runtime_defaults: bool = True,
) -> dict[str, Any]:
    """Fingerprint arena banks, scripts.zip, and (for live runs) current DST build & schema."""
    p = pool_options or {}
    e = eval_pool_options or {}
    train_bank = p.get("arena_bank_path")
    val_bank = e.get("arena_bank_path")
    scripts = p.get("scripts_zip") or e.get("scripts_zip")
    out: dict[str, Any] = {}
    if train_bank:
        out["train_bin_path"] = str(train_bank)
        out["train_bin_sha256"] = sha256_file(train_bank)
    elif include_runtime_defaults:
        out["train_bin_path"] = None
        out["train_bin_sha256"] = None
    if val_bank:
        out["val_bin_path"] = str(val_bank)
        out["val_bin_sha256"] = sha256_file(val_bank)
    elif include_runtime_defaults:
        out["val_bin_path"] = None
        out["val_bin_sha256"] = None
    if scripts:
        out["scripts_zip_path"] = str(scripts)
        out["scripts_zip_sha256"] = sha256_file(scripts)
    elif include_runtime_defaults:
        out["scripts_zip_path"] = None
        out["scripts_zip_sha256"] = None
    if include_runtime_defaults:
        out["dst_build"] = DST_BUILD_ID
        out["obs_schema"] = OBS_SCHEMA_LABEL
    return out


def detect_host_type() -> str:
    """Classify execution environment: colab, wsl2, mac, linux, or windows."""
    if os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU") or (
        Path("/content").is_dir() and "google.colab" in os.environ.get("PYTHONPATH", "")
    ):
        return "colab"
    sysname = platform.system().lower()
    if sysname == "darwin":
        return "mac"
    if sysname == "windows":
        return "windows"
    if sysname == "linux":
        rel = platform.release().lower()
        if "microsoft" in rel or "wsl" in rel:
            return "wsl2"
        return "linux"
    return sysname or "unknown"


def _find_nvidia_smi() -> str | None:
    wsl_path = Path("/usr/lib/wsl/lib/nvidia-smi")
    if wsl_path.is_file():
        return str(wsl_path)
    return shutil.which("nvidia-smi")


def _sample_gpu() -> dict[str, Any]:
    exe = _find_nvidia_smi()
    if not exe:
        return {}
    try:
        proc = subprocess.run(
            [
                exe,
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    if proc.returncode != 0 or not proc.stdout.strip():
        return {}
    parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
    if len(parts) < 5:
        return {}

    def _f(val: str) -> float | None:
        try:
            return float(val)
        except ValueError:
            return None

    return {
        "gpu_name": parts[0],
        "gpu_vram_used_mib": _f(parts[1]),
        "gpu_vram_total_mib": _f(parts[2]),
        "gpu_util_pct": _f(parts[3]),
        "gpu_temp_c": _f(parts[4]),
    }


def _sample_ram_mib() -> tuple[float | None, float | None]:
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            vals: dict[str, int] = {}
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if ":" in line:
                    k, rest = line.split(":", 1)
                    toks = rest.strip().split()
                    if toks and toks[0].isdigit():
                        vals[k] = int(toks[0])
            total = vals.get("MemTotal")
            avail = vals.get("MemAvailable", vals.get("MemFree"))
            if total is not None and avail is not None:
                return round((total - avail) / 1024.0, 1), round(total / 1024.0, 1)
        except OSError:
            pass
    return None, None


def _count_workers() -> int | None:
    try:
        proc = subprocess.run(
            ["pgrep", "-fc", "dst-rl-worker"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode in (0, 1) and proc.stdout.strip().isdigit():
            return int(proc.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def sample_host_health(
    *,
    steps: int | None = None,
    total_steps: int | None = None,
    update: int | None = None,
    samples_per_second: float | None = None,
    status: str = "running",
) -> dict[str, Any]:
    """Capture a lightweight host health & training progress heartbeat."""
    ram_used, ram_total = _sample_ram_mib()
    eta_sec = None
    if (
        steps is not None
        and total_steps is not None
        and samples_per_second is not None
        and samples_per_second > 1e-3
        and total_steps > steps
    ):
        eta_sec = round((total_steps - steps) / samples_per_second, 1)
    payload: dict[str, Any] = {
        "ts": time.time(),
        "hostname": socket.gethostname(),
        "host_type": detect_host_type(),
        "pid": os.getpid(),
        "status": status,
        "steps": steps,
        "total_steps": total_steps,
        "update": update,
        "samples_per_second": samples_per_second,
        "eta_sec": eta_sec,
        "ram_used_mib": ram_used,
        "ram_total_mib": ram_total,
        "worker_count": _count_workers(),
    }
    payload.update(_sample_gpu())
    return payload


def compute_anomalies(
    latest_metric: Mapping[str, Any] | None,
    latest_eval: Mapping[str, Any] | None,
    heartbeat: Mapping[str, Any] | None,
    *,
    now: float | None = None,
    stall_seconds: float = 120.0,
) -> list[dict[str, str]]:
    """Compute structured anomaly badges for the Fleet Bar & Run Detail header."""
    alerts: list[dict[str, str]] = []
    ts_now = time.time() if now is None else now

    if heartbeat and heartbeat.get("status") == "running":
        hb_ts = heartbeat.get("ts")
        if isinstance(hb_ts, (int, float)) and (ts_now - hb_ts) > stall_seconds:
            mins = int((ts_now - hb_ts) // 60)
            alerts.append({
                "code": "stalled",
                "severity": "error",
                "label": f"Stalled ({mins}m)",
                "detail": f"No heartbeat for {int(ts_now - hb_ts)}s",
            })
        used = heartbeat.get("gpu_vram_used_mib")
        total = heartbeat.get("gpu_vram_total_mib")
        if isinstance(used, (int, float)) and isinstance(total, (int, float)) and total > 0:
            pct = 100.0 * used / total
            if pct >= 90.0:
                alerts.append({
                    "code": "vram_high",
                    "severity": "warn",
                    "label": f"VRAM {pct:.0f}%",
                    "detail": f"{used:.0f} / {total:.0f} MiB",
                })

    if latest_metric and isinstance(latest_metric, Mapping):
        kl = latest_metric.get("approx_kl")
        if isinstance(kl, (int, float)) and not isinstance(kl, bool) and kl > 0.03:
            alerts.append({
                "code": "kl_spike",
                "severity": "warn",
                "label": f"KL {kl:.3f}",
                "detail": f"approx_kl={kl:.4f} exceeds 0.03",
            })
        raw_spammed = latest_metric.get("spammed_verbs")
        spammed = [str(v) for v in raw_spammed] if isinstance(raw_spammed, (list, tuple)) else []
        if spammed:
            alerts.append({
                "code": "spammed_verbs",
                "severity": "error",
                "label": f"Spam: {','.join(spammed)}",
                "detail": "Utility verb exceeded 35% of non-idle actions",
            })
        raw_buried = latest_metric.get("buried_verbs")
        buried = [str(v) for v in raw_buried] if isinstance(raw_buried, (list, tuple)) else []
        if buried:
            alerts.append({
                "code": "buried_verbs",
                "severity": "warn",
                "label": f"Buried: {','.join(buried)}",
                "detail": "Legal verbs had 0 uses and severe negative logit gap",
            })

    if latest_eval and isinstance(latest_eval, Mapping):
        ov = latest_eval.get("overall")
        ov = ov if isinstance(ov, Mapping) else {}
        nonfinite = ov.get("nonfinite_observations", 0)
        if isinstance(nonfinite, (int, float)) and not isinstance(nonfinite, bool) and nonfinite > 0:
            alerts.append({
                "code": "nonfinite",
                "severity": "error",
                "label": "Non-finite Obs",
                "detail": f"{nonfinite} non-finite observations",
            })
        illegal = ov.get("illegal_action_attempts", 0)
        if isinstance(illegal, (int, float)) and not isinstance(illegal, bool) and illegal > 0:
            alerts.append({
                "code": "illegal_actions",
                "severity": "error",
                "label": "Illegal Actions",
                "detail": f"{ov['illegal_action_attempts']} illegal action attempts",
            })
        if not latest_metric:
            if latest_eval.get("spammed_verbs"):
                alerts.append({
                    "code": "spammed_verbs",
                    "severity": "error",
                    "label": f"Spam: {','.join(str(v) for v in latest_eval['spammed_verbs'])}",
                    "detail": "Utility verb exceeded 35% of non-idle actions",
                })
            if latest_eval.get("buried_verbs"):
                alerts.append({
                    "code": "buried_verbs",
                    "severity": "warn",
                    "label": f"Buried: {','.join(str(v) for v in latest_eval['buried_verbs'])}",
                    "detail": "Legal verbs had 0 uses and severe negative logit gap",
                })

    return alerts


def select_milestone_replay_targets(
    report: Mapping[str, Any],
    *,
    max_fail: int = 3,
    max_pass: int = 2,
) -> list[dict[str, Any]]:
    """Select worst-K failing + representative passing (scenario, seed) pairs from an eval report."""
    tiers = report.get("tiers") or {}
    worst = report.get("worst_episodes") or {}
    episodes = report.get("episodes") or []
    by_scenario: dict[str, list[Mapping[str, Any]]] = {}
    for ep in episodes:
        by_scenario.setdefault(str(ep["scenario"]), []).append(ep)

    failing = sorted(
        ((name, st) for name, st in tiers.items() if not st.get("passed")),
        key=lambda kv: (kv[1].get("win_rate", 0.0), kv[1].get("avg_return", 0.0), kv[0]),
    )
    passing = sorted(
        ((name, st) for name, st in tiers.items() if st.get("passed")),
        key=lambda kv: (-kv[1].get("win_rate", 0.0), kv[1].get("avg_hits_taken", 999.0), kv[0]),
    )

    picks: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()

    for name, _ in failing[:max_fail]:
        cand = (worst.get(name) or by_scenario.get(name) or [None])[0]
        if cand is not None:
            key = (name, int(cand["seed"]))
            if key not in seen:
                seen.add(key)
                picks.append({"scenario": name, "seed": key[1], "reason": "worst_fail"})

    for name, _ in passing[:max_pass]:
        eps = sorted(
            by_scenario.get(name) or [],
            key=lambda e: (not e.get("won"), e.get("hp_drops", 999), -e.get("return", 0.0), int(e["seed"])),
        )
        if eps:
            key = (name, int(eps[0]["seed"]))
            if key not in seen:
                seen.add(key)
                picks.append({"scenario": name, "seed": key[1], "reason": "key_pass"})

    return picks
