"""Backfill existing local/remote training run directories and replays into MLflow + MonitorStore."""

from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import time
from typing import Any

from .lineage import capture_dataset_digests, classify_stage, sha256_file
from .reporter import _post_binary, _post_json
from .store import MonitorStore


def _read_metrics(run_dir: Path) -> list[dict[str, Any]]:
    mp = run_dir / "metrics.jsonl"
    if not mp.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with mp.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _checkpoint_step_from_file(ckpt_path: Path) -> int | None:
    """Safely read training_state['steps'] from a .pt checkpoint without arbitrary code execution."""
    if not ckpt_path.is_file():
        return None
    try:
        import torch

        data = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if isinstance(data, dict):
            ts = data.get("training_state") or {}
            if isinstance(ts, dict) and isinstance(ts.get("steps"), (int, float)):
                return int(ts["steps"])
    except Exception:
        return None
    return None


def _score_eval(report: dict[str, Any]) -> tuple:
    try:
        from sim.native_train.ppo import checkpoint_score

        return checkpoint_score(report)
    except Exception:
        ov = report.get("overall") or {}
        return (float(ov.get("win_rate", 0.0)), float(ov.get("avg_return", -1e9)), -float(ov.get("avg_hits_taken", 1e9)))


def _collect_evals(run_dir: Path, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    row_by_step = {int(r["steps"]): r for r in rows if isinstance(r.get("steps"), (int, float))}
    evals: list[dict[str, Any]] = []
    for d in sorted(run_dir.glob("eval-*")):
        rp = d / "report.json"
        if not rp.is_file():
            continue
        suffix = d.name.split("-", 1)[1]
        if not suffix.isdigit():
            continue
        step = int(suffix)
        report = json.loads(rp.read_text(encoding="utf-8"))
        bt_path = d / "behavior.txt"
        btxt = bt_path.read_text(encoding="utf-8") if bt_path.is_file() else None
        row = row_by_step.get(step, {})
        evals.append({
            "step": step,
            "update": row.get("update"),
            "report": report,
            "behavior_text": btxt,
            "is_best": bool(row.get("new_best")),
        })
    if evals and not any(e["is_best"] for e in evals):
        best_idx = max(range(len(evals)), key=lambda i: _score_eval(evals[i]["report"]))
        evals[best_idx]["is_best"] = True
    return evals


def _infer_stage_from_run(run_dir: Path, rows: list[dict[str, Any]], evals: list[dict[str, Any]], explicit_stage: str | None) -> str:
    scenarios: list[str] = []
    for r in reversed(rows):
        sw = r.get("scenario_weights") or {}
        if sw:
            scenarios.extend(sw.keys())
            break
    if not scenarios and evals:
        scenarios.extend((evals[-1]["report"].get("tiers") or {}).keys())
    return classify_stage(explicit_stage=explicit_stage, scenario_names=scenarios, run_name=run_dir.name)


def _detect_segments(
    rows: list[dict[str, Any]],
    *,
    git_sha: str | None,
    host_type: str | None,
    hostname: str | None,
    digests: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build honest backfill segments without fabricating current-checkout git/dirty/dataset provenance."""
    base_meta = {
        "git_sha": git_sha,          # None unless operator explicitly supplied historical commit
        "git_dirty": None,           # Unknown for backfilled historical runs
        "host_type": host_type or "unknown",
        "hostname": hostname or "",
        "dataset_digests": digests,  # Empty unless operator supplied explicit dataset paths
        "provenance": "backfilled",
        "imported_at": time.time(),
    }
    if not rows:
        return [{"start_step": 0, "start_update": 0, **base_meta}]
    segs = [{
        "start_step": int(rows[0].get("steps", 0)),
        "start_update": int(rows[0].get("update", 0)),
        "compiled": bool(rows[0].get("compiled")),
        **base_meta,
    }]
    prev_compiled = bool(rows[0].get("compiled"))
    prev_has_timers = "t_rollout" in rows[0]
    for r in rows[1:]:
        cur_compiled = bool(r.get("compiled"))
        cur_has_timers = "t_rollout" in r
        if cur_compiled != prev_compiled or cur_has_timers != prev_has_timers:
            segs.append({
                "start_step": int(r.get("steps", 0)),
                "start_update": int(r.get("update", 0)),
                "compiled": cur_compiled,
                "note": "detected runtime/flag transition on backfill",
                **base_meta,
            })
            prev_compiled = cur_compiled
            prev_has_timers = cur_has_timers
    return segs


def _discover_replays(run_dir: Path, extra_replays_dir: Path | None) -> list[tuple[str, Path, Path | None]]:
    """Discover all .dstreplay pairs under run_dir/replays and optional extra dir without destination collisions."""
    discovered: list[tuple[str, Path, Path | None]] = []
    seen_dests: set[str] = set()
    roots: list[tuple[str, Path]] = [("run", run_dir / "replays")]
    if extra_replays_dir is not None:
        roots.append(("extra", Path(extra_replays_dir).expanduser().resolve()))

    for prefix, base in roots:
        if not base.is_dir():
            continue
        for rp in sorted(base.rglob("*.dstreplay")):
            rel = rp.relative_to(base).as_posix()
            dest_rel = f"replays/{prefix}/{rel}"
            if dest_rel in seen_dests:
                raise ValueError(f"replay destination collision during backfill: {dest_rel}")
            seen_dests.add(dest_rel)
            sidecar = rp.with_suffix(".rl.jsonl")
            discovered.append((dest_rel, rp, sidecar if sidecar.is_file() else None))
    return discovered


def _match_best_checkpoint_step(best_pt: Path, evals: list[dict[str, Any]]) -> int | None:
    """Return the exact verified eval step matching best.pt's embedded training_state['steps'], else None."""
    if not best_pt.is_file() or not evals:
        return None
    ckpt_step = _checkpoint_step_from_file(best_pt)
    if ckpt_step is None:
        return None
    eval_steps = {int(e["step"]) for e in evals}
    return ckpt_step if ckpt_step in eval_steps else None


def _build_explicit_digests(
    *,
    train_bin: Path | None = None,
    val_bin: Path | None = None,
    scripts_zip: Path | None = None,
) -> dict[str, Any]:
    if not (train_bin or val_bin or scripts_zip):
        return {}
    # Never fabricate current hardcoded DST build / observation schema for historical backfills.
    return capture_dataset_digests(
        {"arena_bank_path": str(train_bin) if train_bin else None, "scripts_zip": str(scripts_zip) if scripts_zip else None},
        {"arena_bank_path": str(val_bin) if val_bin else None},
        include_runtime_defaults=False,
    )


def import_run_local(
    store: MonitorStore,
    run_dir: Path,
    *,
    experiment: str | None = None,
    run_key: str | None = None,
    stage: str | None = None,
    host_type: str | None = None,
    hostname: str | None = None,
    git_sha: str | None = None,
    copy_best_pt: bool = True,
    replays_dir: Path | None = None,
    train_bin: Path | None = None,
    val_bin: Path | None = None,
    scripts_zip: Path | None = None,
) -> dict[str, Any]:
    run_dir = Path(run_dir).expanduser().resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"run directory not found: {run_dir}")
    rows = _read_metrics(run_dir)
    evals = _collect_evals(run_dir, rows)
    shard = (rows[-1].get("shard") if rows else None) or ("caves" if "cave" in run_dir.name.lower() else "overworld")
    eff_stage = _infer_stage_from_run(run_dir, rows, evals, stage)
    exp = experiment or f"{shard}-{eff_stage}"
    key = run_key or run_dir.name
    digests = _build_explicit_digests(train_bin=train_bin, val_bin=val_bin, scripts_zip=scripts_zip)
    total_steps = max((int(r.get("steps", 0)) for r in rows), default=0)

    res = store.upsert_run(
        experiment=exp,
        run_key=key,
        run_name=key,
        shard=shard,
        stage=eff_stage,
        params={"shard": shard, "stage": eff_stage, "total_steps": total_steps},
        tags={"backfilled": "true"},
    )
    run_id = res["run_id"]
    # Authorize local checkpoint resolution ONLY through hub-owned trusted directory state.
    store.set_trusted_local_dir(run_id, run_dir)

    for seg in _detect_segments(rows, git_sha=git_sha, host_type=host_type, hostname=hostname, digests=digests):
        store.record_segment(run_id, seg)

    added_metrics = store.record_metrics(run_id, rows)

    best_pt = run_dir / "best.pt"
    matched_best_step = _match_best_checkpoint_step(best_pt, evals)
    best_rel = None
    if copy_best_pt and best_pt.is_file():
        raw = best_pt.read_bytes()
        store.store_artifact(run_id, "checkpoints/best.pt", raw)
        if matched_best_step is not None:
            digest = sha256_file(best_pt) or "unknown"
            best_rel = f"checkpoints/best-step-{matched_best_step:09d}-{digest[:8]}.pt"
            store.store_artifact(run_id, best_rel, raw)

    registered_step: int | None = None
    for ev in evals:
        matches_ckpt = (matched_best_step is not None and int(ev["step"]) == matched_best_step and best_rel is not None)
        ev_res = store.record_eval(
            run_id,
            step=ev["step"],
            update=ev["update"],
            report=ev["report"],
            behavior_text=ev["behavior_text"],
            is_best=ev["is_best"],
            checkpoint_relpath=(best_rel if matches_ckpt else None),
            register_model=matches_ckpt,
        )
        if ev_res.get("model_version") is not None:
            registered_step = int(ev["step"])

    replays = _discover_replays(run_dir, replays_dir)
    for dest_rel, rp, sidecar in replays:
        if sidecar is not None:
            sc_rel = str(Path(dest_rel).with_suffix(".rl.jsonl").as_posix())
            store.store_artifact(run_id, sc_rel, sidecar.read_bytes())
        store.store_artifact(run_id, dest_rel, rp.read_bytes(), metadata={"reason": "imported"})

    store.record_heartbeat(run_id, {
        "ts": os.path.getmtime(run_dir / "metrics.jsonl") if (run_dir / "metrics.jsonl").is_file() else time.time(),
        "hostname": hostname or "",
        "host_type": host_type or "unknown",
        "status": "finished",
        "steps": total_steps,
        "total_steps": total_steps,
        "update": int(rows[-1].get("update", 0)) if rows else 0,
        "samples_per_second": rows[-1].get("samples_per_second") if rows else None,
        "best_pt_sha256": sha256_file(best_pt),
    })
    return {
        "run_id": run_id,
        "run_key": key,
        "experiment": exp,
        "stage": eff_stage,
        "metrics_added": added_metrics,
        "evals_imported": len(evals),
        "replays_imported": len(replays),
        "registered_checkpoint_step": registered_step,
    }


def import_run_remote(
    tracker_url: str,
    token: str,
    run_dir: Path,
    *,
    experiment: str | None = None,
    run_key: str | None = None,
    stage: str | None = None,
    host_type: str | None = None,
    hostname: str | None = None,
    git_sha: str | None = None,
    upload_best_pt: bool = True,
    replays_dir: Path | None = None,
    train_bin: Path | None = None,
    val_bin: Path | None = None,
    scripts_zip: Path | None = None,
) -> dict[str, Any]:
    base = tracker_url.rstrip("/")
    run_dir = Path(run_dir).expanduser().resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"run directory not found: {run_dir}")
    rows = _read_metrics(run_dir)
    evals = _collect_evals(run_dir, rows)
    shard = (rows[-1].get("shard") if rows else None) or ("caves" if "cave" in run_dir.name.lower() else "overworld")
    eff_stage = _infer_stage_from_run(run_dir, rows, evals, stage)
    exp = experiment or f"{shard}-{eff_stage}"
    key = run_key or run_dir.name
    digests = _build_explicit_digests(train_bin=train_bin, val_bin=val_bin, scripts_zip=scripts_zip)
    total_steps = max((int(r.get("steps", 0)) for r in rows), default=0)

    up = _post_json(f"{base}/ingest/v1/runs/upsert", token, {
        "experiment": exp, "run_key": key, "run_name": key, "shard": shard, "stage": eff_stage,
        "params": {"shard": shard, "stage": eff_stage, "total_steps": total_steps},
        "tags": {"backfilled": "true"},
    })
    run_id = up["run_id"]
    for seg in _detect_segments(rows, git_sha=git_sha, host_type=host_type, hostname=hostname, digests=digests):
        _post_json(f"{base}/ingest/v1/runs/{run_id}/segment", token, {"segment": seg})

    added = 0
    for i in range(0, len(rows), 100):
        resp = _post_json(f"{base}/ingest/v1/runs/{run_id}/metrics", token, {"rows": rows[i:i + 100]}, timeout=30.0)
        added += int(resp.get("added", 0))

    best_pt = run_dir / "best.pt"
    matched_best_step = _match_best_checkpoint_step(best_pt, evals)
    best_rel = None
    if upload_best_pt and best_pt.is_file():
        raw = best_pt.read_bytes()
        _post_binary(f"{base}/ingest/v1/runs/{run_id}/artifact", token, raw, extra_headers={"X-Artifact-Path": "checkpoints/best.pt"})
        if matched_best_step is not None:
            digest = sha256_file(best_pt) or "unknown"
            best_rel = f"checkpoints/best-step-{matched_best_step:09d}-{digest[:8]}.pt"
            _post_binary(f"{base}/ingest/v1/runs/{run_id}/artifact", token, raw, extra_headers={"X-Artifact-Path": best_rel})

    registered_step: int | None = None
    for ev in evals:
        matches_ckpt = (matched_best_step is not None and int(ev["step"]) == matched_best_step and best_rel is not None)
        ev_res = _post_json(f"{base}/ingest/v1/runs/{run_id}/eval", token, {
            "step": ev["step"], "update": ev["update"], "report": ev["report"],
            "behavior_text": ev["behavior_text"], "is_best": ev["is_best"],
            "checkpoint_relpath": best_rel if matches_ckpt else None,
            "register_model": matches_ckpt,
        }, timeout=30.0)
        if ev_res.get("model_version") is not None:
            registered_step = int(ev["step"])

    replays = _discover_replays(run_dir, replays_dir)
    meta_b64 = base64.b64encode(json.dumps({"reason": "imported"}).encode()).decode("ascii")
    for dest_rel, rp, sidecar in replays:
        if sidecar is not None:
            sc_rel = str(Path(dest_rel).with_suffix(".rl.jsonl").as_posix())
            _post_binary(f"{base}/ingest/v1/runs/{run_id}/artifact", token, sidecar.read_bytes(),
                         extra_headers={"X-Artifact-Path": sc_rel})
        _post_binary(f"{base}/ingest/v1/runs/{run_id}/artifact", token, rp.read_bytes(),
                     extra_headers={"X-Artifact-Path": dest_rel, "X-Artifact-Meta-B64": meta_b64})

    _post_json(f"{base}/ingest/v1/runs/{run_id}/heartbeat", token, {"heartbeat": {
        "hostname": hostname or "", "host_type": host_type or "unknown", "status": "finished",
        "steps": total_steps, "total_steps": total_steps,
        "update": int(rows[-1].get("update", 0)) if rows else 0,
    }})
    return {
        "run_id": run_id,
        "run_key": key,
        "experiment": exp,
        "stage": eff_stage,
        "metrics_added": added,
        "evals_imported": len(evals),
        "replays_imported": len(replays),
        "registered_checkpoint_step": registered_step,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Existing training output directory (e.g. .local/native_train/ow_v1_1_stage_a)")
    parser.add_argument("--root", type=Path, default=Path(".local/train_monitor"), help="Local MonitorStore root")
    parser.add_argument("--tracker-url", default=None, help="Remote ingest hub URL (if omitted, imports locally into --root)")
    parser.add_argument("--token", default=None, help="Bearer token for --tracker-url")
    parser.add_argument("--experiment", default=None)
    parser.add_argument("--run-key", default=None)
    parser.add_argument("--stage", choices=("stage_a", "stage_b", "full"), default=None)
    parser.add_argument("--host-type", default=None, help="Explicit originating host type (mac, wsl2, colab)")
    parser.add_argument("--hostname", default=None, help="Explicit originating hostname")
    parser.add_argument("--git-sha", default=None, help="Explicit historical git commit SHA")
    parser.add_argument("--train-bin", type=Path, default=None, help="Explicit historical train.bin to fingerprint")
    parser.add_argument("--val-bin", type=Path, default=None, help="Explicit historical val.bin to fingerprint")
    parser.add_argument("--scripts-zip", type=Path, default=None, help="Explicit historical scripts.zip to fingerprint")
    parser.add_argument("--replays-dir", type=Path, default=None, help="Optional extra directory of .dstreplay files to attach")
    parser.add_argument("--no-copy-best", action="store_true", help="Do not copy/upload best.pt into artifact store")
    args = parser.parse_args(argv)

    common = dict(
        experiment=args.experiment,
        run_key=args.run_key,
        stage=args.stage,
        host_type=args.host_type,
        hostname=args.hostname,
        git_sha=args.git_sha,
        replays_dir=args.replays_dir,
        train_bin=args.train_bin,
        val_bin=args.val_bin,
        scripts_zip=args.scripts_zip,
    )
    if args.tracker_url:
        tok = args.token or os.environ.get("DST_TRACKER_TOKEN") or ""
        res = import_run_remote(args.tracker_url, tok, args.run_dir, upload_best_pt=not args.no_copy_best, **common)
    else:
        store = MonitorStore(args.root)
        res = import_run_local(store, args.run_dir, copy_best_pt=not args.no_copy_best, **common)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
