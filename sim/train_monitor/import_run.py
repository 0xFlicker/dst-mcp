"""Backfill existing local/remote training run directories and replays into MLflow + MonitorStore."""

from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
from typing import Any

from .lineage import capture_dataset_digests, capture_git_lineage, detect_host_type, sha256_file
from .reporter import _post_binary, _post_json
from .store import MonitorStore


def _infer_stage(run_dir: Path, rows: list[dict[str, Any]]) -> str:
    name = run_dir.name.lower()
    if "stage_a" in name or "s1" in name:
        return "stage_a"
    if "stage_b" in name or "s2" in name:
        return "stage_b"
    for r in reversed(rows):
        sw = r.get("scenario_weights") or {}
        if any("_s1_" in k for k in sw):
            return "stage_a"
        if any("_s2_" in k for k in sw):
            return "stage_b"
    return "full"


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
    return evals


def _detect_segments(
    rows: list[dict[str, Any]],
    *,
    git_sha: str | None,
    host_type: str,
    hostname: str,
    digests: dict[str, Any],
) -> list[dict[str, Any]]:
    if not rows:
        return [{
            "start_step": 0,
            "start_update": 0,
            "git_sha": git_sha,
            "git_dirty": False,
            "host_type": host_type,
            "hostname": hostname,
            "dataset_digests": digests,
        }]
    segs = [{
        "start_step": int(rows[0].get("steps", 0)),
        "start_update": int(rows[0].get("update", 0)),
        "git_sha": git_sha,
        "git_dirty": False,
        "host_type": host_type,
        "hostname": hostname,
        "compiled": bool(rows[0].get("compiled")),
        "dataset_digests": digests,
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
                "git_sha": git_sha,
                "git_dirty": False,
                "host_type": host_type,
                "hostname": hostname,
                "compiled": cur_compiled,
                "note": "detected runtime/flag transition on backfill",
                "dataset_digests": digests,
            })
            prev_compiled = cur_compiled
            prev_has_timers = cur_has_timers
    return segs


def import_run_local(
    store: MonitorStore,
    run_dir: Path,
    *,
    experiment: str | None = None,
    run_key: str | None = None,
    host_type: str | None = None,
    hostname: str | None = None,
    git_sha: str | None = None,
    copy_best_pt: bool = True,
    replays_dir: Path | None = None,
) -> dict[str, Any]:
    run_dir = Path(run_dir).expanduser().resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"run directory not found: {run_dir}")
    rows = _read_metrics(run_dir)
    shard = (rows[-1].get("shard") if rows else None) or ("caves" if "cave" in run_dir.name.lower() else "overworld")
    stage = _infer_stage(run_dir, rows)
    exp = experiment or f"{shard}-{stage}"
    key = run_key or run_dir.name
    git = capture_git_lineage()
    sha = git_sha or git["git_sha"]
    ht = host_type or detect_host_type()
    hn = hostname or os.uname().nodename
    digests = capture_dataset_digests(
        {"arena_bank_path": ".local/combat_arenas/train.bin", "scripts_zip": ".local/scripts.zip"},
        {"arena_bank_path": ".local/combat_arenas/val.bin"},
    )
    total_steps = max((int(r.get("steps", 0)) for r in rows), default=0)
    params = {
        "shard": shard,
        "stage": stage,
        "total_steps": total_steps,
        "imported_from": str(run_dir),
    }
    res = store.upsert_run(
        experiment=exp,
        run_key=key,
        run_name=key,
        shard=shard,
        stage=stage,
        params=params,
        tags={"dst.local_out_dir": str(run_dir), "dst.backfilled": "true"},
    )
    run_id = res["run_id"]

    # Only add segments if none recorded yet (idempotent backfill).
    detail = store.get_run_detail(run_id)
    if not detail["segments"]:
        for seg in _detect_segments(rows, git_sha=sha, host_type=ht, hostname=hn, digests=digests):
            store.record_segment(run_id, seg)

    added_metrics = store.record_metrics(run_id, rows)

    best_rel = None
    best_pt = run_dir / "best.pt"
    if copy_best_pt and best_pt.is_file():
        best_rel = "checkpoints/best.pt"
        store.store_artifact(run_id, best_rel, best_pt.read_bytes())

    evals = _collect_evals(run_dir, rows)
    # Ensure at least the best-scoring eval is marked is_best if none were flagged in metrics.jsonl.
    if evals and not any(e["is_best"] for e in evals):
        best_idx = max(range(len(evals)), key=lambda i: evals[i]["report"].get("overall", {}).get("win_rate", 0.0))
        evals[best_idx]["is_best"] = True
    for ev in evals:
        store.record_eval(
            run_id,
            step=ev["step"],
            update=ev["update"],
            report=ev["report"],
            behavior_text=ev["behavior_text"],
            is_best=ev["is_best"],
            checkpoint_relpath=(best_rel if ev["is_best"] else None),
        )

    replays_added = 0
    scan_dirs = [run_dir / "replays"]
    if replays_dir is not None:
        scan_dirs.append(Path(replays_dir).expanduser().resolve())
    for rdir in scan_dirs:
        if not rdir.is_dir():
            continue
        for rp in sorted(rdir.rglob("*.dstreplay")):
            rel_replay = f"replays/imported/{rp.name}"
            sidecar = rp.with_suffix(".rl.jsonl")
            if sidecar.is_file():
                store.store_artifact(run_id, f"replays/imported/{sidecar.name}", sidecar.read_bytes())
            store.store_artifact(run_id, rel_replay, rp.read_bytes(), metadata={"reason": "imported"})
            replays_added += 1

    store.record_heartbeat(run_id, {
        "ts": os.path.getmtime(run_dir / "metrics.jsonl") if (run_dir / "metrics.jsonl").is_file() else 0.0,
        "hostname": hn,
        "host_type": ht,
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
        "metrics_added": added_metrics,
        "evals_imported": len(evals),
        "replays_imported": replays_added,
    }


def import_run_remote(
    tracker_url: str,
    token: str,
    run_dir: Path,
    *,
    experiment: str | None = None,
    run_key: str | None = None,
    host_type: str | None = None,
    git_sha: str | None = None,
    upload_best_pt: bool = True,
    replays_dir: Path | None = None,
) -> dict[str, Any]:
    base = tracker_url.rstrip("/")
    run_dir = Path(run_dir).expanduser().resolve()
    rows = _read_metrics(run_dir)
    shard = (rows[-1].get("shard") if rows else None) or ("caves" if "cave" in run_dir.name.lower() else "overworld")
    stage = _infer_stage(run_dir, rows)
    exp = experiment or f"{shard}-{stage}"
    key = run_key or run_dir.name
    git = capture_git_lineage()
    sha = git_sha or git["git_sha"]
    ht = host_type or detect_host_type()
    hn = os.uname().nodename
    total_steps = max((int(r.get("steps", 0)) for r in rows), default=0)

    up = _post_json(f"{base}/ingest/v1/runs/upsert", token, {
        "experiment": exp, "run_key": key, "run_name": key, "shard": shard, "stage": stage,
        "params": {"shard": shard, "stage": stage, "total_steps": total_steps},
        "tags": {"dst.local_out_dir": str(run_dir), "dst.backfilled": "true"},
    })
    run_id = up["run_id"]
    digests = capture_dataset_digests()
    for seg in _detect_segments(rows, git_sha=sha, host_type=ht, hostname=hn, digests=digests):
        _post_json(f"{base}/ingest/v1/runs/{run_id}/segment", token, {"segment": seg})

    added = 0
    for i in range(0, len(rows), 100):
        resp = _post_json(f"{base}/ingest/v1/runs/{run_id}/metrics", token, {"rows": rows[i:i + 100]}, timeout=30.0)
        added += int(resp.get("added", 0))

    best_rel = None
    best_pt = run_dir / "best.pt"
    if upload_best_pt and best_pt.is_file():
        best_rel = "checkpoints/best.pt"
        _post_binary(
            f"{base}/ingest/v1/runs/{run_id}/artifact", token, best_pt.read_bytes(),
            extra_headers={"X-Artifact-Path": best_rel},
        )

    evals = _collect_evals(run_dir, rows)
    for ev in evals:
        _post_json(f"{base}/ingest/v1/runs/{run_id}/eval", token, {
            "step": ev["step"], "update": ev["update"], "report": ev["report"],
            "behavior_text": ev["behavior_text"], "is_best": ev["is_best"],
            "checkpoint_relpath": best_rel if ev["is_best"] else None,
        }, timeout=30.0)

    replays_added = 0
    if replays_dir and Path(replays_dir).is_dir():
        for rp in sorted(Path(replays_dir).rglob("*.dstreplay")):
            sc = rp.with_suffix(".rl.jsonl")
            meta_b64 = base64.b64encode(json.dumps({"reason": "imported"}).encode()).decode("ascii")
            if sc.is_file():
                _post_binary(f"{base}/ingest/v1/runs/{run_id}/artifact", token, sc.read_bytes(),
                             extra_headers={"X-Artifact-Path": f"replays/imported/{sc.name}"})
            _post_binary(f"{base}/ingest/v1/runs/{run_id}/artifact", token, rp.read_bytes(),
                         extra_headers={"X-Artifact-Path": f"replays/imported/{rp.name}",
                                        "X-Artifact-Meta-B64": meta_b64})
            replays_added += 1

    _post_json(f"{base}/ingest/v1/runs/{run_id}/heartbeat", token, {"heartbeat": {
        "hostname": hn, "host_type": ht, "status": "finished",
        "steps": total_steps, "total_steps": total_steps,
        "update": int(rows[-1].get("update", 0)) if rows else 0,
    }})
    return {"run_id": run_id, "run_key": key, "experiment": exp,
            "metrics_added": added, "evals_imported": len(evals), "replays_imported": replays_added}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Existing training output directory (e.g. .local/native_train/ow_v1_1_stage_a)")
    parser.add_argument("--root", type=Path, default=Path(".local/train_monitor"), help="Local MonitorStore root")
    parser.add_argument("--tracker-url", default=None, help="Remote ingest hub URL (if omitted, imports locally into --root)")
    parser.add_argument("--token", default=None, help="Bearer token for --tracker-url")
    parser.add_argument("--experiment", default=None)
    parser.add_argument("--run-key", default=None)
    parser.add_argument("--host-type", default=None)
    parser.add_argument("--git-sha", default=None)
    parser.add_argument("--replays-dir", type=Path, default=None, help="Optional extra directory of .dstreplay files to attach")
    parser.add_argument("--no-copy-best", action="store_true", help="Do not copy/upload best.pt into artifact store")
    args = parser.parse_args(argv)

    if args.tracker_url:
        tok = args.token or os.environ.get("DST_TRACKER_TOKEN") or ""
        res = import_run_remote(
            args.tracker_url, tok, args.run_dir,
            experiment=args.experiment, run_key=args.run_key,
            host_type=args.host_type, git_sha=args.git_sha,
            upload_best_pt=not args.no_copy_best, replays_dir=args.replays_dir,
        )
    else:
        store = MonitorStore(args.root)
        res = import_run_local(
            store, args.run_dir,
            experiment=args.experiment, run_key=args.run_key,
            host_type=args.host_type, git_sha=args.git_sha,
            copy_best_pt=not args.no_copy_best, replays_dir=args.replays_dir,
        )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
