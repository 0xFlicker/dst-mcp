"""MLflow Tracking + Model Registry System of Record & live fleet store for dst-mcp."""

from __future__ import annotations

import asyncio
import json
import math
import os
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Mapping
from urllib.parse import unquote, urlparse

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from mlflow.entities import Metric, Param, RunTag
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from . import ALLOWED_MODEL_ALIASES, MAX_ARTIFACT_BYTES
from .lineage import compute_anomalies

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


def _safe_rel_path(rel_path: str) -> Path:
    """Validate strictly relative artifact path with no traversal or absolute roots."""
    if not rel_path or rel_path.startswith("/") or "\\" in rel_path:
        raise ValueError(f"invalid relative artifact path: {rel_path!r}")
    p = Path(rel_path)
    if p.is_absolute() or any(part in ("", ".", "..") for part in p.parts):
        raise ValueError(f"unsafe relative artifact path: {rel_path!r}")
    return p


def _artifact_dir_from_uri(uri: str) -> Path:
    parsed = urlparse(uri)
    if parsed.scheme == "file":
        return Path(unquote(parsed.path))
    return Path(uri)


def _sanitize_mlflow_metric_name(name: str) -> str:
    return "".join(ch if (ch.isalnum() or ch in ("_", "-", ".", "/", " ")) else "_" for ch in name)


def _is_finite_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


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


class MonitorStore:
    """Thread-safe MLflow + fast local-index store for training campaigns, evals, models, and replays."""

    def __init__(self, root_dir: str | Path):
        self.root = Path(root_dir).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "mlflow.db"
        self.artifacts_root = self.root / "artifacts"
        self.artifacts_root.mkdir(parents=True, exist_ok=True)
        self.tracking_uri = f"sqlite:///{self.db_path}"
        self.client = MlflowClient(tracking_uri=self.tracking_uri, registry_uri=self.tracking_uri)
        # Ensure SQLite WAL mode for concurrent reads from UI + writes from ingest.
        self._enable_wal()
        self._lock = threading.RLock()
        self._heartbeats: dict[str, dict[str, Any]] = {}
        self._subscribers: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = set()
        self._load_persisted_heartbeats()

    def _enable_wal(self) -> None:
        # Force MLflow to initialize schema first, then set WAL pragma.
        try:
            self.client.search_experiments(max_results=1)
        except Exception:
            pass
        if self.db_path.is_file():
            with sqlite3.connect(str(self.db_path)) as conn:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")

    def _load_persisted_heartbeats(self) -> None:
        for exp in self.client.search_experiments():
            for run in self.client.search_runs([exp.experiment_id], max_results=500):
                art = _artifact_dir_from_uri(run.info.artifact_uri)
                hb_file = art / "monitor" / "heartbeat.json"
                if hb_file.is_file():
                    try:
                        self._heartbeats[run.info.run_id] = json.loads(hb_file.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        pass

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
        with self._lock:
            existing = self.client.get_experiment_by_name(exp_name)
            if existing is not None:
                return existing.experiment_id
            exp_art = self.artifacts_root / _sanitize_mlflow_metric_name(exp_name)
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
    ) -> dict[str, Any]:
        """Idempotently find or create one continuous MLflow run per (experiment, run_key)."""
        if not run_key or not run_key.strip():
            raise ValueError("run_key must be non-empty")
        run_key = run_key.strip()
        with self._lock:
            exp_id = self.get_or_create_experiment(experiment)
            # Search existing campaign run by exact dst.run_key tag.
            matches = self.client.search_runs(
                [exp_id],
                filter_string=f"tags.`dst.run_key` = '{run_key.replace(chr(39), '')}'",
                max_results=5,
            )
            if matches:
                run = matches[0]
                run_id = run.info.run_id
                created = False
            else:
                init_tags = {"dst.run_key": run_key}
                if shard:
                    init_tags["dst.shard"] = str(shard)
                if stage:
                    init_tags["dst.stage"] = str(stage)
                run = self.client.create_run(
                    exp_id,
                    run_name=run_name or run_key,
                    tags=init_tags,
                )
                run_id = run.info.run_id
                created = True

            # Record params only for keys not yet set (MLflow params are immutable once written).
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
                sval = json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else str(v)
                tag_objs.append(RunTag(str(k)[:250], sval[:4990]))

            if new_params or tag_objs:
                self.client.log_batch(run_id, params=new_params, tags=tag_objs)

            art_dir = _artifact_dir_from_uri(run.info.artifact_uri)
            (art_dir / "monitor").mkdir(parents=True, exist_ok=True)
            res = {"run_id": run_id, "experiment_id": exp_id, "run_key": run_key, "created": created}
        self.publish_event("run_upserted", res)
        return res

    def run_artifact_dir(self, run_id: str) -> Path:
        run = self.client.get_run(run_id)
        art = _artifact_dir_from_uri(run.info.artifact_uri)
        art.mkdir(parents=True, exist_ok=True)
        return art

    def record_segment(
        self,
        run_id: str,
        segment: Mapping[str, Any],
        *,
        git_diff: str | None = None,
    ) -> dict[str, Any]:
        """Append an immutable revision segment (code/flag/host transition) to a campaign run."""
        with self._lock:
            art = self.run_artifact_dir(run_id)
            seg_path = art / "monitor" / "revision_segments.jsonl"
            existing = _read_jsonl(seg_path)
            seg_idx = len(existing)
            record = dict(segment)
            record.setdefault("ts", time.time())
            record["segment_idx"] = seg_idx

            if git_diff:
                diff_rel = f"monitor/segment_{seg_idx:03d}.diff"
                diff_path = art / diff_rel
                diff_path.parent.mkdir(parents=True, exist_ok=True)
                diff_path.write_text(git_diff, encoding="utf-8")
                record["git_diff_artifact"] = diff_rel

            record.pop("git_diff", None)
            _append_jsonl(seg_path, record)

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
            self.client.log_batch(run_id, tags=tags)
        self.publish_event("segment", {"run_id": run_id, "segment": record})
        return record

    def record_metrics(self, run_id: str, rows: list[Mapping[str, Any]]) -> int:
        """Record a batch of update metric dicts into MLflow and the fast local cache."""
        if not rows:
            return 0
        with self._lock:
            art = self.run_artifact_dir(run_id)
            cache_path = art / "monitor" / "metrics_cache.jsonl"
            existing_steps = {
                int(r["steps"]) for r in _read_jsonl(cache_path) if isinstance(r.get("steps"), (int, float))
            }
            ml_metrics: list[Metric] = []
            added = 0
            last_row: dict[str, Any] | None = None
            for raw in rows:
                row = dict(raw)
                step = int(row.get("steps", 0))
                if step in existing_steps:
                    continue
                existing_steps.add(step)
                ts_ms = int(float(row.get("ts", time.time())) * 1000)
                row.setdefault("ts", ts_ms / 1000.0)
                _append_jsonl(cache_path, row)
                added += 1
                last_row = row

                for key in SCALAR_METRIC_KEYS:
                    val = row.get(key)
                    if _is_finite_number(val):
                        ml_metrics.append(Metric(key, float(val), ts_ms, step))
                if isinstance(row.get("early_stop"), bool):
                    ml_metrics.append(Metric("early_stop", 1.0 if row["early_stop"] else 0.0, ts_ms, step))
                val_ov = row.get("validation")
                if isinstance(val_ov, Mapping):
                    for vk in ("win_rate", "avg_return", "death_rate", "avg_dmg_taken",
                               "avg_hits_taken", "avg_steps", "action_ok_rate"):
                        vv = val_ov.get(vk)
                        if _is_finite_number(vv):
                            ml_metrics.append(Metric(f"val/{vk}", float(vv), ts_ms, step))
                ema = row.get("ema")
                if isinstance(ema, Mapping):
                    for sname, sstats in ema.items():
                        if isinstance(sstats, Mapping) and _is_finite_number(sstats.get("win")):
                            ml_metrics.append(
                                Metric(_sanitize_mlflow_metric_name(f"ema_win/{sname}"),
                                       float(sstats["win"]), ts_ms, step)
                            )

            # MLflow caps log_batch at 1000 metrics per call.
            for idx in range(0, len(ml_metrics), 900):
                self.client.log_batch(run_id, metrics=ml_metrics[idx:idx + 900])

            if last_row is not None:
                tags = [
                    RunTag("dst.latest_step", str(int(last_row.get("steps", 0)))),
                    RunTag("dst.latest_update", str(int(last_row.get("update", 0)))),
                ]
                if _is_finite_number(last_row.get("samples_per_second")):
                    tags.append(RunTag("dst.latest_sps", f"{float(last_row['samples_per_second']):.1f}"))
                self.client.log_batch(run_id, tags=tags)

        if last_row is not None:
            self.publish_event("metrics", {"run_id": run_id, "added": added, "latest": last_row})
        return added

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
    ) -> dict[str, Any]:
        """Persist full 55-scenario Behavior Runner report + auto-register MLflow Model Version on new_best."""
        with self._lock:
            run = self.client.get_run(run_id)
            art = _artifact_dir_from_uri(run.info.artifact_uri)
            eval_dir = art / "evals" / f"eval-{step:09d}"
            eval_dir.mkdir(parents=True, exist_ok=True)
            report_path = eval_dir / "report.json"
            report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            if behavior_text is not None:
                (eval_dir / "behavior.txt").write_text(behavior_text, encoding="utf-8")

            tiers = report.get("tiers") or {}
            tier_total = len(tiers)
            tier_passed = sum(1 for t in tiers.values() if t.get("passed"))
            ov = report.get("overall") or {}
            ts_ms = int(time.time() * 1000)

            ml_metrics: list[Metric] = [
                Metric("val/tier_passed", float(tier_passed), ts_ms, step),
                Metric("val/tier_total", float(tier_total), ts_ms, step),
            ]
            for vk in ("win_rate", "avg_return", "death_rate", "avg_dmg_taken", "avg_hits_taken", "avg_steps"):
                if _is_finite_number(ov.get(vk)):
                    ml_metrics.append(Metric(f"val/{vk}", float(ov[vk]), ts_ms, step))
            for sname, st in tiers.items():
                if _is_finite_number(st.get("win_rate")):
                    ml_metrics.append(Metric(_sanitize_mlflow_metric_name(f"tier_win/{sname}"),
                                             float(st["win_rate"]), ts_ms, step))
                if _is_finite_number(st.get("avg_hits_taken")):
                    ml_metrics.append(Metric(_sanitize_mlflow_metric_name(f"tier_hits/{sname}"),
                                             float(st["avg_hits_taken"]), ts_ms, step))
            for idx in range(0, len(ml_metrics), 900):
                self.client.log_batch(run_id, metrics=ml_metrics[idx:idx + 900])

            entry = {
                "step": int(step),
                "update": update,
                "ts": time.time(),
                "is_best": bool(is_best),
                "passed": bool(report.get("passed")),
                "tier_passed": tier_passed,
                "tier_total": tier_total,
                "overall": dict(ov),
                "buried_verbs": list(report.get("buried_verbs") or []),
                "spammed_verbs": list(report.get("spammed_verbs") or []),
                "standoff": (report.get("standoff") or {}).get("passed"),
                "report_relpath": f"evals/eval-{step:09d}/report.json",
                "checkpoint_relpath": checkpoint_relpath,
            }
            idx_path = art / "monitor" / "evals_index.jsonl"
            existing = [r for r in _read_jsonl(idx_path) if int(r.get("step", -1)) != int(step)]
            existing.append(entry)
            existing.sort(key=lambda r: int(r.get("step", 0)))
            idx_path.write_text(
                "".join(json.dumps(r, allow_nan=False) + "\n" for r in existing),
                encoding="utf-8",
            )

            model_version_info = None
            if is_best:
                model_version_info = self._register_best_version(
                    run, step=step, update=update, entry=entry, checkpoint_relpath=checkpoint_relpath
                )
                tags = [
                    RunTag("dst.best_step", str(step)),
                    RunTag("dst.best_win_rate", f"{float(ov.get('win_rate', 0.0)):.4f}"),
                    RunTag("dst.best_avg_hits", f"{float(ov.get('avg_hits_taken', 0.0)):.2f}"),
                    RunTag("dst.best_tier_pass", f"{tier_passed}/{tier_total}"),
                ]
                if model_version_info:
                    tags.append(RunTag("dst.best_model_name", model_version_info["model_name"]))
                    tags.append(RunTag("dst.best_model_version", str(model_version_info["version"])))
                self.client.log_batch(run_id, tags=tags)

        payload = {"run_id": run_id, "eval": entry, "model_version": model_version_info}
        self.publish_event("eval", payload)
        return payload

    def _register_best_version(
        self,
        run: Any,
        *,
        step: int,
        update: int | None,
        entry: Mapping[str, Any],
        checkpoint_relpath: str | None,
    ) -> dict[str, Any]:
        tags = run.data.tags
        shard = tags.get("dst.shard") or "overworld"
        stage = tags.get("dst.stage") or "full"
        model_name = _sanitize_mlflow_metric_name(f"dst-{shard}-{stage}")
        try:
            self.client.get_registered_model(model_name)
        except MlflowException:
            self.client.create_registered_model(model_name)

        art_uri = run.info.artifact_uri.rstrip("/")
        source = f"{art_uri}/{checkpoint_relpath}" if checkpoint_relpath else f"{art_uri}/evals/eval-{step:09d}"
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
            "dst.checkpoint_relpath": checkpoint_relpath or "",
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
        with self._lock:
            hb = dict(payload)
            hb["ts"] = float(hb.get("ts") or time.time())
            self._heartbeats[run_id] = hb
            art = self.run_artifact_dir(run_id)
            hb_path = art / "monitor" / "heartbeat.json"
            hb_path.parent.mkdir(parents=True, exist_ok=True)
            hb_path.write_text(json.dumps(hb, allow_nan=False) + "\n", encoding="utf-8")
            if hb.get("status") in ("finished", "failed", "stopped"):
                ml_status = {"finished": "FINISHED", "failed": "FAILED", "stopped": "KILLED"}[hb["status"]]
                try:
                    self.client.set_terminated(run_id, status=ml_status)
                except MlflowException:
                    pass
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
        """Store an uploaded artifact safely inside a run's MLflow artifact directory."""
        if len(data) > MAX_ARTIFACT_BYTES:
            raise ValueError(f"artifact exceeds {MAX_ARTIFACT_BYTES} byte limit ({len(data)} bytes)")
        safe = _safe_rel_path(rel_path)
        with self._lock:
            art = self.run_artifact_dir(run_id).resolve()
            dest = (art / safe).resolve()
            if art not in dest.parents:
                raise ValueError(f"artifact path escapes run root: {rel_path!r}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".tmp")
            tmp.write_bytes(data)
            tmp.replace(dest)

            info: dict[str, Any] = {
                "run_id": run_id,
                "rel_path": safe.as_posix(),
                "bytes": len(data),
                "ts": time.time(),
            }
            if safe.suffix == ".dstreplay":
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
        """Index a replay file already written inside the run's artifact directory."""
        with self._lock:
            art = self.run_artifact_dir(run_id).resolve()
            resolved = replay_path.resolve()
            if art not in resolved.parents:
                raise ValueError("replay file must reside inside the run's artifact directory")
            rel = resolved.relative_to(art)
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
        sidecar = rel_path.with_suffix(".rl.jsonl")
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
            "telemetry_relpath": sidecar.as_posix() if (art / sidecar).is_file() else None,
            "filename": rel_path.name,
            "scenario": scenario or stem,
            "seed": int(seed) if seed is not None else None,
            "checkpoint": metadata.get("checkpoint"),
            "step": metadata.get("step"),
            "outcome": metadata.get("outcome"),
            "return": metadata.get("return"),
            "steps": metadata.get("steps"),
            "reason": metadata.get("reason", "recorded"),
            "ts": time.time(),
        }
        rows = [r for r in _read_jsonl(idx_path) if r.get("rel_path") != entry["rel_path"]]
        rows.append(entry)
        idx_path.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows), encoding="utf-8")
        return entry

    def _prune_intermediate_checkpoints_locked(self, art: Path, keep_recent: int = 2) -> list[str]:
        ckpt_dir = art / "checkpoints"
        if not ckpt_dir.is_dir():
            return []
        inter = sorted(ckpt_dir.glob("step-*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
        removed: list[str] = []
        for stale in inter[keep_recent:]:
            try:
                stale.unlink()
                removed.append(stale.name)
            except OSError:
                pass
        return removed

    # ----- Read APIs for Dashboard -----

    def list_runs(self) -> list[dict[str, Any]]:
        now = time.time()
        with self._lock:
            out: list[dict[str, Any]] = []
            for exp in self.client.search_experiments():
                runs = self.client.search_runs(
                    [exp.experiment_id],
                    order_by=["attributes.start_time DESC"],
                    max_results=200,
                )
                for run in runs:
                    rid = run.info.run_id
                    art = _artifact_dir_from_uri(run.info.artifact_uri)
                    metrics = _read_jsonl(art / "monitor" / "metrics_cache.jsonl")
                    latest_m = metrics[-1] if metrics else None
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

                    latest_eval_full = None
                    if latest_e and (art / latest_e["report_relpath"]).is_file():
                        try:
                            latest_eval_full = json.loads((art / latest_e["report_relpath"]).read_text(encoding="utf-8"))
                        except (OSError, json.JSONDecodeError):
                            pass

                    alerts = compute_anomalies(latest_m, latest_eval_full, hb, now=now)
                    total_steps = None
                    if hb and hb.get("total_steps"):
                        total_steps = int(hb["total_steps"])
                    elif params.get("total_steps") and str(params["total_steps"]).isdigit():
                        total_steps = int(params["total_steps"])

                    out.append({
                        "run_id": rid,
                        "experiment": exp.name,
                        "run_key": tags.get("dst.run_key") or run.info.run_name or rid,
                        "run_name": run.info.run_name or rid,
                        "status": status,
                        "shard": tags.get("dst.shard") or (latest_m or {}).get("shard") or "overworld",
                        "stage": tags.get("dst.stage") or "full",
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
            out.sort(key=lambda r: (r["status"] != "running", -(r["start_time"] or 0)))
            return out

    def get_run_detail(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            run = self.client.get_run(run_id)
            exp = self.client.get_experiment(run.info.experiment_id)
            art = _artifact_dir_from_uri(run.info.artifact_uri)
            segments = _read_jsonl(art / "monitor" / "revision_segments.jsonl")
            evals = _read_jsonl(art / "monitor" / "evals_index.jsonl")
            replays = _read_jsonl(art / "monitor" / "replays_index.jsonl")
            ckpts = sorted(
                p.relative_to(art).as_posix()
                for p in (art / "checkpoints").glob("*.pt")
            ) if (art / "checkpoints").is_dir() else []
            return {
                "run_id": run_id,
                "experiment": exp.name,
                "run_key": run.data.tags.get("dst.run_key") or run.info.run_name or run_id,
                "run_name": run.info.run_name or run_id,
                "status": run.info.status.lower(),
                "params": run.data.params,
                "tags": run.data.tags,
                "artifact_dir": str(art),
                "segments": segments,
                "evals": evals,
                "replays": replays,
                "checkpoints": ckpts,
                "heartbeat": self._heartbeats.get(run_id),
            }

    def get_run_metrics(self, run_id: str) -> list[dict[str, Any]]:
        art = self.run_artifact_dir(run_id)
        return _read_jsonl(art / "monitor" / "metrics_cache.jsonl")

    def get_eval_report(self, run_id: str, step: int) -> dict[str, Any]:
        art = self.run_artifact_dir(run_id)
        p = art / "evals" / f"eval-{step:09d}" / "report.json"
        if not p.is_file():
            raise FileNotFoundError(f"eval report not found for run={run_id} step={step}")
        return json.loads(p.read_text(encoding="utf-8"))

    def get_segment_diff(self, run_id: str, segment_idx: int) -> str:
        art = self.run_artifact_dir(run_id)
        p = art / "monitor" / f"segment_{segment_idx:03d}.diff"
        if not p.is_file():
            return ""
        return p.read_text(encoding="utf-8")

    def list_replays(self, run_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            out: list[dict[str, Any]] = []
            if run_id is not None:
                art = self.run_artifact_dir(run_id)
                out.extend(_read_jsonl(art / "monitor" / "replays_index.jsonl"))
            else:
                for exp in self.client.search_experiments():
                    for run in self.client.search_runs([exp.experiment_id], max_results=200):
                        art = _artifact_dir_from_uri(run.info.artifact_uri)
                        rkey = run.data.tags.get("dst.run_key") or run.info.run_name or run.info.run_id
                        for item in _read_jsonl(art / "monitor" / "replays_index.jsonl"):
                            item = dict(item)
                            item["run_key"] = rkey
                            out.append(item)
            out.sort(key=lambda r: -float(r.get("ts", 0.0)))
            return out

    def resolve_replay_file(self, run_id: str, rel_path: str) -> Path:
        safe = _safe_rel_path(rel_path)
        art = self.run_artifact_dir(run_id).resolve()
        dest = (art / safe).resolve()
        if art not in dest.parents or not dest.is_file():
            raise FileNotFoundError(f"replay not found: {run_id}:{rel_path}")
        return dest

    def resolve_checkpoint_file(self, run_id: str, checkpoint_ref: str) -> Path:
        art = self.run_artifact_dir(run_id).resolve()
        if checkpoint_ref in ("best", "best.pt"):
            candidates = [art / "checkpoints" / "best.pt", art / "best.pt"]
        elif checkpoint_ref in ("latest", "latest.pt"):
            candidates = [art / "checkpoints" / "latest.pt", art / "latest.pt"]
        else:
            safe = _safe_rel_path(checkpoint_ref)
            candidates = [art / safe]
        for c in candidates:
            r = c.resolve()
            if (art in r.parents or r == art) and r.is_file():
                return r
        # Fallback: check local_out_dir tag (for runs imported with pointer to originating host).
        run = self.client.get_run(run_id)
        local_dir = run.data.tags.get("dst.local_out_dir")
        if local_dir:
            base = Path(local_dir).expanduser().resolve()
            name = "best.pt" if checkpoint_ref in ("best", "best.pt") else (
                "latest.pt" if checkpoint_ref in ("latest", "latest.pt") else Path(checkpoint_ref).name
            )
            cand = (base / name).resolve()
            if base in cand.parents and cand.is_file():
                return cand
        raise FileNotFoundError(f"checkpoint {checkpoint_ref!r} not found for run {run_id}")

    def list_models(self) -> list[dict[str, Any]]:
        with self._lock:
            models = []
            for rm in self.client.search_registered_models(max_results=100):
                versions = self.client.search_model_versions(f"name='{rm.name}'", max_results=200)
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
            return models
