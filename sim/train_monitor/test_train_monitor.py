"""Comprehensive unit and integration tests for sim.train_monitor (covering F-001..F-023)."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import json
from pathlib import Path
import secrets
import shutil
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import httpx
import torch

from sim.native_train.model import ModelConfig
from sim.native_train.ppo import PPOConfig, main as ppo_main, train_ppo
from sim.train_monitor.import_run import import_run_local, import_run_remote
from sim.train_monitor.lineage import (
    classify_stage,
    compute_anomalies,
    sanitize_cli_args,
    select_milestone_replay_targets,
)
from sim.train_monitor.replay_jobs import ReplayJobManager, ViewerProxyManager
from sim.train_monitor.reporter import PermanentRejectError, TrainingReporter
from sim.train_monitor.server import (
    MAX_JSON_INGEST_BYTES,
    create_ingest_app,
    create_ui_app,
    load_or_create_token,
)
from sim.train_monitor.store import MonitorStore

TEST_TOKEN = "test-secret-token-0123456789abcdef"


def _sample_report(win_rate: float = 0.75) -> dict:
    return {
        "label": "step 12288",
        "backend": "real_lua",
        "passed": False,
        "overall": {
            "n": 8, "win_rate": win_rate, "avg_return": 2.8, "death_rate": 0.125,
            "truncated": 0, "avg_dmg_taken": 22.0, "avg_hits_taken": 2.5,
            "avg_steps": 180.0, "steps": 1440, "illegal_action_attempts": 0,
            "action_ok_rate": 1.0, "takeover_rate": 0.0, "nonfinite_observations": 0,
        },
        "verb_census": [{"verb": "NONE", "pct": 30.0, "buried": False, "spammed": False}],
        "buried_verbs": ["CRAFT"],
        "spammed_verbs": [],
        "standoff": {"passed": 32, "total": 32},
        "tiers": {
            "ow_s1_spider_zero_hit": {
                "win_rate": 1.0, "avg_hits_taken": 0.0, "avg_dmg_taken": 0.0,
                "avg_return": 5.4, "target_win_rate": 0.98, "target_avg_hits": 0.15, "passed": True,
            },
            "ow_s1_tentacle_solo": {
                "win_rate": 0.25, "avg_hits_taken": 3.0, "avg_dmg_taken": 45.0,
                "avg_return": -2.1, "target_win_rate": 0.90, "target_avg_hits": 0.35, "passed": False,
            },
            "ow_s1_tallbird": {
                "win_rate": 0.5, "avg_hits_taken": 2.0, "avg_dmg_taken": 30.0,
                "avg_return": 0.5, "target_win_rate": 0.90, "target_avg_hits": 1.5, "passed": False,
            },
        },
        "worst_episodes": {
            "ow_s1_tentacle_solo": [{"scenario": "ow_s1_tentacle_solo", "seed": 1000032, "won": False, "hp_drops": 3, "return": -3.0}],
            "ow_s1_tallbird": [{"scenario": "ow_s1_tallbird", "seed": 1000014, "won": False, "hp_drops": 2, "return": -1.0}],
        },
        "episodes": [
            {"scenario": "ow_s1_spider_zero_hit", "seed": 1000000, "won": True, "hp_drops": 0, "return": 5.4},
            {"scenario": "ow_s1_tentacle_solo", "seed": 1000032, "won": False, "hp_drops": 3, "return": -3.0},
            {"scenario": "ow_s1_tallbird", "seed": 1000014, "won": False, "hp_drops": 2, "return": -1.0},
        ],
    }


class _InProcessIngestTransport:
    """Route reporter/import_run HTTP calls directly into FastAPI TestClient."""

    def __init__(self, app):
        self.url = "http://inprocess.test"
        self.client = TestClient(app)

    def post_json(self, url, token, payload, *, timeout=15.0):
        path = url.removeprefix(self.url)
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        resp = self.client.post(path, headers=headers, json=payload)
        if resp.status_code in (400, 404, 413, 422):
            raise PermanentRejectError(resp.status_code, resp.text)
        if resp.status_code >= 400:
            raise OSError(f"HTTP {resp.status_code}: {resp.text}")
        return resp.json()

    def post_binary(self, url, token, data, *, extra_headers=None, timeout=60.0):
        path = url.removeprefix(self.url)
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        if extra_headers:
            headers.update(extra_headers)
        resp = self.client.post(path, headers=headers, content=data)
        if resp.status_code in (400, 404, 413, 422):
            raise PermanentRejectError(resp.status_code, resp.text)
        if resp.status_code >= 400:
            raise OSError(f"HTTP {resp.status_code}: {resp.text}")
        return resp.json()

    def __enter__(self):
        self._patches = [
            patch("sim.train_monitor.reporter._post_json", side_effect=self.post_json),
            patch("sim.train_monitor.reporter._post_binary", side_effect=self.post_binary),
            patch("sim.train_monitor.import_run._post_json", side_effect=self.post_json),
            patch("sim.train_monitor.import_run._post_binary", side_effect=self.post_binary),
        ]
        for p in self._patches:
            p.start()
        return self

    def __exit__(self, *args):
        for p in reversed(self._patches):
            p.stop()


class TrainMonitorTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.store = MonitorStore(self.root / "monitor")

    def tearDown(self):
        self._tmp.cleanup()

    def test_f001_f015_cli_token_redaction_and_stage_classification(self):
        # F-001: Redact both `--tracker-token val` and `--tracker-token=val`, plus abbreviated spellings,
        # and verify PPO's ArgumentParser disables option abbreviation (`allow_abbrev=False`).
        clean = sanitize_cli_args([
            "--shard", "overworld",
            "--tracker-token", TEST_TOKEN,
            f"--tracker-token={TEST_TOKEN}",
            "--tracker-t", TEST_TOKEN,
            "--api-key=secret123",
            "--lr", "3e-4",
        ])
        joined = " ".join(clean)
        self.assertNotIn(TEST_TOKEN, joined)
        self.assertNotIn("secret123", joined)
        self.assertIn("--lr 3e-4", joined)
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                ppo_main(["--tracker-t", TEST_TOKEN])

        # F-015: Mixed S1+S2 scenarios -> `full`, never `stage_a`.
        self.assertEqual(classify_stage("full", ["ow_s1_spider_zero_hit"]), "full")
        self.assertEqual(classify_stage(None, ["ow_s1_spider_zero_hit", "ow_s2_spider_den_t2"]), "full")
        self.assertEqual(classify_stage(None, ["cv_s1_bat_group", "cv_s2_depthworm_wave"]), "full")
        self.assertEqual(classify_stage(None, ["ow_s1_spider_zero_hit"]), "stage_a")
        self.assertEqual(classify_stage(None, ["ow_s2_spider_den_t2"]), "stage_b")

    def test_f002_f003_f005_f009_f010_f012_store_hardening_and_idempotency(self):
        # F-002: Path-like experiment names stay strictly inside artifacts_root.
        evil_exp = self.store.upsert_run(experiment="../../escape/dir", run_key="r_safe")
        art_dir = self.store.run_artifact_dir(evil_exp["run_id"])
        self.assertIn(self.store.artifacts_root, art_dir.parents)

        # F-010: Apostrophe run_keys never merge with non-apostrophe keys; reserved tags cannot be overwritten.
        a = self.store.upsert_run(
            experiment="exp-keys", run_key="wilson's_run",
            tags={"dst.run_key": "hijacked", "dst.local_out_dir": "/etc", "custom": "ok"},
        )
        b = self.store.upsert_run(experiment="exp-keys", run_key="wilsons_run")
        a2 = self.store.upsert_run(experiment="exp-keys", run_key="wilson's_run")
        self.assertNotEqual(a["run_id"], b["run_id"])
        self.assertEqual(a["run_id"], a2["run_id"])
        det_a = self.store.get_run_detail(a["run_id"])
        self.assertEqual(det_a["tags"]["dst.run_key"], "wilson's_run")
        self.assertNotIn("dst.local_out_dir", det_a["tags"])
        self.assertEqual(det_a["tags"]["custom"], "ok")

        # F-009: Remote run with no uploaded checkpoint cannot resolve hub filesystem paths.
        with self.assertRaises(FileNotFoundError):
            self.store.resolve_checkpoint_file(a["run_id"], "best.pt")

        # F-003 / F-019 / F-025: Reject uploads outside checkpoints/*.pt and replays/**.{dstreplay,rl.jsonl}
        # and block hub-owned checkpoints/registered/* and replays/_generated/*.
        rid = a["run_id"]
        for bad_path in (
            "monitor/evals_index.jsonl", "evals/eval-000000001/report.json",
            "checkpoints/sub/a.pt", "checkpoints/registered/step-000000001-deadbeef.pt",
            "checkpoints/bad.txt", "replays/bad.sh", "replays/_generated/k/a.dstreplay", "../x.pt",
        ):
            with self.assertRaises(ValueError, msg=f"expected rejection for {bad_path}"):
                self.store.store_artifact(rid, bad_path, b"evil")

        # F-005: Failed MLflow write does NOT suppress retry!
        with patch.object(self.store.client, "log_batch", side_effect=RuntimeError("db locked")):
            with self.assertRaises(RuntimeError):
                self.store.record_metrics(rid, [{"steps": 100, "update": 1, "actor_loss": -0.05}])
        # Retry succeeds and commits cleanly.
        self.assertEqual(self.store.record_metrics(rid, [{"steps": 100, "update": 1, "actor_loss": -0.05}]), 1)
        self.assertEqual(self.store.record_metrics(rid, [{"steps": 100, "update": 1, "actor_loss": -0.05}]), 0)
        self.assertEqual(len(self.store.get_run_metrics(rid)), 1)

        # F-034: Out-of-order late metric batch (step 50 after step 100) preserves history without regressing latest progress!
        self.assertEqual(self.store.record_metrics(rid, [{"steps": 50, "update": 0, "actor_loss": -0.2}]), 1)
        listed_a = {r["run_id"]: r for r in self.store.list_runs()}[rid]
        self.assertEqual(listed_a["steps"], 100)

        # F-028: Malformed metric fields (non-list verbs, explicit update:null) rejected on ingest.
        with self.assertRaises(ValueError):
            self.store.record_metrics(rid, [{"steps": 150, "spammed_verbs": 123}])
        with self.assertRaises(ValueError):
            self.store.record_metrics(rid, [{"steps": 150, "update": None}])

        # F-034: Partial JSONL append failure (step 120 succeeds, step 110 raises OSError) MUST NOT regress
        # latest progress on mixed retry [120, 110]!
        orig_append = __import__("sim.train_monitor.store", fromlist=["_append_jsonl"])._append_jsonl
        append_calls = {"n": 0}

        def _fail_second_append(path, row):
            if path.name == "metrics_cache.jsonl":
                append_calls["n"] += 1
                if append_calls["n"] == 2:
                    raise OSError("disk full on second row")
            return orig_append(path, row)

        with patch("sim.train_monitor.store._append_jsonl", side_effect=_fail_second_append):
            with self.assertRaises(OSError):
                self.store.record_metrics(rid, [
                    {"steps": 120, "update": 2, "actor_loss": -0.04},
                    {"steps": 110, "update": 1, "actor_loss": -0.06},
                ])
        # Retry [120, 110]: step 120 already committed + _latest_metric=120 -> step 110 added WITHOUT regressing latest step!
        self.assertEqual(self.store.record_metrics(rid, [
            {"steps": 120, "update": 2, "actor_loss": -0.04},
            {"steps": 110, "update": 1, "actor_loss": -0.06},
        ]), 1)
        self.assertEqual(sum(1 for r in self.store.get_run_metrics(rid) if r["steps"] == 120), 1)
        lm_path = self.store.run_artifact_dir(rid) / "monitor" / "latest_metric.json"
        self.assertEqual(json.loads(lm_path.read_text(encoding="utf-8"))["steps"], 120)
        self.assertEqual(self.store.get_run_detail(rid)["tags"]["dst.latest_step"], "120")

        # F-012 / F-025 / F-032 / F-037 / F-038 / F-039: Segment dedup, provenance enrichment + newest-segment tag precedence.
        s1 = self.store.record_segment(rid, {"segment_id": "seg-abc", "start_step": 0, "git_sha": "1111111"})
        s2 = self.store.record_segment(rid, {"segment_id": "seg-abc", "start_step": 0, "git_sha": "1111111"})
        self.assertEqual(s1["segment_idx"], s2["segment_idx"])
        # Add a newer segment with val_bin_sha256="newest_val", then enrich older seg-abc with "older_val":
        # run-wide dst.data.val_bin_sha256 tag MUST remain "newest_val" (F-039)!
        self.store.record_segment(rid, {
            "segment_id": "seg-newer-data", "start_step": 10, "git_sha": "1111112",
            "dataset_digests": {"val_bin_sha256": "newest_val"},
            "provenance": "backfilled",
        })
        s3 = self.store.record_segment(rid, {
            "segment_id": "seg-abc", "start_step": 0, "git_sha": "1111111",
            "dataset_digests": {"train_bin_sha256": "aaa111", "val_bin_sha256": "older_val"},
        })
        self.assertEqual(s3["dataset_digests"]["train_bin_sha256"], "aaa111")
        self.assertEqual(s3["dataset_digests"]["val_bin_sha256"], "older_val")
        det_tags = self.store.get_run_detail(rid)["tags"]
        self.assertEqual(det_tags.get("dst.data.train_bin_sha256"), "aaa111")
        self.assertEqual(det_tags.get("dst.data.val_bin_sha256"), "newest_val")
        with self.assertRaises(ValueError):
            self.store.record_segment(rid, {
                "segment_id": "seg-abc", "start_step": 0, "git_sha": "1111111",
                "dataset_digests": {"train_bin_sha256": "bbb222"},
            })
        self.assertEqual(len(self.store.get_run_detail(rid)["segments"]), 2)

        # F-040: Malformed eval reports (list tiers, string/null overall.win_rate, overflow int, path-traversal tier name)
        # are rejected BEFORE persisting report.json or meta.json, allowing a valid retry at the same step!
        for bad_rep in (
            {"tiers": ["bad_list"]},
            {"overall": {"win_rate": "bad"}},
            {"overall": {"win_rate": None}},
            {"overall": {"win_rate": 10**400}},
            {"tiers": {"a/../b": {"win_rate": 1.0}}},
        ):
            with self.assertRaises(ValueError):
                self.store.record_eval(rid, step=100, update=1, report=bad_rep, is_best=True)
            self.assertFalse((self.store.run_artifact_dir(rid) / "evals" / "eval-000000100" / "meta.json").exists())
            self.assertFalse((self.store.run_artifact_dir(rid) / "evals" / "eval-000000100" / "report.json").exists())

        # Eval without checkpoint must NOT register a bare directory as a Model Version.
        ev_no_ckpt = self.store.record_eval(rid, step=100, update=1, report=_sample_report(), is_best=True)
        self.assertIsNone(ev_no_ckpt["model_version"])

        # F-025 / F-037: Digest-shaped immutable snapshot MUST match its real SHA-256 prefix & step even when register_model=False!
        weights_200 = b"WEIGHTS_200"
        sha_200 = hashlib.sha256(weights_200).hexdigest()
        snap_rel = f"checkpoints/best-step-000000200-{sha_200[:8]}.pt"
        # Mismatched hex prefix rejected on upload!
        with self.assertRaises(ValueError):
            self.store.store_artifact(rid, "checkpoints/best-step-000000200-deadbeef.pt", weights_200)
        self.store.store_artifact(rid, snap_rel, weights_200)
        self.assertTrue(self.store.store_artifact(rid, snap_rel, weights_200).get("deduplicated"))
        with self.assertRaises(ValueError):
            self.store.store_artifact(rid, snap_rel, b"TAMPERED_200")
        # Step mismatch rejected even with register_model=False and is_best=False!
        with self.assertRaises(ValueError):
            self.store.record_eval(
                rid, step=250, update=2, report=_sample_report(), is_best=False,
                checkpoint_relpath=snap_rel, register_model=False,
            )

        # F-025 / F-037: Mutable best.pt cannot be bound to an eval even with register_model=False!
        self.store.store_artifact(rid, "checkpoints/best.pt", b"MUTABLE")
        with self.assertRaises(ValueError):
            self.store.record_eval(
                rid, step=150, update=1, report=_sample_report(), is_best=True,
                checkpoint_relpath="checkpoints/best.pt", register_model=False,
            )

        # F-032 / F-035: Canonical behavior_text ignores trailing newline; register_model=False -> True registers without duplicate metrics!
        ev_unreg = self.store.record_eval(
            rid, step=200, update=2, report=_sample_report(), behavior_text="table_body", is_best=True,
            checkpoint_relpath=snap_rel, register_model=False,
        )
        self.assertIsNone(ev_unreg["model_version"])
        # F-012: Simulate failure during model version creation; retry must NOT duplicate val/win_rate metric!
        with patch.object(self.store.client, "create_model_version", side_effect=RuntimeError("registry busy")):
            with self.assertRaises(RuntimeError):
                self.store.record_eval(
                    rid, step=200, update=2, report=_sample_report(), behavior_text="table_body\n", is_best=True,
                    checkpoint_relpath=snap_rel, register_model=True,
                )
        ev1 = self.store.record_eval(
            rid, step=200, update=2, report=_sample_report(), behavior_text="table_body\n", is_best=True,
            checkpoint_relpath=snap_rel, register_model=True,
        )
        ev2 = self.store.record_eval(
            rid, step=200, update=2, report=_sample_report(), behavior_text="table_body", is_best=True,
            checkpoint_relpath=snap_rel, register_model=True,
        )
        self.assertIsNotNone(ev1["model_version"])
        self.assertIn("checkpoints/registered/", ev1["model_version"]["source"])
        self.assertTrue(ev2.get("deduplicated"))
        self.assertEqual(len(self.store.client.get_metric_history(rid, "val/win_rate")), 2)  # step 100 and step 200 once each
        # F-032: Conflicting report for existing step is rejected even against meta.json before index commit.
        with self.assertRaises(ValueError):
            self.store.record_eval(rid, step=200, update=2, report=_sample_report(0.99), is_best=True)

        models = self.store.list_models()
        self.assertEqual(len(models[0]["versions"]), 1)
        self.store.promote_model_alias(models[0]["name"], ev1["model_version"]["version"], "champion")
        self.assertEqual(self.store.list_models()[0]["aliases"]["champion"], ev1["model_version"]["version"])

        # F-033: Terminated run reactivates in MLflow AND list_runs on new live segment; delayed terminal beat
        # for old segment OR unsegmented backfill beat MUST NOT terminate the active resumed segment!
        self.store.record_heartbeat(rid, {"status": "finished", "segment_id": "seg-abc", "steps": 200})
        self.assertEqual(self.store.get_run_detail(rid)["status"], "finished")
        self.store.record_heartbeat(rid, {"status": "running", "segment_id": "seg-abc", "steps": 180})
        self.assertEqual(self.store.get_run_detail(rid)["status"], "finished")
        self.store.record_segment(rid, {"segment_id": "seg-resumed", "start_step": 200, "git_sha": "2222222", "provenance": "live"})
        self.assertEqual(self.store.get_run_detail(rid)["status"], "running")
        self.assertEqual({r["run_id"]: r for r in self.store.list_runs()}[rid]["status"], "running")
        # F-033: Segment B superseding unterminated segment A: delayed running/terminal beats from A
        # cannot reclaim ownership or overwrite B's terminal status!
        self.store.record_segment(rid, {"segment_id": "seg-super-b", "start_step": 300, "git_sha": "3333333", "provenance": "live"})
        # Delayed running beat from superseded seg-resumed MUST NOT reclaim ownership.
        self.store.record_heartbeat(rid, {"status": "running", "segment_id": "seg-resumed", "steps": 210})
        # seg-super-b finishes cleanly.
        self.store.record_heartbeat(rid, {"status": "finished", "segment_id": "seg-super-b", "steps": 350})
        self.assertEqual(self.store.get_run_detail(rid)["status"], "finished")
        # Delayed failed beat from superseded seg-resumed, unsegmented running beat >5s later, empty/unknown status
        # MUST NOT overwrite or reactivate terminated owner seg-super-b!
        self.store.record_heartbeat(rid, {"status": "failed", "segment_id": "seg-resumed", "steps": 215})
        self.store.record_heartbeat(rid, {"status": "running", "ts": time.time() + 100.0, "steps": 220})
        for bad_st in ("", None, "bogus_status"):
            with self.assertRaises(ValueError):
                self.store.record_heartbeat(rid, {"status": bad_st})
        self.assertEqual(self.store.get_run_detail(rid)["status"], "finished")
        self.assertEqual({r["run_id"]: r for r in self.store.list_runs()}[rid]["status"], "finished")

    def test_f006_f007_two_listener_guards_size_limits_and_csrf(self):
        ingest_app = create_ingest_app(self.store, token=TEST_TOKEN)
        ic = TestClient(ingest_app)
        hdrs = {"Authorization": f"Bearer {TEST_TOKEN}"}

        # F-006 / F-031: Pre-auth rejects unauthorized requests; oversized JSON with OR without Content-Length gets 413!
        self.assertEqual(ic.post("/ingest/v1/runs/upsert", content=b"{" * 100).status_code, 401)
        big_json = b'{"x":"' + b"a" * (MAX_JSON_INGEST_BYTES + 1024) + b'"}'
        self.assertEqual(ic.post("/ingest/v1/runs/upsert", headers=hdrs, content=big_json).status_code, 413)

        def _chunked_big():
            yield b'{"x":"'
            for _ in range((MAX_JSON_INGEST_BYTES // 65536) + 2):
                yield b"b" * 65536
            yield b'"}'

        self.assertEqual(ic.post("/ingest/v1/runs/upsert", headers=hdrs, content=_chunked_big()).status_code, 413)

        # F-005 / F-028: Transient MLflow failure returns 503 (retryable), malformed metric returns 400 (permanent).
        up = ic.post("/ingest/v1/runs/upsert", headers=hdrs, json={"experiment": "exp-http", "run_key": "r_http"}).json()
        rid = up["run_id"]
        self.assertEqual(
            ic.post(f"/ingest/v1/runs/{rid}/metrics", headers=hdrs, json={"rows": [{"steps": 1, "spammed_verbs": 99}]}).status_code,
            400,
        )
        self.assertEqual(
            ic.post(f"/ingest/v1/runs/{rid}/metrics", headers=hdrs, json={"rows": [{"steps": 1, "update": None}]}).status_code,
            400,
        )
        with patch.object(self.store.client, "log_batch", side_effect=RuntimeError("sqlite busy")):
            self.assertEqual(
                ic.post(f"/ingest/v1/runs/{rid}/metrics", headers=hdrs, json={"rows": [{"steps": 1, "actor_loss": -0.1}]}).status_code,
                503,
            )
        # F-005: Transient set_terminated failure returns 503 instead of swallowing!
        with patch.object(self.store.client, "set_terminated", side_effect=RuntimeError("sqlite locked")):
            self.assertEqual(
                ic.post(f"/ingest/v1/runs/{rid}/heartbeat", headers=hdrs, json={"heartbeat": {"status": "finished"}}).status_code,
                503,
            )

        # F-007 / F-030: Dashboard Host allowlist, Origin required on mutations, scheme/host/Sec-Fetch-Site enforced,
        # and viewer proxy forwards CSP + X-Content-Type-Options.
        viewer_mgr = ViewerProxyManager(stage_dir=self.root / "stage", viewer_bin=self.root / "nonexistent")
        job_mgr = ReplayJobManager(self.store)
        try:
            ui_app = create_ui_app(self.store, viewer_mgr, job_mgr, allowed_hosts={"wsl-cuda-host:8780", "127.0.0.1:8780"})
            uc = TestClient(ui_app)
            # Unauthorized Host rejected even on GET.
            self.assertEqual(uc.get("/", headers={"Host": "evil.attacker:8780"}).status_code, 403)
            # Authorized Host succeeds on GET.
            self.assertEqual(uc.get("/", headers={"Host": "wsl-cuda-host:8780"}).status_code, 200)
            # Mutation missing Origin -> 403.
            self.assertEqual(uc.post("/monitor/api/models/m/alias",
                                     headers={"Host": "wsl-cuda-host:8780"},
                                     json={"version": "1", "alias": "champion"}).status_code, 403)
            # Scheme mismatch Origin -> 403.
            self.assertEqual(uc.post("/monitor/api/models/m/alias",
                                     headers={"Host": "wsl-cuda-host:8780", "Origin": "https://wsl-cuda-host:8780"},
                                     json={"version": "1", "alias": "champion"}).status_code, 403)
            # Cross-site Sec-Fetch-Site -> 403.
            with patch.object(viewer_mgr, "ensure_started", return_value=True):
                self.assertEqual(uc.post(
                    "/api/select?primary=a.dstreplay",
                    headers={"Host": "wsl-cuda-host:8780", "Origin": "http://wsl-cuda-host:8780", "Sec-Fetch-Site": "cross-site"},
                ).status_code, 403)
                # F-030: Proxied viewer response preserves CSP and X-Content-Type-Options.
                fake_upstream = httpx.Response(
                    200,
                    content=b"<html>viewer</html>",
                    headers={
                        "content-type": "text/html; charset=utf-8",
                        "content-security-policy": "default-src 'self'",
                        "x-content-type-options": "nosniff",
                    },
                )
                with patch("httpx.AsyncClient.request", return_value=fake_upstream) as mock_req:
                    vr = uc.get("/viewer", headers={"Host": "wsl-cuda-host:8780"})
                    self.assertEqual(vr.status_code, 200)
                    self.assertEqual(vr.headers.get("content-security-policy"), "default-src 'self'")
                    self.assertEqual(vr.headers.get("x-content-type-options"), "nosniff")

                    # Proxied /viewer/cinematic and /viewer/assets/anim_sheets/... forward cleanly.
                    vc = uc.get("/viewer/cinematic?replay=demo.dstreplay", headers={"Host": "wsl-cuda-host:8780"})
                    self.assertEqual(vc.status_code, 200)
                    self.assertTrue(
                        mock_req.call_args.args[1].endswith("/cinematic?replay=demo.dstreplay"),
                        f"unexpected upstream url: {mock_req.call_args.args[1]}",
                    )

                    va = uc.get("/viewer/assets/anim_sheets/index.json", headers={"Host": "wsl-cuda-host:8780"})
                    self.assertEqual(va.status_code, 200)
                    self.assertTrue(
                        mock_req.call_args.args[1].endswith("/assets/anim_sheets/index.json"),
                        f"unexpected upstream url: {mock_req.call_args.args[1]}",
                    )

                    # Traversal under /viewer/{path} is rejected with 403.
                    self.assertEqual(
                        uc.get("/viewer/assets/%2e%2e/secret.txt", headers={"Host": "wsl-cuda-host:8780"}).status_code,
                        403,
                    )
        finally:
            job_mgr.shutdown()
            viewer_mgr.stop()

    def test_f004_f011_f013_f014_f020_reporter_snapshots_campaign_spool_deadletter_and_ppo(self):
        ingest_app = create_ingest_app(self.store, token=TEST_TOKEN)

        # F-004: Two rapid best.pt improvements keep distinct immutable snapshot weights.
        # F-001: Use a runtime-generated token so it cannot appear anywhere in git diff.
        ephemeral_token = "tok_" + secrets.token_hex(12)
        out_dir = self.root / "snap_run"
        out_dir.mkdir()
        best_pt = out_dir / "best.pt"
        with patch("sim.train_monitor.reporter._post_json", side_effect=OSError("offline")):
            rep = TrainingReporter(
                tracker_url="http://offline.test", token=ephemeral_token, out_dir=out_dir,
                experiment="exp-snap", run_key="snap_a",
                cli_args=["--tracker-token", ephemeral_token, f"--tracker-token={ephemeral_token}"],
                auto_milestone_replays=False, heartbeat_interval=60.0,
            )
            best_pt.write_bytes(b"WEIGHTS_STEP_100")
            rep.log_eval(step=100, update=1, report=_sample_report(0.5), behavior_text=None, is_best=True, best_checkpoint=best_pt)
            best_pt.write_bytes(b"WEIGHTS_STEP_200")
            rep.log_eval(step=200, update=2, report=_sample_report(0.8), behavior_text=None, is_best=True, best_checkpoint=best_pt)
            rep.finish(flush_timeout=0.2)

        # F-001: Token never appears in spool file!
        spool_text = (out_dir / "tracker_spool.jsonl").read_text(encoding="utf-8")
        self.assertNotIn(ephemeral_token, spool_text)

        # F-011 / F-014: Inject a permanently rejected record, a structurally invalid JSON object (missing fields),
        # AND an unterminated truncated tail line before restart; all must quarantine cleanly without blocking snap_b!
        with (out_dir / "tracker_spool.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({
                "kind": "artifact_file",
                "campaign": {"experiment": "exp-snap", "run_key": "snap_a", "run_name": "snap_a", "shard": "overworld", "stage": "stage_a"},
                "rel_path": "monitor/forbidden.json",
                "local_path": str(best_pt),
            }) + "\n")
            f.write(json.dumps({"kind": "metrics"}) + "\n")  # missing campaign & row
            f.write('{"kind":"metrics","campaign":{"experiment":"exp-snap","run_key":"snap_a"},"row":{"steps":999,"actor_loss":1e400}}\n')  # F-014 non-finite float!
            f.write('{"kind":"metrics","truncated_no_newline":true')  # truncated tail without \n

        with _InProcessIngestTransport(ingest_app) as srv:
            rep2 = TrainingReporter(
                tracker_url=srv.url, token=TEST_TOKEN, out_dir=out_dir,
                experiment="exp-snap", run_key="snap_b", auto_milestone_replays=False, heartbeat_interval=60.0,
            )
            rep2.log_update({"steps": 300, "update": 3, "actor_loss": -0.01})
            rep2.finish(flush_timeout=5.0)

        runs = {r["run_key"]: r for r in self.store.list_runs()}
        self.assertIn("snap_a", runs)
        self.assertIn("snap_b", runs)
        # Verify BOTH immutable snapshots were uploaded with their distinct original bytes!
        art_a = self.store.run_artifact_dir(runs["snap_a"]["run_id"])
        snaps = sorted((art_a / "checkpoints").glob("best-step-*.pt"))
        self.assertEqual(len(snaps), 2)
        self.assertEqual({p.read_bytes() for p in snaps}, {b"WEIGHTS_STEP_100", b"WEIGHTS_STEP_200"})
        # Verify permanent reject was dead-lettered while snap_b's update still arrived!
        self.assertTrue((out_dir / "tracker_deadletter.jsonl").is_file())
        self.assertEqual(len(self.store.get_run_metrics(runs["snap_b"]["run_id"])), 1)
        # F-013: Terminal status persisted as finished and immune to late running heartbeat.
        self.assertEqual(runs["snap_b"]["status"], "finished")
        self.store.record_heartbeat(runs["snap_b"]["run_id"], {"ts": time.time() - 5.0, "status": "running", "pid": 1234})
        self.assertEqual(self.store.get_run_detail(runs["snap_b"]["run_id"])["status"], "finished")

        # F-020 + end-to-end train_ppo with full stage preserved.
        small = ModelConfig(d_model=32, n_layers=1, n_heads=2, gru_dim=32, aux_heads=True)
        with _InProcessIngestTransport(ingest_app) as srv:
            cfg = PPOConfig(
                shard="overworld", stage="full", num_envs=2, total_steps=8, rollout_len=4, bptt_len=2,
                ppo_epochs=1, num_minibatches=1, eval_every=1, eval_episodes=1, eval_steps=3,
                eval_telemetry=False, device="cpu", out_dir=self.root / "ppo_live", model=small,
                tracker_url=srv.url, tracker_token=TEST_TOKEN,
                tracker_experiment="ppo-e2e", tracker_run_name="ppo_live_full",
                auto_milestone_replays=False,
            )
            with contextlib.redirect_stdout(io.StringIO()):
                train_ppo(cfg)
        live_run = next(r for r in self.store.list_runs() if r["run_key"] == "ppo_live_full")
        self.assertEqual(live_run["stage"], "full")
        # F-035: Backfilling the live PPO output directory succeeds cleanly (behavior.txt trailing newline normalized)!
        bf = import_run_local(self.store, self.root / "ppo_live", experiment="ppo-e2e", run_key="ppo_live_full")
        self.assertEqual(bf["run_id"], live_run["run_id"])
        # F-036: Resuming train_ppo with tracking DISABLED does NOT leak .tracker_snapshots/resume-parent-*.pt!
        no_track_dir = self.root / "ppo_no_track"
        cfg_nt = PPOConfig(
            shard="overworld", stage="full", num_envs=2, total_steps=16, rollout_len=4, bptt_len=2,
            ppo_epochs=1, num_minibatches=1, eval_every=2, eval_episodes=1, eval_steps=3,
            eval_telemetry=False, device="cpu", out_dir=no_track_dir, model=small,
            resume=self.root / "ppo_live" / "latest.pt",
        )
        with contextlib.redirect_stdout(io.StringIO()):
            train_ppo(cfg_nt)
        self.assertFalse((no_track_dir / ".tracker_snapshots").exists())

        # F-041: Copy failure + PermissionError on cleanup still resumes PPO and captures synchronous parent digest!
        with _InProcessIngestTransport(ingest_app) as srv:
            f41_dir = self.root / "ppo_f41"
            cfg_f41 = PPOConfig(
                shard="overworld", stage="full", num_envs=2, total_steps=16, rollout_len=4, bptt_len=2,
                ppo_epochs=1, num_minibatches=1, eval_every=2, eval_episodes=1, eval_steps=3,
                eval_telemetry=False, device="cpu", out_dir=f41_dir, model=small,
                resume=self.root / "ppo_live" / "latest.pt",
                tracker_url=srv.url, tracker_token=TEST_TOKEN,
                tracker_experiment="ppo-e2e", tracker_run_name="ppo_f41_res",
                auto_milestone_replays=False,
            )
            orig_unlink = Path.unlink

            def _perm_on_tmp(self_p, *a, **kw):
                if self_p.name.endswith(".pt.tmp"):
                    raise PermissionError("read-only dir")
                return orig_unlink(self_p, *a, **kw)

            with patch("shutil.copy2", side_effect=OSError("copy denied")), patch.object(Path, "unlink", _perm_on_tmp):
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    train_ppo(cfg_f41)
        f41_run = next(r for r in self.store.list_runs() if r["run_key"] == "ppo_f41_res")
        f41_seg = self.store.get_run_detail(f41_run["run_id"])["segments"][0]
        self.assertEqual(
            f41_seg["parent_checkpoint_sha256"],
            hashlib.sha256((self.root / "ppo_live" / "latest.pt").read_bytes()).hexdigest(),
        )

        # F-013: Persisted replay recovery reuses a digest-verified pair (with .verified.json) without re-running subprocess,
        # while unverified leftovers (no .verified.json) are NOT blindly uploaded!
        rec_dir = self.root / "replay_recover"
        rec_dir.mkdir()
        ckpt_snap = rec_dir / "snap.pt"
        ckpt_snap.write_bytes(b"SNAP_BYTES")
        ckpt_sha = hashlib.sha256(b"SNAP_BYTES").hexdigest()
        out_rep = rec_dir / "replays" / f"step-000000100-{ckpt_sha[:8]}"
        out_rep.mkdir(parents=True)
        rep_bytes = b"DSTRPL01_VALID"
        tel_bytes = b'{"t":0}\n'
        (out_rep / "ow_s1_tallbird-1000014.dstreplay").write_bytes(rep_bytes)
        (out_rep / "ow_s1_tallbird-1000014.rl.jsonl").write_bytes(tel_bytes)
        (out_rep / "ow_s1_tallbird-1000014.verified.json").write_text(
            json.dumps({
                "replay_sha256": hashlib.sha256(rep_bytes).hexdigest(),
                "rl_sha256": hashlib.sha256(tel_bytes).hexdigest(),
            }) + "\n",
            encoding="utf-8",
        )
        (rec_dir / "tracker_replay_pending.jsonl").write_text(
            json.dumps({
                "job_id": "job1", "step": 100, "ckpt_snap": str(ckpt_snap),
                "targets": [{"scenario": "ow_s1_tallbird", "seed": 1000014, "reason": "worst_fail"}],
                "campaign": {"experiment": "exp-rec", "run_key": "rec_run", "run_name": "rec_run", "shard": "overworld", "stage": "stage_a"},
            }) + "\n",
            encoding="utf-8",
        )
        orig_sub_run = subprocess.run

        def _guard_record_replay(cmd, *a, **kw):
            if any("record_replay" in str(x) for x in (cmd if isinstance(cmd, (list, tuple)) else [cmd])):
                raise AssertionError("should reuse valid pair instead of re-invoking record_replay")
            return orig_sub_run(cmd, *a, **kw)

        with _InProcessIngestTransport(ingest_app) as srv:
            with patch("sim.train_monitor.reporter.subprocess.run", side_effect=_guard_record_replay):
                rep_rec = TrainingReporter(
                    tracker_url=srv.url, token=TEST_TOKEN, out_dir=rec_dir,
                    experiment="exp-rec", run_key="rec_run",
                    pool_options={"scripts_zip": str(self.root / "fake.zip")},
                    auto_milestone_replays=True, heartbeat_interval=60.0,
                )
                rep_rec.finish(flush_timeout=5.0, replay_drain_timeout=5.0)
        rec_run = next(r for r in self.store.list_runs() if r["run_key"] == "rec_run")
        self.assertEqual(len(self.store.list_replays(rec_run["run_id"])), 1)
        self.assertEqual((rec_dir / "tracker_replay_pending.jsonl").read_text(encoding="utf-8").strip(), "")

        # F-042: Non-object marker JSON (`[]`) does NOT crash the replay worker thread; worker treats as unverified!
        bad_m_dir = self.root / "replay_bad_marker"
        bad_m_dir.mkdir()
        snap2 = bad_m_dir / "snap2.pt"
        snap2.write_bytes(b"SNAP2")
        sha2 = hashlib.sha256(b"SNAP2").hexdigest()
        out2 = bad_m_dir / "replays" / f"step-000000100-{sha2[:8]}"
        out2.mkdir(parents=True)
        (out2 / "ow_s1_tallbird-1000014.dstreplay").write_bytes(b"DSTRPL01_BAD")
        (out2 / "ow_s1_tallbird-1000014.rl.jsonl").write_bytes(b"{}\n")
        (out2 / "ow_s1_tallbird-1000014.verified.json").write_text("[]\n", encoding="utf-8")
        (bad_m_dir / "tracker_replay_pending.jsonl").write_text(
            json.dumps({
                "job_id": "job_bad", "step": 100, "ckpt_snap": str(snap2),
                "targets": [{"scenario": "ow_s1_tallbird", "seed": 1000014, "reason": "worst_fail", "attempts": 2}],
                "campaign": {"experiment": "exp-rec", "run_key": "rec_bad", "run_name": "rec_bad", "shard": "overworld", "stage": "stage_a"},
            }) + "\n",
            encoding="utf-8",
        )
        fake_fail = subprocess.CompletedProcess(["record_replay"], 1, stdout="", stderr="failed")

        def _fail_record(cmd, *a, **kw):
            if any("record_replay" in str(x) for x in (cmd if isinstance(cmd, (list, tuple)) else [cmd])):
                return fake_fail
            return orig_sub_run(cmd, *a, **kw)

        with _InProcessIngestTransport(ingest_app) as srv:
            with patch("sim.train_monitor.reporter.subprocess.run", side_effect=_fail_record):
                rep_bad = TrainingReporter(
                    tracker_url=srv.url, token=TEST_TOKEN, out_dir=bad_m_dir,
                    experiment="exp-rec", run_key="rec_bad",
                    pool_options={"scripts_zip": str(self.root / "fake.zip")},
                    auto_milestone_replays=True, heartbeat_interval=60.0,
                )
                rep_bad.finish(flush_timeout=3.0, replay_drain_timeout=3.0)
        # Worker stayed alive, quarantined the exhausted target, and cleaned up unverified files!
        self.assertTrue((bad_m_dir / "tracker_deadletter.jsonl").is_file())
        self.assertFalse((out2 / "ow_s1_tallbird-1000014.dstreplay").exists())

    def test_f016_f017_f018_backfill_provenance_checkpoints_and_replays(self):
        run_dir = self.root / "hist_run"
        (run_dir / "eval-000012288").mkdir(parents=True)
        (run_dir / "eval-000024576").mkdir(parents=True)
        (run_dir / "replays" / "step-000012288").mkdir(parents=True)
        (run_dir / "replays" / "step-000024576").mkdir(parents=True)
        (run_dir / "metrics.jsonl").write_text(
            json.dumps({"steps": 12288, "update": 1, "shard": "overworld", "new_best": True}) + "\n"
            + json.dumps({"steps": 24576, "update": 2, "shard": "overworld", "new_best": True}) + "\n",
            encoding="utf-8",
        )
        (run_dir / "eval-000012288" / "report.json").write_text(json.dumps(_sample_report(0.6)), encoding="utf-8")
        (run_dir / "eval-000024576" / "report.json").write_text(json.dumps(_sample_report(0.85)), encoding="utf-8")
        # F-016: Unreadable/non-torch best.pt MUST NOT auto-register unverified weights!
        (run_dir / "best.pt").write_bytes(b"UNVERIFIED_BYTES")
        res_unverified = import_run_local(self.store, run_dir, run_key="hist_unverified")
        self.assertIsNone(res_unverified["registered_checkpoint_step"])
        self.assertEqual(len(self.store.list_models()), 0)

        # Now save a real verifiable torch checkpoint with embedded training_state['steps'] == 24576.
        torch.save({"training_state": {"steps": 24576, "update": 2}}, run_dir / "best.pt")
        # F-017: Identically named replays in two different milestone subdirs must BOTH survive!
        (run_dir / "replays" / "step-000012288" / "ow_s1_tallbird-1000014.dstreplay").write_bytes(b"DSTRPL01_OLD")
        (run_dir / "replays" / "step-000012288" / "ow_s1_tallbird-1000014.rl.jsonl").write_text("{}\n", encoding="utf-8")
        (run_dir / "replays" / "step-000024576" / "ow_s1_tallbird-1000014.dstreplay").write_bytes(b"DSTRPL01_NEW")
        (run_dir / "replays" / "step-000024576" / "ow_s1_tallbird-1000014.rl.jsonl").write_text("{}\n", encoding="utf-8")

        # F-018: Even with explicit --train-bin override, do NOT fabricate dst_build or obs_schema!
        fake_train = self.root / "train.bin"
        fake_train.write_bytes(b"TRAIN_BANK")
        res1 = import_run_local(self.store, run_dir, train_bin=fake_train)
        self.assertEqual(res1["replays_imported"], 2)
        self.assertEqual(res1["registered_checkpoint_step"], 24576)

        det = self.store.get_run_detail(res1["run_id"])
        seg = det["segments"][0]
        self.assertIsNone(seg["git_sha"])
        self.assertIsNone(seg["git_dirty"])
        self.assertIn("train_bin_sha256", seg["dataset_digests"])
        self.assertNotIn("dst_build", seg["dataset_digests"])
        self.assertNotIn("obs_schema", seg["dataset_digests"])
        self.assertEqual(seg["provenance"], "backfilled")

        # F-016: Only the verified matching eval (24576) got a registered Model Version (not 12288!).
        models = self.store.list_models()
        self.assertEqual(len(models), 1)
        self.assertEqual(len(models[0]["versions"]), 1)
        self.assertEqual(models[0]["versions"][0]["tags"]["dst.step"], "24576")

        # F-026: Re-importing with copy_best_pt=False (--no-copy-best) preserves existing checkpoint & model bindings!
        import_run_local(self.store, run_dir, copy_best_pt=False)
        ev24 = next(e for e in self.store.get_run_detail(res1["run_id"])["evals"] if e["step"] == 24576)
        self.assertIsNotNone(ev24.get("checkpoint_relpath"))
        self.assertIsNotNone(ev24.get("model_version"))

        # F-017: Both replay files exist with distinct bytes.
        replays = self.store.list_replays(res1["run_id"])
        self.assertEqual(len(replays), 2)
        bytes_set = {self.store.resolve_replay_file(res1["run_id"], r["rel_path"]).read_bytes() for r in replays}
        self.assertEqual(bytes_set, {b"DSTRPL01_OLD", b"DSTRPL01_NEW"})

        # Remote backfill shares discovery, preserves bindings on --no-copy-best, and is idempotent on repeat.
        ingest_app = create_ingest_app(self.store, token=TEST_TOKEN)
        with _InProcessIngestTransport(ingest_app) as srv:
            r1 = import_run_remote(srv.url, TEST_TOKEN, run_dir, run_key="hist_remote")
            r2 = import_run_remote(srv.url, TEST_TOKEN, run_dir, run_key="hist_remote", upload_best_pt=False)
            self.assertEqual(r1["replays_imported"], 2)
            self.assertEqual(r1["registered_checkpoint_step"], 24576)
            self.assertEqual(r2["metrics_added"], 0)
            self.assertEqual(len(self.store.get_run_detail(r1["run_id"])["segments"]), 1)
            ev_rem = next(e for e in self.store.get_run_detail(r1["run_id"])["evals"] if e["step"] == 24576)
            self.assertIsNotNone(ev_rem.get("checkpoint_relpath"))
            self.assertIsNotNone(ev_rem.get("model_version"))

    def test_guardian_replays_require_the_worldgen_validation_bank(self):
        caves = self.root / "val.bin"
        caves.write_bytes(b"DSTCA001")
        path = self.root / "val.json"
        jm = ReplayJobManager(self.store, val_bank=caves, guardian_val_bank=path)
        args = dict(ckpt_sha="a"*64, max_steps=900, shard="caves", with_critic=False)
        try:
            self.assertEqual(jm._bank_for("caves_survival"), caves.resolve())
            with self.assertRaises(FileNotFoundError):
                jm._bank_for("ancient_guardian")
            path.write_bytes(caves.read_bytes())
            with self.assertRaisesRegex(ValueError, "guardian_arenas"):
                jm._bank_for("ancient_guardian")
            bank = {"schema": "dst_guardian_rooms_v2", "split": "train", "rooms": [{}]}
            path.write_text(json.dumps(bank))
            with self.assertRaisesRegex(ValueError, "Guardian val"):
                jm._bank_for("ancient_guardian")
            bank["split"] = "val"
            path.write_text(json.dumps(bank))
            self.assertEqual(jm._bank_for("ancient_guardian"), path.resolve())
            first = jm._cache_dir_name(scenario="ancient_guardian", **args)
            caves.write_bytes(b"changed")
            self.assertEqual(first, jm._cache_dir_name(scenario="ancient_guardian", **args))
            path.write_text(json.dumps(bank, indent=2))
            self.assertNotEqual(first, jm._cache_dir_name(scenario="ancient_guardian", **args))
        finally:
            jm.shutdown()

    def test_f019_f024_f029_replay_cache_scenario_validation_and_viewer_staging(self):
        rid = self.store.upsert_run(experiment="exp-cache", run_key="r_cache")["run_id"]
        self.store.store_artifact(rid, "checkpoints/best.pt", b"WEIGHTS_V1")
        # F-019: Same-size, preserved-mtime replacement of scripts.zip or val.bin MUST change cache identity!
        scripts_f = self.root / "scripts.zip"
        val_f = self.root / "val.bin"
        scripts_f.write_bytes(b"PK_1111")
        val_f.write_bytes(b"VB_1111")
        jm = ReplayJobManager(self.store, scripts_zip=scripts_f, val_bank=val_f)
        try:
            k1 = jm._cache_dir_name(scenario="spider_combat", ckpt_sha="a" * 64, max_steps=675, shard="overworld", with_critic=True)
            k2 = jm._cache_dir_name(scenario="spider_combat", ckpt_sha="b" * 64, max_steps=675, shard="overworld", with_critic=True)
            k3 = jm._cache_dir_name(scenario="spider_combat", ckpt_sha="a" * 64, max_steps=1350, shard="overworld", with_critic=True)
            k4 = jm._cache_dir_name(scenario="spider_combat", ckpt_sha="a" * 64, max_steps=675, shard="caves", with_critic=True)
            self.assertEqual(len({k1, k2, k3, k4}), 4)
            st_s = scripts_f.stat()
            scripts_f.write_bytes(b"PK_2222")
            import os as _os
            _os.utime(scripts_f, ns=(st_s.st_atime_ns, st_s.st_mtime_ns))
            k5 = jm._cache_dir_name(scenario="spider_combat", ckpt_sha="a" * 64, max_steps=675, shard="overworld", with_critic=True)
            self.assertNotEqual(k1, k5)
            # F-024: Path-like or unknown scenario names are rejected before queueing or cleanup!
            for bad_scen in ("../../escape", "ow_s1_spider/evil", "not_a_real_scenario"):
                with self.assertRaises(ValueError):
                    jm.submit_record(run_id=rid, checkpoint_ref="best.pt", scenario=bad_scen)
        finally:
            jm.shutdown()

        # F-029: Replacing a replay or its telemetry sidecar produces a new staged file with updated bytes,
        # and hash failure raises without publishing!
        self.store.store_artifact(rid, "replays/run/s-1.dstreplay", b"DSTRPL01_V1")
        self.store.store_artifact(rid, "replays/run/s-1.rl.jsonl", b'{"v":1}\n')
        vm = ViewerProxyManager(stage_dir=self.root / "stage_f029", viewer_bin=self.root / "nonexistent")
        src = self.store.resolve_replay_file(rid, "replays/run/s-1.dstreplay")
        name1 = vm._stage_file_pair(src, rid, "replays/run/s-1.dstreplay")
        self.assertEqual((vm.stage_dir / name1).read_bytes(), b"DSTRPL01_V1")
        # Compact .rl.jsonl.zst and .rl.jsonl.gz sidecars are accepted in uploads, indexing, and staging!
        self.store.store_artifact(rid, "replays/run/s-2.rl.jsonl.zst", b"\x28\xb5\x2f\xfdFAKEZST")
        self.store.store_artifact(rid, "replays/run/s-2.dstreplay", b"DSTRPL01_ZST")
        self.store.store_artifact(rid, "replays/run/s-3.rl.jsonl.gz", b"\x1f\x8bFAKEGZ")
        self.store.store_artifact(rid, "replays/run/s-3.dstreplay", b"DSTRPL01_GZ")
        replays_by_rel = {r["rel_path"]: r for r in self.store.list_replays(rid)}
        self.assertEqual(replays_by_rel["replays/run/s-2.dstreplay"]["telemetry_relpath"], "replays/run/s-2.rl.jsonl.zst")
        self.assertEqual(replays_by_rel["replays/run/s-3.dstreplay"]["telemetry_relpath"], "replays/run/s-3.rl.jsonl.gz")
        src_zst = self.store.resolve_replay_file(rid, "replays/run/s-2.dstreplay")
        name_zst = vm._stage_file_pair(src_zst, rid, "replays/run/s-2.dstreplay")
        self.assertTrue((vm.stage_dir / Path(name_zst).with_suffix(".rl.jsonl.zst")).is_file())
        src_gz = self.store.resolve_replay_file(rid, "replays/run/s-3.dstreplay")
        name_gz = vm._stage_file_pair(src_gz, rid, "replays/run/s-3.dstreplay")
        self.assertTrue((vm.stage_dir / Path(name_gz).with_suffix(".rl.jsonl.gz")).is_file())
        # P2 #4: Real dst-viewer convert output with content-hashed `<stem>.<hash8>.rl.jsonl.zst`
        # sidecar referenced in DSTRPL01 v2 metadata is discovered, indexed, and staged cleanly!
        viewer_bin = Path(__file__).resolve().parents[2] / "sim" / "dst-rust-sim" / "target" / "release" / "dst-viewer"
        if viewer_bin.is_file():
            conv_dir = self.root / "conv_e2e"
            conv_dir.mkdir()
            trace_in = conv_dir / "live.jsonl"
            trace_in.write_text(
                json.dumps({
                    "req": {"sim_t": 0.0, "tick": 0, "p": {"x": 0.0, "z": 0.0, "hp": 150.0}},
                    "resp": {"move": 1, "verb": 2, "value": 0.5, "move_probs": [0, 1, 0, 0, 0, 0, 0, 0, 0], "verb_probs": [0, 0, 1, 0, 0, 0, 0, 0, 0]},
                }) + "\n",
                encoding="utf-8",
            )
            conv_rpl = conv_dir / "converted-1.dstreplay"
            proc = subprocess.run([str(viewer_bin), "convert", "--in", str(trace_in), "--out", str(conv_rpl)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            hashed_sidecars = list(conv_dir.glob("converted-1.*.rl.jsonl.zst"))
            self.assertEqual(len(hashed_sidecars), 1)
            hsc = hashed_sidecars[0]
            self.store.store_artifact(rid, f"replays/conv/{hsc.name}", hsc.read_bytes())
            self.store.store_artifact(rid, "replays/conv/converted-1.dstreplay", conv_rpl.read_bytes())
            conv_idx = {r["rel_path"]: r for r in self.store.list_replays(rid)}
            self.assertEqual(conv_idx["replays/conv/converted-1.dstreplay"]["telemetry_relpath"], f"replays/conv/{hsc.name}")
            src_conv = self.store.resolve_replay_file(rid, "replays/conv/converted-1.dstreplay")
            staged_conv = vm._stage_file_pair(src_conv, rid, "replays/conv/converted-1.dstreplay")
            staged_sc = vm.stage_dir / Path(staged_conv).with_suffix(".rl.jsonl.zst")
            self.assertTrue(staged_sc.is_file())
            self.assertEqual(staged_sc.read_bytes(), hsc.read_bytes())
        # Atomically replace replay bytes -> staging name updates and serves new bytes.
        self.store.store_artifact(rid, "replays/run/s-1.dstreplay", b"DSTRPL01_V2")
        name2 = vm._stage_file_pair(src, rid, "replays/run/s-1.dstreplay")
        self.assertNotEqual(name1, name2)
        self.assertEqual((vm.stage_dir / name2).read_bytes(), b"DSTRPL01_V2")
        # F-029: Hash failure raises RuntimeError and leaves no partial temp files!
        with patch("sim.train_monitor.replay_jobs.sha256_file", return_value=None):
            with self.assertRaises(RuntimeError):
                vm._stage_file_pair(src, rid, "replays/run/s-1.dstreplay")
        self.assertEqual(list(vm.stage_dir.glob("*.tmp")), [])

        # Viewer proxy uses a single pooled httpx.AsyncClient and gzips compressible GET payloads >= 1024 B.
        import gzip as _gzip
        import httpx as _httpx
        big_json = json.dumps({"frames": [{"tick": i, "pad": "x" * 64} for i in range(40)]}).encode("utf-8")
        created_clients: list[object] = []

        class _FakeAsyncClient:
            def __init__(self, **kwargs):
                self.is_closed = False
                self.calls = 0
                created_clients.append(self)

            async def request(self, method, url, headers=None):
                self.calls += 1
                return _httpx.Response(
                    200,
                    content=(b"" if method == "HEAD" else big_json),
                    headers={"content-type": "application/json", "cache-control": "no-store"},
                )

            async def aclose(self):
                self.is_closed = True

        jm2 = ReplayJobManager(self.store)
        try:
            with patch.object(vm, "ensure_started", return_value=True), \
                 patch("sim.train_monitor.server.httpx.AsyncClient", _FakeAsyncClient):
                ui_app = create_ui_app(self.store, vm, jm2, allowed_hosts={"testserver"})
                with TestClient(ui_app) as client:
                    r1 = client.get("/api/frames?from=0&count=32", headers={"Accept-Encoding": "gzip"})
                    self.assertEqual(r1.status_code, 200)
                    self.assertEqual(r1.headers.get("content-encoding"), "gzip")
                    self.assertEqual(r1.headers.get("vary"), "Accept-Encoding")
                    self.assertEqual(len(r1.json()["frames"]), 40)
                    # F-007: Explicit gzip;q=0 refusal & unrelated coding must return identity WITH Vary: Accept-Encoding!
                    r_refuse = client.get("/api/frames?from=0&count=32", headers={"Accept-Encoding": "gzip;q=0, identity"})
                    self.assertEqual(r_refuse.status_code, 200)
                    self.assertIsNone(r_refuse.headers.get("content-encoding"))
                    self.assertEqual(r_refuse.headers.get("vary"), "Accept-Encoding")
                    r_unrel = client.get("/api/frames?from=0&count=32", headers={"Accept-Encoding": "notgzip, br"})
                    self.assertEqual(r_unrel.status_code, 200)
                    self.assertIsNone(r_unrel.headers.get("content-encoding"))
                    self.assertEqual(r_unrel.headers.get("vary"), "Accept-Encoding")
                    r_star = client.get("/api/frames?from=0&count=32", headers={"Accept-Encoding": "*"})
                    self.assertEqual(r_star.status_code, 200)
                    self.assertEqual(r_star.headers.get("content-encoding"), "gzip")
                    # F-007: Repeated Accept-Encoding header fields in either order honor explicit gzip;q=0 refusal!
                    r_rep1 = client.get("/api/frames?from=0&count=32", headers=[("Accept-Encoding", "*"), ("Accept-Encoding", "gzip;q=0")])
                    self.assertEqual(r_rep1.status_code, 200)
                    self.assertIsNone(r_rep1.headers.get("content-encoding"))
                    self.assertEqual(r_rep1.headers.get("vary"), "Accept-Encoding")
                    r_rep2 = client.get("/api/frames?from=0&count=32", headers=[("Accept-Encoding", "gzip;q=0"), ("Accept-Encoding", "*")])
                    self.assertEqual(r_rep2.status_code, 200)
                    self.assertIsNone(r_rep2.headers.get("content-encoding"))
                    r2 = client.head("/api/frames?from=0&count=32", headers={"Accept-Encoding": "gzip"})
                    self.assertEqual(r2.status_code, 200)
                    self.assertIsNone(r2.headers.get("content-encoding"))
                    self.assertEqual(len(created_clients), 1)
                    self.assertEqual(created_clients[0].calls, 7)
                self.assertTrue(created_clients[0].is_closed)
        finally:
            jm2.shutdown()

    def test_anomalies_milestone_selection_and_token_file(self):
        tok_path = self.root / "tok"
        t1 = load_or_create_token(tok_path)
        self.assertEqual(t1, load_or_create_token(tok_path))
        self.assertGreaterEqual(len(t1), 32)

        alerts = compute_anomalies(
            {"approx_kl": 0.05, "spammed_verbs": ["INV_EQUIP"], "buried_verbs": ["CRAFT"]},
            _sample_report(),
            {"status": "running", "ts": 100.0, "gpu_vram_used_mib": 7600, "gpu_vram_total_mib": 8192},
            now=400.0,
        )
        self.assertEqual({a["code"] for a in alerts}, {"stalled", "vram_high", "kl_spike", "spammed_verbs", "buried_verbs"})
        picks = select_milestone_replay_targets(_sample_report(), max_fail=3, max_pass=2)
        self.assertEqual([(p["scenario"], p["reason"]) for p in picks], [
            ("ow_s1_tentacle_solo", "worst_fail"),
            ("ow_s1_tallbird", "worst_fail"),
            ("ow_s1_spider_zero_hit", "key_pass"),
        ])

    def test_f008_f021_f022_f023_spa_xss_sse_and_o1_store(self):
        # F-008 / F-021 / F-022: Verify static SPA has zero innerHTML/inline handlers and includes reconnect + selection guards.
        html = (Path(__file__).resolve().parent / "static" / "index.html").read_text(encoding="utf-8")
        self.assertNotIn("innerHTML", html)
        self.assertNotIn("outerHTML", html)
        self.assertNotIn("insertAdjacentHTML", html)
        self.assertNotIn("onclick=", html)
        self.assertNotIn("onchange=", html)
        import re as _re_xss
        html_markup = html.split("<script>", 1)[0]
        self.assertIsNone(_re_xss.search(r"\bon[a-z]+\s*=", html_markup, _re_xss.IGNORECASE))
        self.assertIn("refreshGen", html)
        self.assertIn("scSelectedStep", html)
        self.assertIn("scorecardGen", html)

        # F-022 behavioral test: verify reverse-order async renderScorecard completion never mixes rows/buttons!
        if shutil.which("node"):
            script = html.split("<script>", 1)[1].rsplit("</script>", 1)[0]
            # Strip top-level bootstrap calls at bottom of script.
            script_defs = script.rsplit("\nloadInfo();", 1)[0]
            import re as _re
            html_ids = _re.findall(r'\bid="([^"]+)"', html)
            select_ids = _re.findall(r'<select\b[^>]*\bid="([^"]+)"', html)
            harness = f"const HTML_IDS = {json.dumps(html_ids)};\nconst SELECT_IDS = new Set({json.dumps(select_ids)});\n" + r"""
const elements = {};
function optionValuesOf(el) {
  const vals = [];
  for (const ch of el.children) {
    if (String(ch.tagName || '').toLowerCase() === 'optgroup') {
      for (const opt of ch.children) {
        if (opt.value !== undefined) vals.push(String(opt.value));
      }
    } else if (ch.value !== undefined) {
      vals.push(String(ch.value));
    }
  }
  return vals;
}
function makeEl(tag, id) {
  const isSelect = String(tag).toLowerCase() === 'select' || (id && SELECT_IDS.has(id));
  let _val = '';
  const el = {
    tagName: isSelect ? 'select' : tag, id: id || '', textContent: '', className: '',
    disabled: false, checked: false, clientWidth: 600, style: {}, dataset: {}, children: [], listeners: {},
    get value() { return _val; },
    set value(v) {
      const s = v == null ? '' : String(v);
      if (isSelect) {
        const vals = optionValuesOf(this);
        _val = vals.includes(s) ? s : '';
      } else {
        _val = s;
      }
    },
    setAttribute(k, v) { this[k] = v; },
    addEventListener(ev, fn) { this.listeners[ev] = fn; },
    appendChild(c) { this.children.push(c); return c; },
    replaceChildren(...cs) {
      this.children = cs;
      if (isSelect) {
        const vals = optionValuesOf(this);
        _val = vals.length ? vals[0] : '';
      }
    },
    classList: { add(){}, remove(){} },
  };
  if (id) elements[id] = el;
  return el;
}
for (const id of HTML_IDS) {
  makeEl(SELECT_IDS.has(id) ? 'select' : 'div', id);
}
global.uPlot = class { constructor() {} destroy() {} };
global.document = {
  getElementById: (id) => {
    if (!elements[id]) throw new Error('unexpected getElementById: ' + id);
    return elements[id];
  },
  createElement: (tag) => makeEl(tag),
  createTextNode: (t) => ({ text: String(t) }),
  querySelectorAll: () => [],
  querySelector: () => ({ click(){} }),
};
global.window = { addEventListener(){} };
global.EventSource = class { addEventListener(){} };
const pendingQueues = {};
const fetchCounts = {};
const fetchBodies = [];
function resolveNext(url, response) {
  const q = pendingQueues[url];
  if (!q || !q.length) throw new Error('no pending fetch for ' + url);
  q.shift()(response);
}
global.fetch = (url, opts) => {
  fetchCounts[url] = (fetchCounts[url] || 0) + 1;
  if (opts && opts.body) fetchBodies.push({ url, body: JSON.parse(opts.body) });
  return new Promise(resolve => {
    if (!pendingQueues[url]) pendingQueues[url] = [];
    pendingQueues[url].push(resolve);
  });
};
""" + script_defs + r"""
(async () => {
  // Seed select options needed for scorecard tests
  elements['scRunSel'].replaceChildren(
    h('option', { value: 'r1' }, 'r1'),
    h('option', { value: 'rA' }, 'rA'),
    h('option', { value: 'rB' }, 'rB'),
    h('option', { value: 'rFail' }, 'rFail'),
  );
  elements['scCmpRunSel'].replaceChildren(
    h('option', { value: '' }, 'None'),
    h('option', { value: 'rCmpBad' }, 'rCmpBad'),
  );
  elements['scEvalSel'].replaceChildren(
    h('option', { value: '100' }, '100'),
    h('option', { value: '200' }, '200'),
    h('option', { value: '500' }, '500'),
    h('option', { value: '999' }, '999'),
  );

  state.detailByRun['r1'] = { evals: [
    { step: 100, report_digest: 'd1', checkpoint_relpath: 'checkpoints/registered/step-100.pt' },
    { step: 200, report_digest: 'd2', checkpoint_relpath: 'checkpoints/registered/step-200.pt' },
  ]};
  state.metricsByRun['r1'] = [];
  elements['scRunSel'].value = 'r1';
  elements['scEvalSel'].value = '100';
  const p1 = renderScorecard();
  elements['scEvalSel'].value = '200';
  const p2 = renderScorecard();
  const mkRep = (scen, wr) => ({
    overall: { win_rate: wr, avg_hits_taken: 0, avg_return: 1 },
    standoff: { passed: 32, total: 32 }, verb_census: [],
    tiers: { [scen]: { win_rate: wr, avg_hits_taken: 0, avg_dmg_taken: 0, avg_return: 1, passed: true } },
  });
  resolveNext('/monitor/api/runs/r1/evals/200', { ok: true, json: async () => mkRep('scen_200', 0.9) });
  await p2;
  resolveNext('/monitor/api/runs/r1/evals/100', { ok: true, json: async () => mkRep('scen_100', 0.1) });
  await p1;
  const rows = elements['scTbody'].children;
  if (rows.length !== 1) throw new Error('expected 1 row, got ' + rows.length);
  const scenText = rows[0].children[0].children[0].text;
  const btnTitle = rows[0].children[12].children[0].title;
  if (scenText !== 'scen_200') throw new Error('stale scenario rendered: ' + scenText);
  if (!btnTitle.includes('step-200.pt')) throw new Error('stale checkpoint bound: ' + btnTitle);

  // F-021: Reverse-order loadScorecardEvals (run B resolves before run A -> run B's steps stay displayed).
  elements['scRunSel'].value = 'rA';
  const lA = loadScorecardEvals();
  elements['scRunSel'].value = 'rB';
  const lB = loadScorecardEvals();
  resolveNext('/monitor/api/runs/rB/metrics', { ok: true, json: async () => ({ rows: [] }) });
  resolveNext('/monitor/api/runs/rB', { ok: true, json: async () => ({ evals: [{ step: 500, report_digest: 'db', overall: { win_rate: 0.8 } }] }) });
  await new Promise(r => setTimeout(r, 0));
  resolveNext('/monitor/api/runs/rB/evals/500', { ok: true, json: async () => mkRep('scen_B', 0.8) });
  await lB;
  resolveNext('/monitor/api/runs/rA/metrics', { ok: true, json: async () => ({ rows: [] }) });
  resolveNext('/monitor/api/runs/rA', { ok: true, json: async () => ({ evals: [{ step: 100, report_digest: 'da', overall: { win_rate: 0.2 } }] }) });
  await lA;
  if (state.scSelectedRun !== 'rB') throw new Error('stale run overwrote scSelectedRun: ' + state.scSelectedRun);
  if (elements['scEvalSel'].children.length !== 1 || elements['scEvalSel'].children[0].value !== '500') {
    throw new Error('stale run overwrote scEvalSel options');
  }

  // F-022: Failed fetch clears previous rows and displays error state.
  elements['scRunSel'].value = 'rB';
  elements['scEvalSel'].appendChild(h('option', { value: '999' }, '999'));
  elements['scEvalSel'].value = '999';
  const pErr = renderScorecard();
  if (elements['scTbody'].children[0].children[0].children[0].text !== 'Loading evaluation report...') {
    throw new Error('old rows were not immediately cleared during loading');
  }
  resolveNext('/monitor/api/runs/rB/evals/999', { ok: false, status: 500, text: async () => 'boom' });
  await pErr;
  if (!elements['scTbody'].children[0].children[0].children[0].text.includes('Failed to load report')) {
    throw new Error('expected error row after failed eval fetch');
  }
  if (elements['scOverallPill'].textContent !== '-' || elements['verbStrip'].children.length !== 0) {
    throw new Error('failed eval fetch left stale pills or verbStrip behind');
  }

  // F-022: Switching runs via #scRunSel change listener synchronously clears previous options, rows, pills!
  elements['scRunSel'].value = 'rFail';
  elements['scRunSel'].listeners['change']();
  if (elements['scEvalSel'].children.length !== 0) {
    throw new Error('dropdown change listener did not synchronously clear previous eval options');
  }
  if (elements['scOverallPill'].textContent !== '-' || elements['scTbody'].children[0].children[0].children[0].text !== 'Loading run evaluations...') {
    throw new Error('dropdown change listener left previous run pills or rows visible while loading');
  }
  resolveNext('/monitor/api/runs/rFail/metrics', { ok: false, status: 503, text: async () => 'offline' });
  resolveNext('/monitor/api/runs/rFail', { ok: false, status: 503, text: async () => 'offline' });
  await new Promise(r => setTimeout(r, 0));
  if (!elements['scTbody'].children[0].children[0].children[0].text.includes('Failed to load run details')) {
    throw new Error('rejected ensureLoaded did not render error state');
  }

  // F-022: Comparison-run load failure invalidates in-flight renderScorecard and stays in error state!
  elements['scRunSel'].value = 'rB';
  elements['scEvalSel'].replaceChildren(h('option', { value: '500' }, '500'));
  elements['scEvalSel'].value = '500';
  const pPrimary = renderScorecard();
  elements['scCmpRunSel'].value = 'rCmpBad';
  const pCmp = loadCompareEvals();
  resolveNext('/monitor/api/runs/rCmpBad/metrics', { ok: false, status: 500, text: async () => 'cmp_err' });
  resolveNext('/monitor/api/runs/rCmpBad', { ok: false, status: 500, text: async () => 'cmp_err' });
  await pCmp;
  await pPrimary;
  if (!elements['scTbody'].children[0].children[0].children[0].text.includes('Failed to load comparison run')) {
    throw new Error('pending primary render overwrote comparison load failure');
  }
  console.log('OK_SCORECARD_RACE');

  // F-003: Failed loadInfo shows placeholder and retries on next refreshAll.
  const pInfoFail = loadInfo();
  resolveNext('/monitor/api/info', { ok: false, status: 503, text: async () => 'down' });
  await pInfoFail;
  if (state.infoLoaded || !elements['recScenario'].children[0].children[0].text.includes('Failed to load scenarios')) {
    throw new Error('failed loadInfo did not render error placeholder');
  }

  // F-001 + F-006: refreshAll deduplicates requests (1 fetch per unique run) AND refreshes replay-only run B!
  state.selectedRunId = 'runChart';
  state.overlayIds = new Set(['runChart']);
  state.detailByRun['runReplayOnly'] = { checkpoint_options: [], evals: [], segments: [] };
  elements['recRunSel'].replaceChildren(
    h('option', { value: 'runChart' }, 'runChart'),
    h('option', { value: 'runReplayOnly' }, 'runReplayOnly'),
  );
  elements['recRunSel'].value = 'runReplayOnly';
  const beforeChartCount = fetchCounts['/monitor/api/runs/runChart'] || 0;
  const pRef = refreshAll();
  resolveNext('/monitor/api/info', { ok: true, json: async () => ({
    scenario_groups: [
      { label: 'Overworld Stage A (2)', scenarios: ['ow_s1_spider_zero_hit', 'ow_s1_tentacle_solo'] },
      { label: 'Caves Stage A (1)', scenarios: ['cv_s1_cave_spiders'] },
    ],
    scenarios: ['ow_s1_spider_zero_hit', 'ow_s1_tentacle_solo', 'cv_s1_cave_spiders'],
  }) });
  await new Promise(r => setTimeout(r, 0));
  resolveNext('/monitor/api/runs', { ok: true, json: async () => ({ runs: [
    { run_id: 'runChart', run_key: 'chart_run', host_type: 'wsl2', status: 'running', shard: 'overworld', stage: 'stage_a', steps: 100, total_steps: 1000, update: 1, segment_count: 1, replay_count: 0 },
    { run_id: 'runReplayOnly', run_key: 'replay_run', host_type: 'wsl2', status: 'running', shard: 'overworld', stage: 'stage_a', steps: 200, total_steps: 1000, update: 2, segment_count: 1, replay_count: 0 },
  ] }) });
  await new Promise(r => setTimeout(r, 0));
  resolveNext('/monitor/api/runs/runChart/metrics', { ok: true, json: async () => ({ rows: [] }) });
  resolveNext('/monitor/api/runs/runChart', { ok: true, json: async () => ({
    run_key: 'chart_run', evals: [], segments: [],
    checkpoint_options: [{ value: 'best.pt', label: 'best.pt' }, { value: 'latest.pt', label: 'latest.pt' }],
  }) });
  resolveNext('/monitor/api/runs/runReplayOnly/metrics', { ok: true, json: async () => ({ rows: [] }) });
  resolveNext('/monitor/api/runs/runReplayOnly', { ok: true, json: async () => ({
    run_key: 'replay_run', evals: [], segments: [],
    checkpoint_options: [
      { value: 'best.pt', label: 'best.pt' },
      { value: 'checkpoints/step-000000200.pt', label: 'step-000000200.pt' },
    ],
  }) });
  await new Promise(r => setTimeout(r, 0));
  resolveNext('/monitor/api/models', { ok: true, json: async () => ({ models: [] }) });
  await pRef;
  if (!state.infoLoaded || elements['recScenario'].value !== 'ow_s1_tentacle_solo') {
    throw new Error('refreshAll did not recover scenario catalog: ' + elements['recScenario'].value);
  }
  if ((fetchCounts['/monitor/api/runs/runChart'] || 0) - beforeChartCount !== 1) {
    throw new Error('expected exactly 1 detail fetch for runChart during refreshAll, got ' + ((fetchCounts['/monitor/api/runs/runChart'] || 0) - beforeChartCount));
  }
  if (elements['recCkpt'].value !== 'best.pt' || elements['recCkpt'].children.length !== 2) {
    throw new Error('replay-only runReplayOnly checkpoints were not refreshed: ' + elements['recCkpt'].value);
  }

  // F-010: Native empty select rejects arbitrary value assignment.
  elements['recCkpt'].replaceChildren();
  elements['recCkpt'].value = 'nonexistent.pt';
  if (elements['recCkpt'].value !== '') {
    throw new Error('empty select accepted nonexistent value: ' + elements['recCkpt'].value);
  }

  // F-004: Disappearing selected intermediate checkpoint clears selection AND stays cleared across repeated refreshes!
  elements['recRunSel'].replaceChildren(h('option', { value: 'runReplayOnly' }, 'runReplayOnly'));
  elements['recRunSel'].value = 'runReplayOnly';
  state.detailByRun['runReplayOnly'].checkpoint_options = [
    { value: 'best.pt', label: 'best.pt' },
    { value: 'checkpoints/step-000000200.pt', label: 'step-000000200.pt' },
  ];
  await syncCheckpointSelector('recCkpt', 'runReplayOnly', 'best.pt');
  elements['recCkpt'].value = 'checkpoints/step-000000200.pt';
  state.detailByRun['runReplayOnly'].checkpoint_options = [{ value: 'best.pt', label: 'best.pt' }];
  await syncCheckpointSelector('recCkpt', 'runReplayOnly', 'best.pt');
  if (elements['recCkpt'].value !== '') {
    throw new Error('pruned checkpoint was silently replaced on 1st refresh: ' + elements['recCkpt'].value);
  }
  await syncAllCheckpointSelectors();
  if (elements['recCkpt'].value !== '') {
    throw new Error('pruned checkpoint was silently replaced on 2nd refresh: ' + elements['recCkpt'].value);
  }
  const postsBeforeBlocked = fetchBodies.length;
  await submitRecordJob();
  if (fetchBodies.length !== postsBeforeBlocked) {
    throw new Error('submitRecordJob should be blocked while reselection is required');
  }

  // F-001: Switching to cached run B while refreshAll is fetching run A must NOT discard B's fresh response!
  state.selectedRunId = 'runA';
  state.overlayIds = new Set(['runA']);
  state.detailByRun['runB'] = { checkpoint_options: [{ value: 'best.pt', label: 'best.pt' }], evals: [], segments: [] };
  const pBgRef = refreshAll();
  resolveNext('/monitor/api/runs', { ok: true, json: async () => ({ runs: [
    { run_id: 'runA', run_key: 'runA', host_type: 'wsl2', status: 'running', shard: 'overworld', stage: 'stage_a', steps: 10, total_steps: 100, update: 1, segment_count: 1, replay_count: 0 },
    { run_id: 'runB', run_key: 'runB', host_type: 'wsl2', status: 'running', shard: 'overworld', stage: 'stage_a', steps: 20, total_steps: 100, update: 2, segment_count: 1, replay_count: 0 },
  ] }) });
  await new Promise(r => setTimeout(r, 0));
  // User switches recRunSel to cached runB while refreshAll is still fetching runA.
  elements['recRunSel'].value = 'runB';
  const pUserB = syncCheckpointSelector('recCkpt', 'runB', 'best.pt', null, true);
  // Now refreshAll's runA fetch completes BEFORE runB's forced fetch completes!
  resolveNext('/monitor/api/runs/runA/metrics', { ok: true, json: async () => ({ rows: [] }) });
  resolveNext('/monitor/api/runs/runA', { ok: true, json: async () => ({
    run_key: 'runA', evals: [], segments: [], checkpoint_options: [{ value: 'best.pt', label: 'best.pt' }],
  }) });
  await new Promise(r => setTimeout(r, 0));
  resolveNext('/monitor/api/models', { ok: true, json: async () => ({ models: [] }) });
  await pBgRef;
  // Now runB's forced fetch resolves with ONLY latest.pt!
  resolveNext('/monitor/api/runs/runB/metrics', { ok: true, json: async () => ({ rows: [] }) });
  resolveNext('/monitor/api/runs/runB', { ok: true, json: async () => ({
    run_key: 'runB', evals: [], segments: [], checkpoint_options: [{ value: 'latest.pt', label: 'latest.pt' }],
  }) });
  await pUserB;
  if (!optionValuesOf(elements['recCkpt']).includes('latest.pt') || optionValuesOf(elements['recCkpt']).includes('best.pt')) {
    throw new Error('background refreshAll discarded fresh runB checkpoints: ' + JSON.stringify(optionValuesOf(elements['recCkpt'])));
  }

  // F-001 (fleet card): selectRun(runFleetB) during refreshAll() must NOT trigger a duplicate scorecard fetch!
  state.selectedRunId = 'runFleetA';
  state.overlayIds = new Set(['runFleetA']);
  const fleetBBefore = fetchCounts['/monitor/api/runs/runFleetB'] || 0;
  const pRefFleet = refreshAll();
  resolveNext('/monitor/api/runs', { ok: true, json: async () => ({ runs: [
    { run_id: 'runFleetA', run_key: 'runFleetA', host_type: 'wsl2', status: 'running', shard: 'overworld', stage: 'stage_a', steps: 10, total_steps: 100, update: 1, segment_count: 1, replay_count: 0 },
    { run_id: 'runFleetB', run_key: 'runFleetB', host_type: 'wsl2', status: 'running', shard: 'overworld', stage: 'stage_a', steps: 20, total_steps: 100, update: 2, segment_count: 1, replay_count: 0 },
  ] }) });
  await new Promise(r => setTimeout(r, 0));
  const pSelFleetB = selectRun('runFleetB');
  resolveNext('/monitor/api/runs/runFleetA/metrics', { ok: true, json: async () => ({ rows: [] }) });
  resolveNext('/monitor/api/runs/runFleetA', { ok: true, json: async () => ({ run_key: 'runFleetA', evals: [], segments: [], checkpoint_options: [] }) });
  await new Promise(r => setTimeout(r, 0));
  resolveNext('/monitor/api/models', { ok: true, json: async () => ({ models: [] }) });
  await pRefFleet;
  resolveNext('/monitor/api/runs/runFleetB/metrics', { ok: true, json: async () => ({ rows: [] }) });
  resolveNext('/monitor/api/runs/runFleetB', { ok: true, json: async () => ({ run_key: 'runFleetB', evals: [], segments: [], checkpoint_options: [] }) });
  await pSelFleetB;
  if ((fetchCounts['/monitor/api/runs/runFleetB'] || 0) - fleetBBefore !== 1) {
    throw new Error('background refreshAll issued duplicate fetch for fleet-selected runFleetB: ' + ((fetchCounts['/monitor/api/runs/runFleetB'] || 0) - fleetBBefore));
  }

  // F-006: Uncached failing run triggers EXACTLY 1 metrics+detail request pair during refreshAll!
  delete state.detailByRun['runBad'];
  state.selectedRunId = 'runBad';
  state.overlayIds = new Set(['runBad']);
  const badBefore = fetchCounts['/monitor/api/runs/runBad'] || 0;
  const pBadRef = refreshAll();
  resolveNext('/monitor/api/runs', { ok: true, json: async () => ({ runs: [
    { run_id: 'runBad', run_key: 'runBad', host_type: 'wsl2', status: 'running', shard: 'overworld', stage: 'stage_a', steps: 1, total_steps: 100, update: 1, segment_count: 1, replay_count: 0 },
  ] }) });
  await new Promise(r => setTimeout(r, 0));
  resolveNext('/monitor/api/runs/runBad/metrics', { ok: false, status: 500, text: async () => 'err' });
  resolveNext('/monitor/api/runs/runBad', { ok: false, status: 500, text: async () => 'err' });
  await new Promise(r => setTimeout(r, 0));
  resolveNext('/monitor/api/models', { ok: true, json: async () => ({ models: [] }) });
  await pBadRef;
  if ((fetchCounts['/monitor/api/runs/runBad'] || 0) - badBefore !== 1) {
    throw new Error('failing uncached run retried multiple times in one refreshAll: ' + ((fetchCounts['/monitor/api/runs/runBad'] || 0) - badBefore));
  }

  // Rapid switch race: rSlow resolves AFTER rFast -> rFast wins.
  elements['recRunSel'].replaceChildren(
    h('option', { value: 'rSlow' }, 'rSlow'),
    h('option', { value: 'rFast' }, 'rFast'),
  );
  elements['recRunSel'].value = 'rSlow';
  const pSlow = syncCheckpointSelector('recCkpt', 'rSlow', 'best.pt');
  elements['recRunSel'].value = 'rFast';
  const pFast = syncCheckpointSelector('recCkpt', 'rFast', 'best.pt');
  resolveNext('/monitor/api/runs/rFast/metrics', { ok: true, json: async () => ({ rows: [] }) });
  resolveNext('/monitor/api/runs/rFast', { ok: true, json: async () => ({
    checkpoint_options: [{ value: 'checkpoints/fast.pt', label: 'fast.pt' }],
  }) });
  await pFast;
  resolveNext('/monitor/api/runs/rSlow/metrics', { ok: true, json: async () => ({ rows: [] }) });
  resolveNext('/monitor/api/runs/rSlow', { ok: true, json: async () => ({
    checkpoint_options: [{ value: 'checkpoints/slow.pt', label: 'slow.pt' }],
  }) });
  await pSlow;
  if (elements['recCkpt'].value !== 'checkpoints/fast.pt') {
    throw new Error('stale checkpoint response overwrote newer run selection: ' + elements['recCkpt'].value);
  }

  // F-007: Accepted POST followed by rejected /monitor/api/jobs keeps queued job_id in banner!
  elements['recSeed'].value = '42';
  elements['recMaxSteps'].value = '675';
  const pSub = submitRecordJob();
  resolveNext('/monitor/api/replays/record', { ok: true, json: async () => ({ job_id: 'job_abc123', status: 'queued' }) });
  await new Promise(r => setTimeout(r, 0));
  resolveNext('/monitor/api/jobs', { ok: false, status: 500, text: async () => 'jobs_down' });
  await pSub;
  if (!elements['viewerBanner'].textContent.includes('job_abc123') || elements['viewerBanner'].textContent.includes('Record failed')) {
    throw new Error('jobs refresh failure misreported accepted submission: ' + elements['viewerBanner'].textContent);
  }
  const lastPost = fetchBodies[fetchBodies.length - 1];
  if (lastPost.body.checkpoint !== 'checkpoints/fast.pt' || lastPost.body.scenario !== 'ow_s1_tentacle_solo') {
    throw new Error('unexpected record payload: ' + JSON.stringify(lastPost.body));
  }
  // F-010: quickRecord binds the exact eval checkpoint and scenario into the POST payload.
  elements['scRunSel'].replaceChildren(h('option', { value: 'rFast' }, 'rFast'));
  elements['scRunSel'].value = 'rFast';
  elements['scEvalSel'].replaceChildren(h('option', { value: '300' }, '300'));
  elements['scEvalSel'].value = '300';
  const pQuick = quickRecord('rFast', 300, 'checkpoints/registered/step-000000300.pt', 'cv_s1_cave_spiders', 77);
  await new Promise(r => setTimeout(r, 0));
  resolveNext('/monitor/api/replays/record', { ok: true, json: async () => ({ job_id: 'job_q1', status: 'queued' }) });
  await new Promise(r => setTimeout(r, 0));
  resolveNext('/monitor/api/jobs', { ok: true, json: async () => ({ jobs: [] }) });
  await pQuick;
  const qPost = fetchBodies[fetchBodies.length - 1];
  if (qPost.body.run_id !== 'rFast' || qPost.body.checkpoint !== 'checkpoints/registered/step-000000300.pt' || qPost.body.scenario !== 'cv_s1_cave_spiders' || qPost.body.seed !== 77) {
    throw new Error('unexpected quickRecord payload: ' + JSON.stringify(qPost.body));
  }
  // MLflow UI link builds from current browser hostname + info.mlflow_port (fixes WSL2 local vs remote hostname).
  global.window.location = { protocol: 'http:', hostname: 'wsl-cuda-host' };
  const pInfo = loadInfo();
  resolveNext('/monitor/api/info', { ok: true, json: async () => ({
    mlflow_url: 'http://wsl-cuda:5000',
    mlflow_port: 5000,
    allowed_aliases: ['champion'],
    scenario_groups: [],
    scenarios: [],
  }) });
  await pInfo;
  if (elements['mlflowLink'].href !== 'http://wsl-cuda-host:5000') {
    throw new Error('expected http://wsl-cuda-host:5000, got ' + elements['mlflowLink'].href);
  }
  console.log('OK_DROPDOWNS');
})().catch(e => { console.error(e); process.exit(1); });
"""
            proc = subprocess.run(["node", "-e", harness], capture_output=True, text=True, timeout=10, check=False)
            self.assertEqual(proc.returncode, 0, msg=f"Node SPA race test failed: {proc.stderr}\n{proc.stdout}")
            self.assertIn("OK_SCORECARD_RACE", proc.stdout)
            self.assertIn("OK_DROPDOWNS", proc.stdout)

        # Verify backend /monitor/api/info scenario catalog, mlflow_port, _mlflow_host_config & store.list_checkpoints.
        from sim.native_train.env import ALL_REAL_LUA_SCENARIOS
        from sim.train_monitor.server import _mlflow_host_config
        m_url, m_allowed, m_cors = _mlflow_host_config(
            {"127.0.0.1", "localhost", "WSL-CUDA", "wsl-cuda-host", "100.64.0.10:8780"},
            ui_host="0.0.0.0",
            mlflow_port=5000,
            fallback_hostname="WSL-CUDA",
            preferred_hosts=["wsl-cuda-host", "100.64.0.10"],
        )
        self.assertEqual(m_url, "http://wsl-cuda-host:5000")
        allowed_set = set(m_allowed.split(","))
        self.assertIn("wsl-cuda-host", allowed_set)
        self.assertIn("wsl-cuda-host:5000", allowed_set)
        self.assertIn("100.64.0.10:5000", allowed_set)
        self.assertNotIn("100.64.0.10:8780", allowed_set)
        self.assertIn("http://wsl-cuda-host:5000", set(m_cors.split(",")))

        vm = ViewerProxyManager(stage_dir=self.root / "stage_dd", viewer_bin=self.root / "nonexistent")
        jm = ReplayJobManager(self.store)
        try:
            ui_client = TestClient(
                create_ui_app(
                    self.store, vm, jm,
                    mlflow_url="http://wsl-cuda-host:5000",
                    mlflow_port=5000,
                    allowed_hosts={"testserver"},
                )
            )
            info = ui_client.get("/monitor/api/info").json()
            self.assertEqual(info["mlflow_url"], "http://wsl-cuda-host:5000")
            self.assertEqual(info["mlflow_port"], 5000)
            self.assertEqual(set(info["scenarios"]), set(ALL_REAL_LUA_SCENARIOS))
            flat_from_groups = [sc for g in info["scenario_groups"] for sc in g["scenarios"]]
            self.assertEqual(set(flat_from_groups), set(ALL_REAL_LUA_SCENARIOS))

            import hashlib as _hl
            import os as _os
            rid_dd = self.store.upsert_run(experiment="exp-dd", run_key="dd_run")["run_id"]
            best_sha16 = _hl.sha256(b"BEST").hexdigest()[:16]
            imm_ckpt = f"checkpoints/best-step-000012288-{best_sha16}.pt"
            self.store.store_artifact(rid_dd, "checkpoints/best.pt", b"BEST")
            self.store.store_artifact(rid_dd, imm_ckpt, b"BEST")
            self.store.store_artifact(rid_dd, "checkpoints/latest.pt", b"LATEST")
            self.store.record_eval(
                rid_dd,
                step=12288,
                update=1,
                report=_sample_report(),
                is_best=True,
                checkpoint_relpath=imm_ckpt,
            )
            # F-002: Unsupported nested checkpoint & escaping symlink MUST NOT be advertised.
            art_dd = self.store.run_artifact_dir(rid_dd)
            (art_dd / "checkpoints" / "archive").mkdir(parents=True, exist_ok=True)
            (art_dd / "checkpoints" / "archive" / "nested.pt").write_bytes(b"NESTED")
            outside_pt = self.root / "outside.pt"
            outside_pt.write_bytes(b"OUTSIDE")
            _os.symlink(outside_pt, art_dd / "checkpoints" / "escape.pt")

            local_dir = self.root / "local_dd"
            local_dir.mkdir()
            (local_dir / "ckpt_u050.pt").write_bytes(b"LOCAL50")
            self.store.set_trusted_local_dir(rid_dd, local_dir)

            det = ui_client.get(f"/monitor/api/runs/{rid_dd}").json()
            reg_rel = det["evals"][-1]["checkpoint_relpath"]
            opts_by_val = {o["value"]: o["label"] for o in det["checkpoint_options"]}
            opt_vals = [o["value"] for o in det["checkpoint_options"]]
            self.assertEqual(opt_vals[:2], ["best.pt", "latest.pt"])
            self.assertIn(reg_rel, opt_vals)
            self.assertIn("local/ckpt_u050.pt", opt_vals)
            self.assertNotIn("checkpoints/archive/nested.pt", opt_vals)
            self.assertNotIn("checkpoints/escape.pt", opt_vals)
            # F-012: Uploading a same-name artifact checkpoint keeps local/ckpt_u050.pt distinct!
            self.store.store_artifact(rid_dd, "checkpoints/ckpt_u050.pt", b"ARTIFACT50")
            self.assertEqual(self.store.resolve_checkpoint_file(rid_dd, "local/ckpt_u050.pt").read_bytes(), b"LOCAL50")
            self.assertEqual(self.store.resolve_checkpoint_file(rid_dd, "checkpoints/ckpt_u050.pt").read_bytes(), b"ARTIFACT50")
            # F-009: Real eval labels include step AND nested overall.win_rate percentage!
            self.assertIn("step 12,288", opts_by_val["best.pt"])
            self.assertIn("75.0% win", opts_by_val["best.pt"])
            self.assertIn("75.0% win", opts_by_val[reg_rel])
            # Every advertised checkpoint_option MUST resolve through resolve_checkpoint_file!
            for v in opt_vals:
                p = self.store.resolve_checkpoint_file(rid_dd, v)
                self.assertTrue(p.is_file(), f"checkpoint option {v!r} failed to resolve")

            # F-005 & F-011: Newer unsaved is_best eval must NOT mislabel older best.pt, and equal-size/same-mtime replacement drops stale label!
            rep2 = _sample_report()
            rep2["overall"]["win_rate"] = 0.95
            self.store.record_eval(rid_dd, step=24576, update=2, report=rep2, is_best=True, checkpoint_relpath=None)
            det2 = ui_client.get(f"/monitor/api/runs/{rid_dd}").json()
            best_lbl2 = next(o["label"] for o in det2["checkpoint_options"] if o["value"] == "best.pt")
            self.assertIn("step 12,288", best_lbl2)
            self.assertNotIn("24,576", best_lbl2)
            best_file = art_dd / "checkpoints" / "best.pt"
            st_b = best_file.stat()
            best_file.write_bytes(b"DIFF")
            _os.utime(best_file, ns=(st_b.st_atime_ns, st_b.st_mtime_ns))
            det3 = ui_client.get(f"/monitor/api/runs/{rid_dd}").json()
            best_lbl3 = next(o["label"] for o in det3["checkpoint_options"] if o["value"] == "best.pt")
            self.assertEqual(best_lbl3, "best.pt")

            # F-008: Cyclic symlink alias MUST NOT break get_run_detail (returns 200 and skips cyclic latest.pt).
            (art_dd / "checkpoints" / "latest.pt").unlink()
            _os.symlink(art_dd / "checkpoints" / "latest.pt", art_dd / "checkpoints" / "latest.pt")
            r_cyc = ui_client.get(f"/monitor/api/runs/{rid_dd}")
            self.assertEqual(r_cyc.status_code, 200)
            cyc_vals = [o["value"] for o in r_cyc.json()["checkpoint_options"]]
            self.assertNotIn("latest.pt", cyc_vals)
            self.assertIn("best.pt", cyc_vals)
        finally:
            jm.shutdown()

        # F-023: latest_metric.json persisted and reloaded across fresh MonitorStore instances.
        rid = self.store.upsert_run(experiment="exp-o1", run_key="o1_run")["run_id"]
        self.store.record_metrics(rid, [
            {"steps": 100, "update": 1, "actor_loss": -0.05},
            {"steps": 200, "update": 2, "actor_loss": -0.02},
        ])
        art = self.store.run_artifact_dir(rid)
        self.assertTrue((art / "monitor" / "latest_metric.json").is_file())
        reopened = MonitorStore(self.root / "monitor")
        listed = {r["run_id"]: r for r in reopened.list_runs()}
        self.assertEqual(listed[rid]["steps"], 200)
        # Dedup still rejects step 100 and accepts step 300 after reopen.
        added = reopened.record_metrics(rid, [
            {"steps": 100, "update": 1, "actor_loss": -0.99},
            {"steps": 300, "update": 3, "actor_loss": -0.01},
        ])
        self.assertEqual(added, 1)

    def test_store_authoritative_guardian_run_family_classification(self):
        # P2 #3: Backend derives authoritative run_family / is_guardian from recorded scenario_mix / eval / metric
        # metadata rather than fragile run-name regexes.
        ag_rep = {
            "overall": {"win_rate": 0.5, "avg_hits_taken": 1.0, "avg_return": 2.0},
            "standoff": {"passed": 32, "total": 32},
            "tiers": {
                "ancient_guardian": {
                    "win_rate": 0.5, "avg_hits_taken": 1.0, "avg_dmg_taken": 20.0,
                    "avg_return": 2.0, "target_win_rate": 0.8, "target_avg_hits": 1.0, "passed": False,
                },
            },
        }
        mixed_cv_rep = {
            "overall": {"win_rate": 0.5, "avg_hits_taken": 1.0, "avg_return": 2.0},
            "standoff": {"passed": 32, "total": 32},
            "tiers": {
                "cv_s1_bat_group": {
                    "win_rate": 0.8, "avg_hits_taken": 0.2, "avg_dmg_taken": 4.0,
                    "avg_return": 4.0, "target_win_rate": 0.8, "target_avg_hits": 1.0, "passed": True,
                },
                "ancient_guardian": {
                    "win_rate": 0.2, "avg_hits_taken": 2.0, "avg_dmg_taken": 40.0,
                    "avg_return": -1.0, "target_win_rate": 0.8, "target_avg_hits": 1.0, "passed": False,
                },
            },
        }

        # 1. Generic run_key ("experiment_42") with Guardian-only segment pool_options -> AG!
        r_ag_mix = self.store.upsert_run(experiment="caves-full", run_key="experiment_42", shard="caves", stage="full")["run_id"]
        self.store.record_segment(r_ag_mix, {
            "segment_id": "seg_ag_1", "start_step": 0,
            "pool_options": {"scenario_mix": ["ancient_guardian"]},
            "eval_pool_options": {"scenario_mix": ["ancient_guardian"]},
        })

        # 2. Run named "ag_mixed_caves_test" whose pool_options mix caves + ancient_guardian -> CV (NOT AG)!
        r_cv_mix = self.store.upsert_run(experiment="caves-full", run_key="ag_mixed_caves_test", shard="caves", stage="full")["run_id"]
        self.store.record_segment(r_cv_mix, {
            "segment_id": "seg_cv_1", "start_step": 0,
            "pool_options": {"scenario_mix": ["cv_s1_bat_group", "ancient_guardian"]},
        })

        # 3. Backfilled Guardian-only run (no pool_options, eval tiers exclusively ancient_guardian) -> AG!
        r_ag_eval = self.store.upsert_run(experiment="caves-full", run_key="backfill_boss_run", shard="caves", stage="full")["run_id"]
        self.store.record_eval(r_ag_eval, step=1000, update=1, report=ag_rep, is_best=True)

        # 4. Backfilled mixed Caves run (no pool_options, eval tiers have cv + ancient_guardian) -> CV (NOT AG)!
        r_cv_eval = self.store.upsert_run(experiment="caves-full", run_key="backfill_caves_with_boss", shard="caves", stage="full")["run_id"]
        self.store.record_eval(r_cv_eval, step=1000, update=1, report=mixed_cv_rep, is_best=True)

        # 5. Overworld run with misleading "ag_" prefix in run_key and no scenarios yet -> OW (NOT AG)!
        r_ow_name = self.store.upsert_run(experiment="overworld-stage_a", run_key="ag_ablation_ow", shard="overworld", stage="stage_a")["run_id"]

        # 6. Pre-eval Guardian run identified only by explicit experiment="ancient-guardian" fallback -> AG!
        r_ag_exp = self.store.upsert_run(experiment="ancient-guardian", run_key="fresh_pre_eval", shard="caves", stage="full")["run_id"]

        # 7. Guardian-only curriculum metric (scenario_weights exclusively ancient_guardian) -> AG!
        r_ag_metric = self.store.upsert_run(experiment="caves-full", run_key="metric_only_run", shard="caves", stage="full")["run_id"]
        self.store.record_metrics(r_ag_metric, [{"steps": 500, "update": 1, "scenario_weights": {"ancient_guardian": 1.0}}])

        # 8. Codex R2 P2 #3a: Conflicting Guardian-only eval tiers + mixed curriculum scenario_weights -> CV (NOT AG)!
        r_conflict_sw = self.store.upsert_run(experiment="caves-full", run_key="conflict_eval_ag_metric_mixed", shard="caves", stage="full")["run_id"]
        self.store.record_eval(r_conflict_sw, step=1000, update=1, report=ag_rep, is_best=True)
        self.store.record_metrics(r_conflict_sw, [{
            "steps": 1000, "update": 1,
            "scenario_weights": {"cv_s1_bat_group": 1.5, "ancient_guardian": 1.0},
        }])

        # 9. Codex R2 P2 #3a: Conflicting Guardian-only eval tiers + mixed curriculum ema -> CV (NOT AG)!
        r_conflict_ema = self.store.upsert_run(experiment="caves-full", run_key="conflict_eval_ag_ema_mixed", shard="caves", stage="full")["run_id"]
        self.store.record_eval(r_conflict_ema, step=1000, update=1, report=ag_rep, is_best=True)
        self.store.record_metrics(r_conflict_ema, [{
            "steps": 1000, "update": 1,
            "ema": {"cv_s1_cave_spiders": {"win": 0.9}, "ancient_guardian": {"win": 0.2}},
        }])

        # 10. Codex R2 P2 #3a: Conflicting mixed pool_options + Guardian-only eval_pool_options -> CV (NOT AG)!
        r_conflict_pool = self.store.upsert_run(experiment="caves-full", run_key="conflict_pool_vs_eval_pool", shard="caves", stage="full")["run_id"]
        self.store.record_segment(r_conflict_pool, {
            "segment_id": "seg_conf_pool", "start_step": 0,
            "pool_options": {"scenario_mix": ["cv_s1_bat_group", "ancient_guardian"]},
            "eval_pool_options": {"scenario_mix": ["ancient_guardian"]},
        })

        # 11. Codex R2 P2 #3a: Conflicting earlier mixed segment + newer Guardian-only segment -> CV (NOT AG)!
        r_conflict_segs = self.store.upsert_run(experiment="caves-full", run_key="conflict_across_segments", shard="caves", stage="full")["run_id"]
        self.store.record_segment(r_conflict_segs, {
            "segment_id": "seg_old_mixed", "start_step": 0,
            "pool_options": {"scenario_mix": ["cv_s1_bat_group", "ancient_guardian"]},
        })
        self.store.record_segment(r_conflict_segs, {
            "segment_id": "seg_new_ag", "start_step": 1000,
            "pool_options": {"scenario_mix": ["ancient_guardian"]},
        })

        # 12. Codex R2 P2 #3a: Conflicting Guardian-only segment pool_options + mixed metric scenario_weights -> CV (NOT AG)!
        r_conflict_seg_metric = self.store.upsert_run(experiment="caves-full", run_key="conflict_seg_ag_metric_mixed", shard="caves", stage="full")["run_id"]
        self.store.record_segment(r_conflict_seg_metric, {
            "segment_id": "seg_only_ag", "start_step": 0,
            "pool_options": {"scenario_mix": ["ancient_guardian"]},
        })
        self.store.record_metrics(r_conflict_seg_metric, [{
            "steps": 500, "update": 1,
            "scenario_weights": {"cv_s1_bat_group": 1.0, "ancient_guardian": 1.0},
        }])

        # 13. Codex R2 P2 #3a: Conflicting Guardian-only eval tiers + mixed eval episodes -> CV (NOT AG)!
        ag_tiers_mixed_eps = dict(ag_rep)
        ag_tiers_mixed_eps["episodes"] = [
            {"scenario": "ancient_guardian", "seed": 1, "won": True, "hp_drops": 0, "return": 3.0},
            {"scenario": "cv_s1_bat_group", "seed": 2, "won": True, "hp_drops": 0, "return": 2.0},
        ]
        r_conflict_eps = self.store.upsert_run(experiment="caves-full", run_key="conflict_tiers_vs_episodes", shard="caves", stage="full")["run_id"]
        self.store.record_eval(r_conflict_eps, step=1000, update=1, report=ag_tiers_mixed_eps, is_best=True)

        # 14. Codex R2 P2 #3b: Mixed Caves scenarios with explicit shard=="ag" -> ("cv", False), NEVER ("ag", False)!
        r_ag_shard_mixed_cv = self.store.upsert_run(experiment="ancient-guardian", run_key="ag_shard_mixed_cv", shard="ag", stage="full")["run_id"]
        self.store.record_segment(r_ag_shard_mixed_cv, {
            "segment_id": "seg_ag_shard_cv", "start_step": 0,
            "pool_options": {"scenario_mix": ["cv_s1_bat_group", "ancient_guardian"]},
        })

        # 15. Codex R2 P2 #3b: Mixed Overworld scenarios with explicit shard=="ag" -> ("ow", False), NEVER ("ag", False)!
        r_ag_shard_mixed_ow = self.store.upsert_run(experiment="ancient-guardian", run_key="ag_shard_mixed_ow", shard="ag", stage="full")["run_id"]
        self.store.record_segment(r_ag_shard_mixed_ow, {
            "segment_id": "seg_ag_shard_ow", "start_step": 0,
            "pool_options": {"scenario_mix": ["ow_s1_tallbird", "ancient_guardian"]},
        })

        # 16. Pre-scenario explicit shard=="ag" (no scenarios recorded yet) -> ("ag", True)!
        self.store.upsert_run(experiment="custom-exp", run_key="ag_shard_pre_scenario", shard="ag", stage="full")

        # 17. Pre-scenario explicit dst.run_family=="ag" tag (no scenarios recorded yet) -> ("ag", True)!
        self.store.upsert_run(
            experiment="caves-full", run_key="ag_tag_pre_scenario", shard="caves", stage="full",
            tags={"dst.run_family": "ag"}, allow_reserved_tags=True,
        )

        all_runs = self.store.list_runs()
        by_key = {r["run_key"]: r for r in all_runs}
        self.assertEqual((by_key["experiment_42"]["run_family"], by_key["experiment_42"]["is_guardian"]), ("ag", True))
        self.assertEqual((by_key["ag_mixed_caves_test"]["run_family"], by_key["ag_mixed_caves_test"]["is_guardian"]), ("cv", False))
        self.assertEqual((by_key["backfill_boss_run"]["run_family"], by_key["backfill_boss_run"]["is_guardian"]), ("ag", True))
        self.assertEqual((by_key["backfill_caves_with_boss"]["run_family"], by_key["backfill_caves_with_boss"]["is_guardian"]), ("cv", False))
        self.assertEqual((by_key["ag_ablation_ow"]["run_family"], by_key["ag_ablation_ow"]["is_guardian"]), ("ow", False))
        self.assertEqual((by_key["fresh_pre_eval"]["run_family"], by_key["fresh_pre_eval"]["is_guardian"]), ("ag", True))
        self.assertEqual((by_key["metric_only_run"]["run_family"], by_key["metric_only_run"]["is_guardian"]), ("ag", True))
        self.assertEqual((by_key["conflict_eval_ag_metric_mixed"]["run_family"], by_key["conflict_eval_ag_metric_mixed"]["is_guardian"]), ("cv", False))
        self.assertEqual((by_key["conflict_eval_ag_ema_mixed"]["run_family"], by_key["conflict_eval_ag_ema_mixed"]["is_guardian"]), ("cv", False))
        self.assertEqual((by_key["conflict_pool_vs_eval_pool"]["run_family"], by_key["conflict_pool_vs_eval_pool"]["is_guardian"]), ("cv", False))
        self.assertEqual((by_key["conflict_across_segments"]["run_family"], by_key["conflict_across_segments"]["is_guardian"]), ("cv", False))
        self.assertEqual((by_key["conflict_seg_ag_metric_mixed"]["run_family"], by_key["conflict_seg_ag_metric_mixed"]["is_guardian"]), ("cv", False))
        self.assertEqual((by_key["conflict_tiers_vs_episodes"]["run_family"], by_key["conflict_tiers_vs_episodes"]["is_guardian"]), ("cv", False))
        self.assertEqual((by_key["ag_shard_mixed_cv"]["run_family"], by_key["ag_shard_mixed_cv"]["is_guardian"]), ("cv", False))
        self.assertEqual((by_key["ag_shard_mixed_ow"]["run_family"], by_key["ag_shard_mixed_ow"]["is_guardian"]), ("ow", False))
        self.assertEqual((by_key["ag_shard_pre_scenario"]["run_family"], by_key["ag_shard_pre_scenario"]["is_guardian"]), ("ag", True))
        self.assertEqual((by_key["ag_tag_pre_scenario"]["run_family"], by_key["ag_tag_pre_scenario"]["is_guardian"]), ("ag", True))

        # Strictly enforce invariant `is_guardian == (run_family == "ag")` across EVERY run!
        for r in all_runs:
            self.assertIn(r["run_family"], {"ow", "cv", "ag", "other"})
            self.assertEqual(r["is_guardian"], r["run_family"] == "ag", msg=f"invariant violated for {r['run_key']}: {r['run_family']!r}/{r['is_guardian']!r}")

        # Verify /monitor/api/runs exposes run_family and is_guardian identically and preserves the invariant.
        vm = ViewerProxyManager(stage_dir=self.root / "stage_fam", viewer_bin=self.root / "nonexistent")
        jm = ReplayJobManager(self.store)
        try:
            uc = TestClient(create_ui_app(self.store, vm, jm, allowed_hosts={"testserver"}))
            api_list = uc.get("/monitor/api/runs").json()["runs"]
            api_runs = {r["run_key"]: r for r in api_list}
            self.assertEqual(api_runs["experiment_42"]["run_family"], "ag")
            self.assertTrue(api_runs["experiment_42"]["is_guardian"])
            self.assertEqual(api_runs["ag_mixed_caves_test"]["run_family"], "cv")
            self.assertFalse(api_runs["ag_mixed_caves_test"]["is_guardian"])
            self.assertEqual((api_runs["conflict_eval_ag_metric_mixed"]["run_family"], api_runs["conflict_eval_ag_metric_mixed"]["is_guardian"]), ("cv", False))
            self.assertEqual((api_runs["ag_shard_mixed_cv"]["run_family"], api_runs["ag_shard_mixed_cv"]["is_guardian"]), ("cv", False))
            self.assertEqual((api_runs["ag_shard_mixed_ow"]["run_family"], api_runs["ag_shard_mixed_ow"]["is_guardian"]), ("ow", False))
            for r in api_list:
                self.assertEqual(r["is_guardian"], r["run_family"] == "ag", msg=f"API invariant violated for {r['run_key']}")
        finally:
            jm.shutdown()

    def test_sidebar_layout_filters_search_collapse_and_chart_resize(self):
        import re as _re

        html = (Path(__file__).resolve().parent / "static" / "index.html").read_text(encoding="utf-8")
        # Structural & responsive CSS verification: sticky desktop sidebar + <=900px 1-row horizontal strip.
        for req_id in (
            "appShell", "fleetSidebar", "fleetGrid", "workspaceMain",
            "btnSidebarToggle", "btnSidebarCollapse", "sidebarCountPill", "sidebarOverlayPill",
            "fleetFilterPills", "fpAll", "fpActive", "fpOw", "fpCv", "fpAg",
            "fleetSearch", "btnFleetSearchClear",
            "chartActiveStatus", "chartDisplayedPill", "chartErrorNotice", "chartHiddenNotice", "btnChartResetFilter",
        ):
            self.assertIn(f'id="{req_id}"', html)
        self.assertIn("position: sticky;", html)
        self.assertIn("overflow-y: auto;", html)
        self.assertIn(".app-shell.sidebar-collapsed", html)
        self.assertIn("@media (max-width: 900px)", html)
        self.assertIn("flex-direction: row; flex-wrap: nowrap; overflow-x: auto; overflow-y: hidden;", html)
        self.assertIn(".uplot .u-legend .u-label", html)
        self.assertIn("ResizeObserver", html)
        self.assertIn("localStorage", html)

        # Zero innerHTML or inline HTML event handlers in markup.
        html_markup = html.split("<script>", 1)[0]
        self.assertNotIn("innerHTML", html)
        self.assertNotIn("outerHTML", html)
        self.assertNotIn("insertAdjacentHTML", html)
        self.assertIsNone(_re.search(r"\bon[a-z]+\s*=", html_markup, _re.IGNORECASE))

        if not shutil.which("node"):
            self.skipTest("node binary not found; cannot execute SPA behavioral tests")

        script = html.split("<script>", 1)[1].rsplit("</script>", 1)[0]
        script_defs = script.rsplit("\nloadInfo();", 1)[0]
        html_ids = _re.findall(r'\bid="([^"]+)"', html)
        select_ids = _re.findall(r'<select\b[^>]*\bid="([^"]+)"', html)
        harness = f"const HTML_IDS = {json.dumps(html_ids)};\nconst SELECT_IDS = new Set({json.dumps(select_ids)});\n" + r"""
const elements = {};
const storage = {};
global.localStorage = {
  getItem: (k) => (Object.prototype.hasOwnProperty.call(storage, k) ? storage[k] : null),
  setItem: (k, v) => { storage[k] = String(v); },
  removeItem: (k) => { delete storage[k]; },
};
function optionValuesOf(el) {
  const vals = [];
  for (const ch of el.children) {
    if (String(ch.tagName || '').toLowerCase() === 'optgroup') {
      for (const opt of ch.children) {
        if (opt.value !== undefined) vals.push(String(opt.value));
      }
    } else if (ch.value !== undefined) {
      vals.push(String(ch.value));
    }
  }
  return vals;
}
const cssVars = {};
const docState = { activeElement: null };
function makeEl(tag, id) {
  const isSelect = String(tag).toLowerCase() === 'select' || (id && SELECT_IDS.has(id));
  let _val = '';
  const _classes = new Set();
  const el = {
    tagName: isSelect ? 'select' : tag, id: id || '', textContent: '', className: '',
    disabled: false, checked: false, clientWidth: 520, offsetHeight: 49, scrollTop: 0, scrollLeft: 0,
    parentNode: null, lastFocusOpts: undefined,
    style: {}, dataset: {}, attrs: {}, children: [], listeners: {},
    get value() { return _val; },
    set value(v) {
      const s = v == null ? '' : String(v);
      if (isSelect) {
        const vals = optionValuesOf(this);
        _val = vals.includes(s) ? s : '';
      } else {
        _val = s;
      }
    },
    setAttribute(k, v) {
      const sv = String(v);
      this[k] = sv;
      this.attrs[k] = sv;
      if (k.startsWith('data-')) {
        const camel = k.slice(5).replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
        this.dataset[camel] = sv;
      }
    },
    getAttribute(k) { return this.attrs[k]; },
    addEventListener(ev, fn) {
      if (!this.listeners[ev]) this.listeners[ev] = [];
      this.listeners[ev].push(fn);
    },
    appendChild(c) {
      if (c && typeof c === 'object') c.parentNode = this;
      this.children.push(c);
      return c;
    },
    replaceChildren(...cs) {
      for (const old of this.children) {
        if (old && typeof old === 'object') old.parentNode = null;
      }
      this.children = cs;
      for (const ch of cs) {
        if (ch && typeof ch === 'object') ch.parentNode = this;
      }
      if (isSelect) {
        const vals = optionValuesOf(this);
        _val = vals.length ? vals[0] : '';
      }
    },
    contains(target) {
      if (!target) return false;
      if (target === this) return true;
      for (const ch of this.children) {
        if (ch && typeof ch.contains === 'function' && ch.contains(target)) return true;
      }
      return false;
    },
    focus(opts) {
      this._focused = true;
      this.lastFocusOpts = opts;
      docState.activeElement = this;
    },
    classList: {
      add(c) { _classes.add(c); },
      remove(c) { _classes.delete(c); },
      contains(c) { return _classes.has(c); },
    },
  };
  if (id) elements[id] = el;
  return el;
}
function dispatch(el, ev, eventObj = {}) {
  const fns = (el.listeners && el.listeners[ev]) || [];
  const evt = Object.assign({ target: el, stopPropagation() {}, preventDefault() {} }, eventObj);
  for (const fn of fns) fn(evt);
}
for (const id of HTML_IDS) {
  makeEl(SELECT_IDS.has(id) ? 'select' : 'div', id);
}
// Wire containment hierarchy needed for focus-inside-sidebar checks.
elements['appShell'].appendChild(elements['fleetSidebar']);
elements['fleetSidebar'].appendChild(elements['btnSidebarCollapse']);
elements['fleetSidebar'].appendChild(elements['fleetGrid']);

const uplotInstances = [];
global.uPlot = class {
  constructor(opts) {
    this.width = opts.width;
    this.height = opts.height;
    this.sizeHistory = [{ width: opts.width, height: opts.height }];
    // Build synthetic legend DOM so legend title plugin can be verified.
    this.legendRows = (opts.series || []).map((s, idx) => {
      const lbl = makeEl('div');
      lbl.textContent = idx === 0 ? 'x' : (s.label || '');
      const tr = makeEl('tr');
      tr.appendChild(lbl);
      tr.querySelector = (sel) => (sel === '.u-label' ? lbl : null);
      return tr;
    });
    this.root = {
      querySelectorAll: (sel) => (sel === '.u-legend .u-series' ? this.legendRows : []),
    };
    for (const pl of (opts.plugins || [])) {
      for (const fn of ((pl.hooks && pl.hooks.init) || [])) fn(this);
    }
    uplotInstances.push(this);
  }
  setSize(sz) {
    this.width = sz.width;
    this.height = sz.height;
    this.sizeHistory.push({ width: sz.width, height: sz.height });
  }
  destroy() {}
};
const roCallbacks = [];
global.ResizeObserver = class {
  constructor(cb) { this.cb = cb; roCallbacks.push(this); }
  observe(target) { this.target = target; }
};
let nextRafId = 1;
const rafQueue = new Map();
global.requestAnimationFrame = (fn) => {
  const id = nextRafId++;
  rafQueue.set(id, fn);
  return id;
};
global.cancelAnimationFrame = (id) => {
  rafQueue.delete(id);
};
function flushRaf() {
  const entries = [...rafQueue.entries()];
  rafQueue.clear();
  for (const [, fn] of entries) fn();
}

global.document = {
  get activeElement() { return docState.activeElement; },
  documentElement: { style: { setProperty: (k, v) => { cssVars[k] = v; } } },
  getElementById: (id) => {
    if (!elements[id]) throw new Error('unexpected getElementById: ' + id);
    return elements[id];
  },
  createElement: (tag) => makeEl(tag),
  createTextNode: (t) => ({ text: String(t) }),
  querySelectorAll: () => [],
  querySelector: () => ({ click(){} }),
};
global.window = { addEventListener(){} };
global.EventSource = class { addEventListener(){} };
global.fetch = async () => ({ ok: true, json: async () => ({ rows: [], evals: [], segments: [] }) });

function collectText(node) {
  if (!node) return '';
  if (typeof node.text === 'string') return node.text;
  return (node.children || []).map(collectText).join('');
}
function findAll(node, pred, out = []) {
  if (!node || typeof node !== 'object') return out;
  if (pred(node)) out.push(node);
  for (const ch of (node.children || [])) findAll(ch, pred, out);
  return out;
}
""" + script_defs + r"""
(async () => {
  // 1. Persisted collapsed preference loads cleanly from localStorage + focus transfers cleanly on collapse.
  localStorage.setItem('dst_monitor_sidebar_collapsed', '1');
  initSidebar();
  if (!elements['appShell'].classList.contains('sidebar-collapsed')) {
    throw new Error('initSidebar did not restore collapsed class from localStorage');
  }
  if (elements['btnSidebarToggle'].getAttribute('aria-expanded') !== 'false') {
    throw new Error('header toggle aria-expanded not false when collapsed');
  }
  // Toggle open via header button -> persists '0'.
  dispatch(elements['btnSidebarToggle'], 'click');
  if (elements['appShell'].classList.contains('sidebar-collapsed') || localStorage.getItem('dst_monitor_sidebar_collapsed') !== '0') {
    throw new Error('header toggle failed to expand and persist 0');
  }
  // P2 #2: Focus collapse button inside sidebar and click -> collapses, persists '1', transfers focus to header toggle!
  elements['btnSidebarCollapse'].focus();
  dispatch(elements['btnSidebarCollapse'], 'click');
  if (!elements['appShell'].classList.contains('sidebar-collapsed') || localStorage.getItem('dst_monitor_sidebar_collapsed') !== '1') {
    throw new Error('sidebar collapse button failed to collapse and persist 1');
  }
  if (document.activeElement !== elements['btnSidebarToggle']) {
    throw new Error('collapsing via sidebar button did not transfer focus to header toggle');
  }
  // Re-open for layout/filter tests.
  dispatch(elements['btnSidebarToggle'], 'click');

  // 2. Seed diverse 6-run fleet with authoritative backend run_family / is_guardian fields.
  state.runs = [
    {
      run_id: 'r_ow_live', run_key: 'ow_s1_live', experiment: 'overworld-stage_a',
      status: 'running', shard: 'overworld', stage: 'stage_a', run_family: 'ow', is_guardian: false,
      host_type: 'wsl2', git_short_sha: 'abc1234',
      steps: 120000, total_steps: 500000, update: 42, samples_per_second: 1450,
      best_win_rate: 0.785, best_tier_passed: 11, best_tier_total: 14, best_avg_hits: 0.42,
      segment_count: 2, replay_count: 5,
      heartbeat: { eta_sec: 3600, worker_count: 8, gpu_vram_used_mib: 5120, gpu_vram_total_mib: 8192, gpu_util_pct: 94, gpu_temp_c: 71 },
      alerts: [{ code: 'buried_verbs', severity: 'warn', label: 'Buried: CRAFT', detail: 'zero uses' }],
    },
    {
      run_id: 'r_ow_colab', run_key: 'ow_s2_colab_very_long_experiment_identifier_name_v9', experiment: 'overworld-stage_b',
      status: 'finished', shard: 'overworld', stage: 'stage_b', run_family: 'ow', is_guardian: false,
      host_type: 'colab', git_short_sha: 'def5678',
      steps: 500000, total_steps: 500000, update: 120, samples_per_second: 2100,
      best_win_rate: 0.91, best_tier_passed: 15, best_tier_total: 15, best_avg_hits: 0.12,
      segment_count: 1, replay_count: 3, heartbeat: { gpu_name: 'NVIDIA A100' }, alerts: [],
    },
    {
      run_id: 'r_cv_live', run_key: 'ag_mixed_caves_live', experiment: 'caves-full',
      status: 'running', shard: 'caves', stage: 'full', run_family: 'cv', is_guardian: false,
      host_type: 'wsl2', git_short_sha: '1122334',
      steps: 80000, total_steps: 400000, update: 20, samples_per_second: 900,
      best_win_rate: 0.62, best_tier_passed: 12, best_tier_total: 22, best_avg_hits: 1.15,
      segment_count: 1, replay_count: 2, heartbeat: { worker_count: 6 },
      alerts: [{ code: 'stalled', severity: 'error', label: 'Stalled (3m)', detail: 'No heartbeat for 180s' }],
    },
    {
      run_id: 'r_ag_1', run_key: 'experiment_42', experiment: 'caves-full',
      status: 'finished', shard: 'caves', stage: 'full', run_family: 'ag', is_guardian: true,
      host_type: 'mac', steps: 300000, total_steps: 300000, update: 80, segment_count: 1, replay_count: 4, heartbeat: {}, alerts: [],
    },
    {
      run_id: 'r_ag_2', run_key: 'boss_run_r2', experiment: 'ancient-guardian',
      status: 'running', shard: 'caves', stage: 'full', run_family: 'ag', is_guardian: true,
      host_type: 'mac', steps: 50000, total_steps: 300000, update: 12, segment_count: 1, replay_count: 1, heartbeat: {}, alerts: [],
    },
    {
      run_id: 'r_ow_dmg', run_key: 'ow_damage_stage_a_<img src=x onerror=alert(1)>', experiment: 'overworld-stage_a',
      status: 'stalled', shard: 'overworld', stage: 'stage_a', run_family: 'ow', is_guardian: false,
      host_type: 'wsl2', steps: 10000, total_steps: 100000, update: 4, segment_count: 1, replay_count: 0, heartbeat: {}, alerts: [],
    },
  ];
  state.selectedRunId = 'r_ow_live';
  state.overlayIds = new Set(['r_ow_live']);
  state.metricsByRun['r_ow_live'] = [
    { steps: 1000, update: 1, actor_loss: -0.1, critic_loss: 0.4, samples_per_second: 1200, validation: { win_rate: 0.5, avg_hits_taken: 1.0, avg_return: 2.0 } },
  ];
  elements['xAxisSel'].replaceChildren(h('option', { value: 'steps' }, 'Env Steps'));
  elements['xAxisSel'].value = 'steps';
  renderCharts();

  // Preserve scrollTop/scrollLeft across SSE re-renders.
  elements['fleetGrid'].scrollTop = 240;
  elements['fleetGrid'].scrollLeft = 45;
  renderFleet();
  if (elements['fleetGrid'].scrollTop !== 240 || elements['fleetGrid'].scrollLeft !== 45) {
    throw new Error('renderFleet SSE refresh reset scroll position');
  }
  // P2 #1: Single displayed run is always identified in chart toolbar, with hidden notice hidden when visible.
  if (elements['chartDisplayedPill'].textContent !== 'Showing: ow_s1_live') {
    throw new Error('expected single displayed run in toolbar, got ' + elements['chartDisplayedPill'].textContent);
  }
  if (elements['valSummaryPill'].textContent !== 'Best 78.5% · 0.42 hits') {
    throw new Error('expected validation summary for r_ow_live, got ' + elements['valSummaryPill'].textContent);
  }
  if (elements['chartHiddenNotice'].style.display !== 'none' || elements['btnChartResetFilter'].style.display !== 'none') {
    throw new Error('hidden notice should be hidden when selected run is visible');
  }

  // Verify exact filter pill counts (authoritative backend family: experiment_42 is AG; ag_mixed_caves_live is CV!).
  const expectedCounts = { fcAll: '6', fcActive: '3', fcOw: '3', fcCv: '1', fcAg: '2' };
  for (const [id, want] of Object.entries(expectedCounts)) {
    if (elements[id].textContent !== want) {
      throw new Error(`expected ${id}=${want}, got ${elements[id].textContent}`);
    }
  }
  // Verify card telemetry, native button selection control, & XSS text-node safety.
  const firstCard = elements['fleetGrid'].children[0];
  const firstCardText = collectText(firstCard);
  for (const tok of ['ow_s1_live', 'running', 'wsl2', 'overworld/stage_a', 'abc1234', '2 seg', '5 repl', '1450 sps', '78.5%', '11/14 tiers', '0.42 hits', 'W=8', '5120/8192 MiB (94% 71°C)', 'Buried: CRAFT']) {
    if (!firstCardText.includes(tok)) {
      throw new Error('missing telemetry token in sidebar card: ' + tok + ' in ' + firstCardText);
    }
  }
  const selectBtns = findAll(firstCard, n => n.tagName === 'button' && n.attrs['data-control-type'] === 'select');
  const overlayChks = findAll(firstCard, n => n.tagName === 'input' && n.attrs['data-control-type'] === 'overlay');
  if (selectBtns.length !== 1 || selectBtns[0].attrs['type'] !== 'button') {
    throw new Error('run card missing native <button type="button"> for keyboard selection');
  }
  if (overlayChks.length !== 1) throw new Error('run card missing overlay checkbox control');
  const xssCardText = collectText(elements['fleetGrid'].children[5]);
  if (!xssCardText.includes('<img src=x onerror=alert(1)>')) {
    throw new Error('XSS test string was not preserved safely as literal text');
  }

  // P2 #2: Focus preservation across SSE renderFleet() for BOTH select button and overlay checkbox!
  selectBtns[0].focus();
  renderFleet();
  const rebuiltSelect = findAll(elements['fleetGrid'].children[0], n => n.tagName === 'button' && n.attrs['data-control-type'] === 'select')[0];
  if (document.activeElement !== rebuiltSelect || !rebuiltSelect.lastFocusOpts || rebuiltSelect.lastFocusOpts.preventScroll !== true) {
    throw new Error('renderFleet did not restore focus with preventScroll onto rebuilt select button');
  }
  const rebuiltChk0 = findAll(elements['fleetGrid'].children[0], n => n.tagName === 'input' && n.attrs['data-control-type'] === 'overlay')[0];
  rebuiltChk0.focus();
  renderFleet();
  const rebuiltChk1 = findAll(elements['fleetGrid'].children[0], n => n.tagName === 'input' && n.attrs['data-control-type'] === 'overlay')[0];
  if (document.activeElement !== rebuiltChk1 || !rebuiltChk1.lastFocusOpts || rebuiltChk1.lastFocusOpts.preventScroll !== true) {
    throw new Error('renderFleet did not restore focus with preventScroll onto rebuilt overlay checkbox');
  }

  // 3. Test quick filter pills + P3 #4 scroll reset + P2 #1 hidden-selected indicator & Show all runs button.
  const visibleIds = () => elements['fleetGrid'].children.map(c => c.attrs['data-run-id']).filter(Boolean);
  elements['fleetGrid'].scrollTop = 300;
  elements['fleetGrid'].scrollLeft = 60;
  dispatch(elements['fpCv'], 'click');
  if (elements['fleetGrid'].scrollTop !== 0 || elements['fleetGrid'].scrollLeft !== 0) {
    throw new Error('explicit filter click did not reset scroll position');
  }
  if (JSON.stringify(visibleIds()) !== JSON.stringify(['r_cv_live'])) {
    throw new Error('CV filter mismatch: ' + JSON.stringify(visibleIds()));
  }
  // Selected run r_ow_live is now hidden by CV filter -> preserved, identified in toolbar, warning + Show all visible!
  if (state.selectedRunId !== 'r_ow_live' || !state.overlayIds.has('r_ow_live')) {
    throw new Error('filtering dropped selectedRunId or overlayIds');
  }
  if (elements['chartDisplayedPill'].textContent !== 'Showing: ow_s1_live') {
    throw new Error('toolbar lost displayed run identity when filtered out: ' + elements['chartDisplayedPill'].textContent);
  }
  if (!elements['chartHiddenNotice'].textContent.includes('Selected run hidden') || elements['chartHiddenNotice'].style.display === 'none') {
    throw new Error('expected Selected run hidden notice, got: ' + elements['chartHiddenNotice'].textContent);
  }
  if (elements['btnChartResetFilter'].style.display === 'none') {
    throw new Error('expected Show all runs reset button when selected run is hidden');
  }
  // Clicking Show all runs resets filters and clears hidden warning.
  elements['fleetGrid'].scrollTop = 120;
  dispatch(elements['btnChartResetFilter'], 'click');
  if (state.fleetFilter !== 'all' || visibleIds().length !== 6 || elements['chartHiddenNotice'].style.display !== 'none' || elements['fleetGrid'].scrollTop !== 0) {
    throw new Error('Show all runs button did not reset filter, scroll, and hidden notice');
  }

  // Test checkbox click + filter + SSE refresh sequence (overlay hidden while selected stays visible).
  const cvCard = elements['fleetGrid'].children.find(c => c.attrs['data-run-id'] === 'r_cv_live');
  const cvChk = findAll(cvCard, n => n.tagName === 'input' && n.attrs['data-control-type'] === 'overlay')[0];
  dispatch(cvChk, 'click', { target: { checked: true } });
  await new Promise(r => setTimeout(r, 0));
  if (!state.overlayIds.has('r_cv_live') || elements['sidebarOverlayPill'].textContent !== '2 overlaid') {
    throw new Error('checkbox click did not add overlay or update sidebarOverlayPill');
  }
  if (!elements['chartDisplayedPill'].textContent.includes('+1 overlaid')) {
    throw new Error('toolbar did not reflect overlaid run count: ' + elements['chartDisplayedPill'].textContent);
  }
  dispatch(elements['fpOw'], 'click');
  if (JSON.stringify(visibleIds()) !== JSON.stringify(['r_ow_live', 'r_ow_colab', 'r_ow_dmg'])) {
    throw new Error('OW filter mismatch: ' + JSON.stringify(visibleIds()));
  }
  // Selected r_ow_live is visible, overlaid r_cv_live is hidden -> notice flags overlaid hidden, survives SSE refresh!
  renderFleet();
  if (!elements['chartHiddenNotice'].textContent.includes('1 overlaid run hidden') || elements['btnChartResetFilter'].style.display === 'none') {
    throw new Error('expected overlaid-hidden notice after filter + SSE refresh, got: ' + elements['chartHiddenNotice'].textContent);
  }

  // Test AG & Active filter pills.
  dispatch(elements['fpAg'], 'click');
  if (JSON.stringify(visibleIds()) !== JSON.stringify(['r_ag_1', 'r_ag_2'])) {
    throw new Error('AG filter mismatch: ' + JSON.stringify(visibleIds()));
  }
  dispatch(elements['fpActive'], 'click');
  if (JSON.stringify(visibleIds()) !== JSON.stringify(['r_ow_live', 'r_cv_live', 'r_ag_2'])) {
    throw new Error('Active filter mismatch: ' + JSON.stringify(visibleIds()));
  }
  dispatch(elements['fpAll'], 'click');

  // 4. Test search input + scroll reset + clear + empty reset + Escape.
  elements['fleetGrid'].scrollTop = 180;
  dispatch(elements['fleetSearch'], 'input', { target: { value: 'colab' } });
  if (elements['fleetGrid'].scrollTop !== 0 || JSON.stringify(visibleIds()) !== JSON.stringify(['r_ow_colab']) || elements['fcAll'].textContent !== '1') {
    throw new Error('search "colab" did not filter or reset scroll');
  }
  dispatch(elements['fleetSearch'], 'input', { target: { value: 'buried' } });
  if (JSON.stringify(visibleIds()) !== JSON.stringify(['r_ow_live'])) {
    throw new Error('search "buried" alert match failed');
  }
  dispatch(elements['fleetSearch'], 'input', { target: { value: 'abc1234' } });
  if (JSON.stringify(visibleIds()) !== JSON.stringify(['r_ow_live'])) {
    throw new Error('search by git sha failed');
  }
  dispatch(elements['fpAg'], 'click');
  if (visibleIds().length !== 0) throw new Error('expected 0 matches for AG + abc1234');
  const resetBtn = findAll(elements['fleetGrid'], n => n.tagName === 'button')[0];
  if (!resetBtn) throw new Error('missing Reset filters button in empty state');
  dispatch(resetBtn, 'click');
  if (state.fleetFilter !== 'all' || state.fleetSearch !== '' || visibleIds().length !== 6) {
    throw new Error('Reset filters button did not restore full list');
  }
  dispatch(elements['fleetSearch'], 'input', { target: { value: 'mac' } });
  if (visibleIds().length !== 2) throw new Error('search "mac" expected 2 runs');
  dispatch(elements['fleetSearch'], 'keydown', { key: 'Escape' });
  if (state.fleetSearch !== '' || visibleIds().length !== 6) throw new Error('Escape key did not clear search');

  // Keyboard selection via native select button selects run and keeps focus on rebuilt button.
  const ag1Card = elements['fleetGrid'].children.find(c => c.attrs['data-run-id'] === 'r_ag_1');
  const ag1Btn = findAll(ag1Card, n => n.tagName === 'button' && n.attrs['data-control-type'] === 'select')[0];
  ag1Btn.focus();
  dispatch(ag1Btn, 'click');
  await new Promise(r => setTimeout(r, 0));
  if (state.selectedRunId !== 'r_ag_1') throw new Error('native select button click did not select r_ag_1');
  if (!document.activeElement || document.activeElement.attrs['data-run-id'] !== 'r_ag_1' || document.activeElement.attrs['data-control-type'] !== 'select') {
    throw new Error('focus lost after selecting run via native button');
  }

  // 5. Verify uPlot narrow-viewport width, legend title accessibility, rAF resize on toggle, and ResizeObserver.
  state.metricsByRun['r_ow_live'] = [
    { steps: 1000, update: 1, actor_loss: -0.1, critic_loss: 0.4, samples_per_second: 1200, validation: { win_rate: 0.5, avg_hits_taken: 1.0, avg_return: 2.0 } },
    { steps: 2000, update: 2, actor_loss: -0.05, critic_loss: 0.2, samples_per_second: 1400, validation: { win_rate: 0.7, avg_hits_taken: 0.5, avg_return: 4.0 } },
  ];
  state.metricsByRun['r_ow_colab'] = [
    { steps: 1000, update: 1, actor_loss: -0.2, critic_loss: 0.3, samples_per_second: 2000, validation: { win_rate: 0.6, avg_hits_taken: 0.8, avg_return: 3.0 } },
  ];
  state.selectedRunId = 'r_ow_live';
  state.overlayIds = new Set(['r_ow_live', 'r_ow_colab']);
  elements['xAxisSel'].replaceChildren(h('option', { value: 'steps' }, 'Env Steps'));
  elements['xAxisSel'].value = 'steps';
  // P3 #5: Narrow 320px viewport chart interior (248px) must NOT force 260px overflow!
  elements['chartVal'].clientWidth = 248;
  elements['chartLoss'].clientWidth = 248;
  renderCharts();
  const valChart = state.charts['chartVal'];
  if (!valChart || valChart.width !== 244) {
    throw new Error('expected narrow chartVal width=244 (no 260px overflow), got ' + (valChart && valChart.width));
  }
  // Legend rows carry full series label in accessible title attribute!
  const longSeriesRow = valChart.legendRows.find(tr => tr.getAttribute('title') && tr.getAttribute('title').includes('ow_s2_colab_very_long_experiment_identifier_name_v9:val_win%'));
  if (!longSeriesRow) {
    throw new Error('uPlot legend title plugin did not set accessible full title on overlaid series row');
  }
  // Collapse sidebar -> schedules requestAnimationFrame resize (does not resize until rAF runs)!
  elements['chartVal'].clientWidth = 760;
  elements['chartLoss'].clientWidth = 760;
  dispatch(elements['btnSidebarCollapse'], 'click');
  if (valChart.width !== 244 || rafQueue.size !== 1) {
    throw new Error('expected deferred rAF chart resize on sidebar collapse');
  }
  flushRaf();
  if (valChart.width !== 756) {
    throw new Error('rAF chart resize did not update chartVal to 756, got ' + valChart.width);
  }
  // Init layout observers & simulate ResizeObserver firing when sidebar expands back (width=480).
  initLayoutObservers();
  if (cssVars['--header-h'] !== '49px') {
    throw new Error('syncHeaderHeight did not set --header-h: ' + cssVars['--header-h']);
  }
  const mainRo = roCallbacks.find(r => r.target === elements['workspaceMain']);
  if (!mainRo) throw new Error('ResizeObserver not attached to workspaceMain');
  elements['chartVal'].clientWidth = 480;
  mainRo.cb();
  await new Promise(r => setTimeout(r, 90));
  if (valChart.width !== 476) {
    throw new Error('ResizeObserver did not resize chartVal to 476, got ' + valChart.width);
  }
  console.log('OK_SIDEBAR');
})().catch(e => { console.error(e); process.exit(1); });
"""
        proc = subprocess.run(["node", "-e", harness], capture_output=True, text=True, timeout=10, check=False)
        self.assertEqual(proc.returncode, 0, msg=f"Node sidebar SPA test failed: {proc.stderr}\n{proc.stdout}")
        self.assertIn("OK_SIDEBAR", proc.stdout)

    def test_codex_r2_validation_summary_fetch_failure_and_guardian_invariant_spa(self):
        import re as _re

        if not shutil.which("node"):
            self.skipTest("node binary not found; cannot execute SPA behavioral tests")

        html = (Path(__file__).resolve().parent / "static" / "index.html").read_text(encoding="utf-8")
        script = html.split("<script>", 1)[1].rsplit("</script>", 1)[0]
        script_defs = script.rsplit("\nloadInfo();", 1)[0]
        html_ids = _re.findall(r'\bid="([^"]+)"', html)
        select_ids = _re.findall(r'<select\b[^>]*\bid="([^"]+)"', html)
        harness = f"const HTML_IDS = {json.dumps(html_ids)};\nconst SELECT_IDS = new Set({json.dumps(select_ids)});\n" + r"""
const elements = {};
function optionValuesOf(el) {
  const vals = [];
  for (const ch of el.children) {
    if (String(ch.tagName || '').toLowerCase() === 'optgroup') {
      for (const opt of ch.children) {
        if (opt.value !== undefined) vals.push(String(opt.value));
      }
    } else if (ch.value !== undefined) {
      vals.push(String(ch.value));
    }
  }
  return vals;
}
function makeEl(tag, id) {
  const isSelect = String(tag).toLowerCase() === 'select' || (id && SELECT_IDS.has(id));
  let _val = '';
  const _classes = new Set();
  const el = {
    tagName: isSelect ? 'select' : tag, id: id || '', textContent: '', className: '',
    disabled: false, checked: false, clientWidth: 520, offsetHeight: 49, scrollTop: 0, scrollLeft: 0,
    style: {}, dataset: {}, attrs: {}, children: [], listeners: {},
    get value() { return _val; },
    set value(v) {
      const s = v == null ? '' : String(v);
      if (isSelect) {
        const vals = optionValuesOf(this);
        _val = vals.includes(s) ? s : '';
      } else {
        _val = s;
      }
    },
    setAttribute(k, v) {
      const sv = String(v);
      this[k] = sv;
      this.attrs[k] = sv;
    },
    getAttribute(k) { return this.attrs[k]; },
    addEventListener(ev, fn) {
      if (!this.listeners[ev]) this.listeners[ev] = [];
      this.listeners[ev].push(fn);
    },
    appendChild(c) { this.children.push(c); return c; },
    replaceChildren(...cs) {
      this.children = cs;
      if (isSelect) {
        const vals = optionValuesOf(this);
        _val = vals.length ? vals[0] : '';
      }
    },
    contains() { return false; },
    focus() {},
    classList: {
      add(c) { _classes.add(c); },
      remove(c) { _classes.delete(c); },
      contains(c) { return _classes.has(c); },
    },
  };
  if (id) elements[id] = el;
  return el;
}
for (const id of HTML_IDS) {
  makeEl(SELECT_IDS.has(id) ? 'select' : 'div', id);
}
const uplotBuilds = [];
global.uPlot = class {
  constructor(opts, data, el) {
    this.opts = opts;
    this.data = data;
    this.elId = el && el.id;
    this.width = opts.width;
    this.height = opts.height;
    this.destroyed = false;
    uplotBuilds.push(this);
  }
  setSize(sz) { this.width = sz.width; this.height = sz.height; }
  destroy() { this.destroyed = true; }
};
global.document = {
  activeElement: null,
  documentElement: { style: { setProperty() {} } },
  getElementById: (id) => {
    if (!elements[id]) throw new Error('unexpected getElementById: ' + id);
    return elements[id];
  },
  createElement: (tag) => makeEl(tag),
  createTextNode: (t) => ({ text: String(t) }),
  querySelectorAll: () => [],
  querySelector: () => ({ click() {} }),
};
global.window = { addEventListener() {} };
global.EventSource = class { addEventListener() {} };

let fetchHandler = null;
global.fetch = (url, opts) => {
  if (!fetchHandler) throw new Error('unexpected fetch: ' + url);
  return fetchHandler(url, opts);
};
""" + script_defs + r"""
(async () => {
  elements['xAxisSel'].replaceChildren(
    h('option', { value: 'steps' }, 'Env Steps'),
    h('option', { value: 'update' }, 'Update #'),
  );
  elements['xAxisSel'].value = 'steps';

  state.runs = [
    {
      run_id: 'runA', run_key: 'run_alpha', experiment: 'overworld-stage_a',
      status: 'running', shard: 'overworld', stage: 'stage_a', run_family: 'ow', is_guardian: false,
      host_type: 'wsl2', steps: 10000, total_steps: 100000, update: 10,
      best_win_rate: 0.812, best_avg_hits: 0.35, segment_count: 1, replay_count: 0, heartbeat: {}, alerts: [],
    },
    {
      run_id: 'runB', run_key: 'run_beta', experiment: 'caves-full',
      status: 'running', shard: 'caves', stage: 'full', run_family: 'cv', is_guardian: false,
      host_type: 'wsl2', steps: 20000, total_steps: 100000, update: 20,
      best_win_rate: 0.445, best_avg_hits: 2.10, segment_count: 1, replay_count: 0, heartbeat: {}, alerts: [],
    },
    {
      run_id: 'runC', run_key: 'run_gamma', experiment: 'ancient-guardian',
      status: 'finished', shard: 'caves', stage: 'full', run_family: 'ag', is_guardian: true,
      host_type: 'mac', steps: 30000, total_steps: 100000, update: 30,
      best_win_rate: 0.930, best_avg_hits: 0.05, segment_count: 1, replay_count: 0, heartbeat: {}, alerts: [],
    },
    {
      run_id: 'runFail', run_key: 'run_broken', experiment: 'caves-full',
      status: 'failed', shard: 'caves', stage: 'full', run_family: 'cv', is_guardian: false,
      host_type: 'wsl2', steps: 5000, total_steps: 100000, update: 5,
      best_win_rate: 0.123, best_avg_hits: 4.50, segment_count: 1, replay_count: 0, heartbeat: {}, alerts: [],
    },
  ];
  elements['scRunSel'].replaceChildren(...state.runs.map(r => h('option', { value: r.run_id }, r.run_key)));

  const metricsData = {
    runA: [{ steps: 1000, update: 1, critic_loss: 0.5, validation: { win_rate: 0.8, avg_hits_taken: 0.4, avg_return: 4.0 } }],
    runB: [{ steps: 1000, update: 1, critic_loss: 0.9, validation: { win_rate: 0.4, avg_hits_taken: 2.2, avg_return: 1.0 } }],
    runC: [{ steps: 1000, update: 1, critic_loss: 0.2, validation: { win_rate: 0.9, avg_hits_taken: 0.1, avg_return: 5.0 } }],
  };

  const okFetch = async (url) => {
    const mMetrics = url.match(/^\/monitor\/api\/runs\/([^/]+)\/metrics$/);
    if (mMetrics) {
      const id = decodeURIComponent(mMetrics[1]);
      return { ok: true, json: async () => ({ rows: metricsData[id] || [] }) };
    }
    const mDet = url.match(/^\/monitor\/api\/runs\/([^/]+)$/);
    if (mDet) {
      const id = decodeURIComponent(mDet[1]);
      return { ok: true, json: async () => ({ run_key: id, evals: [], segments: [], checkpoint_options: [] }) };
    }
    return { ok: true, json: async () => ({}) };
  };
  fetchHandler = okFetch;

  // --- Regression 1 (P2 #1): Select A, overlay B, uncheck A -> BOTH toolbar AND validation summary switch to B! ---
  await selectRun('runA');
  if (elements['chartDisplayedPill'].textContent !== 'Showing: run_alpha') {
    throw new Error('P2#1 select A toolbar mismatch: ' + elements['chartDisplayedPill'].textContent);
  }
  if (elements['valSummaryPill'].textContent !== 'Best 81.2% · 0.35 hits') {
    throw new Error('P2#1 select A summary mismatch: ' + elements['valSummaryPill'].textContent);
  }

  await toggleOverlay('runB', true);
  if (elements['chartDisplayedPill'].textContent !== 'Showing: run_alpha +1 overlaid') {
    throw new Error('P2#1 overlay B toolbar mismatch: ' + elements['chartDisplayedPill'].textContent);
  }
  if (elements['valSummaryPill'].textContent !== 'Best 81.2% · 0.35 hits') {
    throw new Error('P2#1 overlay B summary mismatch: ' + elements['valSummaryPill'].textContent);
  }

  // Uncheck A while B stays overlaid (selectedRunId is still runA, overlayIds is {runB}).
  await toggleOverlay('runA', false);
  if (elements['chartDisplayedPill'].textContent !== 'Showing: run_beta') {
    throw new Error('P2#1 uncheck A toolbar did not switch to B: ' + elements['chartDisplayedPill'].textContent);
  }
  if (elements['valSummaryPill'].textContent !== 'Best 44.5% · 2.10 hits') {
    throw new Error('P2#1 uncheck A validation summary did not switch to B: ' + elements['valSummaryPill'].textContent);
  }
  if (!String(elements['valSummaryPill'].getAttribute('title') || '').includes('run_beta')) {
    throw new Error('P2#1 valSummaryPill title did not switch to run_beta: ' + elements['valSummaryPill'].getAttribute('title'));
  }
  const latestValChartB = uplotBuilds.filter(u => u.elId === 'chartVal').pop();
  if (!latestValChartB || latestValChartB.data[1][0] !== 40) {
    throw new Error('P2#1 chartVal series did not plot B only');
  }

  // Also overlay C while A remains unchecked -> primary stays B for toolbar, summary, AND series!
  await toggleOverlay('runC', true);
  if (elements['chartDisplayedPill'].textContent !== 'Showing: run_beta +1 overlaid') {
    throw new Error('P2#1 overlay C while A unchecked toolbar mismatch: ' + elements['chartDisplayedPill'].textContent);
  }
  if (elements['valSummaryPill'].textContent !== 'Best 44.5% · 2.10 hits') {
    throw new Error('P2#1 overlay C while A unchecked summary mismatch: ' + elements['valSummaryPill'].textContent);
  }
  // Uncheck B and C -> falls back to selectedRunId (runA) for BOTH toolbar AND summary!
  await toggleOverlay('runB', false);
  await toggleOverlay('runC', false);
  if (elements['chartDisplayedPill'].textContent !== 'Showing: run_alpha') {
    throw new Error('P2#1 uncheck all toolbar fallback mismatch: ' + elements['chartDisplayedPill'].textContent);
  }
  if (elements['valSummaryPill'].textContent !== 'Best 81.2% · 0.35 hits') {
    throw new Error('P2#1 uncheck all summary fallback mismatch: ' + elements['valSummaryPill'].textContent);
  }

  // --- Regression 2 (P2 #2): Failed ensureLoaded() NEVER mislabels old curves and displays explicit error! ---
  const chartValBeforeFail = state.charts['chartVal'];

  // 2a: Deferred fetch for selectRun('runFail') -> toolbar MUST preserve run_alpha while pending AND after rejection!
  let rejectFailFetch = [];
  fetchHandler = (url) => {
    if (url.includes('/runs/runFail')) {
      return new Promise((resolve) => {
        rejectFailFetch.push(() => resolve({ ok: false, status: 503, text: async () => 'metrics backend down' }));
      });
    }
    return okFetch(url);
  };
  const pSelectFail = selectRun('runFail');
  // While fetch is still in-flight: toolbar must NOT prematurely switch to run_broken!
  if (elements['chartDisplayedPill'].textContent !== 'Showing: run_alpha') {
    throw new Error('P2#2 selectRun changed toolbar BEFORE ensureLoaded settled: ' + elements['chartDisplayedPill'].textContent);
  }
  for (const fn of rejectFailFetch) fn();
  await pSelectFail;
  if (elements['chartDisplayedPill'].textContent !== 'Showing: run_alpha') {
    throw new Error('P2#2 failed selectRun mislabeled old curves: ' + elements['chartDisplayedPill'].textContent);
  }
  if (elements['valSummaryPill'].textContent !== 'Best 81.2% · 0.35 hits') {
    throw new Error('P2#2 failed selectRun corrupted valSummaryPill: ' + elements['valSummaryPill'].textContent);
  }
  if (state.charts['chartVal'] !== chartValBeforeFail || chartValBeforeFail.destroyed) {
    throw new Error('P2#2 failed selectRun destroyed or replaced previously plotted curves');
  }
  if (elements['chartErrorNotice'].style.display === 'none' || !elements['chartErrorNotice'].textContent.includes('run_broken')) {
    throw new Error('P2#2 failed selectRun missing explicit load-error notice: ' + elements['chartErrorNotice'].textContent);
  }
  // Changing x-axis or filtering sidebar during error MUST NOT overwrite rendered identity or drop error notice!
  elements['xAxisSel'].value = 'update';
  renderCharts();
  renderFleet();
  if (elements['chartDisplayedPill'].textContent !== 'Showing: run_alpha') {
    throw new Error('P2#2 renderCharts/renderFleet during error mislabeled toolbar: ' + elements['chartDisplayedPill'].textContent);
  }
  if (elements['chartErrorNotice'].style.display === 'none' || !elements['chartErrorNotice'].textContent.includes('run_broken')) {
    throw new Error('P2#2 error notice disappeared after renderCharts/renderFleet');
  }

  // 2b: Reset cleanly to runA, then fail toggleOverlay('runFail', true) -> toolbar stays Showing: run_alpha + error shown!
  fetchHandler = okFetch;
  state.overlayIds = new Set(['runA']);
  await selectRun('runA');
  if (elements['chartErrorNotice'].style.display !== 'none') {
    throw new Error('P2#2 recovery did not clear chartErrorNotice: ' + elements['chartErrorNotice'].textContent);
  }
  fetchHandler = (url) => {
    if (url.includes('/runs/runFail')) {
      return Promise.resolve({ ok: false, status: 500, text: async () => 'db unavailable' });
    }
    return okFetch(url);
  };
  await toggleOverlay('runFail', true);
  if (elements['chartDisplayedPill'].textContent !== 'Showing: run_alpha') {
    throw new Error('P2#2 failed toggleOverlay(true) mislabeled toolbar: ' + elements['chartDisplayedPill'].textContent);
  }
  if (elements['valSummaryPill'].textContent !== 'Best 81.2% · 0.35 hits') {
    throw new Error('P2#2 failed toggleOverlay(true) changed summary: ' + elements['valSummaryPill'].textContent);
  }
  if (elements['chartErrorNotice'].style.display === 'none' || !elements['chartErrorNotice'].textContent.includes('run_broken')) {
    throw new Error('P2#2 failed toggleOverlay(true) missing error notice: ' + elements['chartErrorNotice'].textContent);
  }

  // 2c: Render [runA, runB], then fail unchecking runA (ensureLoaded(runB) rejects) -> toolbar keeps Showing: run_alpha +1 overlaid!
  fetchHandler = okFetch;
  state.overlayIds = new Set(['runA']);
  await selectRun('runA');
  await toggleOverlay('runB', true);
  if (elements['chartDisplayedPill'].textContent !== 'Showing: run_alpha +1 overlaid') {
    throw new Error('P2#2 setup [A, B] failed: ' + elements['chartDisplayedPill'].textContent);
  }
  fetchHandler = (url) => {
    if (url.includes('/runs/runB')) {
      return Promise.resolve({ ok: false, status: 502, text: async () => 'gateway error' });
    }
    return okFetch(url);
  };
  await toggleOverlay('runA', false);
  if (elements['chartDisplayedPill'].textContent !== 'Showing: run_alpha +1 overlaid') {
    throw new Error('P2#2 failed uncheck A mislabeled [A, B] curves: ' + elements['chartDisplayedPill'].textContent);
  }
  if (elements['valSummaryPill'].textContent !== 'Best 81.2% · 0.35 hits') {
    throw new Error('P2#2 failed uncheck A changed summary from A: ' + elements['valSummaryPill'].textContent);
  }
  if (elements['chartErrorNotice'].style.display === 'none' || !elements['chartErrorNotice'].textContent.includes('run_beta')) {
    throw new Error('P2#2 failed uncheck A missing error notice for run_beta: ' + elements['chartErrorNotice'].textContent);
  }

  // 2d: With [runA, runB] rendered and runA primary, failed selectRun('runB') keeps toolbar & summary on run_alpha +1 overlaid!
  state.overlayIds = new Set(['runA', 'runB']);
  await selectRun('runB');
  if (elements['chartDisplayedPill'].textContent !== 'Showing: run_alpha +1 overlaid') {
    throw new Error('P2#2 failed selectRun(B) prematurely flipped primary in toolbar: ' + elements['chartDisplayedPill'].textContent);
  }
  if (elements['valSummaryPill'].textContent !== 'Best 81.2% · 0.35 hits') {
    throw new Error('P2#2 failed selectRun(B) flipped summary: ' + elements['valSummaryPill'].textContent);
  }

  // --- Regression 3 (P2 #3): Frontend getRunFamily strictly enforces is_guardian == (family == 'ag')! ---
  const mixedAgShard = { run_key: 'mixed_ag_shard', shard: 'ag', run_family: 'ag', is_guardian: false };
  if (getRunFamily(mixedAgShard) !== 'cv' || matchesFleetFilter(mixedAgShard, 'ag') || !matchesFleetFilter(mixedAgShard, 'cv')) {
    throw new Error('P2#3 frontend classified is_guardian=false + run_family=ag as AG: ' + getRunFamily(mixedAgShard));
  }
  const mixedOw = { run_key: 'mixed_ow', shard: 'overworld', run_family: 'ag', is_guardian: false };
  if (getRunFamily(mixedOw) !== 'ow' || matchesFleetFilter(mixedOw, 'ag')) {
    throw new Error('P2#3 frontend misclassified is_guardian=false overworld run: ' + getRunFamily(mixedOw));
  }
  const trueAg = { run_key: 'pure_ag', shard: 'caves', run_family: 'cv', is_guardian: true };
  if (getRunFamily(trueAg) !== 'ag' || !matchesFleetFilter(trueAg, 'ag')) {
    throw new Error('P2#3 frontend did not enforce is_guardian=true => ag: ' + getRunFamily(trueAg));
  }
  const nonAgCaves = { run_key: 'mixed_caves_run', shard: 'caves', run_family: 'ag', is_guardian: false };
  if (matchesFleetSearch(nonAgCaves, 'ag')) {
    throw new Error('P2#3 matchesFleetSearch matched raw contradictory run_family=ag when is_guardian=false');
  }

  console.log('OK_CODEX_R2');
})().catch(e => { console.error(e); process.exit(1); });
"""
        proc = subprocess.run(["node", "-e", harness], capture_output=True, text=True, timeout=10, check=False)
        self.assertEqual(proc.returncode, 0, msg=f"Node Codex R2 regression test failed: {proc.stderr}\n{proc.stdout}")
        self.assertIn("OK_CODEX_R2", proc.stdout)

    def test_codex_r3_failed_refresh_snapshot_and_overlapping_overlay_race_spa(self):
        import re as _re

        if not shutil.which("node"):
            self.skipTest("node binary not found; cannot execute SPA behavioral tests")

        html = (Path(__file__).resolve().parent / "static" / "index.html").read_text(encoding="utf-8")
        script = html.split("<script>", 1)[1].rsplit("</script>", 1)[0]
        script_defs = script.rsplit("\nloadInfo();", 1)[0]
        html_ids = _re.findall(r'\bid="([^"]+)"', html)
        select_ids = _re.findall(r'<select\b[^>]*\bid="([^"]+)"', html)
        harness = f"const HTML_IDS = {json.dumps(html_ids)};\nconst SELECT_IDS = new Set({json.dumps(select_ids)});\n" + r"""
const elements = {};
function optionValuesOf(el) {
  const vals = [];
  for (const ch of el.children) {
    if (String(ch.tagName || '').toLowerCase() === 'optgroup') {
      for (const opt of ch.children) {
        if (opt.value !== undefined) vals.push(String(opt.value));
      }
    } else if (ch.value !== undefined) {
      vals.push(String(ch.value));
    }
  }
  return vals;
}
function makeEl(tag, id) {
  const isSelect = String(tag).toLowerCase() === 'select' || (id && SELECT_IDS.has(id));
  let _val = '';
  const _classes = new Set();
  const el = {
    tagName: isSelect ? 'select' : tag, id: id || '', textContent: '', className: '',
    disabled: false, checked: false, clientWidth: 520, offsetHeight: 49, scrollTop: 0, scrollLeft: 0,
    style: {}, dataset: {}, attrs: {}, children: [], listeners: {},
    get value() { return _val; },
    set value(v) {
      const s = v == null ? '' : String(v);
      if (isSelect) {
        const vals = optionValuesOf(this);
        _val = vals.includes(s) ? s : '';
      } else {
        _val = s;
      }
    },
    setAttribute(k, v) {
      const sv = String(v);
      this[k] = sv;
      this.attrs[k] = sv;
    },
    getAttribute(k) { return this.attrs[k]; },
    addEventListener(ev, fn) {
      if (!this.listeners[ev]) this.listeners[ev] = [];
      this.listeners[ev].push(fn);
    },
    appendChild(c) { this.children.push(c); return c; },
    replaceChildren(...cs) {
      this.children = cs;
      if (isSelect) {
        const vals = optionValuesOf(this);
        _val = vals.length ? vals[0] : '';
      }
    },
    contains() { return false; },
    focus() {},
    classList: {
      add(c) { _classes.add(c); },
      remove(c) { _classes.delete(c); },
      contains(c) { return _classes.has(c); },
    },
  };
  if (id) elements[id] = el;
  return el;
}
function dispatch(el, ev, eventObj = {}) {
  const fns = (el.listeners && el.listeners[ev]) || [];
  const evt = Object.assign({ target: el, stopPropagation() {}, preventDefault() {} }, eventObj);
  for (const fn of fns) fn(evt);
}
function findAll(node, pred, out = []) {
  if (!node || typeof node !== 'object') return out;
  if (pred(node)) out.push(node);
  for (const ch of (node.children || [])) findAll(ch, pred, out);
  return out;
}
for (const id of HTML_IDS) {
  makeEl(SELECT_IDS.has(id) ? 'select' : 'div', id);
}
const uplotBuilds = [];
global.uPlot = class {
  constructor(opts, data, el) {
    this.opts = opts;
    this.data = data;
    this.elId = el && el.id;
    this.width = opts.width;
    this.height = opts.height;
    this.destroyed = false;
    uplotBuilds.push(this);
  }
  setSize(sz) { this.width = sz.width; this.height = sz.height; }
  destroy() { this.destroyed = true; }
};
global.document = {
  activeElement: null,
  documentElement: { style: { setProperty() {} } },
  getElementById: (id) => {
    if (!elements[id]) throw new Error('unexpected getElementById: ' + id);
    return elements[id];
  },
  createElement: (tag) => makeEl(tag),
  createTextNode: (t) => ({ text: String(t) }),
  querySelectorAll: () => [],
  querySelector: () => ({ click() {} }),
};
global.window = { addEventListener() {} };
global.EventSource = class { addEventListener() {} };

let fetchHandler = null;
global.fetch = (url, opts) => {
  if (!fetchHandler) throw new Error('unexpected fetch: ' + url);
  return fetchHandler(url, opts);
};
""" + script_defs + r"""
(async () => {
  elements['xAxisSel'].replaceChildren(
    h('option', { value: 'steps' }, 'Env Steps'),
    h('option', { value: 'update' }, 'Update #'),
  );
  elements['xAxisSel'].value = 'steps';
  state.infoLoaded = true;

  const makeRuns = (overrides = {}) => ([
    Object.assign({
      run_id: 'runA', run_key: 'run_alpha', experiment: 'overworld-stage_a',
      status: 'running', shard: 'overworld', stage: 'stage_a', run_family: 'ow', is_guardian: false,
      host_type: 'wsl2', steps: 10000, total_steps: 100000, update: 10,
      best_win_rate: 0.812, best_avg_hits: 0.35, segment_count: 1, replay_count: 0, heartbeat: {}, alerts: [],
    }, overrides.runA || {}),
    Object.assign({
      run_id: 'runB', run_key: 'run_beta', experiment: 'caves-full',
      status: 'running', shard: 'caves', stage: 'full', run_family: 'cv', is_guardian: false,
      host_type: 'wsl2', steps: 20000, total_steps: 100000, update: 20,
      best_win_rate: 0.445, best_avg_hits: 2.10, segment_count: 1, replay_count: 0, heartbeat: {}, alerts: [],
    }, overrides.runB || {}),
    Object.assign({
      run_id: 'runC', run_key: 'run_gamma', experiment: 'ancient-guardian',
      status: 'finished', shard: 'caves', stage: 'full', run_family: 'ag', is_guardian: true,
      host_type: 'mac', steps: 30000, total_steps: 100000, update: 30,
      best_win_rate: 0.930, best_avg_hits: 0.05, segment_count: 1, replay_count: 0, heartbeat: {}, alerts: [],
    }, overrides.runC || {}),
  ]);

  const baseMetrics = {
    runA: [{ steps: 1000, update: 1, critic_loss: 0.5, validation: { win_rate: 0.80, avg_hits_taken: 0.4, avg_return: 4.0 } }],
    runB: [{ steps: 1000, update: 1, critic_loss: 0.9, validation: { win_rate: 0.40, avg_hits_taken: 2.2, avg_return: 1.0 } }],
    runC: [{ steps: 1000, update: 1, critic_loss: 0.2, validation: { win_rate: 0.90, avg_hits_taken: 0.1, avg_return: 5.0 } }],
  };

  function makeRouter(cfg = {}) {
    const runsFn = cfg.runs || (() => makeRuns());
    const metricsMap = cfg.metrics || baseMetrics;
    const failIds = new Set(cfg.failIds || []);
    const deferred = cfg.deferred || {};
    return (url) => {
      if (url === '/monitor/api/runs') {
        return Promise.resolve({ ok: true, json: async () => ({ runs: runsFn() }) });
      }
      if (url === '/monitor/api/models') {
        return Promise.resolve({ ok: true, json: async () => ({ models: [] }) });
      }
      const mMetrics = url.match(/^\/monitor\/api\/runs\/([^/]+)\/metrics$/);
      if (mMetrics) {
        const id = decodeURIComponent(mMetrics[1]);
        const respond = () => {
          if (failIds.has(id)) {
            return { ok: false, status: 500, text: async () => `metrics failure for ${id}` };
          }
          return { ok: true, json: async () => ({ rows: metricsMap[id] || [] }) };
        };
        if (deferred[id]) {
          return new Promise(resolve => { deferred[id].push(() => resolve(respond())); });
        }
        return Promise.resolve(respond());
      }
      const mDet = url.match(/^\/monitor\/api\/runs\/([^/]+)$/);
      if (mDet) {
        const id = decodeURIComponent(mDet[1]);
        const respond = () => {
          if (failIds.has(id)) {
            return { ok: false, status: 500, text: async () => `detail failure for ${id}` };
          }
          return { ok: true, json: async () => ({ run_key: id, evals: [], segments: [{ start_step: 1000, start_update: 1, git_sha: 'abc1234' }], checkpoint_options: [] }) };
        };
        if (deferred[id]) {
          return new Promise(resolve => { deferred[id].push(() => resolve(respond())); });
        }
        return Promise.resolve(respond());
      }
      return Promise.resolve({ ok: true, json: async () => ({}) });
    };
  }

  function chartWinSeries(chart) {
    if (!chart || !chart.opts || !chart.data) return [];
    const out = [];
    for (let i = 1; i < chart.opts.series.length; i++) {
      const lbl = chart.opts.series[i].label || '';
      if (lbl.endsWith('val_win%')) {
        out.push({ label: lbl, values: chart.data[i].map(v => (v == null ? null : Math.round(v * 100) / 100)) });
      }
    }
    return out;
  }

  function checkedRunIdsInDom() {
    return findAll(elements['fleetGrid'], n => n.tagName === 'input' && n.attrs['data-control-type'] === 'overlay' && n.checked)
      .map(n => n.attrs['data-run-id']);
  }

  // =========================================================================
  // Codex R3 P2 #1: Failed SSE refresh MUST NOT alter rendered curves,
  //                 #chartDisplayedPill, #valSummaryPill, or committed metrics!
  // =========================================================================
  state.runs = makeRuns();
  elements['scRunSel'].replaceChildren(...state.runs.map(r => h('option', { value: r.run_id }, r.run_key)));
  fetchHandler = makeRouter();
  await selectRun('runA');
  await toggleOverlay('runB', true);

  if (elements['chartDisplayedPill'].textContent !== 'Showing: run_alpha +1 overlaid') {
    throw new Error('R3 P2#1 setup toolbar mismatch: ' + elements['chartDisplayedPill'].textContent);
  }
  if (elements['valSummaryPill'].textContent !== 'Best 81.2% · 0.35 hits') {
    throw new Error('R3 P2#1 setup summary mismatch: ' + elements['valSummaryPill'].textContent);
  }
  const initWins = chartWinSeries(state.charts['chartVal']);
  if (JSON.stringify(initWins) !== JSON.stringify([
    { label: 'run_alpha:val_win%', values: [80] },
    { label: 'run_beta:val_win%', values: [40] },
  ])) {
    throw new Error('R3 P2#1 setup chartVal mismatch: ' + JSON.stringify(initWins));
  }
  const chartValBeforeFailedRefresh = state.charts['chartVal'];

  // Simulate SSE refresh where /monitor/api/runs updates runA best_win_rate 81.2% -> 99.9%,
  // runA metrics fetch FAILS, and runB metrics fetch returns EMPTY []!
  fetchHandler = makeRouter({
    runs: () => makeRuns({
      runA: { best_win_rate: 0.999, best_avg_hits: 0.01 },
      runB: { best_win_rate: 0.555, best_avg_hits: 1.11 },
    }),
    metrics: { runA: [], runB: [] },
    failIds: ['runA'],
  });
  await refreshAll();

  if (elements['chartDisplayedPill'].textContent !== 'Showing: run_alpha +1 overlaid') {
    throw new Error('R3 P2#1 failed SSE refresh altered #chartDisplayedPill: ' + elements['chartDisplayedPill'].textContent);
  }
  if (elements['valSummaryPill'].textContent !== 'Best 81.2% · 0.35 hits') {
    throw new Error('R3 P2#1 failed SSE refresh altered #valSummaryPill from 81.2%: ' + elements['valSummaryPill'].textContent);
  }
  if (state.charts['chartVal'] !== chartValBeforeFailedRefresh || chartValBeforeFailedRefresh.destroyed) {
    throw new Error('R3 P2#1 failed SSE refresh destroyed previously plotted chartVal');
  }
  if (!Array.isArray(state.metricsByRun['runB']) || state.metricsByRun['runB'].length !== 1 || state.metricsByRun['runB'][0].critic_loss !== 0.9) {
    throw new Error('R3 P2#1 failed SSE refresh mutated state.metricsByRun[runB]: ' + JSON.stringify(state.metricsByRun['runB']));
  }
  if (elements['chartErrorNotice'].style.display === 'none' || !elements['chartErrorNotice'].textContent.includes('run_alpha')) {
    throw new Error('R3 P2#1 failed SSE refresh did not show #chartErrorNotice: ' + elements['chartErrorNotice'].textContent);
  }

  // Triggering xAxisSel change, showSegMarkers change, preserveRendered, bare renderCharts,
  // and renderFleet during failed state MUST keep 81.2% summary AND B's original curves intact!
  elements['xAxisSel'].value = 'update';
  dispatch(elements['xAxisSel'], 'change');
  dispatch(elements['showSegMarkers'], 'change');
  renderCharts({ preserveRendered: true });
  renderCharts();
  renderFleet();

  if (elements['valSummaryPill'].textContent !== 'Best 81.2% · 0.35 hits') {
    throw new Error('R3 P2#1 re-render during error leaked 99.9% summary: ' + elements['valSummaryPill'].textContent);
  }
  if (elements['chartDisplayedPill'].textContent !== 'Showing: run_alpha +1 overlaid') {
    throw new Error('R3 P2#1 re-render during error altered toolbar: ' + elements['chartDisplayedPill'].textContent);
  }
  const postFailWins = chartWinSeries(state.charts['chartVal']);
  if (JSON.stringify(postFailWins) !== JSON.stringify([
    { label: 'run_alpha:val_win%', values: [80] },
    { label: 'run_beta:val_win%', values: [40] },
  ])) {
    throw new Error('R3 P2#1 re-render during error dropped or altered B curves: ' + JSON.stringify(postFailWins));
  }
  if (elements['chartErrorNotice'].style.display === 'none' || !elements['chartErrorNotice'].textContent.includes('run_alpha')) {
    throw new Error('R3 P2#1 re-render during error cleared #chartErrorNotice');
  }

  // Subsequent healthy SSE refresh updates curves & summary cleanly AND clears #chartErrorNotice!
  elements['xAxisSel'].value = 'steps';
  fetchHandler = makeRouter({
    runs: () => makeRuns({
      runA: { best_win_rate: 0.999, best_avg_hits: 0.01 },
      runB: { best_win_rate: 0.555, best_avg_hits: 1.11 },
    }),
    metrics: {
      runA: [{ steps: 2000, update: 2, critic_loss: 0.1, validation: { win_rate: 0.99, avg_hits_taken: 0.02, avg_return: 6.0 } }],
      runB: [{ steps: 2000, update: 2, critic_loss: 0.3, validation: { win_rate: 0.55, avg_hits_taken: 1.10, avg_return: 2.5 } }],
    },
  });
  await refreshAll();

  if (elements['valSummaryPill'].textContent !== 'Best 99.9% · 0.01 hits') {
    throw new Error('R3 P2#1 healthy SSE refresh did not update #valSummaryPill: ' + elements['valSummaryPill'].textContent);
  }
  if (elements['chartDisplayedPill'].textContent !== 'Showing: run_alpha +1 overlaid') {
    throw new Error('R3 P2#1 healthy SSE refresh toolbar mismatch: ' + elements['chartDisplayedPill'].textContent);
  }
  const recoveredWins = chartWinSeries(state.charts['chartVal']);
  if (JSON.stringify(recoveredWins) !== JSON.stringify([
    { label: 'run_alpha:val_win%', values: [99] },
    { label: 'run_beta:val_win%', values: [55] },
  ])) {
    throw new Error('R3 P2#1 healthy SSE refresh did not update curves: ' + JSON.stringify(recoveredWins));
  }
  if (elements['chartErrorNotice'].style.display !== 'none' || elements['chartErrorNotice'].textContent !== '') {
    throw new Error('R3 P2#1 healthy SSE refresh did not clear #chartErrorNotice: ' + elements['chartErrorNotice'].textContent);
  }

  // =========================================================================
  // Codex R3 P2 #2: Overlapping selection + overlay race (BOTH orderings:
  //                 B resolves before C, AND C resolves before B)!
  // =========================================================================
  for (const order of ['B_before_C', 'C_before_B']) {
    state.runs = makeRuns();
    state.selectedRunId = null;
    state.overlayIds = new Set();
    state.committedChartSnapshot = null;
    state.renderedChartRunIds = [];
    state.metricsByRun = {};
    state.detailByRun = {};
    state.chartLoadError = null;
    state.inFlightRunFetch = {};

    fetchHandler = makeRouter();
    await selectRun('runA');

    const deferB = [];
    const deferC = [];
    fetchHandler = makeRouter({ deferred: { runB: deferB, runC: deferC } });

    const pB = toggleOverlay('runB', true);
    await new Promise(r => setTimeout(r, 0));
    if (deferB.length < 2) {
      throw new Error(`R3 P2#2 (${order}) expected runB fetch pair to be in-flight, got ${deferB.length}`);
    }

    // While runB's fetch is still pending, select runC!
    const pC = selectRun('runC');
    await new Promise(r => setTimeout(r, 0));
    if (deferC.length < 2) {
      throw new Error(`R3 P2#2 (${order}) expected runC fetch pair to be in-flight, got ${deferC.length}`);
    }
    // runB's in-flight fetch was coalesced rather than duplicated or orphaned.
    if (deferB.length !== 2) {
      throw new Error(`R3 P2#2 (${order}) expected coalesced single fetch pair for runB, got ${deferB.length}`);
    }
    // While both are pending, committed view stays cleanly on run_alpha with no premature error.
    if (elements['chartDisplayedPill'].textContent !== 'Showing: run_alpha') {
      throw new Error(`R3 P2#2 (${order}) toolbar mutated before pending fetches settled: ` + elements['chartDisplayedPill'].textContent);
    }

    const flush = (arr) => { const fns = arr.splice(0, arr.length); for (const fn of fns) fn(); };
    if (order === 'B_before_C') {
      flush(deferB);
      await new Promise(r => setTimeout(r, 0));
      if (elements['chartErrorNotice'].textContent.includes('Metrics not yet loaded')) {
        throw new Error('R3 P2#2 (B_before_C) emitted stale Metrics not yet loaded notice mid-flight');
      }
      flush(deferC);
    } else {
      flush(deferC);
      await new Promise(r => setTimeout(r, 0));
      if (elements['chartErrorNotice'].textContent.includes('Metrics not yet loaded')) {
        throw new Error('R3 P2#2 (C_before_B) emitted stale Metrics not yet loaded notice when C settled before B');
      }
      flush(deferB);
    }

    await Promise.all([pB, pC]);

    // All three A, B, C remain checked (both state and DOM)!
    for (const id of ['runA', 'runB', 'runC']) {
      if (!state.overlayIds.has(id)) {
        throw new Error(`R3 P2#2 (${order}) dropped ${id} from state.overlayIds`);
      }
    }
    const domChecked = new Set(checkedRunIdsInDom());
    for (const id of ['runA', 'runB', 'runC']) {
      if (!domChecked.has(id)) {
        throw new Error(`R3 P2#2 (${order}) checkbox for ${id} not checked in DOM`);
      }
    }
    // ALL THREE [C, A, B] are plotted in exact order with C primary and ZERO error notice!
    if (JSON.stringify(state.committedChartSnapshot.runIds) !== JSON.stringify(['runC', 'runA', 'runB'])) {
      throw new Error(`R3 P2#2 (${order}) snapshot runIds mismatch: ` + JSON.stringify(state.committedChartSnapshot.runIds));
    }
    const finalWins = chartWinSeries(state.charts['chartVal']);
    if (JSON.stringify(finalWins) !== JSON.stringify([
      { label: 'run_gamma:val_win%', values: [90] },
      { label: 'run_alpha:val_win%', values: [80] },
      { label: 'run_beta:val_win%', values: [40] },
    ])) {
      throw new Error(`R3 P2#2 (${order}) chartVal did not plot [C, A, B]: ` + JSON.stringify(finalWins));
    }
    if (elements['chartDisplayedPill'].textContent !== 'Showing: run_gamma +2 overlaid') {
      throw new Error(`R3 P2#2 (${order}) toolbar mismatch: ` + elements['chartDisplayedPill'].textContent);
    }
    if (elements['valSummaryPill'].textContent !== 'Best 93.0% · 0.05 hits') {
      throw new Error(`R3 P2#2 (${order}) summary did not switch to primary C: ` + elements['valSummaryPill'].textContent);
    }
    if (elements['chartErrorNotice'].style.display !== 'none' || elements['chartErrorNotice'].textContent !== '') {
      throw new Error(`R3 P2#2 (${order}) stale error notice persisted: ` + elements['chartErrorNotice'].textContent);
    }
  }

  // P2 #2 (b): Select A -> check B (fails) -> select C while B still checked & failing -> uncheck B -> recheck B after recovery.
  state.runs = makeRuns();
  state.selectedRunId = null;
  state.overlayIds = new Set();
  state.committedChartSnapshot = null;
  state.metricsByRun = {};
  state.detailByRun = {};
  state.chartLoadError = null;
  fetchHandler = makeRouter();
  await selectRun('runA');

  fetchHandler = makeRouter({ failIds: ['runB'] });
  await toggleOverlay('runB', true);
  if (elements['chartErrorNotice'].style.display === 'none' || !elements['chartErrorNotice'].textContent.includes('run_beta')) {
    throw new Error('R3 P2#2(b) failed B overlay did not surface error for run_beta');
  }
  await selectRun('runC');
  // B is still checked and failing -> chart keeps committed [A] and surfaces error for run_beta, while C's scorecard succeeds.
  if (elements['chartDisplayedPill'].textContent !== 'Showing: run_alpha') {
    throw new Error('R3 P2#2(b) select C with failing checked B corrupted toolbar: ' + elements['chartDisplayedPill'].textContent);
  }
  if (elements['chartErrorNotice'].style.display === 'none' || !elements['chartErrorNotice'].textContent.includes('run_beta')) {
    throw new Error('R3 P2#2(b) select C with failing checked B hid error notice');
  }
  // Uncheck failing B -> [C, A] commits cleanly with zero error!
  await toggleOverlay('runB', false);
  if (JSON.stringify(state.committedChartSnapshot.runIds) !== JSON.stringify(['runC', 'runA'])) {
    throw new Error('R3 P2#2(b) unchecking failing B did not commit [C, A]: ' + JSON.stringify(state.committedChartSnapshot.runIds));
  }
  if (elements['chartErrorNotice'].style.display !== 'none' || elements['chartErrorNotice'].textContent !== '') {
    throw new Error('R3 P2#2(b) unchecking failing B did not clear error notice');
  }
  // Backend recovers for B -> recheck B -> [C, A, B] commits cleanly!
  fetchHandler = makeRouter();
  await toggleOverlay('runB', true);
  if (JSON.stringify(state.committedChartSnapshot.runIds) !== JSON.stringify(['runC', 'runA', 'runB'])) {
    throw new Error('R3 P2#2(b) rechecking recovered B did not commit [C, A, B]: ' + JSON.stringify(state.committedChartSnapshot.runIds));
  }
  if (elements['chartErrorNotice'].style.display !== 'none') {
    throw new Error('R3 P2#2(b) rechecking recovered B left error notice visible');
  }

  // P2 #2 (c): Rapidly switching A -> B -> C where A resolves LAST -> stale A ignored, final state is C!
  state.runs = makeRuns();
  state.selectedRunId = null;
  state.overlayIds = new Set();
  state.committedChartSnapshot = null;
  state.metricsByRun = {};
  state.detailByRun = {};
  state.chartLoadError = null;
  const deferA = [];
  fetchHandler = makeRouter({ deferred: { runA: deferA } });
  const pRapidA = selectRun('runA');
  await new Promise(r => setTimeout(r, 0));
  state.overlayIds.delete('runA');
  const pRapidB = selectRun('runB');
  await pRapidB;
  state.overlayIds.delete('runB');
  const pRapidC = selectRun('runC');
  await pRapidC;
  // Now stale runA resolves LAST!
  for (const fn of deferA.splice(0, deferA.length)) fn();
  await pRapidA;

  if (JSON.stringify(state.committedChartSnapshot.runIds) !== JSON.stringify(['runC'])) {
    throw new Error('R3 P2#2(c) stale runA overwrote final runC snapshot: ' + JSON.stringify(state.committedChartSnapshot.runIds));
  }
  if (elements['chartDisplayedPill'].textContent !== 'Showing: run_gamma') {
    throw new Error('R3 P2#2(c) stale runA overwrote toolbar: ' + elements['chartDisplayedPill'].textContent);
  }
  if (elements['valSummaryPill'].textContent !== 'Best 93.0% · 0.05 hits') {
    throw new Error('R3 P2#2(c) stale runA overwrote summary: ' + elements['valSummaryPill'].textContent);
  }
  if (elements['chartErrorNotice'].style.display !== 'none') {
    throw new Error('R3 P2#2(c) rapid switch left error notice visible');
  }

  console.log('OK_CODEX_R3');
})().catch(e => { console.error(e); process.exit(1); });
"""
        proc = subprocess.run(["node", "-e", harness], capture_output=True, text=True, timeout=10, check=False)
        self.assertEqual(proc.returncode, 0, msg=f"Node Codex R3 regression test failed: {proc.stderr}\n{proc.stdout}")
        self.assertIn("OK_CODEX_R3", proc.stdout)

    def test_codex_r4_scorecard_metrics_stale_selection_and_runs_failure_spa(self):
        import re as _re

        if not shutil.which("node"):
            self.skipTest("node binary not found; cannot execute SPA behavioral tests")

        html = (Path(__file__).resolve().parent / "static" / "index.html").read_text(encoding="utf-8")
        script = html.split("<script>", 1)[1].rsplit("</script>", 1)[0]
        script_defs = script.rsplit("\nloadInfo();", 1)[0]
        html_ids = _re.findall(r'\bid="([^"]+)"', html)
        select_ids = _re.findall(r'<select\b[^>]*\bid="([^"]+)"', html)
        harness = f"const HTML_IDS = {json.dumps(html_ids)};\nconst SELECT_IDS = new Set({json.dumps(select_ids)});\n" + r"""
const unhandledRejections = [];
process.on('unhandledRejection', (err) => {
  unhandledRejections.push(err);
});
const elements = {};
function optionValuesOf(el) {
  const vals = [];
  for (const ch of el.children) {
    if (String(ch.tagName || '').toLowerCase() === 'optgroup') {
      for (const opt of ch.children) {
        if (opt.value !== undefined) vals.push(String(opt.value));
      }
    } else if (ch.value !== undefined) {
      vals.push(String(ch.value));
    }
  }
  return vals;
}
function makeEl(tag, id) {
  const isSelect = String(tag).toLowerCase() === 'select' || (id && SELECT_IDS.has(id));
  let _val = '';
  const _classes = new Set();
  const el = {
    tagName: isSelect ? 'select' : tag, id: id || '', textContent: '', className: '',
    disabled: false, checked: false, clientWidth: 520, offsetHeight: 49, scrollTop: 0, scrollLeft: 0,
    style: {}, dataset: {}, attrs: {}, children: [], listeners: {},
    get value() { return _val; },
    set value(v) {
      const s = v == null ? '' : String(v);
      if (isSelect) {
        const vals = optionValuesOf(this);
        _val = vals.includes(s) ? s : '';
      } else {
        _val = s;
      }
    },
    setAttribute(k, v) {
      const sv = String(v);
      this[k] = sv;
      this.attrs[k] = sv;
    },
    getAttribute(k) { return this.attrs[k]; },
    addEventListener(ev, fn) {
      if (!this.listeners[ev]) this.listeners[ev] = [];
      this.listeners[ev].push(fn);
    },
    appendChild(c) { this.children.push(c); return c; },
    replaceChildren(...cs) {
      this.children = cs;
      if (isSelect) {
        const vals = optionValuesOf(this);
        _val = vals.length ? vals[0] : '';
      }
    },
    contains() { return false; },
    focus() {},
    classList: {
      add(c) { _classes.add(c); },
      remove(c) { _classes.delete(c); },
      contains(c) { return _classes.has(c); },
    },
  };
  if (id) elements[id] = el;
  return el;
}
function collectText(node) {
  if (!node) return '';
  if (typeof node.text === 'string') return node.text;
  return (node.children || []).map(collectText).join('');
}
for (const id of HTML_IDS) {
  makeEl(SELECT_IDS.has(id) ? 'select' : 'div', id);
}
const uplotBuilds = [];
global.uPlot = class {
  constructor(opts, data, el) {
    this.opts = opts;
    this.data = data;
    this.elId = el && el.id;
    this.width = opts.width;
    this.height = opts.height;
    this.destroyed = false;
    uplotBuilds.push(this);
  }
  setSize(sz) { this.width = sz.width; this.height = sz.height; }
  destroy() { this.destroyed = true; }
};
global.document = {
  activeElement: null,
  documentElement: { style: { setProperty() {} } },
  getElementById: (id) => {
    if (!elements[id]) throw new Error('unexpected getElementById: ' + id);
    return elements[id];
  },
  createElement: (tag) => makeEl(tag),
  createTextNode: (t) => ({ text: String(t) }),
  querySelectorAll: () => [],
  querySelector: () => ({ click() {} }),
};
global.window = { addEventListener() {} };
global.EventSource = class { addEventListener() {} };

let fetchHandler = null;
global.fetch = (url, opts) => {
  if (!fetchHandler) throw new Error('unexpected fetch: ' + url);
  return fetchHandler(url, opts);
};
""" + script_defs + r"""
(async () => {
  elements['xAxisSel'].replaceChildren(
    h('option', { value: 'steps' }, 'Env Steps'),
    h('option', { value: 'update' }, 'Update #'),
  );
  elements['xAxisSel'].value = 'steps';
  state.infoLoaded = true;

  const makeRuns = (overrides = {}) => ([
    Object.assign({
      run_id: 'runA', run_key: 'run_alpha', experiment: 'overworld-stage_a',
      status: 'running', shard: 'overworld', stage: 'stage_a', run_family: 'ow', is_guardian: false,
      host_type: 'wsl2', steps: 10000, total_steps: 100000, update: 10,
      best_win_rate: 0.812, best_avg_hits: 0.35, segment_count: 1, replay_count: 0, heartbeat: {}, alerts: [],
    }, overrides.runA || {}),
    Object.assign({
      run_id: 'runB', run_key: 'run_beta', experiment: 'caves-full',
      status: 'running', shard: 'caves', stage: 'full', run_family: 'cv', is_guardian: false,
      host_type: 'wsl2', steps: 20000, total_steps: 100000, update: 20,
      best_win_rate: 0.445, best_avg_hits: 2.10, segment_count: 1, replay_count: 0, heartbeat: {}, alerts: [],
    }, overrides.runB || {}),
    Object.assign({
      run_id: 'runC', run_key: 'run_gamma', experiment: 'ancient-guardian',
      status: 'finished', shard: 'caves', stage: 'full', run_family: 'ag', is_guardian: true,
      host_type: 'mac', steps: 30000, total_steps: 100000, update: 30,
      best_win_rate: 0.930, best_avg_hits: 0.05, segment_count: 1, replay_count: 0, heartbeat: {}, alerts: [],
    }, overrides.runC || {}),
  ]);

  const evalReportC = {
    overall: { win_rate: 0.80, avg_hits_taken: 0.25, avg_return: 4.5 },
    standoff: { passed: 32, total: 32 },
    verb_census: [{ verb: 'ATTACK', pct: 42.0, buried: false, spammed: false }],
    tiers: {
      ow_s1_tallbird: {
        win_rate: 0.80, target_win_rate: 0.75,
        avg_hits_taken: 0.25, target_avg_hits: 1.0,
        avg_dmg_taken: 5.0, avg_return: 4.5, passed: true,
      },
    },
  };

  const baseMetrics = {
    runA: [{
      steps: 1000, update: 1, critic_loss: 0.5,
      validation: { win_rate: 0.80, avg_hits_taken: 0.4, avg_return: 4.0 },
      scenario_weights: { ow_s1_tallbird: 1.25 },
      ema: { ow_s1_tallbird: { win: 0.82 } },
    }],
    runB: [{
      steps: 1000, update: 1, critic_loss: 0.9,
      validation: { win_rate: 0.40, avg_hits_taken: 2.2, avg_return: 1.0 },
    }],
    runC: [{
      steps: 1000, update: 1, critic_loss: 0.2,
      validation: { win_rate: 0.80, avg_hits_taken: 0.25, avg_return: 4.5 },
      scenario_weights: { ow_s1_tallbird: 2.50 },
      ema: { ow_s1_tallbird: { win: 0.75 } },
    }],
  };

  const baseDetails = {
    runA: {
      run_key: 'run_alpha',
      evals: [{ step: 1000, update: 1, report_digest: 'da1', overall: { win_rate: 0.80 }, checkpoint_relpath: 'checkpoints/a-1000.pt' }],
      segments: [{ start_step: 1000, start_update: 1, git_sha: 'aaa1111' }],
      checkpoint_options: [{ value: 'best.pt', label: 'best.pt' }],
    },
    runB: {
      run_key: 'run_beta',
      evals: [],
      segments: [],
      checkpoint_options: [],
    },
    runC: {
      run_key: 'run_gamma',
      evals: [{ step: 1000, update: 1, report_digest: 'dc1', overall: { win_rate: 0.80 }, checkpoint_relpath: 'checkpoints/c-1000.pt' }],
      segments: [{ start_step: 1000, start_update: 1, git_sha: 'ccc3333' }],
      checkpoint_options: [{ value: 'best.pt', label: 'best.pt' }],
    },
  };

  function makeRouter(cfg = {}) {
    const runsFn = cfg.runs || (() => makeRuns());
    const runsFail = cfg.runsFail || null;
    const metricsMap = cfg.metrics || baseMetrics;
    const detailsMap = cfg.details || baseDetails;
    const failIds = new Set(cfg.failIds || []);
    const deferred = cfg.deferred || {};
    return (url) => {
      if (url === '/monitor/api/runs') {
        if (runsFail) {
          return Promise.resolve({ ok: false, status: runsFail.status || 503, text: async () => runsFail.text || 'offline' });
        }
        return Promise.resolve({ ok: true, json: async () => ({ runs: runsFn() }) });
      }
      if (url === '/monitor/api/models') {
        return Promise.resolve({ ok: true, json: async () => ({ models: [] }) });
      }
      const mEval = url.match(/^\/monitor\/api\/runs\/([^/]+)\/evals\/([^/]+)$/);
      if (mEval) {
        return Promise.resolve({ ok: true, json: async () => evalReportC });
      }
      const mMetrics = url.match(/^\/monitor\/api\/runs\/([^/]+)\/metrics$/);
      if (mMetrics) {
        const id = decodeURIComponent(mMetrics[1]);
        const respond = () => {
          if (failIds.has(id)) {
            return { ok: false, status: 500, text: async () => `metrics failure for ${id}` };
          }
          return { ok: true, json: async () => ({ rows: metricsMap[id] || [] }) };
        };
        if (deferred[id]) {
          return new Promise(resolve => { deferred[id].push(() => resolve(respond())); });
        }
        return Promise.resolve(respond());
      }
      const mDet = url.match(/^\/monitor\/api\/runs\/([^/]+)$/);
      if (mDet) {
        const id = decodeURIComponent(mDet[1]);
        const respond = () => {
          if (failIds.has(id)) {
            return { ok: false, status: 500, text: async () => `detail failure for ${id}` };
          }
          return { ok: true, json: async () => (detailsMap[id] || { run_key: id, evals: [], segments: [], checkpoint_options: [] }) };
        };
        if (deferred[id]) {
          return new Promise(resolve => { deferred[id].push(() => resolve(respond())); });
        }
        return Promise.resolve(respond());
      }
      return Promise.resolve({ ok: true, json: async () => ({}) });
    };
  }

  function chartWinSeries(chart) {
    if (!chart || !chart.opts || !chart.data) return [];
    const out = [];
    for (let i = 1; i < chart.opts.series.length; i++) {
      const lbl = chart.opts.series[i].label || '';
      if (lbl.endsWith('val_win%')) {
        out.push({ label: lbl, values: chart.data[i].map(v => (v == null ? null : Math.round(v * 100) / 100)) });
      }
    }
    return out;
  }

  function resetHarnessState() {
    state.runs = makeRuns();
    state.selectedRunId = null;
    state.overlayIds = new Set();
    state.committedChartSnapshot = null;
    state.renderedChartRunIds = [];
    state.metricsByRun = {};
    state.detailByRun = {};
    state.evalCache = {};
    state.chartLoadError = null;
    state.runsListError = null;
    state.inFlightRunFetch = {};
    state.inFlightEval = {};
    state.runFetchSeq = {};
    state.runMetricsCommitSeq = {};
    state.runDetailCommitSeq = {};
    state.scSelectedRun = null;
    state.scSelectedStep = null;
    elements['scRunSel'].replaceChildren(...state.runs.map(r => h('option', { value: r.run_id }, r.run_key)));
  }

  // =========================================================================
  // Codex R4 P2 #1: Overlay runB fails while selectRun('runC') succeeds with
  //                 populated evals + metrics -> Scorecard shows matched PFSP
  //                 & EMA immediately AND after unchecking runB, while chart
  //                 snapshot stays preserved during error and recovers!
  // =========================================================================
  resetHarnessState();
  fetchHandler = makeRouter();
  await selectRun('runA');

  // Check failing overlay runB, then select runC (which succeeds with evals + PFSP/EMA metrics).
  fetchHandler = makeRouter({ failIds: ['runB'] });
  await toggleOverlay('runB', true);
  await selectRun('runC');

  // Chart snapshot MUST still be preserved on [runA] while chartErrorNotice reports run_beta!
  if (elements['chartDisplayedPill'].textContent !== 'Showing: run_alpha') {
    throw new Error('R4 P2#1 chart toolbar did not stay preserved on run_alpha: ' + elements['chartDisplayedPill'].textContent);
  }
  if (elements['valSummaryPill'].textContent !== 'Best 81.2% · 0.35 hits') {
    throw new Error('R4 P2#1 chart summary did not stay preserved on run_alpha: ' + elements['valSummaryPill'].textContent);
  }
  if (elements['chartErrorNotice'].style.display === 'none' || !elements['chartErrorNotice'].textContent.includes('run_beta')) {
    throw new Error('R4 P2#1 chart error notice missing run_beta: ' + elements['chartErrorNotice'].textContent);
  }
  // Scorecard for runC MUST immediately show matched PFSP weights & EMA (NOT unavailable)!
  if (!elements['scWeightNote'].textContent.includes('Curriculum weights & EMA matched to step 1.0k')) {
    throw new Error('R4 P2#1 scorecard lost runC metrics immediately after selectRun(C): ' + elements['scWeightNote'].textContent);
  }
  if (!elements['scOverallPill'].textContent.includes('1/1 gates · Win 80.0%')) {
    throw new Error('R4 P2#1 scorecard overall pill mismatch: ' + elements['scOverallPill'].textContent);
  }
  const scRowTextImmediate = collectText(elements['scTbody']);
  if (!scRowTextImmediate.includes('2.50×') || !scRowTextImmediate.includes('75%')) {
    throw new Error('R4 P2#1 scorecard table missing matched PFSP 2.50× / EMA 75%: ' + scRowTextImmediate);
  }

  // Also verify SSE refreshAll() while runB still fails and runC is selected keeps matched PFSP/EMA!
  await refreshAll();
  if (!elements['scWeightNote'].textContent.includes('Curriculum weights & EMA matched to step 1.0k')) {
    throw new Error('R4 P2#1 refreshAll with failing overlay dropped runC scorecard metrics: ' + elements['scWeightNote'].textContent);
  }
  if (elements['chartDisplayedPill'].textContent !== 'Showing: run_alpha') {
    throw new Error('R4 P2#1 refreshAll with failing overlay altered committed chart snapshot');
  }

  // Uncheck failing runB -> charts recover cleanly to [runC, runA], error clears, Scorecard stays matched!
  await toggleOverlay('runB', false);
  if (JSON.stringify(state.committedChartSnapshot.runIds) !== JSON.stringify(['runC', 'runA'])) {
    throw new Error('R4 P2#1 unchecking runB did not commit [runC, runA]: ' + JSON.stringify(state.committedChartSnapshot.runIds));
  }
  if (elements['chartErrorNotice'].style.display !== 'none' || elements['chartErrorNotice'].textContent !== '') {
    throw new Error('R4 P2#1 unchecking runB did not clear #chartErrorNotice');
  }
  if (!elements['scWeightNote'].textContent.includes('Curriculum weights & EMA matched to step 1.0k')) {
    throw new Error('R4 P2#1 scorecard lost matched PFSP/EMA after unchecking runB: ' + elements['scWeightNote'].textContent);
  }

  // =========================================================================
  // Codex R4 P2 #2: Delayed failing selectRun('runC') superseded by healthy
  //                 refreshAll() -> resolving delayed failure MUST NOT
  //                 overwrite healthy Scorecard with "Failed to load run details"!
  // =========================================================================
  resetHarnessState();
  fetchHandler = makeRouter();
  await selectRun('runA');

  // Start selectRun('runC') with a deferred FAILING fetch for runC.
  const deferFailC = [];
  fetchHandler = makeRouter({ failIds: ['runC'], deferred: { runC: deferFailC } });
  const pDelayedFailC = selectRun('runC');
  await new Promise(r => setTimeout(r, 0));
  if (deferFailC.length < 2) {
    throw new Error('R4 P2#2 expected deferred failing fetch pair for runC, got ' + deferFailC.length);
  }

  // While pDelayedFailC is still pending, backend recovers and SSE refreshAll() succeeds cleanly!
  fetchHandler = makeRouter();
  await refreshAll();

  if (!elements['scOverallPill'].textContent.includes('1/1 gates · Win 80.0%')) {
    throw new Error('R4 P2#2 healthy refreshAll did not render Scorecard: ' + elements['scOverallPill'].textContent);
  }
  if (!elements['scWeightNote'].textContent.includes('Curriculum weights & EMA matched to step 1.0k')) {
    throw new Error('R4 P2#2 healthy refreshAll did not match PFSP/EMA: ' + elements['scWeightNote'].textContent);
  }
  if (elements['chartDisplayedPill'].textContent !== 'Showing: run_gamma +1 overlaid') {
    throw new Error('R4 P2#2 healthy refreshAll chart toolbar mismatch: ' + elements['chartDisplayedPill'].textContent);
  }

  // Now resolve the delayed failing selectRun('runC')!
  for (const fn of deferFailC.splice(0, deferFailC.length)) fn();
  await pDelayedFailC;

  const scBodyAfterStaleFail = collectText(elements['scTbody']);
  if (scBodyAfterStaleFail.includes('Failed to load run details')) {
    throw new Error('R4 P2#2 stale failing selectRun overwrote healthy Scorecard: ' + scBodyAfterStaleFail);
  }
  if (!elements['scOverallPill'].textContent.includes('1/1 gates · Win 80.0%')) {
    throw new Error('R4 P2#2 stale failing selectRun wiped #scOverallPill: ' + elements['scOverallPill'].textContent);
  }
  if (!elements['scWeightNote'].textContent.includes('Curriculum weights & EMA matched to step 1.0k')) {
    throw new Error('R4 P2#2 stale failing selectRun wiped #scWeightNote: ' + elements['scWeightNote'].textContent);
  }
  if (elements['chartErrorNotice'].style.display !== 'none' || elements['chartErrorNotice'].textContent !== '') {
    throw new Error('R4 P2#2 stale failing selectRun set stale #chartErrorNotice: ' + elements['chartErrorNotice'].textContent);
  }

  // =========================================================================
  // Codex R4 P2 #3: /monitor/api/runs HTTP 503 during refreshAll() resolves
  //                 cleanly (zero unhandled rejection), surfaces visible
  //                 #chartErrorNotice with 503, preserves committed chart
  //                 snapshot, and clears cleanly on next healthy refreshAll()!
  // =========================================================================
  resetHarnessState();
  fetchHandler = makeRouter();
  await selectRun('runA');

  const chartValBefore503 = state.charts['chartVal'];
  const fleetChildrenBefore503 = elements['fleetGrid'].children.slice();
  const winsBefore503 = chartWinSeries(state.charts['chartVal']);

  fetchHandler = makeRouter({ runsFail: { status: 503, text: 'offline' } });
  // Must resolve cleanly without throwing or triggering unhandledRejection!
  await refreshAll();
  await new Promise(r => setTimeout(r, 0));

  if (unhandledRejections.length > 0) {
    throw new Error('R4 P2#3 /monitor/api/runs 503 caused unhandledRejection: ' + unhandledRejections[0]);
  }
  if (elements['chartErrorNotice'].style.display === 'none' || !elements['chartErrorNotice'].textContent.includes('503') || !elements['chartErrorNotice'].textContent.includes('offline')) {
    throw new Error('R4 P2#3 /monitor/api/runs 503 did not surface visible #chartErrorNotice: ' + elements['chartErrorNotice'].textContent);
  }
  if (elements['chartDisplayedPill'].textContent !== 'Showing: run_alpha') {
    throw new Error('R4 P2#3 /monitor/api/runs 503 altered #chartDisplayedPill: ' + elements['chartDisplayedPill'].textContent);
  }
  if (elements['valSummaryPill'].textContent !== 'Best 81.2% · 0.35 hits') {
    throw new Error('R4 P2#3 /monitor/api/runs 503 altered #valSummaryPill: ' + elements['valSummaryPill'].textContent);
  }
  if (state.charts['chartVal'] !== chartValBefore503 || chartValBefore503.destroyed) {
    throw new Error('R4 P2#3 /monitor/api/runs 503 destroyed previously plotted chartVal');
  }
  if (JSON.stringify(chartWinSeries(state.charts['chartVal'])) !== JSON.stringify(winsBefore503)) {
    throw new Error('R4 P2#3 /monitor/api/runs 503 altered chart curves');
  }
  if (elements['fleetGrid'].children.length !== fleetChildrenBefore503.length) {
    throw new Error('R4 P2#3 /monitor/api/runs 503 mutated fleet DOM');
  }

  // Subsequent healthy refreshAll() clears #chartErrorNotice and updates charts & summary cleanly!
  fetchHandler = makeRouter({
    runs: () => makeRuns({ runA: { best_win_rate: 0.945, best_avg_hits: 0.10 } }),
    metrics: {
      runA: [{ steps: 2000, update: 2, critic_loss: 0.15, validation: { win_rate: 0.95, avg_hits_taken: 0.1, avg_return: 5.5 } }],
    },
  });
  await refreshAll();

  if (elements['chartErrorNotice'].style.display !== 'none' || elements['chartErrorNotice'].textContent !== '') {
    throw new Error('R4 P2#3 subsequent healthy refreshAll did not clear #chartErrorNotice: ' + elements['chartErrorNotice'].textContent);
  }
  if (elements['valSummaryPill'].textContent !== 'Best 94.5% · 0.10 hits') {
    throw new Error('R4 P2#3 subsequent healthy refreshAll did not update #valSummaryPill: ' + elements['valSummaryPill'].textContent);
  }
  const winsAfterRecovery = chartWinSeries(state.charts['chartVal']);
  if (JSON.stringify(winsAfterRecovery) !== JSON.stringify([{ label: 'val_win%', values: [95] }])) {
    throw new Error('R4 P2#3 subsequent healthy refreshAll did not update curves: ' + JSON.stringify(winsAfterRecovery));
  }
  if (unhandledRejections.length > 0) {
    throw new Error('R4 P2#3 unexpected unhandledRejection during test: ' + unhandledRejections[0]);
  }

  console.log('OK_CODEX_R4');
})().catch(e => { console.error(e); process.exit(1); });
"""
        proc = subprocess.run(["node", "-e", harness], capture_output=True, text=True, timeout=10, check=False)
        self.assertEqual(proc.returncode, 0, msg=f"Node Codex R4 regression test failed: {proc.stderr}\n{proc.stdout}")
        self.assertIn("OK_CODEX_R4", proc.stdout)

    def test_codex_r5_uncheck_while_loading_and_runs_outage_isolation_spa(self):
        import re as _re

        if not shutil.which("node"):
            self.skipTest("node binary not found; cannot execute SPA behavioral tests")

        html = (Path(__file__).resolve().parent / "static" / "index.html").read_text(encoding="utf-8")
        script = html.split("<script>", 1)[1].rsplit("</script>", 1)[0]
        script_defs = script.rsplit("\nloadInfo();", 1)[0]
        html_ids = _re.findall(r'\bid="([^"]+)"', html)
        select_ids = _re.findall(r'<select\b[^>]*\bid="([^"]+)"', html)
        harness = f"const HTML_IDS = {json.dumps(html_ids)};\nconst SELECT_IDS = new Set({json.dumps(select_ids)});\n" + r"""
const unhandledRejections = [];
process.on('unhandledRejection', (err) => {
  unhandledRejections.push(err);
});
const elements = {};
function optionValuesOf(el) {
  const vals = [];
  for (const ch of el.children) {
    if (String(ch.tagName || '').toLowerCase() === 'optgroup') {
      for (const opt of ch.children) {
        if (opt.value !== undefined) vals.push(String(opt.value));
      }
    } else if (ch.value !== undefined) {
      vals.push(String(ch.value));
    }
  }
  return vals;
}
function makeEl(tag, id) {
  const isSelect = String(tag).toLowerCase() === 'select' || (id && SELECT_IDS.has(id));
  let _val = '';
  const _classes = new Set();
  const el = {
    tagName: isSelect ? 'select' : tag, id: id || '', textContent: '', className: '',
    disabled: false, checked: false, clientWidth: 520, offsetHeight: 49, scrollTop: 0, scrollLeft: 0,
    style: {}, dataset: {}, attrs: {}, children: [], listeners: {},
    get value() { return _val; },
    set value(v) {
      const s = v == null ? '' : String(v);
      if (isSelect) {
        const vals = optionValuesOf(this);
        _val = vals.includes(s) ? s : '';
      } else {
        _val = s;
      }
    },
    setAttribute(k, v) {
      const sv = String(v);
      this[k] = sv;
      this.attrs[k] = sv;
    },
    getAttribute(k) { return this.attrs[k]; },
    addEventListener(ev, fn) {
      if (!this.listeners[ev]) this.listeners[ev] = [];
      this.listeners[ev].push(fn);
    },
    appendChild(c) { this.children.push(c); return c; },
    replaceChildren(...cs) {
      this.children = cs;
      if (isSelect) {
        const vals = optionValuesOf(this);
        _val = vals.length ? vals[0] : '';
      }
    },
    contains() { return false; },
    focus() {},
    classList: {
      add(c) { _classes.add(c); },
      remove(c) { _classes.delete(c); },
      contains(c) { return _classes.has(c); },
    },
  };
  if (id) elements[id] = el;
  return el;
}
function collectText(node) {
  if (!node) return '';
  if (typeof node.text === 'string') return node.text;
  return (node.children || []).map(collectText).join('');
}
for (const id of HTML_IDS) {
  makeEl(SELECT_IDS.has(id) ? 'select' : 'div', id);
}
global.uPlot = class {
  constructor(opts, data, el) {
    this.opts = opts;
    this.data = data;
    this.elId = el && el.id;
    this.width = opts.width;
    this.height = opts.height;
    this.destroyed = false;
  }
  setSize(sz) { this.width = sz.width; this.height = sz.height; }
  destroy() { this.destroyed = true; }
};
global.document = {
  activeElement: null,
  documentElement: { style: { setProperty() {} } },
  getElementById: (id) => {
    if (!elements[id]) throw new Error('unexpected getElementById: ' + id);
    return elements[id];
  },
  createElement: (tag) => makeEl(tag),
  createTextNode: (t) => ({ text: String(t) }),
  querySelectorAll: () => [],
  querySelector: () => ({ click() {} }),
};
global.window = { addEventListener() {} };
global.EventSource = class { addEventListener() {} };

let fetchHandler = null;
const fetchCounts = {};
global.fetch = (url, opts) => {
  fetchCounts[url] = (fetchCounts[url] || 0) + 1;
  if (!fetchHandler) throw new Error('unexpected fetch: ' + url);
  return fetchHandler(url, opts);
};
""" + script_defs + r"""
(async () => {
  elements['xAxisSel'].replaceChildren(
    h('option', { value: 'steps' }, 'Env Steps'),
    h('option', { value: 'update' }, 'Update #'),
  );
  elements['xAxisSel'].value = 'steps';
  state.infoLoaded = true;

  const makeRuns = () => ([
    {
      run_id: 'runA', run_key: 'run_alpha', experiment: 'overworld-stage_a',
      status: 'running', shard: 'overworld', stage: 'stage_a', run_family: 'ow', is_guardian: false,
      host_type: 'wsl2', steps: 10000, total_steps: 100000, update: 10,
      best_win_rate: 0.812, best_avg_hits: 0.35, segment_count: 1, replay_count: 0, heartbeat: {}, alerts: [],
    },
    {
      run_id: 'runB', run_key: 'run_beta', experiment: 'caves-full',
      status: 'running', shard: 'caves', stage: 'full', run_family: 'cv', is_guardian: false,
      host_type: 'wsl2', steps: 20000, total_steps: 100000, update: 20,
      best_win_rate: 0.445, best_avg_hits: 2.10, segment_count: 1, replay_count: 0, heartbeat: {}, alerts: [],
    },
    {
      run_id: 'runC', run_key: 'run_gamma', experiment: 'ancient-guardian',
      status: 'finished', shard: 'caves', stage: 'full', run_family: 'ag', is_guardian: true,
      host_type: 'mac', steps: 30000, total_steps: 100000, update: 30,
      best_win_rate: 0.930, best_avg_hits: 0.05, segment_count: 1, replay_count: 0, heartbeat: {}, alerts: [],
    },
  ]);

  const evalReportC = {
    overall: { win_rate: 0.80, avg_hits_taken: 0.25, avg_return: 4.5 },
    standoff: { passed: 32, total: 32 },
    verb_census: [{ verb: 'ATTACK', pct: 42.0, buried: false, spammed: false }],
    tiers: {
      ow_s1_tallbird: {
        win_rate: 0.80, target_win_rate: 0.75,
        avg_hits_taken: 0.25, target_avg_hits: 1.0,
        avg_dmg_taken: 5.0, avg_return: 4.5, passed: true,
      },
    },
  };

  const baseMetrics = {
    runA: [{
      steps: 1000, update: 1, critic_loss: 0.5,
      validation: { win_rate: 0.80, avg_hits_taken: 0.4, avg_return: 4.0 },
      scenario_weights: { ow_s1_tallbird: 1.25 },
      ema: { ow_s1_tallbird: { win: 0.82 } },
    }],
    runB: [{
      steps: 1000, update: 1, critic_loss: 0.9,
      validation: { win_rate: 0.40, avg_hits_taken: 2.2, avg_return: 1.0 },
    }],
    runC: [{
      steps: 1000, update: 1, critic_loss: 0.2,
      validation: { win_rate: 0.80, avg_hits_taken: 0.25, avg_return: 4.5 },
      scenario_weights: { ow_s1_tallbird: 2.50 },
      ema: { ow_s1_tallbird: { win: 0.75 } },
    }],
  };

  const baseDetails = {
    runA: {
      run_key: 'run_alpha',
      evals: [{ step: 1000, update: 1, report_digest: 'da1', overall: { win_rate: 0.80 }, checkpoint_relpath: 'checkpoints/a-1000.pt' }],
      segments: [{ segment_idx: 0, start_step: 1000, start_update: 1, git_sha: 'aaa1111' }],
      checkpoint_options: [{ value: 'best.pt', label: 'best.pt' }],
    },
    runB: {
      run_key: 'run_beta',
      evals: [],
      segments: [],
      checkpoint_options: [],
    },
    runC: {
      run_key: 'run_gamma',
      evals: [{ step: 1000, update: 1, report_digest: 'dc1', overall: { win_rate: 0.80 }, checkpoint_relpath: 'checkpoints/c-1000.pt' }],
      segments: [{ segment_idx: 0, start_step: 1000, start_update: 1, git_sha: 'ccc3333' }],
      checkpoint_options: [{ value: 'best.pt', label: 'best.pt' }],
    },
  };

  function makeRouter(cfg = {}) {
    const runsFn = cfg.runs || (() => makeRuns());
    const runsFail = cfg.runsFail || null;
    const deferRuns = cfg.deferRuns || null;
    const deferEvals = cfg.deferEvals || null;
    const detailsMap = cfg.details || baseDetails;
    const failIds = new Set(cfg.failIds || []);
    const deferred = cfg.deferred || {};
    return (url) => {
      if (url === '/monitor/api/runs') {
        const respond = () => {
          if (runsFail) {
            return { ok: false, status: runsFail.status || 503, text: async () => runsFail.text || 'offline' };
          }
          return { ok: true, json: async () => ({ runs: runsFn() }) };
        };
        if (deferRuns) {
          return new Promise(resolve => { deferRuns.push(() => resolve(respond())); });
        }
        return Promise.resolve(respond());
      }
      if (url === '/monitor/api/models') {
        return Promise.resolve({ ok: true, json: async () => ({ models: [] }) });
      }
      const mEval = url.match(/^\/monitor\/api\/runs\/([^/]+)\/evals\/([^/]+)$/);
      if (mEval) {
        const respond = () => ({ ok: true, json: async () => evalReportC });
        if (deferEvals) {
          return new Promise(resolve => { deferEvals.push(() => resolve(respond())); });
        }
        return Promise.resolve(respond());
      }
      const mMetrics = url.match(/^\/monitor\/api\/runs\/([^/]+)\/metrics$/);
      if (mMetrics) {
        const id = decodeURIComponent(mMetrics[1]);
        const respond = () => {
          if (failIds.has(id)) {
            return { ok: false, status: 500, text: async () => `metrics failure for ${id}` };
          }
          return { ok: true, json: async () => ({ rows: baseMetrics[id] || [] }) };
        };
        if (deferred[id]) {
          return new Promise(resolve => { deferred[id].push(() => resolve(respond())); });
        }
        return Promise.resolve(respond());
      }
      const mDet = url.match(/^\/monitor\/api\/runs\/([^/]+)$/);
      if (mDet) {
        const id = decodeURIComponent(mDet[1]);
        const respond = () => {
          if (failIds.has(id)) {
            return { ok: false, status: 500, text: async () => `detail failure for ${id}` };
          }
          return { ok: true, json: async () => (detailsMap[id] || { run_key: id, evals: [], segments: [], checkpoint_options: [] }) };
        };
        if (deferred[id]) {
          return new Promise(resolve => { deferred[id].push(() => resolve(respond())); });
        }
        return Promise.resolve(respond());
      }
      return Promise.resolve({ ok: true, json: async () => ({}) });
    };
  }

  function resetHarnessState() {
    state.runs = makeRuns();
    state.selectedRunId = null;
    state.overlayIds = new Set();
    state.committedChartSnapshot = null;
    state.renderedChartRunIds = [];
    state.metricsByRun = {};
    state.detailByRun = {};
    state.evalCache = {};
    state.chartLoadError = null;
    state.runsListError = null;
    state.inFlightRunFetch = {};
    state.inFlightEval = {};
    state.runFetchSeq = {};
    state.runMetricsCommitSeq = {};
    state.runDetailCommitSeq = {};
    state.scSelectedRun = null;
    state.scSelectedStep = null;
    elements['scRunSel'].replaceChildren(...state.runs.map(r => h('option', { value: r.run_id }, r.run_key)));
  }

  // =========================================================================
  // Codex R5 Probe 1: Select runC while runA is overlaid -> immediately
  //                   toggleOverlay('runC', false) while runC is pending ->
  //                   resolve runC -> Scorecard displays populated evals +
  //                   matched PFSP/EMA (NOT 'Loading run evaluations...'),
  //                   Lineage renders run_gamma, single-flight avoids duplicate
  //                   fetch, and Charts plot ONLY [runA]!
  // =========================================================================
  resetHarnessState();
  fetchHandler = makeRouter();
  await selectRun('runA');

  const deferC = [];
  fetchHandler = makeRouter({ deferred: { runC: deferC } });
  const beforeDetC = fetchCounts['/monitor/api/runs/runC'] || 0;
  const beforeMetC = fetchCounts['/monitor/api/runs/runC/metrics'] || 0;
  const pSelC = selectRun('runC');
  await new Promise(r => setTimeout(r, 0));
  if (deferC.length !== 2) {
    throw new Error('R5 Probe 1 expected single-flight 2 deferred fetches for runC, got ' + deferC.length);
  }
  // Uncheck runC from overlays BEFORE runC's requests settle.
  await toggleOverlay('runC', false);
  if (JSON.stringify(state.committedChartSnapshot.runIds) !== JSON.stringify(['runA'])) {
    throw new Error('R5 Probe 1 uncheck C did not keep charts on [runA]: ' + JSON.stringify(state.committedChartSnapshot.runIds));
  }
  if (elements['chartDisplayedPill'].textContent !== 'Showing: run_alpha') {
    throw new Error('R5 Probe 1 uncheck C toolbar mismatch: ' + elements['chartDisplayedPill'].textContent);
  }

  // Now resolve runC's pending requests!
  for (const fn of deferC.splice(0, deferC.length)) fn();
  await pSelC;

  const scBodyC = collectText(elements['scTbody']);
  if (scBodyC.includes('Loading run evaluations')) {
    throw new Error('R5 Probe 1 scorecard stranded on Loading run evaluations: ' + scBodyC);
  }
  if (!elements['scOverallPill'].textContent.includes('1/1 gates · Win 80.0%')) {
    throw new Error('R5 Probe 1 scorecard overall pill missing populated evals: ' + elements['scOverallPill'].textContent);
  }
  if (!elements['scWeightNote'].textContent.includes('Curriculum weights & EMA matched to step 1.0k')) {
    throw new Error('R5 Probe 1 scorecard missing matched PFSP/EMA note: ' + elements['scWeightNote'].textContent);
  }
  if (!scBodyC.includes('2.50×') || !scBodyC.includes('75%')) {
    throw new Error('R5 Probe 1 scorecard table missing matched PFSP 2.50× / EMA 75%: ' + scBodyC);
  }
  if (elements['lineageRunPill'].textContent !== 'run_gamma') {
    throw new Error('R5 Probe 1 lineage did not render run_gamma: ' + elements['lineageRunPill'].textContent);
  }
  if (JSON.stringify(state.committedChartSnapshot.runIds) !== JSON.stringify(['runA'])) {
    throw new Error('R5 Probe 1 resolving runC mutated charts away from [runA]: ' + JSON.stringify(state.committedChartSnapshot.runIds));
  }
  if (elements['chartDisplayedPill'].textContent !== 'Showing: run_alpha') {
    throw new Error('R5 Probe 1 resolving runC altered chart toolbar: ' + elements['chartDisplayedPill'].textContent);
  }
  if ((fetchCounts['/monitor/api/runs/runC'] || 0) - beforeDetC !== 1 || (fetchCounts['/monitor/api/runs/runC/metrics'] || 0) - beforeMetC !== 1) {
    throw new Error('R5 Probe 1 did not share single-flight fetch for runC');
  }

  // Failure variant of Probe 1: uncheck runC while its failing fetch is pending -> Scorecard surfaces error cleanly (NOT stuck loading), Charts stay clean on [runA]!
  resetHarnessState();
  fetchHandler = makeRouter();
  await selectRun('runA');
  const deferFailC = [];
  fetchHandler = makeRouter({ failIds: ['runC'], deferred: { runC: deferFailC } });
  const pSelFailC = selectRun('runC');
  await new Promise(r => setTimeout(r, 0));
  await toggleOverlay('runC', false);
  for (const fn of deferFailC.splice(0, deferFailC.length)) fn();
  await pSelFailC;
  const scBodyFailC = collectText(elements['scTbody']);
  if (!scBodyFailC.includes('Failed to load run details') || scBodyFailC.includes('Loading run evaluations')) {
    throw new Error('R5 Probe 1 (error variant) scorecard did not show error cleanly: ' + scBodyFailC);
  }
  if (elements['chartErrorNotice'].style.display !== 'none' || elements['chartDisplayedPill'].textContent !== 'Showing: run_alpha') {
    throw new Error('R5 Probe 1 (error variant) leaked unchecked runC error onto charts');
  }

  // =========================================================================
  // Codex R5 Probe 2 & Probe 3: /monitor/api/runs HTTP 503 outage isolation
  //   - Probe 2: Start refreshAll() with deferred /monitor/api/runs 503 ->
  //     succeeding toggleOverlay('runB', true) runs while /runs is pending ->
  //     resolve /runs with 503 -> #chartErrorNotice MUST be visible with 503!
  //   - Probe 3: With /runs 503 active, succeeding toggleOverlay('runB', false)
  //     MUST keep #chartErrorNotice visible with 503 -> then healthy refreshAll()
  //     clears #chartErrorNotice cleanly!
  // =========================================================================
  resetHarnessState();
  fetchHandler = makeRouter();
  await selectRun('runA');

  const deferRuns503 = [];
  fetchHandler = makeRouter({ runsFail: { status: 503, text: 'offline' }, deferRuns: deferRuns503 });
  const pRef503 = refreshAll();
  await new Promise(r => setTimeout(r, 0));
  if (deferRuns503.length !== 1) {
    throw new Error('R5 Probe 2 expected 1 deferred /monitor/api/runs request, got ' + deferRuns503.length);
  }

  // Overlay sync completes cleanly WHILE /monitor/api/runs is still pending.
  await toggleOverlay('runB', true);
  if (JSON.stringify(state.committedChartSnapshot.runIds) !== JSON.stringify(['runA', 'runB'])) {
    throw new Error('R5 Probe 2 toggleOverlay(runB, true) did not commit [runA, runB]: ' + JSON.stringify(state.committedChartSnapshot.runIds));
  }
  if (elements['chartDisplayedPill'].textContent !== 'Showing: run_alpha +1 overlaid') {
    throw new Error('R5 Probe 2 chart toolbar mismatch after overlay B: ' + elements['chartDisplayedPill'].textContent);
  }

  // Now resolve deferred /monitor/api/runs with HTTP 503!
  for (const fn of deferRuns503.splice(0, deferRuns503.length)) fn();
  await pRef503;
  await new Promise(r => setTimeout(r, 0));

  if (unhandledRejections.length > 0) {
    throw new Error('R5 Probe 2 /monitor/api/runs 503 caused unhandledRejection: ' + unhandledRejections[0]);
  }
  if (elements['chartErrorNotice'].style.display === 'none' || !elements['chartErrorNotice'].textContent.includes('503') || !elements['chartErrorNotice'].textContent.includes('offline')) {
    throw new Error('R5 Probe 2 concurrent overlay sync suppressed /monitor/api/runs 503 notice: ' + elements['chartErrorNotice'].textContent);
  }
  if (elements['chartDisplayedPill'].textContent !== 'Showing: run_alpha +1 overlaid') {
    throw new Error('R5 Probe 2 /monitor/api/runs 503 altered committed chart toolbar: ' + elements['chartDisplayedPill'].textContent);
  }

  // Probe 3: While /monitor/api/runs 503 is active, succeeding toggleOverlay('runB', false) MUST NOT clear the 503 warning!
  await toggleOverlay('runB', false);
  if (JSON.stringify(state.committedChartSnapshot.runIds) !== JSON.stringify(['runA'])) {
    throw new Error('R5 Probe 3 toggleOverlay(runB, false) did not update charts to [runA]: ' + JSON.stringify(state.committedChartSnapshot.runIds));
  }
  if (elements['chartDisplayedPill'].textContent !== 'Showing: run_alpha') {
    throw new Error('R5 Probe 3 toggleOverlay(runB, false) toolbar mismatch: ' + elements['chartDisplayedPill'].textContent);
  }
  if (elements['chartErrorNotice'].style.display === 'none' || !elements['chartErrorNotice'].textContent.includes('503') || !elements['chartErrorNotice'].textContent.includes('offline')) {
    throw new Error('R5 Probe 3 succeeding toggleOverlay cleared active /monitor/api/runs 503 notice: ' + elements['chartErrorNotice'].textContent);
  }

  // Healthy refreshAll() recovers /monitor/api/runs and clears #chartErrorNotice cleanly!
  fetchHandler = makeRouter();
  await refreshAll();
  if (elements['chartErrorNotice'].style.display !== 'none' || elements['chartErrorNotice'].textContent !== '') {
    throw new Error('R5 Probe 3 healthy refreshAll did not clear #chartErrorNotice: ' + elements['chartErrorNotice'].textContent);
  }

  // =========================================================================
  // Codex R6 Probe: Select runC (delayed, will fail) while overlay runB is
  //                 checked -> start refreshAll() where runC succeeds
  //                 immediately while overlay runB is deferred -> resolve
  //                 delayed failing runC BEFORE runB finishes -> Scorecard
  //                 MUST already show healthy runC data (NOT 'Failed to load
  //                 run details') with zero duplicate runC fetches -> resolve
  //                 runB -> Charts + Scorecard are both healthy!
  // =========================================================================
  resetHarnessState();
  fetchHandler = makeRouter();
  await selectRun('runA');
  await toggleOverlay('runB', true);

  const deferFailC6 = [];
  fetchHandler = makeRouter({ failIds: ['runC'], deferred: { runC: deferFailC6 } });
  const pDelayedFailC6 = selectRun('runC');
  await new Promise(r => setTimeout(r, 0));
  if (deferFailC6.length !== 2) {
    throw new Error('R6 expected 2 deferred failing fetches for runC, got ' + deferFailC6.length);
  }

  const deferSlowB6 = [];
  const beforeRefDetC6 = fetchCounts['/monitor/api/runs/runC'] || 0;
  const beforeRefMetC6 = fetchCounts['/monitor/api/runs/runC/metrics'] || 0;
  fetchHandler = makeRouter({ deferred: { runB: deferSlowB6 } });
  const pRefSlowB6 = refreshAll();
  await new Promise(r => setTimeout(r, 0));
  await new Promise(r => setTimeout(r, 0));
  if (deferSlowB6.length !== 2) {
    throw new Error('R6 expected 2 deferred fetches for slow overlay runB, got ' + deferSlowB6.length);
  }
  if ((fetchCounts['/monitor/api/runs/runC'] || 0) - beforeRefDetC6 !== 1 || (fetchCounts['/monitor/api/runs/runC/metrics'] || 0) - beforeRefMetC6 !== 1) {
    throw new Error('R6 refreshAll issued duplicate fetches for runC: det=' + ((fetchCounts['/monitor/api/runs/runC'] || 0) - beforeRefDetC6) + ' met=' + ((fetchCounts['/monitor/api/runs/runC/metrics'] || 0) - beforeRefMetC6));
  }

  // BEFORE slow overlay runB resolves, Scorecard MUST already display healthy runC data!
  const scBeforeFail6 = collectText(elements['scTbody']);
  if (!elements['scOverallPill'].textContent.includes('1/1 gates · Win 80.0%') || scBeforeFail6.includes('Loading run evaluations')) {
    throw new Error('R6 scorecard did not settle independently before slow overlay B: ' + elements['scOverallPill'].textContent + ' / ' + scBeforeFail6);
  }

  // Now resolve the older delayed FAILING selectRun('runC') while runB is STILL pending!
  for (const fn of deferFailC6.splice(0, deferFailC6.length)) fn();
  await pDelayedFailC6;
  await new Promise(r => setTimeout(r, 0));

  const scAfterStaleFail6 = collectText(elements['scTbody']);
  if (scAfterStaleFail6.includes('Failed to load run details')) {
    throw new Error('R6 stale failing selectRun overwrote healthy scorecard while overlay B was pending: ' + scAfterStaleFail6);
  }
  if (!elements['scOverallPill'].textContent.includes('1/1 gates · Win 80.0%')) {
    throw new Error('R6 stale failing selectRun wiped #scOverallPill while overlay B was pending: ' + elements['scOverallPill'].textContent);
  }
  if (!scAfterStaleFail6.includes('2.50×') || !scAfterStaleFail6.includes('75%')) {
    throw new Error('R6 stale failing selectRun wiped matched PFSP/EMA while overlay B was pending: ' + scAfterStaleFail6);
  }

  // Now resolve slow overlay runB -> Charts + Scorecard both healthy!
  for (const fn of deferSlowB6.splice(0, deferSlowB6.length)) fn();
  await pRefSlowB6;

  if (JSON.stringify(state.committedChartSnapshot.runIds) !== JSON.stringify(['runC', 'runA', 'runB'])) {
    throw new Error('R6 charts did not commit [runC, runA, runB] after runB resolved: ' + JSON.stringify(state.committedChartSnapshot.runIds));
  }
  if (elements['chartDisplayedPill'].textContent !== 'Showing: run_gamma +2 overlaid') {
    throw new Error('R6 chart toolbar mismatch after runB resolved: ' + elements['chartDisplayedPill'].textContent);
  }
  if (elements['chartErrorNotice'].style.display !== 'none' || elements['chartErrorNotice'].textContent !== '') {
    throw new Error('R6 unexpected #chartErrorNotice after healthy refresh: ' + elements['chartErrorNotice'].textContent);
  }
  if (!elements['scOverallPill'].textContent.includes('1/1 gates · Win 80.0%')) {
    throw new Error('R6 scorecard degraded after runB resolved: ' + elements['scOverallPill'].textContent);
  }

  // =========================================================================
  // Codex R7 Probe: Slow /evals/<step> report MUST NOT block checkpoint
  //                 selector reconciliation (recCkpt) or /monitor/api/models
  //                 during refreshAll(), AND await refreshAll() still settles
  //                 cleanly once /evals/<step> finishes!
  // =========================================================================
  resetHarnessState();
  fetchHandler = makeRouter();
  await selectRun('runC');
  elements['recRunSel'].replaceChildren(...state.runs.map(r => h('option', { value: r.run_id }, r.run_key)));
  elements['recRunSel'].value = 'runC';
  await syncCheckpointSelector('recCkpt', 'runC', 'best.pt');
  if (elements['recCkpt'].value !== 'best.pt') {
    throw new Error('R7 setup expected recCkpt=best.pt, got ' + elements['recCkpt'].value);
  }

  // Clear eval cache so refreshAll() fetches /monitor/api/runs/runC/evals/1000, defer it, and remove best.pt!
  state.evalCache = {};
  const deferEvals7 = [];
  const updatedDetails7 = Object.assign({}, baseDetails, {
    runC: Object.assign({}, baseDetails.runC, {
      checkpoint_options: [{ value: 'step-2000.pt', label: 'step-2000.pt' }],
    }),
  });
  const modelsCountBefore7 = fetchCounts['/monitor/api/models'] || 0;
  fetchHandler = makeRouter({ details: updatedDetails7, deferEvals: deferEvals7 });
  const pRefSlowEval7 = refreshAll();
  await new Promise(r => setTimeout(r, 0));
  await new Promise(r => setTimeout(r, 0));

  if (deferEvals7.length !== 1) {
    throw new Error('R7 expected 1 deferred /evals/1000 request, got ' + deferEvals7.length);
  }
  // BEFORE /evals/1000 resolves: recCkpt MUST already be reconciled (no longer 'best.pt') AND /monitor/api/models fetched!
  const recCkptOpts7 = optionValuesOf(elements['recCkpt']);
  const recCkptText7 = collectText(elements['recCkpt']);
  if (elements['recCkpt'].value !== '' || !recCkptOpts7.includes('step-2000.pt') || recCkptOpts7.includes('best.pt') || !recCkptText7.includes('Previous checkpoint unavailable')) {
    throw new Error('R7 slow /evals/1000 blocked recCkpt reconciliation: val=' + elements['recCkpt'].value + ' opts=' + JSON.stringify(recCkptOpts7) + ' text=' + recCkptText7);
  }
  if ((fetchCounts['/monitor/api/models'] || 0) <= modelsCountBefore7) {
    throw new Error('R7 slow /evals/1000 blocked /monitor/api/models fetch');
  }

  // Codex R8 Probe: state.refreshInFlight MUST already be released while /evals/1000 is still pending,
  // so a subsequent refreshAll() immediately hits /monitor/api/runs instead of queueing!
  if (state.refreshInFlight !== false) {
    throw new Error('R8 slow /evals/1000 kept state.refreshInFlight=true after checkpoints & models settled');
  }
  const runsCountBefore8 = fetchCounts['/monitor/api/runs'] || 0;
  fetchHandler = makeRouter({ runsFail: { status: 503, text: 'outage_during_eval' } });
  await refreshAll();
  if ((fetchCounts['/monitor/api/runs'] || 0) !== runsCountBefore8 + 1) {
    throw new Error('R8 second refreshAll did not immediately fetch /monitor/api/runs while /evals/1000 was pending');
  }
  if (elements['chartErrorNotice'].style.display === 'none' || !elements['chartErrorNotice'].textContent.includes('503') || !elements['chartErrorNotice'].textContent.includes('outage_during_eval')) {
    throw new Error('R8 second refreshAll 503 was not surfaced in #chartErrorNotice: ' + elements['chartErrorNotice'].textContent);
  }

  // Resolve /evals/1000 -> first refreshAll() settles cleanly, Scorecard renders, and a healthy refreshAll() clears 503!
  for (const fn of deferEvals7.splice(0, deferEvals7.length)) fn();
  await pRefSlowEval7;
  if (!elements['scOverallPill'].textContent.includes('1/1 gates · Win 80.0%')) {
    throw new Error('R7/R8 scorecard did not finish after /evals/1000 resolved: ' + elements['scOverallPill'].textContent);
  }
  fetchHandler = makeRouter({ details: updatedDetails7 });
  await refreshAll();
  if (elements['chartErrorNotice'].style.display !== 'none' || elements['chartErrorNotice'].textContent !== '') {
    throw new Error('R8 healthy refreshAll did not clear #chartErrorNotice: ' + elements['chartErrorNotice'].textContent);
  }

  // Codex R9 Probe: Two overlapping refreshAll() calls requesting the same /evals/1000 MUST share one in-flight fetch!
  state.evalCache = {};
  state.inFlightEval = {};
  const deferEvals9 = [];
  const evalCountBefore9 = fetchCounts['/monitor/api/runs/runC/evals/1000'] || 0;
  fetchHandler = makeRouter({ details: updatedDetails7, deferEvals: deferEvals9 });
  const pRef9a = refreshAll();
  await new Promise(r => setTimeout(r, 0));
  await new Promise(r => setTimeout(r, 0));
  const pRef9b = refreshAll();
  await new Promise(r => setTimeout(r, 0));
  await new Promise(r => setTimeout(r, 0));
  if ((fetchCounts['/monitor/api/runs/runC/evals/1000'] || 0) - evalCountBefore9 !== 1 || deferEvals9.length !== 1) {
    throw new Error('R9 overlapping refreshAll fired duplicate /evals/1000 fetches: count=' + ((fetchCounts['/monitor/api/runs/runC/evals/1000'] || 0) - evalCountBefore9) + ' deferred=' + deferEvals9.length);
  }
  for (const fn of deferEvals9.splice(0, deferEvals9.length)) fn();
  await Promise.all([pRef9a, pRef9b]);
  if (!elements['scOverallPill'].textContent.includes('1/1 gates · Win 80.0%')) {
    throw new Error('R9 scorecard did not render cleanly after shared /evals/1000 resolved: ' + elements['scOverallPill'].textContent);
  }
  if (elements['chartErrorNotice'].style.display !== 'none' || elements['chartErrorNotice'].textContent !== '') {
    throw new Error('R9 unexpected #chartErrorNotice: ' + elements['chartErrorNotice'].textContent);
  }
  if (unhandledRejections.length > 0) {
    throw new Error('R5/R6/R7/R8/R9 unexpected unhandledRejection: ' + unhandledRejections[0]);
  }

  console.log('OK_CODEX_R5');
})().catch(e => { console.error(e); process.exit(1); });
"""
        proc = subprocess.run(["node", "-e", harness], capture_output=True, text=True, timeout=10, check=False)
        self.assertEqual(proc.returncode, 0, msg=f"Node Codex R5 regression test failed: {proc.stderr}\n{proc.stdout}")
        self.assertIn("OK_CODEX_R5", proc.stdout)

    def test_non_best_eval_uploads_latest_and_step_checkpoint_for_replays(self):
        ingest_app = create_ingest_app(self.store, token=TEST_TOKEN)
        out_dir = self.root / "nonbest_run"
        out_dir.mkdir()
        latest_pt = out_dir / "latest.pt"
        with _InProcessIngestTransport(ingest_app) as srv:
            rep = TrainingReporter(
                tracker_url=srv.url,
                token=TEST_TOKEN,
                out_dir=out_dir,
                experiment="exp-nonbest",
                run_key="nonbest_replay_run",
                auto_milestone_replays=False,
                heartbeat_interval=60.0,
            )
            latest_pt.write_bytes(b"NON_BEST_EVAL_WEIGHTS_100")
            rep.log_eval(
                step=100,
                update=1,
                report=_sample_report(0.67),
                behavior_text=None,
                is_best=False,
                best_checkpoint=None,
                latest_checkpoint=latest_pt,
            )
            rep.finish(flush_timeout=5.0)

        run = next(r for r in self.store.list_runs() if r["run_key"] == "nonbest_replay_run")
        rid = run["run_id"]
        opts = self.store.list_checkpoints(rid)
        values = [o["value"] for o in opts]
        self.assertIn("latest.pt", values)
        self.assertTrue(any(v.startswith("checkpoints/step-000000100-") and v.endswith(".pt") for v in values), values)
        latest_opt = next(o for o in opts if o["value"] == "latest.pt")
        self.assertIn("step 100", latest_opt["label"])
        self.assertIn("67.0% win", latest_opt["label"])
        # Non-best eval must NOT register a champion model version.
        self.assertEqual(self.store.list_models(), [])


if __name__ == "__main__":
    unittest.main()
