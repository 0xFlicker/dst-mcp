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
                with patch("httpx.AsyncClient.request", return_value=fake_upstream):
                    vr = uc.get("/viewer", headers={"Host": "wsl-cuda-host:8780"})
                    self.assertEqual(vr.status_code, 200)
                    self.assertEqual(vr.headers.get("content-security-policy"), "default-src 'self'")
                    self.assertEqual(vr.headers.get("x-content-type-options"), "nosniff")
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
        self.assertNotIn("onclick=", html)
        self.assertNotIn("onchange=", html)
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


if __name__ == "__main__":
    unittest.main()
