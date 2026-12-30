"""Unit and integration tests for sim.train_monitor (MLflow store, two-listener hub, reporter, backfill)."""

from __future__ import annotations

import base64
import contextlib
import io
import json
from pathlib import Path
import socket
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from sim.native_train.model import ModelConfig
from sim.native_train.ppo import PPOConfig, train_ppo
from sim.train_monitor.import_run import import_run_local, import_run_remote
from sim.train_monitor.lineage import compute_anomalies, select_milestone_replay_targets
from sim.train_monitor.replay_jobs import ReplayJobManager, ViewerProxyManager
from sim.train_monitor.reporter import TrainingReporter
from sim.train_monitor.server import create_ingest_app, create_ui_app, load_or_create_token
from sim.train_monitor.store import MonitorStore

TEST_TOKEN = "test-secret-token-0123456789abcdef"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _sample_report() -> dict:
    return {
        "label": "step 12288",
        "backend": "real_lua",
        "passed": False,
        "overall": {
            "n": 8, "win_rate": 0.75, "avg_return": 2.8, "death_rate": 0.125,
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
    """Route reporter/import_run HTTP calls directly into FastAPI TestClient (no TCP port required)."""

    def __init__(self, app):
        self.url = "http://inprocess.test"
        self.client = TestClient(app)

    def post_json(self, url, token, payload, *, timeout=15.0):
        path = url.removeprefix(self.url)
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        resp = self.client.post(path, headers=headers, json=payload)
        if resp.status_code >= 400:
            raise OSError(f"HTTP {resp.status_code}: {resp.text}")
        return resp.json()

    def post_binary(self, url, token, data, *, extra_headers=None, timeout=60.0):
        path = url.removeprefix(self.url)
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        if extra_headers:
            headers.update(extra_headers)
        resp = self.client.post(path, headers=headers, content=data)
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

    def test_store_campaign_segments_evals_registry_and_pruning(self):
        r1 = self.store.upsert_run(
            experiment="overworld-stage-a", run_key="ow_stage_a", shard="overworld", stage="stage_a",
            params={"lr": 3e-4, "total_steps": 4000000},
        )
        # Re-upserting same (experiment, run_key) returns identical continuous run_id.
        r2 = self.store.upsert_run(
            experiment="overworld-stage-a", run_key="ow_stage_a", shard="overworld", stage="stage_a",
        )
        self.assertEqual(r1["run_id"], r2["run_id"])
        self.assertFalse(r2["created"])
        rid = r1["run_id"]

        seg0 = self.store.record_segment(rid, {"start_step": 0, "start_update": 0, "git_sha": "8e646ec000", "host_type": "wsl2"},
                                         git_diff="diff --git a/x b/x\n+hello\n")
        seg1 = self.store.record_segment(rid, {"start_step": 3231744, "start_update": 263, "git_sha": "055684c000", "host_type": "wsl2"})
        self.assertEqual(seg0["segment_idx"], 0)
        self.assertEqual(seg1["segment_idx"], 1)
        self.assertIn("+hello", self.store.get_segment_diff(rid, 0))

        added = self.store.record_metrics(rid, [
            {"steps": 12288, "update": 1, "actor_loss": -0.02, "critic_loss": 1.3, "approx_kl": 0.008,
             "samples_per_second": 1050.0, "t_step": 2.2, "t_fwd": 0.75, "t_update": 8.1},
            {"steps": 12288, "update": 1, "actor_loss": -0.02},  # duplicate step ignored
        ])
        self.assertEqual(added, 1)

        # Store checkpoint + eval with is_best=True -> auto-registers MLflow Model Version.
        self.store.store_artifact(rid, "checkpoints/best.pt", b"FAKE_CKPT")
        ev = self.store.record_eval(rid, step=12288, update=1, report=_sample_report(),
                                    behavior_text="TABLE", is_best=True, checkpoint_relpath="checkpoints/best.pt")
        mv = ev["model_version"]
        self.assertIsNotNone(mv)
        self.assertEqual(mv["model_name"], "dst-overworld-stage_a")
        self.assertEqual(mv["tags"]["dst.tier_pass"], "1/3")

        # Promote alias + reject invalid alias.
        self.store.promote_model_alias(mv["model_name"], mv["version"], "champion")
        with self.assertRaises(ValueError):
            self.store.promote_model_alias(mv["model_name"], mv["version"], "not-allowed")
        models = self.store.list_models()
        self.assertEqual(models[0]["aliases"]["champion"], mv["version"])

        # Path traversal must be rejected.
        with self.assertRaises(ValueError):
            self.store.store_artifact(rid, "../escape.pt", b"bad")

        # Intermediate step-*.pt checkpoints are pruned while best.pt & latest.pt survive.
        self.store.store_artifact(rid, "checkpoints/latest.pt", b"L")
        for s in (1, 2, 3, 4):
            self.store.store_artifact(rid, f"checkpoints/step-{s:09d}.pt", b"X")
            time.sleep(0.01)
        art = self.store.run_artifact_dir(rid)
        remaining = sorted(p.name for p in (art / "checkpoints").glob("*.pt"))
        self.assertIn("best.pt", remaining)
        self.assertIn("latest.pt", remaining)
        self.assertEqual(len([n for n in remaining if n.startswith("step-")]), 2)

    def test_two_listener_security_and_ui_endpoints(self):
        with self.assertRaises(ValueError):
            create_ingest_app(self.store, token="short")

        ingest_app = create_ingest_app(self.store, token=TEST_TOKEN)
        ic = TestClient(ingest_app)

        # Unauthenticated & wrong-token requests rejected with 401.
        self.assertEqual(ic.get("/ingest/v1/health").status_code, 401)
        self.assertEqual(ic.get("/ingest/v1/health", headers={"Authorization": "Bearer wrong"}).status_code, 401)
        self.assertEqual(ic.get("/ingest/v1/health", headers={"Authorization": f"Bearer {TEST_TOKEN}"}).status_code, 200)
        # Ingest listener exposes ZERO UI or read routes.
        self.assertEqual(ic.get("/").status_code, 404)
        self.assertEqual(ic.get("/monitor/api/runs").status_code, 404)

        hdrs = {"Authorization": f"Bearer {TEST_TOKEN}"}
        up = ic.post("/ingest/v1/runs/upsert", headers=hdrs, json={
            "experiment": "overworld-stage-a", "run_key": "r_sec", "shard": "overworld", "stage": "stage_a",
        })
        self.assertEqual(up.status_code, 200)
        rid = up.json()["run_id"]

        # Upload a replay pair via ingest.
        meta_b64 = base64.b64encode(json.dumps({"scenario": "ow_s1_tentacle_solo", "seed": 1000032}).encode()).decode()
        r_art = ic.post(
            f"/ingest/v1/runs/{rid}/artifact",
            headers={**hdrs, "X-Artifact-Path": "replays/ow_s1_tentacle_solo-1000032.dstreplay", "X-Artifact-Meta-B64": meta_b64},
            content=b"DSTRPL01fake",
        )
        self.assertEqual(r_art.status_code, 200)
        # Path traversal via header rejected with 400.
        r_bad = ic.post(
            f"/ingest/v1/runs/{rid}/artifact",
            headers={**hdrs, "X-Artifact-Path": "../../pwn"},
            content=b"x",
        )
        self.assertEqual(r_bad.status_code, 400)

        # Private UI app serves SPA, runs, replays, and blocks cross-origin POST to viewer proxy.
        viewer_mgr = ViewerProxyManager(stage_dir=self.root / "stage", viewer_bin=self.root / "nonexistent")
        job_mgr = ReplayJobManager(self.store)
        try:
            ui_app = create_ui_app(self.store, viewer_mgr, job_mgr)
            uc = TestClient(ui_app)
            self.assertEqual(uc.get("/").status_code, 200)
            self.assertIn("dst-mcp Training Monitor", uc.get("/").text)
            runs = uc.get("/monitor/api/runs").json()["runs"]
            self.assertEqual(len(runs), 1)
            replays = uc.get("/monitor/api/replays").json()["replays"]
            self.assertEqual(len(replays), 1)
            self.assertEqual(replays[0]["scenario"], "ow_s1_tentacle_solo")
            with patch.object(viewer_mgr, "ensure_started", return_value=True):
                res_csrf = uc.post("/api/select?primary=foo.dstreplay",
                                   headers={"Origin": "http://evil.example", "Host": "borg-pc-1:8780"})
                self.assertEqual(res_csrf.status_code, 403)
        finally:
            job_mgr.shutdown()
            viewer_mgr.stop()

    def test_reporter_spool_resilience_and_ppo_integration(self):
        # 1. Start reporter while hub is offline -> verify spool queues locally without raising.
        spool_dir = self.root / "spool_run"
        with patch("sim.train_monitor.reporter._post_json", side_effect=OSError("offline")):
            rep = TrainingReporter(
                tracker_url="http://offline.test",
                token=TEST_TOKEN,
                out_dir=spool_dir,
                experiment="spool-test",
                run_key="offline_resilient",
                total_steps=16,
                auto_milestone_replays=False,
                heartbeat_interval=60.0,
            )
            rep.log_update({"steps": 8, "update": 1, "actor_loss": -0.01, "samples_per_second": 500.0})
            rep.finish(flush_timeout=0.3)
        self.assertTrue((spool_dir / "tracker_spool.jsonl").is_file())
        self.assertGreater((spool_dir / "tracker_spool.jsonl").stat().st_size, 0)

        # 2. Run real synthetic train_ppo hooked to the Ingest FastAPI app.
        ingest_app = create_ingest_app(self.store, token=TEST_TOKEN)
        small = ModelConfig(d_model=32, n_layers=1, n_heads=2, gru_dim=32, aux_heads=True)
        with _InProcessIngestTransport(ingest_app) as srv:
            cfg = PPOConfig(
                shard="overworld", num_envs=2, total_steps=8, rollout_len=4, bptt_len=2,
                ppo_epochs=1, num_minibatches=1, eval_every=1, eval_episodes=1, eval_steps=3,
                eval_telemetry=False, device="cpu", out_dir=self.root / "ppo_live",
                model=small,
                tracker_url=srv.url, tracker_token=TEST_TOKEN,
                tracker_experiment="ppo-e2e", tracker_run_name="ppo_live_run",
                auto_milestone_replays=False,
            )
            with contextlib.redirect_stdout(io.StringIO()):
                train_ppo(cfg)

        runs = self.store.list_runs()
        live = [r for r in runs if r["run_key"] == "ppo_live_run"]
        self.assertEqual(len(live), 1)
        rid = live[0]["run_id"]
        self.assertEqual(len(self.store.get_run_metrics(rid)), 1)
        det = self.store.get_run_detail(rid)
        self.assertEqual(len(det["segments"]), 1)
        self.assertEqual(len(det["evals"]), 1)
        self.assertTrue(len(self.store.list_models()) >= 1)

    def test_backfill_local_and_remote_idempotent(self):
        run_dir = self.root / "legacy_run"
        (run_dir / "eval-000012288").mkdir(parents=True)
        (run_dir / "replays").mkdir(parents=True)
        (run_dir / "metrics.jsonl").write_text(
            json.dumps({"steps": 12288, "update": 1, "shard": "overworld", "compiled": True, "new_best": True, "samples_per_second": 600.0}) + "\n"
            + json.dumps({"steps": 24576, "update": 2, "shard": "overworld", "compiled": True, "t_rollout": 3.5, "samples_per_second": 1020.0}) + "\n",
            encoding="utf-8",
        )
        (run_dir / "eval-000012288" / "report.json").write_text(json.dumps(_sample_report()), encoding="utf-8")
        (run_dir / "best.pt").write_bytes(b"BEST_BYTES")
        (run_dir / "replays" / "ow_s1_tentacle_solo-1000032.dstreplay").write_bytes(b"DSTRPL01abc")
        (run_dir / "replays" / "ow_s1_tentacle_solo-1000032.rl.jsonl").write_text("{}\n", encoding="utf-8")

        res1 = import_run_local(self.store, run_dir, host_type="wsl2")
        self.assertEqual(res1["metrics_added"], 2)
        self.assertEqual(res1["evals_imported"], 1)
        self.assertEqual(res1["replays_imported"], 1)
        # Re-import is idempotent (0 duplicate metrics, same segments).
        res2 = import_run_local(self.store, run_dir, host_type="wsl2")
        self.assertEqual(res1["run_id"], res2["run_id"])
        self.assertEqual(res2["metrics_added"], 0)
        self.assertEqual(len(self.store.get_run_detail(res1["run_id"])["segments"]), 2)

        # Remote backfill over the Ingest FastAPI app.
        ingest_app = create_ingest_app(self.store, token=TEST_TOKEN)
        with _InProcessIngestTransport(ingest_app) as srv:
            rres = import_run_remote(srv.url, TEST_TOKEN, run_dir, run_key="legacy_remote", host_type="colab")
            self.assertEqual(rres["metrics_added"], 2)
            self.assertEqual(rres["evals_imported"], 1)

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
        codes = {a["code"] for a in alerts}
        self.assertEqual(codes, {"stalled", "vram_high", "kl_spike", "spammed_verbs", "buried_verbs"})

        picks = select_milestone_replay_targets(_sample_report(), max_fail=3, max_pass=2)
        self.assertEqual([(p["scenario"], p["reason"]) for p in picks], [
            ("ow_s1_tentacle_solo", "worst_fail"),
            ("ow_s1_tallbird", "worst_fail"),
            ("ow_s1_spider_zero_hit", "key_pass"),
        ])


if __name__ == "__main__":
    unittest.main()
