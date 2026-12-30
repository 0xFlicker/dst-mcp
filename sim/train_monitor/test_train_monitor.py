"""Comprehensive unit and integration tests for sim.train_monitor (covering F-001..F-023)."""

from __future__ import annotations

import base64
import contextlib
import io
import json
from pathlib import Path
import secrets
import tempfile
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from sim.native_train.model import ModelConfig
from sim.native_train.ppo import PPOConfig, train_ppo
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
        # F-001: Redact both `--tracker-token val` and `--tracker-token=val`.
        clean = sanitize_cli_args([
            "--shard", "overworld",
            "--tracker-token", TEST_TOKEN,
            f"--tracker-token={TEST_TOKEN}",
            "--api-key=secret123",
            "--lr", "3e-4",
        ])
        joined = " ".join(clean)
        self.assertNotIn(TEST_TOKEN, joined)
        self.assertNotIn("secret123", joined)
        self.assertIn("--lr 3e-4", joined)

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

        # F-003: Reject uploads outside checkpoints/*.pt and replays/**.{dstreplay,rl.jsonl}.
        rid = a["run_id"]
        for bad_path in ("monitor/evals_index.jsonl", "evals/eval-000000001/report.json",
                         "checkpoints/sub/a.pt", "checkpoints/bad.txt", "replays/bad.sh", "../x.pt"):
            with self.assertRaises(ValueError, msg=f"expected rejection for {bad_path}"):
                self.store.store_artifact(rid, bad_path, b"evil")

        # F-005: Failed MLflow write does NOT suppress retry!
        orig_log_batch = self.store.client.log_batch
        with patch.object(self.store.client, "log_batch", side_effect=RuntimeError("db locked")):
            with self.assertRaises(RuntimeError):
                self.store.record_metrics(rid, [{"steps": 100, "update": 1, "actor_loss": -0.05}])
        # Retry succeeds and commits cleanly.
        self.assertEqual(self.store.record_metrics(rid, [{"steps": 100, "update": 1, "actor_loss": -0.05}]), 1)
        self.assertEqual(self.store.record_metrics(rid, [{"steps": 100, "update": 1, "actor_loss": -0.05}]), 0)
        self.assertEqual(len(self.store.get_run_metrics(rid)), 1)
        _ = orig_log_batch

        # F-012: Duplicate segment & eval retries are idempotent; no duplicate model versions.
        s1 = self.store.record_segment(rid, {"segment_id": "seg-abc", "start_step": 0, "git_sha": "1111111"})
        s2 = self.store.record_segment(rid, {"segment_id": "seg-abc", "start_step": 0, "git_sha": "1111111"})
        self.assertEqual(s1["segment_idx"], s2["segment_idx"])
        self.assertEqual(len(self.store.get_run_detail(rid)["segments"]), 1)

        # Eval without checkpoint must NOT register a bare directory as a Model Version.
        ev_no_ckpt = self.store.record_eval(rid, step=100, update=1, report=_sample_report(), is_best=True)
        self.assertIsNone(ev_no_ckpt["model_version"])

        # Eval with verified immutable checkpoint registers once and deduplicates on retry.
        self.store.store_artifact(rid, "checkpoints/best-step-000000200-deadbeef.pt", b"WEIGHTS_200")
        ev1 = self.store.record_eval(
            rid, step=200, update=2, report=_sample_report(), is_best=True,
            checkpoint_relpath="checkpoints/best-step-000000200-deadbeef.pt",
        )
        ev2 = self.store.record_eval(
            rid, step=200, update=2, report=_sample_report(), is_best=True,
            checkpoint_relpath="checkpoints/best-step-000000200-deadbeef.pt",
        )
        self.assertIsNotNone(ev1["model_version"])
        self.assertTrue(ev2.get("deduplicated"))
        models = self.store.list_models()
        self.assertEqual(len(models[0]["versions"]), 1)
        self.store.promote_model_alias(models[0]["name"], ev1["model_version"]["version"], "champion")
        self.assertEqual(self.store.list_models()[0]["aliases"]["champion"], ev1["model_version"]["version"])

    def test_f006_f007_two_listener_guards_size_limits_and_csrf(self):
        ingest_app = create_ingest_app(self.store, token=TEST_TOKEN)
        ic = TestClient(ingest_app)
        hdrs = {"Authorization": f"Bearer {TEST_TOKEN}"}

        # F-006: Pre-auth rejects unauthorized oversized JSON before parsing; authorized oversized JSON gets 413.
        self.assertEqual(ic.post("/ingest/v1/runs/upsert", content=b"{" * 100).status_code, 401)
        big_json = b'{"x":"' + b"a" * (MAX_JSON_INGEST_BYTES + 1024) + b'"}'
        self.assertEqual(ic.post("/ingest/v1/runs/upsert", headers=hdrs, content=big_json).status_code, 413)

        # F-007: Dashboard Host allowlist, Origin required on mutations, scheme/host/Sec-Fetch-Site enforced.
        viewer_mgr = ViewerProxyManager(stage_dir=self.root / "stage", viewer_bin=self.root / "nonexistent")
        job_mgr = ReplayJobManager(self.store)
        try:
            ui_app = create_ui_app(self.store, viewer_mgr, job_mgr, allowed_hosts={"borg-pc-1:8780", "127.0.0.1:8780"})
            uc = TestClient(ui_app)
            # Unauthorized Host rejected even on GET.
            self.assertEqual(uc.get("/", headers={"Host": "evil.attacker:8780"}).status_code, 403)
            # Authorized Host succeeds on GET.
            self.assertEqual(uc.get("/", headers={"Host": "borg-pc-1:8780"}).status_code, 200)
            # Mutation missing Origin -> 403.
            self.assertEqual(uc.post("/monitor/api/models/m/alias",
                                     headers={"Host": "borg-pc-1:8780"},
                                     json={"version": "1", "alias": "champion"}).status_code, 403)
            # Scheme mismatch Origin -> 403.
            self.assertEqual(uc.post("/monitor/api/models/m/alias",
                                     headers={"Host": "borg-pc-1:8780", "Origin": "https://borg-pc-1:8780"},
                                     json={"version": "1", "alias": "champion"}).status_code, 403)
            # Cross-site Sec-Fetch-Site -> 403.
            with patch.object(viewer_mgr, "ensure_started", return_value=True):
                self.assertEqual(uc.post(
                    "/api/select?primary=a.dstreplay",
                    headers={"Host": "borg-pc-1:8780", "Origin": "http://borg-pc-1:8780", "Sec-Fetch-Site": "cross-site"},
                ).status_code, 403)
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

        # F-011: Restarting in the SAME out_dir with a NEW run_key delivers pending snap_a records to snap_a!
        # F-014: Inject a permanently rejected record ahead of valid records; spool dead-letters it and advances.
        with (out_dir / "tracker_spool.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({
                "kind": "artifact_file",
                "campaign": {"experiment": "exp-snap", "run_key": "snap_a", "run_name": "snap_a", "shard": "overworld", "stage": "stage_a"},
                "rel_path": "monitor/forbidden.json",
                "local_path": str(best_pt),
            }) + "\n")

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
        (run_dir / "best.pt").write_bytes(b"FINAL_BEST_24576")
        # F-017: Identically named replays in two different milestone subdirs must BOTH survive!
        (run_dir / "replays" / "step-000012288" / "ow_s1_tallbird-1000014.dstreplay").write_bytes(b"DSTRPL01_OLD")
        (run_dir / "replays" / "step-000012288" / "ow_s1_tallbird-1000014.rl.jsonl").write_text("{}\n", encoding="utf-8")
        (run_dir / "replays" / "step-000024576" / "ow_s1_tallbird-1000014.dstreplay").write_bytes(b"DSTRPL01_NEW")
        (run_dir / "replays" / "step-000024576" / "ow_s1_tallbird-1000014.rl.jsonl").write_text("{}\n", encoding="utf-8")

        res1 = import_run_local(self.store, run_dir)
        self.assertEqual(res1["replays_imported"], 2)
        self.assertEqual(res1["registered_checkpoint_step"], 24576)

        # F-018: No fabricated current git SHA, git_dirty=False, or dataset digests without explicit input!
        det = self.store.get_run_detail(res1["run_id"])
        seg = det["segments"][0]
        self.assertIsNone(seg["git_sha"])
        self.assertIsNone(seg["git_dirty"])
        self.assertEqual(seg["dataset_digests"], {})
        self.assertEqual(seg["provenance"], "backfilled")

        # F-016: Only the final matching eval (24576) got a registered Model Version (not 12288!).
        models = self.store.list_models()
        self.assertEqual(len(models), 1)
        self.assertEqual(len(models[0]["versions"]), 1)
        self.assertEqual(models[0]["versions"][0]["tags"]["dst.step"], "24576")

        # F-017: Both replay files exist with distinct bytes.
        replays = self.store.list_replays(res1["run_id"])
        self.assertEqual(len(replays), 2)
        bytes_set = {self.store.resolve_replay_file(res1["run_id"], r["rel_path"]).read_bytes() for r in replays}
        self.assertEqual(bytes_set, {b"DSTRPL01_OLD", b"DSTRPL01_NEW"})

        # Remote backfill shares discovery and is idempotent on repeat.
        ingest_app = create_ingest_app(self.store, token=TEST_TOKEN)
        with _InProcessIngestTransport(ingest_app) as srv:
            r1 = import_run_remote(srv.url, TEST_TOKEN, run_dir, run_key="hist_remote")
            r2 = import_run_remote(srv.url, TEST_TOKEN, run_dir, run_key="hist_remote")
            self.assertEqual(r1["replays_imported"], 2)
            self.assertEqual(r2["metrics_added"], 0)
            self.assertEqual(len(self.store.get_run_detail(r1["run_id"])["segments"]), 1)

    def test_f019_replay_cache_key_changes_with_weights_and_horizon(self):
        rid = self.store.upsert_run(experiment="exp-cache", run_key="r_cache")["run_id"]
        self.store.store_artifact(rid, "checkpoints/best.pt", b"WEIGHTS_V1")
        jm = ReplayJobManager(self.store, scripts_zip=self.root / "scripts.zip")
        (self.root / "scripts.zip").write_bytes(b"PK")
        try:
            k1 = jm._cache_dir_name(ckpt_sha="a" * 64, max_steps=675, shard="overworld", with_critic=True)
            k2 = jm._cache_dir_name(ckpt_sha="b" * 64, max_steps=675, shard="overworld", with_critic=True)
            k3 = jm._cache_dir_name(ckpt_sha="a" * 64, max_steps=1350, shard="overworld", with_critic=True)
            k4 = jm._cache_dir_name(ckpt_sha="a" * 64, max_steps=675, shard="caves", with_critic=True)
            self.assertEqual(len({k1, k2, k3, k4}), 4)
        finally:
            jm.shutdown()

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
