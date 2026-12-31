"""Milestone recordings retain the seed's evaluation settings across restarts."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from sim.native_train import OBS_SPEC
from sim.native_train.behavior_runner import build_report
from sim.native_train.env import DstNativePool, SCENARIOS
from sim.native_train.eval import VAL_SEED_MIN, _evaluate_batch
from sim.native_train.model import DstNativeV1ActorCritic
from sim.native_train.test_native_train import SMALL
from sim.train_monitor.reporter import TrainingReporter


class MilestoneRecordingTests(unittest.TestCase):
    def report(self, cap=None, **options):
        with DstNativePool(num_envs=2) as native:
            batch = native.reset()
        pool = Mock(scenarios=[SCENARIOS[1], SCENARIOS[3]], ticks_per_step=2,
                    outcomes=np.array([1, 2], np.uint8), step_damage=np.array([0., 10.], np.float32))
        pool.reset.return_value = batch
        pool.step.return_value = (*batch, np.zeros(2, np.float32), np.ones(2, np.uint8))
        episodes, census = _evaluate_batch(DstNativeV1ActorCritic(SMALL), pool,
                                          np.arange(VAL_SEED_MIN, VAL_SEED_MIN + 2, dtype=np.uint64),
                                          cap, None, None, options, True)
        return build_report(episodes, census, dict(passed=32, total=32), spec=OBS_SPEC)

    def test_native_caps_and_explicit_episode_limit(self):
        def horizons(*args, **kwargs):
            return [e["horizon_steps"] for e in self.report(*args, **kwargs)["episodes"]]

        self.assertEqual(horizons(), [675, 13500])
        self.assertEqual(horizons(1350), [675, 1350])
        self.assertEqual(horizons(1350, max_episode_steps=1500), [1350, 1350])
        self.assertEqual(horizons(1350, max_episode_steps=900), [900, 900])

    def test_pending_jobs_replay_with_original_validation_settings(self):
        report = self.report(1350)
        with tempfile.TemporaryDirectory() as tmp, patch("threading.Thread.start"):
            root = Path(tmp)
            checkpoint = root / "best.pt"
            checkpoint.write_bytes(b"checkpoint")

            def reporter(mean, jitter):
                return TrainingReporter(
                    tracker_url="http://localhost", token=None, out_dir=root, experiment="test", run_key="test",
                    pool_options=dict(rtt_mean_ms=55, rtt_jitter_ms=25),
                    eval_pool_options=dict(scripts_zip="scripts.zip", rtt_mean_ms=mean, rtt_jitter_ms=jitter))

            source = reporter(50, 20)
            source.log_eval(step=42, update=1, report=report, behavior_text=None, is_best=True,
                            best_checkpoint=checkpoint)
            events = list(source._mem_queue.queue)
            self.assertEqual(events[-1]["report"]["overall"]["clean_win_rate"], 0.5)
            self.assertEqual(events[-1]["report"]["overall"]["avg_dmg_first_5s"], 5.)
            worker = reporter(0, 0)
            worker._replay_stop.set()
            with patch("sim.train_monitor.reporter.subprocess.run", return_value=Mock(returncode=1)) as run:
                worker._replay_loop()
            self.assertEqual(run.call_count, 2)
            for call in run.call_args_list:
                cmd = call.args[0]
                args = dict(zip(cmd[3::2], cmd[4::2], strict=True))
                self.assertEqual(call.kwargs["timeout"], 180)
                self.assertEqual(args["--rtt-mean-ms"], "50")
                self.assertEqual(args["--rtt-jitter-ms"], "20")
                expected = {"spider_combat": "675", "ancient_guardian": "1350"}
                self.assertEqual(args["--max-steps"], expected[args["--scenarios"]])
            retained = json.loads((root / "tracker_replay_pending.jsonl").read_text())
            self.assertTrue(all(t["attempts"] == 1 for t in retained["targets"]))
