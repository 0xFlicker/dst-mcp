"""Evaluation uses authoritative damage and outcomes, including automatic resets."""

import unittest
from unittest.mock import Mock

import numpy as np

from . import OBS_SPEC
from .behavior_runner import build_report, format_behavior_runner_report
from .env import DstNativePool, SCENARIOS
from .eval import VAL_SEED_MIN, _evaluate_batch
from .test_native_train import SMALL
from .model import DstNativeV1ActorCritic


class DamageTests(unittest.TestCase):
    def test_damage_window_lethal_step_and_clean_win_denominator(self):
        model = DstNativeV1ActorCritic(SMALL)
        with DstNativePool(num_envs=6) as native:
            batch = native.reset()
        pool = Mock(scenarios=[SCENARIOS[1]] * 5 + [SCENARIOS[0]], ticks_per_step=30,
                    supports_masked_step=True)
        pool.reset.return_value = batch
        # Two victories, a death, a combat timeout, a truncated run and a survival.
        codes = np.array([1, 1, 2, 4, 0, 3], np.uint8)
        ends = np.array([6, 1, 5, 6, 7, 6])
        pool.outcomes = codes

        def step(actions, *, active_mask):
            t = pool.step.call_count
            np.testing.assert_array_equal(active_mask, t <= ends)
            pool.step_damage = np.array([2 * (t >= 5), 99 * (t > 1), 27 * (t == 5), 0, 0, 0],
                                        np.float32)
            # Reset views show no HP loss and even a timeout gets a large positive
            # reward. Neither signal should override a native receipt.
            return (*batch, np.full(6, 5., np.float32), (ends == t).astype(np.uint8))

        pool.step.side_effect = step
        episodes, census = _evaluate_batch(model, pool, np.arange(VAL_SEED_MIN, VAL_SEED_MIN + 6),
                                           6, None, None, None, True)
        self.assertEqual([e["outcome"] for e in episodes],
                         ["victory", "victory", "death", "timeout", "truncated", "survived"])
        self.assertEqual([e["hp_drops"] for e in episodes], [2, 0, 1, 0, 0, 0])
        self.assertEqual([e["damage_taken"] for e in episodes], [4, 0, 27, 0, 0, 0])
        self.assertEqual([e["damage_first_5s"] for e in episodes], [2, 0, 27, 0, 0, 0])
        report = build_report(episodes, census, dict(passed=32, total=32), spec=OBS_SPEC)
        self.assertEqual(report["overall"]["clean_win_rate"], 2 / 6)
        self.assertEqual(report["overall"]["avg_dmg_first_5s"], 29 / 6)
        combat = report["tiers"]["spider_combat"]
        self.assertEqual(combat["clean_win_rate"], 1 / 5)
        self.assertEqual(combat["win_rate"], 2 / 5)
        self.assertEqual(combat["avg_dmg_first_5s"], 29 / 5)
        tables = format_behavior_runner_report(report)
        self.assertIn("Clean wins 33.3%", tables)
        self.assertIn("First 5s 4.83", tables)
        self.assertIn("20.0%", tables)
        self.assertIn("5.80", tables)
