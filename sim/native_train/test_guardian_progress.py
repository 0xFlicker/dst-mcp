"""Guardian diagnostics use the last decision's HP, before native auto-reset."""

import unittest
from unittest.mock import Mock

import numpy as np
import torch

from . import OBS_SPEC, PRIV_OBS
from .behavior_runner import build_report, format_behavior_runner_report
from .env import DstNativePool, SCENARIOS
from .eval import VAL_SEED_MIN, _evaluate_batch
from .model import DstNativeV1ActorCritic
from .ppo import checkpoint_score
from .test_native_train import SMALL


class GuardianProgressTests(unittest.TestCase):
    def evaluate(self, *, enabled=True, mixed=False, hp=.5):
        with DstNativePool(num_envs=2) as native:
            batch = native.reset()
        priv = np.zeros((2, PRIV_OBS), dtype=np.float32)
        priv[:, 11] = [.75, 1]
        pool = Mock(scenarios=[SCENARIOS[3], SCENARIOS[1 if mixed else 3]],
                    supports_masked_step=True, priv_obs=priv if enabled else None,
                    step_damage=np.zeros(2, np.float32))
        pool.reset.return_value = batch

        def step(actions, *, active_mask):
            first = pool.step.call_count == 1
            pool.outcomes = np.array([2, 0] if first else [0, 2], np.uint8)
            priv[:, 11] = [1, hp if first else 1]
            return (*batch, np.zeros(2, np.float32), (pool.outcomes != 0).astype(np.uint8))

        def actor(obs, ids, masks, hx):
            for actual, expected in zip((obs, ids, masks), batch, strict=True):
                np.testing.assert_array_equal(actual.numpy(), expected)
            return (torch.zeros(2, 4, dtype=torch.uint8), torch.zeros(2, 9),
                    hx, torch.ones(2, dtype=torch.bool))

        pool.step.side_effect = step
        episodes, census = _evaluate_batch(
            DstNativeV1ActorCritic(SMALL), pool, [VAL_SEED_MIN, VAL_SEED_MIN + 1],
            2, None, None, dict(enable_priv_obs=enabled, ticks_per_step=2), True, actor_fn=actor)
        return build_report(episodes, census, dict(passed=32, total=32), spec=OBS_SPEC, backend="real_lua")

    def test_preterminal_progress_and_no_win_selection(self):
        report = self.evaluate()
        self.assertEqual([e["guardian_preterminal_depletion"] for e in report["episodes"]], [.25, .5])
        self.assertEqual(report["overall"]["avg_guardian_preterminal_depletion"], .375)
        self.assertIn("Guardian preterminal HP depletion 37.50%", format_behavior_runner_report(report))
        worse = self.evaluate(hp=.875)
        worse["overall"]["avg_return"] = 50
        self.assertGreater(checkpoint_score(report), checkpoint_score(worse))
        worse["overall"]["win_rate"] = .5
        self.assertGreater(checkpoint_score(worse), checkpoint_score(report))
        report["overall"]["win_rate"] = .5
        worse["overall"]["clean_win_rate"] = .5
        self.assertGreater(checkpoint_score(worse), checkpoint_score(report))

    def test_disabled_and_mixed_preserve_standard_ranking(self):
        disabled = self.evaluate(enabled=False)
        mixed = self.evaluate(mixed=True, hp=float("nan"))
        self.assertNotIn("avg_guardian_preterminal_depletion", disabled["overall"])
        self.assertNotIn("avg_guardian_preterminal_depletion", mixed["overall"])
        self.assertEqual(mixed["tiers"]["ancient_guardian"]["avg_guardian_preterminal_depletion"], .25)
        self.assertEqual(checkpoint_score(mixed), checkpoint_score(disabled))
        self.assertEqual(len(checkpoint_score(mixed)), 12)

    def test_bad_hp_rejected(self):
        for hp in (float("nan"), -.01, 1.01):
            with self.assertRaisesRegex(ValueError, "Guardian HP fraction"):
                self.evaluate(hp=hp)
