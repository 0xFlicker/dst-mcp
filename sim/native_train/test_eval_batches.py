"""Bounded validation must grade the original ordered episodes exactly once."""

import unittest
from contextlib import contextmanager
from unittest.mock import patch

import torch

from .env import MultiScenarioPool, _pack_real_lua_configs, stage_scenarios
from .eval import VAL_SEED_MIN, _validation_batches, evaluate_policy, validation_configs
from .model import DstNativeV1ActorCritic, ModelConfig


class EvalBatchTests(unittest.TestCase):
    def test_full_real_lua_stages_reuse_worker_budget(self):
        for shard, width in (("caves", 22), ("overworld", 29)):
            names = stage_scenarios(shard, "full")
            opts = {"scenario_mix": names, "num_workers": 8}
            configs = validation_configs(shard, 4, VAL_SEED_MIN, True, opts)
            lanes = []
            for batch in _validation_batches(configs, width):
                packed, = _pack_real_lua_configs(batch, pack_workers=8)
                self.assertEqual(packed.num_envs, width)
                self.assertEqual(packed.options["num_workers"], 8)
                lanes.extend(packed.options["lane_scenarios"])
            self.assertEqual(lanes, [name for name in names for _ in range(4)])

    def test_native_report_parity_and_fixed_actor_shape(self):
        model = DstNativeV1ActorCritic(ModelConfig(
            d_model=32, n_layers=1, n_heads=4, gru_dim=48, prefab_buckets=128,
            anim_buckets=64, recipe_buckets=32, emb_dim=8))
        widths = []

        def idle(obs, ids, masks, hx):
            n = len(obs)
            widths.append(n)
            self.assertEqual((len(ids), len(masks), len(hx)), (n, n, n))
            self.assertTrue(masks[:, [0, 9]].all())
            self.assertTrue((hx == (len(widths) - 1) % 3).all())
            return (torch.zeros(n, 4, dtype=torch.uint8), torch.arange(9).expand(n, 9),
                    hx + 1, torch.ones(n, dtype=torch.bool))

        kwargs = dict(shard="all", episodes_per_scenario=3, max_steps=3, actor_fn=idle)
        expected = evaluate_policy(model, **kwargs)
        self.assertEqual(widths, [12] * 3)
        widths.clear()
        opened = []
        create = MultiScenarioPool.from_configs
        active = False

        @contextmanager
        def tracked(configs, lib_path):
            nonlocal active
            self.assertFalse(active)
            active = True
            opened.append(sum(c.num_envs for c in configs))
            with create(configs, lib_path) as pool:
                yield pool
            active = False

        with patch.object(MultiScenarioPool, "from_configs", tracked):
            actual = evaluate_policy(model, **kwargs, max_lanes=5)
        self.assertFalse(active)
        self.assertEqual(opened, [5, 5, 2])
        self.assertEqual(widths, [5] * 9)
        self.assertEqual(actual, expected)
        self.assertTrue(model.training)

    def test_invalid_caps_fail_before_allocation(self):
        for cap in (0, -1, True, 1.5):
            with self.assertRaisesRegex(ValueError, "max_lanes"):
                evaluate_policy(None, max_lanes=cap)
