"""Automated unit tests for `sim/train` (Truth Gate #6 lock, FFI parity, Actor isolation, GRU resets)."""

from __future__ import annotations

import ctypes
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from sim.train import (
    CRITIC_EXTRA_DIM,
    EXPECTED_ENGINE_FINGERPRINT,
    EXPECTED_OBS_SCHEMA_HASH,
    MOVE_ACTIONS,
    OBS_DIM,
    VERB_ACTIONS,
)
from sim.train.dataset import quantize_dir
from sim.train.env import ArenaVecEnv, CEpisodeStats, CSimConfig, ReplayRecorder, SimConfigSpec, load_sim_lib
from sim.train.model import ActorCritic, load_checkpoint, masked_logits, save_checkpoint


class TestSimTrainPipeline(unittest.TestCase):
    def test_abi_and_struct_sizes(self) -> None:
        lib = load_sim_lib()
        self.assertEqual(lib.dst_sim_obs_dim(), OBS_DIM)
        self.assertEqual(lib.dst_sim_critic_extra_dim(), CRITIC_EXTRA_DIM)
        self.assertEqual(lib.dst_sim_move_actions(), MOVE_ACTIONS)
        self.assertEqual(lib.dst_sim_verb_actions(), VERB_ACTIONS)
        self.assertEqual(lib.dst_sim_obs_schema_hash(), EXPECTED_OBS_SCHEMA_HASH)
        self.assertEqual(lib.dst_sim_engine_fingerprint(), EXPECTED_ENGINE_FINGERPRINT)
        self.assertEqual(ctypes.sizeof(CEpisodeStats), 128)
        self.assertEqual(ctypes.sizeof(CSimConfig), 36)

    def test_vec_env_multithread_bit_determinism_and_stats(self) -> None:
        cfg = SimConfigSpec(randomize=True, auto_reset=True, max_ticks=90, dense_reward_scale=0.5)
        seeds = np.arange(500, 508, dtype=np.uint64)
        rng = np.random.default_rng(99)
        with ArenaVecEnv(8, num_threads=1, config=cfg) as e1, ArenaVecEnv(8, num_threads=4, config=cfg) as e4:
            o1, c1, mm1, vm1 = e1.reset(seeds)
            o4, c4, mm4, vm4 = e4.reset(seeds)
            np.testing.assert_array_equal(o1, o4)
            np.testing.assert_array_equal(c1, c4)
            np.testing.assert_array_equal(mm1, mm4)
            np.testing.assert_array_equal(vm1, vm4)
            done_cnt = 0
            for _ in range(100):
                mv = rng.integers(0, MOVE_ACTIONS, size=8, dtype=np.uint8)
                vb = rng.integers(0, VERB_ACTIONS, size=8, dtype=np.uint8)
                o1, c1, r1, d1, oc1, mm1, vm1, st1 = e1.step(mv, vb)
                o4, c4, r4, d4, oc4, mm4, vm4, st4 = e4.step(mv, vb)
                np.testing.assert_array_equal(o1, o4)
                np.testing.assert_array_equal(c1, c4)
                np.testing.assert_array_equal(r1, r4)
                np.testing.assert_array_equal(d1, d4)
                np.testing.assert_array_equal(oc1, oc4)
                self.assertEqual(len(st1), len(st4))
                done_cnt += len(st1)
                for s in st1:
                    self.assertEqual(s["takeovers"], 0)
            self.assertGreaterEqual(done_cnt, 16)

    def test_gru_reset_parity_and_mask_safety(self) -> None:
        torch.manual_seed(0)
        model = ActorCritic(hidden_dim=64, arch="gru")
        T, B = 16, 4
        obs = torch.randn(T, B, OBS_DIM)
        pd = torch.zeros(T, B)
        pd[0, 1] = 1.0
        pd[4, 2] = 1.0
        pd[5, 0] = 1.0
        pd[15, 3] = 1.0
        h0 = torch.randn(1, B, 64)
        m_seq, v_seq, h_seq = model.actor.forward_sequence(obs, pd, h0)
        h = h0.clone()
        ms, vs = [], []
        for t in range(T):
            h = h * (1.0 - pd[t]).view(1, B, 1)
            ml, vl, h = model.actor.forward_step(obs[t], h)
            ms.append(ml)
            vs.append(vl)
        self.assertLess((m_seq - torch.stack(ms)).abs().max().item(), 1e-5)
        self.assertLess((v_seq - torch.stack(vs)).abs().max().item(), 1e-5)
        self.assertLess((h_seq - h).abs().max().item(), 1e-5)

        # All-false mask row must NOT produce NaN softmax
        logits = torch.randn(2, VERB_ACTIONS)
        mask = torch.zeros(2, VERB_ACTIONS, dtype=torch.bool)
        mask[0, 0] = True
        ml = masked_logits(logits, mask)
        probs = torch.softmax(ml, dim=-1)
        self.assertTrue(torch.isfinite(probs).all().item())
        self.assertAlmostEqual(float(probs[1, 0].item()), 1.0, places=5)

    def test_checkpoint_schema_lock_and_replay_recorder(self) -> None:
        model = ActorCritic(hidden_dim=64, arch="mlp")
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "test.pt"
            save_checkpoint(ckpt, model, metadata={"test": True})
            loaded, meta = load_checkpoint(ckpt)
            self.assertTrue(meta["test"])
            self.assertEqual(loaded.hidden_dim, 64)
            # Tamper schema hash -> must abort on load
            bad = torch.load(ckpt, weights_only=True)
            bad["obs_schema_hash"] = 0xDEADBEEF
            bad_path = Path(td) / "bad.pt"
            torch.save(bad, bad_path)
            with self.assertRaises(RuntimeError):
                load_checkpoint(bad_path)

            # Replay recorder writes valid JSON
            rep_path = Path(td) / "rep.json"
            with ArenaVecEnv(1, 1, SimConfigSpec(auto_reset=False), with_critic_extra=False) as env:
                env.reset([7])
                with ReplayRecorder(env, 0, "unit_test") as rec:
                    rec.capture(0, 0, "init")
                    env.step([1], [0])
                    rec.capture(1, 0, "step1")
                    rec.write("Ongoing", rep_path)
            text = rep_path.read_text(encoding="utf-8")
            self.assertIn("dst_ag_sim_replay", text)
            self.assertIn("unit_test", text)

    def test_quantize_dir(self) -> None:
        self.assertEqual(quantize_dir(0.0, 0.0), 0)
        self.assertEqual(quantize_dir(1.0, 0.0), 1)
        self.assertEqual(quantize_dir(0.0, 1.0), 5)
        self.assertEqual(quantize_dir(-1.0, 0.0), 9)
        self.assertEqual(quantize_dir(0.0, -1.0), 13)


if __name__ == "__main__":
    unittest.main()
