"""Unit tests for `sim.train.distill_gru` chunking and GRU distillation loop."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sim.train import (
    EXPECTED_ENGINE_FINGERPRINT,
    EXPECTED_OBS_SCHEMA_HASH,
    MOVE_ACTIONS,
    OBS_DIM,
    VERB_ACTIONS,
)
from sim.train.distill_gru import (
    HarvestedDataset,
    _slice_episode_chunks,
    dagger_distill_to_gru,
    distill_to_gru,
    load_harvested_cache,
)
from sim.train.model import ActorCritic, load_checkpoint, save_checkpoint


class DistillGruTests(unittest.TestCase):
    def test_slice_episode_chunks_respects_episode_boundaries(self) -> None:
        ep_ids = np.array([0] * 10 + [1] * 5, dtype=np.int32)
        chunks = _slice_episode_chunks(ep_ids, seq_len=6)
        self.assertEqual(chunks, [(0, 6), (6, 10), (10, 15)])
        with self.assertRaises(ValueError):
            _slice_episode_chunks(ep_ids, seq_len=0)
        with self.assertRaises(ValueError):
            _slice_episode_chunks(ep_ids, seq_len=-4)

    def test_distill_to_gru_trains_and_saves_schema_locked_checkpoint(self) -> None:
        rng = np.random.default_rng(7)
        n = 48
        obs = rng.normal(0.0, 0.2, size=(n, OBS_DIM)).astype(np.float32)
        mp = np.full((n, MOVE_ACTIONS), 1.0 / MOVE_ACTIONS, dtype=np.float32)
        vp = np.zeros((n, VERB_ACTIONS), dtype=np.float32)
        vp[:, 0] = 0.8
        vp[:, 1] = 0.2
        ma = rng.integers(0, MOVE_ACTIONS, size=(n,), dtype=np.int64)
        va = np.zeros((n,), dtype=np.int64)
        vm = np.ones((n, VERB_ACTIONS), dtype=np.uint8)
        ep = np.array([0] * 24 + [1] * 24, dtype=np.int32)
        ds = HarvestedDataset(obs=obs, move_probs=mp, verb_probs=vp, move_acts=ma, verb_acts=va, verb_masks=vm, ep_ids=ep, meta={"unit": True})
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = distill_to_gru(
                ds,
                hidden_dim=32,
                arch="gru",
                epochs=2,
                batch_size=4,
                seq_len=16,
                human_mix_weight=0.0,
                device_str="cpu",
                out_dir=Path(tmp),
                eval_seeds=1,
                demos_dir=None,
            )
            self.assertTrue(ckpt.is_file())
            model, meta = load_checkpoint(ckpt, device="cpu", load_critic=False)
            self.assertEqual(model.arch, "gru")
            self.assertEqual(model.hidden_dim, 32)
            self.assertEqual(meta["stage"], "distill")

    def test_unbury_verb_logit_gaps_raises_buried_verbs_without_flipping_argmax(self) -> None:
        import torch
        from sim.train.model import ActorCritic

        model = ActorCritic(hidden_dim=32, arch="gru")
        vl = torch.zeros((64, VERB_ACTIONS), dtype=torch.float32)
        vl[:, 0] = 2.0
        vl[:, 10] = -6.0  # gap = -8.0 (buried!)
        vm = torch.ones((64, VERB_ACTIONS), dtype=torch.uint8)
        before_b = float(model.actor.verb_head.bias[10].item())
        boosts = model.actor.unbury_verb_logit_gaps(
            vl, vm, target_p90_gap=-2.2, trigger_p90_gap=-4.0, cap_max_gap=-1.5, max_boost=6.0
        )
        self.assertIn(10, boosts)
        self.assertAlmostEqual(boosts[10], 5.8, places=2)
        self.assertAlmostEqual(float(model.actor.verb_head.bias[10].item()) - before_b, 5.8, places=2)
        self.assertNotIn(0, boosts)
        # Verify cap_max_gap (p99) prevents flipping argmax when top tail is already close
        vl2 = vl.clone()
        vl2[:2, 10] = 0.0  # top 2/64 (>1%) at gap=-2.0 -> p99=-2.0 -> safe_delta <= -1.5 - (-2.0) = 0.5
        b2_before = float(model.actor.verb_head.bias[10].item())
        boosts2 = model.actor.unbury_verb_logit_gaps(
            vl2, vm, target_p90_gap=-2.2, trigger_p90_gap=-4.0, cap_max_gap=-1.5, max_boost=6.0
        )
        self.assertAlmostEqual(boosts2[10], 0.5, places=2)
        self.assertAlmostEqual(float(model.actor.verb_head.bias[10].item()) - b2_before, 0.5, places=2)

    def test_dagger_distill_to_gru_runs_and_saves_schema_locked_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t_ckpt = Path(tmp) / "teacher_mlp.pt"
            save_checkpoint(t_ckpt, ActorCritic(hidden_dim=32, arch="mlp"), metadata={"stage": "unit"})
            s_ckpt = dagger_distill_to_gru(
                t_ckpt,
                hidden_dim=32,
                arch="gru",
                rounds=2,
                num_envs=4,
                num_threads=2,
                rollout_len=8,
                train_epochs=1,
                num_minibatches=2,
                device_str="cpu",
                out_dir=Path(tmp) / "out",
                eval_seeds=1,
            )
            self.assertTrue(s_ckpt.is_file())
            stu, meta = load_checkpoint(s_ckpt, device="cpu", load_critic=False)
            self.assertEqual(stu.arch, "gru")
            self.assertEqual(meta["stage"], "dagger_distill")

    def test_dagger_handles_non_divisible_and_small_num_envs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t_ckpt = Path(tmp) / "teacher_mlp.pt"
            save_checkpoint(t_ckpt, ActorCritic(hidden_dim=32, arch="mlp"), metadata={"stage": "unit"})
            # num_envs=5 < num_minibatches=8 (and non-divisible) must not drop envs or produce empty slices/NaNs
            s_ckpt = dagger_distill_to_gru(
                t_ckpt,
                hidden_dim=32,
                arch="gru",
                rounds=1,
                num_envs=5,
                num_threads=2,
                rollout_len=6,
                train_epochs=1,
                num_minibatches=8,
                device_str="cpu",
                out_dir=Path(tmp) / "out_small",
                eval_seeds=1,
            )
            stu, _ = load_checkpoint(s_ckpt, device="cpu", load_critic=False)
            for p in stu.actor.parameters():
                self.assertTrue(bool(np.all(np.isfinite(p.detach().numpy()))))

    def test_load_harvested_cache_validates_schema_and_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            def _write_cache(name: str, meta: dict) -> Path:
                p = Path(tmp) / name
                np.savez_compressed(
                    p,
                    obs=np.zeros((4, OBS_DIM), dtype=np.float32),
                    move_probs=np.full((4, MOVE_ACTIONS), 1.0 / MOVE_ACTIONS, dtype=np.float32),
                    verb_probs=np.full((4, VERB_ACTIONS), 1.0 / VERB_ACTIONS, dtype=np.float32),
                    move_acts=np.zeros((4,), dtype=np.int64),
                    verb_acts=np.zeros((4,), dtype=np.int64),
                    verb_masks=np.ones((4, VERB_ACTIONS), dtype=np.uint8),
                    ep_ids=np.zeros((4,), dtype=np.int32),
                    meta_json=json.dumps(meta),
                )
                return p

            good = _write_cache(
                "good.npz",
                {
                    "obs_schema_hash": EXPECTED_OBS_SCHEMA_HASH,
                    "engine_fingerprint": EXPECTED_ENGINE_FINGERPRINT,
                    "clean_wins": 1,
                },
            )
            ds = load_harvested_cache(good)
            self.assertEqual(len(ds.obs), 4)

            bad_fp = _write_cache(
                "bad_fp.npz",
                {
                    "obs_schema_hash": EXPECTED_OBS_SCHEMA_HASH,
                    "engine_fingerprint": EXPECTED_ENGINE_FINGERPRINT ^ 1,
                },
            )
            with self.assertRaises(ValueError):
                load_harvested_cache(bad_fp)

            bad_schema = _write_cache(
                "bad_schema.npz",
                {
                    "obs_schema_hash": EXPECTED_OBS_SCHEMA_HASH ^ 1,
                    "engine_fingerprint": EXPECTED_ENGINE_FINGERPRINT,
                },
            )
            with self.assertRaises(ValueError):
                load_harvested_cache(bad_schema)

    def test_load_distill_teacher_prior_rev_uses_weights_only_and_checks_schema(self) -> None:
        import torch
        from sim.train.distill_gru import _load_distill_teacher

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "prior_rev.pt"
            save_checkpoint(p, ActorCritic(hidden_dim=32, arch="mlp"), metadata={"stage": "unit"})
            ck = torch.load(p, map_location="cpu", weights_only=True)
            ck["engine_fingerprint"] = EXPECTED_ENGINE_FINGERPRINT ^ 0xFF
            torch.save(ck, p)
            # Strict mode rejects prior rev; allow_prior_rev_teacher accepts with weights_only=True
            with self.assertRaises(RuntimeError):
                _load_distill_teacher(p, torch.device("cpu"), allow_prior_rev_teacher=False)
            teacher = _load_distill_teacher(p, torch.device("cpu"), allow_prior_rev_teacher=True)
            self.assertEqual(teacher.arch, "mlp")
            # Mismatched obs_schema_hash is STILL rejected even with allow_prior_rev_teacher=True!
            ck["obs_schema_hash"] = EXPECTED_OBS_SCHEMA_HASH ^ 1
            torch.save(ck, p)
            with self.assertRaises(ValueError):
                _load_distill_teacher(p, torch.device("cpu"), allow_prior_rev_teacher=True)

    def test_ppo_spider_frac_and_target_kl_guards(self) -> None:
        from sim.train.env import SimConfigSpec
        from sim.train.ppo import _build_training_env_specs, train_ppo

        specs = _build_training_env_specs(
            num_envs=100,
            train_cfg=SimConfigSpec(randomize=True),
            exact_kit_frac=0.80,
            spawn_ruins_nightmare=False,
            spider_frac=0.75,
        )
        # 20 rand + 60 exact Spiders=ON + 20 exact Spiders=OFF
        self.assertEqual([(n, c.randomize, c.spawn_spiders) for n, c in specs], [
            (20, True, True),
            (60, False, True),
            (20, False, False),
        ])
        # Verify target_kl runs cleanly, persists spider_frac/target_kl across resume, and respects vf_coef=0
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = train_ppo(
                run_name="kl_guard_unit",
                arch="gru",
                hidden_dim=16,
                total_steps=32,
                num_envs=4,
                num_threads=2,
                rollout_len=4,
                ppo_epochs=2,
                num_minibatches=2,
                target_kl=1e-6,
                spider_frac=0.75,
                exact_kit_frac=1.0,
                vf_coef=0.0,
                eval_every=2,
                eval_seeds=1,
                stop_after_update=1,
                out_dir=Path(tmp),
                device_str="cpu",
            )
            self.assertTrue(ckpt.is_file())
            latest = Path(tmp) / "kl_guard_unit" / "latest.pt"
            raw = torch.load(latest, map_location="cpu", weights_only=True)
            ts = raw["training_state"]
            self.assertAlmostEqual(float(ts["spider_frac"]), 0.75, places=6)
            self.assertAlmostEqual(float(ts["target_kl"]), 1e-6, places=9)
            critic_before = {k: v.clone() for k, v in raw["critic_state_dict"].items()}

            resumed = train_ppo(
                run_name="kl_guard_unit_res",
                resume_ckpt=str(latest),
                total_steps=32,
                num_envs=4,
                num_threads=2,
                rollout_len=4,
                ppo_epochs=2,
                num_minibatches=2,
                vf_coef=0.0,
                eval_every=2,
                eval_seeds=1,
                out_dir=Path(tmp),
                device_str="cpu",
            )
            self.assertTrue(resumed.is_file())
            raw2 = torch.load(Path(tmp) / "kl_guard_unit_res" / "latest.pt", map_location="cpu", weights_only=True)
            self.assertAlmostEqual(float(raw2["training_state"]["spider_frac"]), 0.75, places=6)
            self.assertAlmostEqual(float(raw2["training_state"]["target_kl"]), 1e-6, places=9)
            for k, v0 in critic_before.items():
                self.assertTrue(torch.equal(v0, raw2["critic_state_dict"][k]), f"critic param {k} changed under vf_coef=0")

    def test_compute_hat_craft_bonus_is_non_farmable_and_capped(self) -> None:
        from sim.train.ppo import _compute_hat_craft_bonus

        # Env 0: low hats (1 -> 2) & skin consumed (7 -> 6) -> pays bonus!
        # Env 1: already has 2 hats (2 -> 3) & skin consumed -> pays 0 (no hoarding!)
        # Env 2: low hats (1 -> 2) on auto-reset terminal step -> pays 0 & resets count!
        # Env 3: low hats (1 -> 2) at cap (3/3) -> pays 0!
        rew, cnt = _compute_hat_craft_bonus(
            prev_hats=np.array([1.0, 2.0, 1.0, 1.0], dtype=np.float32),
            cur_hats=np.array([2.0, 3.0, 2.0, 2.0], dtype=np.float32),
            prev_skins=np.array([7.0, 7.0, 7.0, 4.0], dtype=np.float32),
            cur_skins=np.array([6.0, 6.0, 6.0, 3.0], dtype=np.float32),
            is_done=np.array([False, False, True, False], dtype=bool),
            ep_hat_crafts=np.array([0, 0, 2, 3], dtype=np.int32),
            hat_craft_bonus=0.80,
            hat_craft_cap=3,
        )
        np.testing.assert_allclose(rew, [0.80, 0.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_array_equal(cnt, [1, 0, 0, 3])

    def test_ppo_cuda_on_device_rollout_packed_actions_and_staged_buffers(self) -> None:
        from unittest import mock
        import torch
        from sim.train import ppo as ppo_mod
        from sim.train.env import ArenaVecEnv
        from sim.train.model import ActorCritic
        from sim.train.ppo import train_ppo

        if not torch.cuda.is_available():
            return
        orig_step = ArenaVecEnv.step
        orig_gae = ppo_mod._compute_gae
        orig_eval_seq = ActorCritic.evaluate_sequences
        rollout_calls = {"n": 0}
        gae_seen: list[tuple[torch.Tensor, torch.Tensor]] = []
        pd_t3_max: list[float] = []

        def _spy_step(self_env, move_acts, verb_acts, collect_stats=False):
            out = orig_step(self_env, move_acts, verb_acts, collect_stats=collect_stats)
            if collect_stats:
                idx = rollout_calls["n"]
                rollout_calls["n"] += 1
                if idx == 2:
                    obs_np, extra_np, rew_np, done_np, out_np, mm_np, vm_np, done_stats = out
                    rew_np = rew_np.copy()
                    done_np = done_np.copy()
                    out_np = out_np.copy()
                    done_np[0] = 1
                    out_np[0] = 3  # WilsonDied
                    rew_np[0] = -10.0005
                    return obs_np, extra_np, rew_np, done_np, out_np, mm_np, vm_np, done_stats
            return out

        def _spy_gae(rew, val, done, last_val, gamma, gae_lambda):
            gae_seen.append((rew.detach().cpu().clone(), done.detach().cpu().clone()))
            return orig_gae(rew, val, done, last_val, gamma, gae_lambda)

        def _spy_eval_seq(self_ac, obs_seq, extra_seq, prev_dones_seq, *args, **kwargs):
            pd_t3_max.append(float(prev_dones_seq[3].max().item()))
            return orig_eval_seq(self_ac, obs_seq, extra_seq, prev_dones_seq, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            with (
                mock.patch.object(ArenaVecEnv, "step", _spy_step),
                mock.patch.object(ppo_mod, "_compute_gae", _spy_gae),
                mock.patch.object(ActorCritic, "evaluate_sequences", _spy_eval_seq),
            ):
                ckpt = train_ppo(
                    run_name="cuda_packed_unit",
                    arch="gru",
                    hidden_dim=32,
                    total_steps=64,
                    num_envs=8,
                    num_threads=2,
                    rollout_len=8,
                    ppo_epochs=1,
                    num_minibatches=2,
                    eval_every=1,
                    eval_seeds=1,
                    out_dir=Path(tmp),
                    device_str="cuda",
                    rollout_device_str="train",
                )
            self.assertEqual(len(gae_seen), 1)
            rew_buf, done_buf = gae_seen[0]
            self.assertLess(float(rew_buf[2, 0].item()), -1.0, "staged death reward was not copied to b_rew")
            self.assertEqual(float(done_buf[2, 0].item()), 1.0, "staged done flag was not copied to b_done")
            self.assertGreater(max(pd_t3_max), 0.5, "staged prev_done reset flag at t+1 did not reach evaluate_sequences")
            self.assertTrue(ckpt.is_file())
            raw = torch.load(ckpt, map_location="cpu", weights_only=True)
            for k, t in raw["actor_state_dict"].items():
                self.assertEqual(t.dtype, torch.float32, f"actor param {k} must stay fp32")
                self.assertTrue(bool(torch.isfinite(t).all()), f"actor param {k} has non-finite values")
            for k, t in raw["critic_state_dict"].items():
                self.assertEqual(t.dtype, torch.float32, f"critic param {k} must stay fp32")
                self.assertTrue(bool(torch.isfinite(t).all()), f"critic param {k} has non-finite values")

    def test_discipline_penalties_are_non_farmable_and_cover_light_torch_overcraft(self) -> None:
        from sim.train import OBS_DIM
        from sim.train.ppo import _compute_discipline_penalties

        obs = np.zeros((5, OBS_DIM), dtype=np.float32)
        v_act = np.zeros((5,), dtype=np.uint8)
        # Env 0: holding torch & ATTACK_AG -> torch_ag_pen
        obs[0, 13] = 1.0
        v_act[0] = 1
        # Env 1: holding lantern inside lit flower_cave (r=8.0, d=2.0 <= 6.8) -> light_in_light_pen
        obs[1, 12] = 1.0
        obs[1, 150] = 2.0 / 25.0
        obs[1, 152] = 8.0 / 10.0
        # Env 2: holding hambat inside lit flower_cave -> 0 penalty
        obs[2, 11] = 1.0
        obs[2, 150] = 1.0 / 25.0
        obs[2, 152] = 8.0 / 10.0
        # Env 3: holding torch in darkness (near flower edge d=7.5 > 8.0-1.2) & crafting 3rd hat (hats=2 -> ok) -> 0
        obs[3, 13] = 1.0
        obs[3, 150] = 7.5 / 25.0
        obs[3, 152] = 8.0 / 10.0
        obs[3, 17] = 2.0 / 4.0
        v_act[3] = 11
        # Env 4: crafting 4th hat (hats=3 >= 2.9) while holding hambat in fresh glow -> overcraft_pen only
        obs[4, 11] = 1.0
        obs[4, 10] = 0.8
        obs[4, 17] = 3.0 / 4.0
        v_act[4] = 11

        pen = _compute_discipline_penalties(
            obs, v_act, torch_ag_pen=0.05, light_in_light_pen=0.004, overcraft_pen=0.15
        )
        self.assertTrue(bool((pen >= 0.0).all()), "discipline penalties must be strictly non-negative")
        np.testing.assert_allclose(pen, [0.05, 0.004, 0.0, 0.0, 0.15], atol=1e-6)

        # Torch overcraft & lantern over-refuel checks:
        # crafting when carrying >= 1 torch OR with an active ground torch (`obs[156] > 0.5`),
        # or refueling lantern at >= 78% fuel (`obs[15] >= 0.78`), triggers overcraft_pen.
        obs2 = np.zeros((5, OBS_DIM), dtype=np.float32)
        obs2[0, 18] = 0.0
        obs2[1, 18] = 1.0 / 3.0
        obs2[2, 18] = 0.0
        obs2[2, 156] = 1.0  # tossed burning torch already on the ground!
        obs2[3, 15] = 0.74  # lantern at 74% -> refuel ok
        obs2[4, 15] = 0.82  # lantern at 82% -> clips bulb fuel!
        v2 = np.array([12, 12, 12, 13, 13], dtype=np.uint8)
        pen2 = _compute_discipline_penalties(obs2, v2, overcraft_pen=0.15)
        np.testing.assert_allclose(pen2, [0.0, 0.15, 0.15, 0.0, 0.15], atol=1e-6)

        # Dark unequip check: EQUIP_HAMBAT (verb 4) while holding lantern with no external light
        # is penalized, while DROP_LANTERN (verb 7) or EQUIP_HAMBAT inside a lit flower_cave is 0.
        obs_du = np.zeros((3, OBS_DIM), dtype=np.float32)
        obs_du[:, 12] = 1.0  # holding lantern
        obs_du[2, 152] = 0.6  # Env 2 inside lit flower_cave (r=6u, d=0)
        v_du = np.array([4, 7, 4], dtype=np.uint8)
        pen_du = _compute_discipline_penalties(obs_du, v_du, dark_unequip_pen=0.05)
        np.testing.assert_allclose(pen_du, [0.05, 0.0, 0.0], atol=1e-6)

        # Ground-lantern ambiguity, glowberry combat-vision cutoff (0.65), confirmed ground torch,
        # active swing exemption (`obs[7]=1`), and dark-target attack exemption:
        # Env 0: holding torch next to a ground lantern (`obs[147]=1` can be dark!) -> 0 penalty.
        # Env 1: holding lantern next to a confirmed-lit landed ground torch (`obs[156]=1, obs[159]=1`) -> light_in_light_pen.
        # Env 2: holding lantern with fading glowberry (`obs[10]=0.60 < 0.65` pinhole!) -> 0 penalty.
        # Env 3: holding lantern with fresh glowberry (`obs[10]=0.70 >= 0.65` full vision) -> light_in_light_pen.
        # Env 4: Wilson in lit flower (r=8, d=2) attacking AG in darkness (12u away from flower) -> 0 penalty!
        # Env 5: Wilson in lit flower (r=8, d=2) attacking AG ALSO inside flower (3u away) -> light_in_light_pen!
        # Env 6: Wilson in lit flower holding NONE while `swing_active` (`obs[7]=1`) resolves -> 0 penalty!
        obs3 = np.zeros((7, OBS_DIM), dtype=np.float32)
        v3 = np.zeros((7,), dtype=np.uint8)
        obs3[0, 13] = 1.0
        obs3[0, 15] = 0.8
        obs3[0, 147] = 1.0
        obs3[0, 148] = 1.0 / 25.0
        obs3[1, 12] = 1.0
        obs3[1, 156] = 1.0
        obs3[1, 157] = 1.5 / 25.0
        obs3[1, 159] = 1.0
        obs3[2, 12] = 1.0
        obs3[2, 10] = 0.60
        obs3[3, 12] = 1.0
        obs3[3, 10] = 0.70
        obs3[4, 12] = 1.0
        obs3[4, 150] = 2.0 / 25.0
        obs3[4, 152] = 8.0 / 10.0
        obs3[4, 36] = 1.0
        obs3[4, 37] = 14.0 / 25.0  # 12u from flower (outside r=8!)
        v3[4] = 1
        obs3[5, 12] = 1.0
        obs3[5, 150] = 2.0 / 25.0
        obs3[5, 152] = 8.0 / 10.0
        obs3[5, 36] = 1.0
        obs3[5, 37] = 5.0 / 25.0  # 3u from flower (inside r=8!)
        v3[5] = 1
        obs3[6, 12] = 1.0
        obs3[6, 7] = 1.0  # swing_active
        obs3[6, 150] = 2.0 / 25.0
        obs3[6, 152] = 8.0 / 10.0
        pen3 = _compute_discipline_penalties(obs3, v3, light_in_light_pen=0.004)
        np.testing.assert_allclose(pen3, [0.0, 0.004, 0.0, 0.004, 0.0, 0.004, 0.0], atol=1e-6)

        # Light-release verbs (EQUIP_HAMBAT=4, DROP_LANTERN=7, TOSS_TORCH=14) and approaching a
        # dark stunned AG (StunLoop=obs[51]) from inside a flower must never be penalized;
        # holding lantern inside a flower when stunned AG is ALSO lit is still penalized.
        obs4 = np.zeros((5, OBS_DIM), dtype=np.float32)
        v4 = np.array([4, 7, 14, 0, 0], dtype=np.uint8)
        for i in range(3):
            obs4[i, 12] = 1.0
            obs4[i, 10] = 0.80  # fresh glowberry
        # Env 3: Wilson in flower, stunned AG in darkness 12u away -> 0 penalty
        obs4[3, 12] = 1.0
        obs4[3, 150] = 2.0 / 25.0
        obs4[3, 152] = 8.0 / 10.0
        obs4[3, 36] = 1.0
        obs4[3, 37] = 14.0 / 25.0
        obs4[3, 51] = 1.0  # StunLoop
        # Env 4: Wilson in flower, stunned AG ALSO in flower 3u away -> penalized
        obs4[4, 12] = 1.0
        obs4[4, 150] = 2.0 / 25.0
        obs4[4, 152] = 8.0 / 10.0
        obs4[4, 36] = 1.0
        obs4[4, 37] = 5.0 / 25.0
        obs4[4, 51] = 1.0  # StunLoop
        pen4 = _compute_discipline_penalties(obs4, v4, light_in_light_pen=0.004)
        np.testing.assert_allclose(pen4, [0.0, 0.0, 0.0, 0.0, 0.004], atol=1e-6)

    def test_clean_rev9_teacher_verb_probs_blocks_torch_ag_and_overcraft(self) -> None:
        import torch
        from sim.train import OBS_DIM, VERB_ACTIONS
        from sim.train.distill_gru import _clean_rev9_teacher_verb_probs

        obs = torch.zeros((3, OBS_DIM), dtype=torch.float32)
        vm = torch.ones((3, VERB_ACTIONS), dtype=torch.uint8)
        vp = torch.zeros((3, VERB_ACTIONS), dtype=torch.float32)

        # Row 0: holding torch, teacher puts 0.7 on ATTACK_AG (1) and 0.3 on NONE (0) -> redirected to EQUIP_HAMBAT (4)
        obs[0, 13] = 1.0
        vp[0, 1] = 0.7
        vp[0, 0] = 0.3
        # Row 1: already has 1 carried torch, teacher puts 1.0 on CRAFT_TORCH (12) -> falls back to NONE (0)
        obs[1, 18] = 1.0 / 3.0
        vp[1, 12] = 1.0
        # Row 2: 0 carried + 0 ground torches, teacher puts 0.8 on CRAFT_TORCH (12), 0.2 on NONE (0) -> preserved!
        vp[2, 12] = 0.8
        vp[2, 0] = 0.2

        cleaned = _clean_rev9_teacher_verb_probs(obs, vm, vp)
        self.assertAlmostEqual(float(cleaned[0, 1].item()), 0.0, places=6)
        self.assertAlmostEqual(float(cleaned[0, 4].item()), 0.7, places=6)
        self.assertAlmostEqual(float(cleaned[0, 0].item()), 0.3, places=6)
        self.assertAlmostEqual(float(cleaned[1, 12].item()), 0.0, places=6)
        self.assertAlmostEqual(float(cleaned[1, 0].item()), 1.0, places=6)
        self.assertAlmostEqual(float(cleaned[2, 12].item()), 0.8, places=6)
        self.assertTrue(torch.allclose(cleaned.sum(dim=-1), torch.ones(3), atol=1e-6))

    def test_compute_bluecap_heal_bonus_is_non_farmable_and_gated(self) -> None:
        from sim.train.ppo import _compute_bluecap_heal_bonus, _validate_bluecap_heal_bonus

        # Non-farmability guard: bonus + 20*hp_heal_coef must stay <= 0.9 * 20 * hp_loss_coef
        self.assertAlmostEqual(_validate_bluecap_heal_bonus(0.50, 0.032, 0.0), 0.50)
        with self.assertRaises(ValueError):
            _validate_bluecap_heal_bonus(0.60, 0.032, 0.0)  # 0.60 > 0.576
        with self.assertRaises(ValueError):
            _validate_bluecap_heal_bonus(0.20, 0.0, 0.0)

        # Env 0: high HP (110) + sane (80) eats bluecap -> 0 bonus (don't crash sanity in P1!)
        # Env 1: critical HP (45) + sane (60) eats bluecap -> +0.50 bonus
        # Env 2: hurt HP (78) + insane (12) eats bluecap -> +0.50 bonus
        # Env 3: critical HP (40) already at cap (3) -> 0 bonus
        # Env 4: terminal auto-reset (is_done=True) -> 0 bonus & resets counter to 0
        # Env 5: HP increased without consuming bluecap -> 0 bonus
        prev_hp = np.array([110.0, 45.0, 78.0, 40.0, 40.0, 40.0], dtype=np.float32)
        cur_hp = np.array([130.0, 65.0, 98.0, 60.0, 150.0, 60.0], dtype=np.float32)
        prev_san = np.array([80.0, 60.0, 12.0, 10.0, 10.0, 10.0], dtype=np.float32)
        prev_blues = np.array([3.0, 3.0, 2.0, 1.0, 2.0, 3.0], dtype=np.float32)
        cur_blues = np.array([2.0, 2.0, 1.0, 0.0, 3.0, 3.0], dtype=np.float32)
        is_done = np.array([False, False, False, False, True, False], dtype=bool)
        ep_cnt = np.array([0, 1, 2, 3, 2, 0], dtype=np.int32)
        bonus, next_cnt = _compute_bluecap_heal_bonus(
            prev_hp, cur_hp, prev_san, prev_blues, cur_blues, is_done, ep_cnt,
            bluecap_heal_bonus=0.50, bluecap_heal_cap=3,
        )
        np.testing.assert_allclose(bonus, [0.0, 0.50, 0.50, 0.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_array_equal(next_cnt, [0, 2, 3, 3, 0, 0])

    def test_compute_wall_push_penalty_is_non_farmable_and_gated(self) -> None:
        from sim.train.ppo import _compute_wall_push_penalty

        # Env 0: pushing move=9, v=0, !busy/!swing/!flinch, post speed=0.0 -> penalized!
        # Env 1: pushing move=9, v=0, normal speed=0.95 -> 0 penalty
        # Env 2: move=0 (standing still intentionally) -> 0 penalty
        # Env 3: move=9 while busy (crafting/eating) -> 0 penalty
        # Env 4: move=9 with v=1 (ATTACK_AG) -> 0 penalty
        # Env 5: terminal step (is_done=True) -> 0 penalty
        pre = np.zeros((6, OBS_DIM), dtype=np.float32)
        post = np.zeros((6, OBS_DIM), dtype=np.float32)
        post[1, 3] = 0.95
        pre[3, 6] = 1.0  # busy
        m = np.array([9, 9, 0, 9, 9, 9], dtype=np.uint8)
        v = np.array([0, 0, 0, 0, 1, 0], dtype=np.uint8)
        done = np.array([False, False, False, False, False, True], dtype=bool)
        pen = _compute_wall_push_penalty(pre, post, m, v, done, wall_push_pen=0.008)
        np.testing.assert_allclose(pen, [0.008, 0.0, 0.0, 0.0, 0.0, 0.0], atol=1e-6)

    def test_compute_weak_ag_and_dark_swap_penalties(self) -> None:
        from sim.train.ppo import _compute_discipline_penalties

        obs = np.zeros((6, OBS_DIM), dtype=np.float32)
        v = np.array([1, 1, 1, 3, 2, 4], dtype=np.uint8)
        # Row 0: ATTACK_AG holding lantern (obs[12]=1) -> penalized
        obs[0, 12] = 1.0
        # Row 1: ATTACK_AG empty-handed (obs[11..13]=0) -> penalized
        # Row 2: ATTACK_AG holding hambat (obs[11]=1) -> 0
        obs[2, 11] = 1.0
        # Row 3: ATTACK_NEAREST_CRAWLER (3) holding lantern -> penalized (use hambat!)
        obs[3, 12] = 1.0
        # Row 4: ATTACK_NEAREST_BEAK (2) holding hambat -> 0
        obs[4, 11] = 1.0
        # Row 5: EQUIP_HAMBAT while holding lantern -> 0 (must not suppress lantern usage!)
        obs[5, 12] = 1.0
        pen = _compute_discipline_penalties(obs, v, weak_ag_pen=0.025)
        np.testing.assert_allclose(pen, [0.025, 0.025, 0.0, 0.025, 0.0, 0.0], atol=1e-6)

    def test_compute_shadow_atk_and_cavein_prox_penalties(self) -> None:
        from sim.train.ppo import _compute_cavein_prox_penalty, _compute_shadow_atk_prox_penalty

        obs = np.zeros((3, OBS_DIM), dtype=np.float32)
        done = np.array([False, False, True], dtype=bool)
        # Env 0: Terrorbeak in pre-impact windup (atk=1, aelap=0.2s -> 0.10 < 0.27) at 2.0u -> fires with 1.5x mult
        obs[0, 95] = 1.0
        obs[0, 95 + 3] = 1.0
        obs[0, 95 + 5] = 1.0
        obs[0, 95 + 6] = 0.10
        obs[0, 95 + 8] = 2.0 / 25.0
        # Env 1: Crawler post-impact recovery (aelap=0.6s -> 0.30 >= 0.27) at 2.0u -> 0.0 (allows counter-hit!)
        obs[1, 95] = 1.0
        obs[1, 95 + 5] = 1.0
        obs[1, 95 + 6] = 0.30
        obs[1, 95 + 8] = 2.0 / 25.0
        # Env 2: done -> 0.0
        obs[2, 95] = 1.0
        obs[2, 95 + 3] = 1.0
        obs[2, 95 + 5] = 1.0
        obs[2, 95 + 6] = 0.05
        obs[2, 95 + 8] = 1.0 / 25.0
        p_sh = _compute_shadow_atk_prox_penalty(obs, done, 0.20, radius=4.1)
        self.assertGreater(float(p_sh[0]), 0.14)
        self.assertEqual(float(p_sh[1]), 0.0)
        self.assertEqual(float(p_sh[2]), 0.0)

        # Cavein: Env 0 falling at 1.75u (half of 3.5u -> 0.10); Env 1 settled (falling=0) at 1.0u -> 0.0
        obs[0, 59] = 1.0
        obs[0, 60] = 1.75 / 25.0
        obs[0, 63] = 1.0
        obs[1, 59] = 1.0
        obs[1, 60] = 1.0 / 25.0
        obs[1, 63] = 0.0
        p_ci = _compute_cavein_prox_penalty(obs, done, 0.20, radius=3.5)
        self.assertAlmostEqual(float(p_ci[0]), 0.10, places=5)
        self.assertEqual(float(p_ci[1]), 0.0)
        self.assertEqual(float(p_ci[2]), 0.0)


if __name__ == "__main__":
    unittest.main()
