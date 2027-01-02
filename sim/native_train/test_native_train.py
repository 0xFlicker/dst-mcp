"""Run with -W error, with and without -O, after building dst-rl --release."""

import contextlib
import ctypes as ct
import io
import json
import os
import sys
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from . import (ARG_SLICES, ENT_END, ENT_FEAT, INV_END, MASKS, MOVE_VERBS,
               OBS, OBS_SPEC, PRIV_OBS, SELF_END)
from . import env, record_replay, truth_gate
from .behavior_runner import TIER_TARGETS, VerbCensus, build_report, format_behavior_runner_report
from .env import (ALL_REAL_LUA_SCENARIOS, CAVES_SCENARIOS, CAVES_STAGE_A, CAVES_STAGE_B,
                  OVERWORLD_SCENARIOS, OVERWORLD_STAGE_A, OVERWORLD_STAGE_B, DstNativePool,
                  MultiScenarioPool, PoolConfig, SCENARIOS, ScenarioSpec, library_path,
                  scenario_shard, stage_scenarios, validate_actions, validate_masks)
from .eval import (SCENARIO_DURATIONS, _evaluate_batch, episode_outcome, evaluate_policy,
                   main as eval_main, scenario_configs, validation_configs)
from .model import (DstNativeV1Actor, DstNativeV1ActorCritic, HLGauss, ModelConfig,
                    PrivilegedCriticNet, _run_gru_with_resets, configure_torch_fast,
                    klei_hash, klei_hash_to_bucket, load_actor, load_checkpoint,
                    make_adam_fast, make_autocast, masked_log_probs_and_entropy,
                    save_checkpoint, symexp, symlog)
from .ppo import (Curriculum, PPOConfig, RolloutCollector, _aux_loss, _build_rollout_step_fn,
                  _check_compile_device, _make_pool, _microbatch_denoms, _risk_loss,
                  checkpoint_score, compute_gae, compute_risk_targets, main as ppo_main,
                  ppo_update, recurrent_minibatches, risk_horizon_steps, schedule, train_ppo)
from .replay_io import (default_telemetry_suffix, export_episode_telemetry,
                        read_telemetry_lines, telemetry_step)

SMALL = ModelConfig(d_model=32, n_layers=1, n_heads=4, gru_dim=48,
                    prefab_buckets=128, anim_buckets=64, recipe_buckets=32, emb_dim=8)


class AbiTests(unittest.TestCase):
    def test_checked_release_abi_and_optimized_adversaries(self):
        self.assertEqual(truth_gate.abi_gate(None)["fields"], OBS_SPEC)
        truth_gate.ffi_adversaries(None)
        self.assertTrue(truth_gate.optimized_ffi_gate(None)["optimized"])

    def test_reject_each_abi_field_before_allocating(self):
        for i, (name, _) in enumerate(env.DstPoolObsSpec._fields_):
            with self.subTest(name=name):
                lib = Mock()
                def bad_spec(ptr):
                    ct.cast(ptr, ct.POINTER(env.DstPoolObsSpec))[0] = env.DstPoolObsSpec(*OBS_SPEC)
                    setattr(ct.cast(ptr, ct.POINTER(env.DstPoolObsSpec)).contents, name, 100 + i)
                    return 0
                lib.dst_pool_obs_spec.side_effect = bad_spec
                with patch.object(ct, "CDLL", return_value=lib), self.assertRaisesRegex(RuntimeError, name):
                    DstNativePool(num_envs=2)
                lib.dst_pool_create.assert_not_called()

    def test_borrowed_views_snapshots_and_selective_reset(self):
        with DstNativePool(library_path(), 3, scenario=0) as pool:
            self.assertIsNone(pool.priv_obs)
            before = pool.reset(seeds=np.array([42, 21, 77], np.uint64))
            borrowed = pool.views
            self.assertEqual([a.dtype for a in borrowed], [np.float32, np.uint32, np.uint8])
            for original, view in zip(before, borrowed):
                self.assertFalse(np.shares_memory(original, view))
                self.assertFalse(view.flags.writeable)
            act = np.zeros((3, 8), np.uint8)[:, ::2]
            act[:, 0] = 1
            after = pool.step(act)
            self.assertFalse(np.array_equal(before[0], borrowed[0]))
            np.testing.assert_array_equal(after[0], borrowed[0])
            selective = pool.reset(np.array([0, 1, 0], np.uint8), np.array([23, 21, 22], np.uint64), copy=False)
            for x, y, z in zip(selective, before, after):
                np.testing.assert_array_equal(x[1], y[1])
                np.testing.assert_array_equal(x[[0, 2]], z[[0, 2]])
            self.assertTrue(np.shares_memory(selective[0], borrowed[0]))
            spec = pool.spec
            spec.flat_obs_dim = 7
            self.assertEqual(pool.spec.as_tuple(), OBS_SPEC)
            view_slice = borrowed[0][:, 5]
        np.testing.assert_array_equal(view_slice, np.ones(3))
        with self.assertRaises(RuntimeError):
            _ = pool.views

    def test_optional_abi_json_constructor_and_privileged_borrow(self):
        # Keep the real step/reset/destroy functions. Simulate only new symbols.
        lib = ct.CDLL(str(library_path()))
        cfg = PoolConfig(2, SCENARIOS[2], seed=22, real_lua=True, options={"workers": 2})
        def create(raw):
            obj = json.loads(raw)
            self.assertEqual(obj, dict(num_envs=2, scenario=2, seed=22, real_lua=True, workers=2))
            return lib.dst_pool_create(2, 2, 22)
        lib.dst_pool_create_with_config = Mock(side_effect=create)
        raw = (ct.c_float * (2 * PRIV_OBS))()
        out_buf = (ct.c_uint8 * 2)()
        lib.dst_pool_priv_ptr = Mock(return_value=ct.cast(raw, ct.POINTER(ct.c_float)))
        lib.dst_pool_outcomes_ptr = Mock(return_value=ct.addressof(out_buf))
        def spec(out):
            ct.cast(out, ct.POINTER(env.DstPoolPrivSpec))[0] = env.DstPoolPrivSpec(1, 16, 32, 16, 528)
            return 0
        lib.dst_pool_priv_spec = Mock(side_effect=spec)
        with patch.object(ct, "CDLL", return_value=lib):
            with DstNativePool.from_config(cfg) as pool:
                self.assertEqual(pool.priv_obs.shape, (2, 528))
                raw[528] = 3.25
                self.assertEqual(pool.priv_obs[1, 0], 3.25)
                self.assertFalse(pool.priv_obs.flags.writeable)
            lib.dst_pool_priv_spec.side_effect = lambda _: 0
            with self.assertRaisesRegex(RuntimeError, "privileged observation ABI"):
                DstNativePool.from_config(cfg)
            lib.dst_pool_priv_ptr.return_value = None
            with DstNativePool.from_config(cfg) as pool:
                self.assertIsNone(pool.priv_obs)

    def test_outcomes_borrow_batch_refresh_and_alias_preflight(self):
        lib = ct.CDLL(str(library_path()))
        a, b = (ct.c_uint8 * 2)(), (ct.c_uint8 * 1)()
        lib.dst_pool_outcomes_ptr = Mock(side_effect=[ct.addressof(a), ct.addressof(b), None])
        with patch.object(ct, "CDLL", return_value=lib), DstNativePool(num_envs=2) as first, \
                DstNativePool() as second, DstNativePool() as missing:
            self.assertEqual(lib.dst_pool_outcomes_ptr.argtypes, [ct.c_void_p])
            self.assertIs(lib.dst_pool_outcomes_ptr.restype, ct.c_void_p)
            self.assertIsNone(missing.outcomes)
            self.assertIsNone(MultiScenarioPool([missing]).outcomes)
            with self.assertRaisesRegex(ValueError, "outcome availability"):
                MultiScenarioPool([first, missing])
            pool = MultiScenarioPool([first, second])
            pool.reset()
            view = pool.outcomes
            self.assertEqual(view.shape, (3,))
            self.assertEqual(view.dtype, np.uint8)
            self.assertFalse(view.flags.writeable)
            with self.assertRaises(ValueError):
                first.outcomes.setflags(write=True)
            a[0], a[1], b[0] = 4, 1, 3
            self.assertEqual(first.outcomes.tolist(), [4, 1])
            pool.step(np.zeros((3, 4), np.uint8))
            self.assertEqual(view.tolist(), [4, 1, 3])
            a[0], a[1], b[0] = 0, 0, 0
            pool.reset()
            self.assertEqual(view.tolist(), [0, 0, 0])
            for mask in (view, first.outcomes, second.outcomes):
                with self.assertRaisesRegex(ValueError, "overlaps"):
                    pool.reset(mask)
                with self.assertRaisesRegex(ValueError, "overlaps"):
                    pool.step(mask)

    def test_optional_real_constructor_and_fail_closed(self):
        lib = ct.CDLL(str(library_path()))
        core = SimpleNamespace()
        for name in ("obs_spec", "create", "destroy", "obs_ptr", "id_ptr", "mask_ptr", "step", "reset"):
            setattr(core, "dst_pool_" + name, getattr(lib, "dst_pool_" + name))
        # Exercise the optional real-only constructor even when the installed
        # library also exports the higher-priority JSON constructor.
        outcomes_buf = (ct.c_uint8 * 1)(0)
        dmg_buf = (ct.c_float * 1)(0.0)
        real_only = SimpleNamespace(
            **vars(core),
            dst_pool_create_real_lua=Mock(side_effect=core.dst_pool_create),
            dst_pool_outcomes_ptr=Mock(return_value=ct.addressof(outcomes_buf)),
            dst_pool_step_damage_ptr=Mock(return_value=ct.cast(dmg_buf, ct.POINTER(ct.c_float))),
        )
        with patch.object(ct, "CDLL", return_value=real_only):
            with DstNativePool(real_lua=True) as pool:
                self.assertIsNotNone(pool.outcomes)
                self.assertIsNotNone(pool.step_damage)
                pool.step(np.zeros((1, 4), np.uint8))
            real_only.dst_pool_create_real_lua.assert_called_once_with(1, 1, 42)
        real_no_outcomes = SimpleNamespace(
            **vars(core),
            dst_pool_create_real_lua=Mock(side_effect=core.dst_pool_create),
            dst_pool_step_damage_ptr=Mock(return_value=ct.cast(dmg_buf, ct.POINTER(ct.c_float))),
        )
        with patch.object(ct, "CDLL", return_value=real_no_outcomes):
            with self.assertRaisesRegex(RuntimeError, "dst_pool_outcomes_ptr"):
                DstNativePool(real_lua=True)
        real_null_outcomes = SimpleNamespace(
            **vars(core),
            dst_pool_create_real_lua=Mock(side_effect=core.dst_pool_create),
            dst_pool_outcomes_ptr=Mock(return_value=None),
            dst_pool_step_damage_ptr=Mock(return_value=ct.cast(dmg_buf, ct.POINTER(ct.c_float))),
        )
        with patch.object(ct, "CDLL", return_value=real_null_outcomes):
            with self.assertRaisesRegex(RuntimeError, "dst_pool_outcomes_ptr"):
                DstNativePool(real_lua=True)
        # F-003: Missing or NULL dst_pool_step_damage_ptr must fail fast instead of falling back.
        real_no_damage = SimpleNamespace(
            **vars(core),
            dst_pool_create_real_lua=Mock(side_effect=core.dst_pool_create),
            dst_pool_outcomes_ptr=Mock(return_value=ct.addressof(outcomes_buf)),
        )
        with patch.object(ct, "CDLL", return_value=real_no_damage):
            with self.assertRaisesRegex(RuntimeError, "dst_pool_step_damage_ptr"):
                DstNativePool(real_lua=True)
        real_null_damage = SimpleNamespace(
            **vars(core),
            dst_pool_create_real_lua=Mock(side_effect=core.dst_pool_create),
            dst_pool_outcomes_ptr=Mock(return_value=ct.addressof(outcomes_buf)),
            dst_pool_step_damage_ptr=Mock(return_value=None),
        )
        with patch.object(ct, "CDLL", return_value=real_null_damage):
            with self.assertRaisesRegex(RuntimeError, "dst_pool_step_damage_ptr"):
                DstNativePool(real_lua=True)
        with patch.object(ct, "CDLL", return_value=core):
            with self.assertRaisesRegex(RuntimeError, "dst_pool_step_damage_ptr"):
                DstNativePool()
            with self.assertRaisesRegex(RuntimeError, "real Lua"):
                DstNativePool(real_lua=True)
            with self.assertRaisesRegex(RuntimeError, "with_config"):
                DstNativePool(options={"workers": 3})
        with self.assertRaises(ValueError):
            PoolConfig(1, options={"num_envs": 500})
        self.assertEqual(PoolConfig(1, ScenarioSpec(20, "cv_future", "caves", True)).spec.scenario_id, 20)

    def test_heterogeneous_batch_and_atomic_rejection(self):
        with self.assertRaises(ValueError):
            MultiScenarioPool.for_shard("all", 4, seed=-1)
        with self.assertRaises(TypeError):
            PoolConfig(4, options=["bad"])
        for shard, expected in (("all", [0, 0, 1, 2, 3]), ("overworld", [0, 0, 0, 1, 1]),
                                ("caves", [2, 2, 2, 3, 3])):
            with MultiScenarioPool.for_shard(shard, 5) as pool:
                self.assertEqual([s.scenario_id for s in pool.scenarios], expected)
                obs, ids, masks = pool.reset()
                self.assertIsNone(pool.priv_obs)
                validate_masks(masks)
                a = np.zeros((5, 4), np.uint8)
                a[0, 0] = 1
                a[-1, 2] = 1
                with self.assertRaises(ValueError):
                    pool.step(a)
                np.testing.assert_array_equal(pool.pools[0].views[0], obs[pool.slices[0]])
                a[-1] = 0
                new = pool.step(a)
                self.assertEqual([x.shape for x in new], [(5, OBS), (5, 120), (5, 2250), (5,), (5,)])
                self.assertFalse(np.array_equal(new[0], obs))

    def test_reset_validates_every_slice_before_mutation(self):
        with MultiScenarioPool.for_shard("overworld", 2) as pool:
            before = pool.reset()[0][:1]
            pool.step(np.zeros((2, 4), np.uint8))
            current = pool.pools[0].views[0].copy()
            self.assertFalse(np.array_equal(before, current))
            with self.assertRaisesRegex(ValueError, "binary"):
                pool.reset(np.array([1, 2], np.uint8))
            np.testing.assert_array_equal(pool.pools[0].views[0], current)
            pool.pools[1].close()
            with self.assertRaisesRegex(RuntimeError, "closed"):
                pool.reset()
            np.testing.assert_array_equal(pool.pools[0].views[0], current)

    def test_component_output_aliases_rejected_before_first_mutation(self):
        with MultiScenarioPool.for_shard("overworld", 2) as pool, MultiScenarioPool.for_shard("overworld", 2) as control:
            actions = np.zeros((2, 4), np.uint8)
            for batch in (pool, control):
                batch.reset()
                batch.step(actions)
            first, later = pool.pools
            outputs = (*first.views, first._rewards, first._dones)
            before = [x.copy() for x in outputs]
            obs = later.views[0].ravel()
            zeros = np.flatnonzero((obs[:-1] == 0) & (obs[1:] == 0))[0]
            borrowed = obs[zeros:zeros + 2].view(np.uint8)
            for call in (lambda: pool.reset(seeds=obs[:4].view(np.uint64)),
                         lambda: pool.reset(env_mask=borrowed[:2]),
                         lambda: pool.step(borrowed.reshape(2, 4))):
                with self.assertRaisesRegex(ValueError, "overlaps"):
                    call()
                for actual, expected in zip(outputs, before):
                    np.testing.assert_array_equal(actual, expected)
            for actual, expected in zip(pool.step(actions), control.step(actions)):
                np.testing.assert_array_equal(actual, expected)

    def test_rust_hashes_and_slot_buckets(self):
        with DstNativePool(num_envs=1) as pool:
            _, ids, _ = pool.reset()
        for slot, name in ((0, "AXE"), (1, "footballhat"), (2, "armorwood"), (32, "SpIder")):
            self.assertEqual(klei_hash(name), int(ids[0, slot]))
        self.assertEqual(klei_hash(""), 0)
        self.assertNotEqual(klei_hash("Ä"), klei_hash("ä"))
        x = torch.tensor([0, 1, 0xFFFFFFFF, 0xF118E223], dtype=torch.uint32)
        self.assertEqual(klei_hash_to_bucket(x, 4096).tolist(),
                         [0] + [1 + ((i * 2654435761) & 0xFFFFFFFF) % 4095 for i in x.tolist()[1:]])


class PolicyTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(127)
        self.actor = DstNativeV1Actor(SMALL)
        self.batch = truth_gate.adversarial_batch()

    def test_joint_mass_entropy_and_derivatives(self):
        proof = truth_gate.entropy_gate(self.actor)
        self.assertLess(proof["max_diff"], 1e-6)
        self.assertEqual(proof["actions"], 135 + 2721)
        out = self.actor(*self.batch, return_factors=True)
        self.assertEqual(out["arg2_cond"].shape, (3, 2, 32, 32))
        self.assertEqual(out["log_prob"].dtype, torch.float64)
        self.assertIsNot(self.actor.inv_equip_head, self.actor.inv_use_head)
        out["entropy"].sum().backward()
        for head in (self.actor.verb_head, self.actor.move_head, self.actor.inv_equip_head,
                     self.actor.inv_use_head, self.actor.arg1_q, self.actor.arg2_q, self.actor.arg2_ent_k):
            self.assertTrue(torch.isfinite(head.weight.grad).all())
            self.assertGreater(head.weight.grad.norm().item(), 0)

    def test_conditional_entropy_reg_does_not_bribe_verb_head(self):
        self.actor.zero_grad(set_to_none=True)
        out = self.actor(*self.batch)
        torch.testing.assert_close(out["ent_move_reg"], out["ent_move"])
        torch.testing.assert_close(out["ent_arg_reg"], out["ent_arg"])
        self.assertEqual(out["ent_move_reg"].dtype, torch.float32)
        self.assertEqual(out["ent_arg_reg"].dtype, torch.float32)
        (out["ent_move_reg"] + out["ent_arg_reg"]).sum().backward()
        self.assertIsNone(self.actor.verb_head.weight.grad)
        self.assertIsNone(self.actor.verb_head.bias.grad)
        for head in (self.actor.move_head, self.actor.inv_equip_head, self.actor.inv_use_head,
                     self.actor.arg1_q, self.actor.arg2_q, self.actor.arg2_ent_k):
            self.assertIsNotNone(head.weight.grad)
            self.assertTrue(torch.isfinite(head.weight.grad).all())
            self.assertGreater(head.weight.grad.norm().item(), 0)

        # Verify ap.detach(): asymmetric arg2 fanout must not bias arg1_q at uniform arg1 probs.
        obs, ids, _ = truth_gate.adversarial_batch(1)
        asym = torch.zeros(1, MASKS, dtype=torch.uint8)
        asym[0, 0] = 1      # move STOP legal
        asym[0, 9] = 1      # verb NONE legal
        asym[0, 9 + 7] = 1  # verb INV_APPLY_WORLD legal
        base = 178 + 1024   # INV_APPLY_WORLD pair mask [32, 32]
        asym[0, base + 0 * 32 + 0] = 1              # arg1 slot 0: 1 arg2 target (bh = 0)
        asym[0, base + 1 * 32:base + 1 * 32 + 16] = 1  # arg1 slot 1: 16 arg2 targets (bh = ln 16)
        actor = DstNativeV1Actor(SMALL)
        with torch.no_grad():
            actor.arg1_q.weight.zero_()
            actor.arg1_q.bias.zero_()
        actor.zero_grad(set_to_none=True)
        out_asym = actor(obs, ids, asym)
        out_asym["ent_arg"].sum().backward(retain_graph=True)
        biased_norm = actor.arg1_q.weight.grad.norm().item()
        self.assertGreater(biased_norm, 1e-4)
        actor.zero_grad(set_to_none=True)
        out_asym["ent_arg_reg"].sum().backward()
        self.assertLess(actor.arg1_q.weight.grad.norm().item(), 1e-7)
        self.assertIsNone(actor.verb_head.weight.grad)

        # End-to-end ppo_update with zero advantages and ent_verb=0 leaves verb_head unchanged.
        model = DstNativeV1ActorCritic(replace(SMALL, aux_heads=False))
        with torch.no_grad():
            model.actor.move_head.bias[0] = 3.0
        t_len, b_sz = 4, 2
        obs_t, ids_t, masks_t = (x[:b_sz].unsqueeze(0).expand(t_len, -1, -1).contiguous()
                                 if x.ndim == 2 else x[:b_sz].unsqueeze(0).expand(t_len, -1).contiguous()
                                 for x in self.batch)
        with torch.no_grad():
            init = model(obs_t, ids_t, masks_t)
        rollout = dict(
            obs=obs_t, ids=ids_t, masks=masks_t,
            hx=torch.zeros(t_len, b_sz, SMALL.gru_dim),
            critic_hx=torch.zeros(t_len, b_sz, SMALL.gru_dim),
            prev_done=torch.zeros(t_len, b_sz, dtype=torch.bool),
            actions=init["actions"], log_prob=init["log_prob"],
            adv=torch.zeros(t_len, b_sz), returns=torch.zeros(t_len, b_sz),
            rewards=torch.zeros(t_len, b_sz), dones=torch.zeros(t_len, b_sz),
            weights=torch.ones(t_len, b_sz),
            risk_win_target=torch.zeros(t_len, b_sz), risk_win_valid=torch.zeros(t_len, b_sz, dtype=torch.bool),
            risk_death_target=torch.zeros(t_len, b_sz), risk_death_valid=torch.zeros(t_len, b_sz, dtype=torch.bool),
            risk_dmg_target=torch.zeros(t_len, b_sz), risk_dmg_valid=torch.zeros(t_len, b_sz, dtype=torch.bool),
        )
        cfg = PPOConfig(lr=0.05, ppo_epochs=1, bptt_len=4, num_minibatches=1,
                        ent_verb=0.0, ent_move=0.05, ent_arg=0.05)
        w_before = model.actor.verb_head.weight.detach().clone()
        b_before = model.actor.verb_head.bias.detach().clone()
        m_before = model.actor.move_head.weight.detach().clone()
        actor_opt = torch.optim.SGD(model.actor.parameters(), lr=0.1)
        critic_opt = torch.optim.SGD(model.critic.parameters(), lr=0.1)
        ppo_update(model, rollout, actor_opt, critic_opt, cfg, progress=0.0, bf16=False)
        torch.testing.assert_close(model.actor.verb_head.weight, w_before, atol=0, rtol=0)
        torch.testing.assert_close(model.actor.verb_head.bias, b_before, atol=0, rtol=0)
        self.assertGreater((model.actor.move_head.weight - m_before).abs().max().item(), 1e-4)

    def test_move_activation_and_unused_bytes(self):
        obs, ids, masks = truth_gate.adversarial_batch(9)
        actions = torch.zeros(9, 4, dtype=torch.long)
        actions[:, 1] = torch.arange(9)
        actions[list(MOVE_VERBS), 0] = 8
        actions[6:8, 3] = 1
        result = self.actor(obs, ids, masks, actions=actions)
        self.assertEqual(result["move_active"].nonzero().flatten().tolist(), list(MOVE_VERBS))
        ignored = actions.clone()
        ignored[[1, 2, 4, 6, 7, 8], 0] = 2
        rescored = self.actor(obs, ids, masks, actions=ignored)
        torch.testing.assert_close(result["log_prob"], rescored["log_prob"], rtol=0, atol=0)
        for row, col, bad in ((0, 0, -1), (0, 0, 1), (0, 0, 9), (0, 1, 9), (0, 1, -1),
                              (0, 2, 1), (1, 2, -1), (2, 2, 32), (8, 2, 24), (5, 3, 1),
                              (6, 3, 0), (7, 3, 16), (7, 3, 32), (8, 3, -1), (2, 1, 256)):
            with self.subTest(row=row, col=col, bad=bad):
                invalid = actions.clone()
                invalid[row, col] = bad
                with self.assertRaises(ValueError):
                    self.actor(obs, ids, masks, actions=invalid)
        for wrong in (actions.tolist(), actions.float(), actions.bool()):
            with self.assertRaises(TypeError):
                self.actor(obs, ids, masks, actions=wrong)
        with self.assertRaises(ValueError):
            self.actor(obs, ids, masks, actions=actions[:, :3])

    def test_bad_hierarchy_rejected(self):
        obs, ids, masks = self.batch
        for i, value in ((0, 0), (9, 0), (17, 0), (52, 2), (178, 1)):
            m = masks.clone()
            m[0, i] = value
            with self.assertRaises(ValueError):
                self.actor(obs, ids, m)
            with self.assertRaises(ValueError):
                validate_masks(m.numpy())
        bad = obs.clone()
        bad[1, 0] = torch.inf
        with self.assertRaises(ValueError):
            self.actor(bad, ids, masks)

    def test_gumbel_max_no_tensor_reads_and_rescoring(self):
        def forbidden(*args, **kwargs):
            raise RuntimeError("sampling read a scalar on the host")
        with patch.object(torch.Tensor, "item", forbidden), patch.object(torch.Tensor, "__bool__", forbidden), \
                patch.object(torch.Tensor, "tolist", forbidden):
            out = self.actor(*self.batch, validate_inputs=False)
        actions = out["actions"]
        validate_actions(actions.numpy(), self.batch[2].numpy())
        check = self.actor(*self.batch, actions=actions)
        for key in ("actions", "entropy", "log_prob", "ent_verb", "ent_arg", "ent_move",
                    "ent_move_reg", "ent_arg_reg"):
            torch.testing.assert_close(out[key], check[key], atol=0, rtol=0)
        with torch.no_grad():
            self.actor.verb_head.bias.fill_(-99)
        self.actor.enforce_survival_bias_floor()
        self.assertEqual(self.actor.verb_head.bias.tolist(), [-99] + [-6] * 8)

    def test_extreme_logits_and_inactive_rows(self):
        self.assertTrue(truth_gate.extreme_gate()["finite_gradients"])
        with self.assertRaises(ValueError):
            masked_log_probs_and_entropy(torch.zeros(2, 4), torch.zeros(2, 4))
        with self.assertRaises(ValueError):
            masked_log_probs_and_entropy(torch.tensor([[1.79e308, -1.79e308]], dtype=torch.float64),
                                         torch.ones(1, 2))
        x = torch.tensor([[1., torch.nan, -torch.inf], [1., torch.inf, 1.]], requires_grad=True)
        lp, p, h = masked_log_probs_and_entropy(x, torch.tensor([[1, 0, 0], [1, 1, 1]]), torch.tensor([1, 0]))
        self.assertEqual(p.tolist(), [[1., 0., 0.]] * 2)
        self.assertEqual(h.tolist(), [0., 0.])
        (lp.sum() + h.sum()).backward()
        self.assertEqual(x.grad.abs().max().item(), 0)

    def test_spatial_bias_padding_permutation_and_circular_rays(self):
        obs, ids, _ = self.batch
        entities = obs[:, INV_END:ENT_END].view(-1, 32, ENT_FEAT)
        bias = self.actor.spatial_bias(obs, entities)
        self.assertEqual(bias.shape, (3, 4, 89, 89))
        self.assertTrue((bias[:, :, 33:, :] == 0).all())
        self.assertTrue((bias[:, :, :, 33:] == 0).all())
        self.assertFalse(torch.equal(bias[:, :, 0, 1], bias[:, :, 1, 0]))
        swapped = entities.clone()
        swapped[:, [0, 1]] = swapped[:, [1, 0]]
        other = self.actor.spatial_bias(obs, swapped)
        torch.testing.assert_close(other[:, :, 0, 1], bias[:, :, 0, 2])
        torch.testing.assert_close(other[:, :, 1, 2], bias[:, :, 2, 1])
        rays = obs[:, SELF_END - 24:SELF_END].reshape(-1, 3, 8)
        conv = self.actor.rays[:-1]
        torch.testing.assert_close(conv(rays.roll(1, -1)), conv(rays).roll(1, -1))
        obs[:, INV_END] = 0
        ctx = self.actor.encode(obs, ids)[0]
        obs[:, INV_END + 1:INV_END + ENT_FEAT] = 17
        ids[:, 32] = 111
        torch.testing.assert_close(ctx, self.actor.encode(obs, ids)[0], rtol=0, atol=0)

    def test_strict_ctde_and_auxiliary_ownership(self):
        model = DstNativeV1ActorCritic(replace(SMALL, aux_heads=True))
        self.assertEqual(truth_gate.isolation_gate(model)["actor_max_delta"], 0)
        priv = torch.randn(3, 528, requires_grad=True)
        with self.assertRaises(TypeError):
            model.actor(*self.batch, priv_obs=priv)
        result = model(*self.batch, priv_obs=priv)
        self.assertEqual(result["hp_frac"].shape, (3, 32))
        self.assertIn("windup_next", result)
        self.assertIn("incoming_hit", result)
        # Risk Advisor head runs on detached GRU context: zero gradient into actor trunk/verb head.
        model.zero_grad(set_to_none=True)
        (result["p_win"].sum() + result["p_death_5s"].sum() + result["expected_dmg_5s"].sum()).backward(
            retain_graph=True
        )
        self.assertGreater(model.actor.risk_head[0].weight.grad.norm().item(), 0)
        self.assertIsNone(model.actor.verb_head.weight.grad)
        self.assertIsNone(model.actor.gru.weight_ih_l0.grad)
        model.zero_grad(set_to_none=True)
        result["log_prob"].sum().backward()
        self.assertIsNone(priv.grad)
        self.assertTrue(all(p.grad is None for p in model.critic.parameters()))
        result["value"].sum().backward()
        self.assertGreater(priv.grad[:, :16].abs().sum().item(), 0)
        self.assertGreater(priv.grad[:, 16:].abs().sum().item(), 0)
        model.eval()
        without = model(*self.batch, deterministic=True)
        self.assertNotIn("hp_frac", without)
        zero = model(*self.batch, deterministic=True, priv_obs=torch.zeros_like(priv))
        torch.testing.assert_close(without["value"], zero["value"])
        with self.assertRaises(ValueError):
            model.critic(*self.batch[:2], priv_obs=torch.zeros(3, 527))

    def test_risk_advisor_targets_respect_horizon_and_episode_boundaries(self):
        # Lane 0: death at step 4 (horizon=3 -> steps 2,3,4 have death=1; steps 0,1 have death=0),
        # then unfinished tail steps 5..9 (only steps 5..7 have full 3-step survival window).
        # Lane 1: victory at step 2, then unfinished tail steps 3..9.
        dmg = np.zeros((10, 2), dtype=np.float32)
        dmg[:, 0] = [5, 10, 15, 20, 50, 0, 10, 0, 30, 0]
        dmg[:, 1] = [0, 25, 0, 5, 5, 5, 0, 0, 0, 0]
        completed = [(4, 0, 1, 5, -3.0, "death"), (2, 1, 2, 3, 4.0, "victory")]
        t = compute_risk_targets(10, 2, completed, dmg, horizon=3)
        self.assertTrue(t["risk_win_valid"][:5, 0].all())
        self.assertFalse(t["risk_win_valid"][5:, 0].any())
        self.assertEqual(t["risk_win_target"][:5, 0].tolist(), [0., 0., 0., 0., 0.])
        self.assertEqual(t["risk_win_target"][:3, 1].tolist(), [1., 1., 1.])
        self.assertEqual(t["risk_death_target"][:5, 0].tolist(), [0., 0., 1., 1., 1.])
        # Step 4 death dmg must not leak into step 5 tail; step 8,9 lack full 3-step future window.
        self.assertTrue(t["risk_death_valid"][:8, 0].all())
        self.assertFalse(t["risk_death_valid"][8:, 0].any())
        self.assertAlmostEqual(float(t["risk_dmg_target"][2, 0]), (15 + 20 + 50) / 150.0, places=5)
        self.assertAlmostEqual(float(t["risk_dmg_target"][5, 0]), (0 + 10 + 0) / 150.0, places=5)
        self.assertAlmostEqual(float(t["risk_dmg_target"][0, 1]), 25 / 150.0, places=5)


class RecurrentValueTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_fused_gru_spans_match_steps_and_gradients(self):
        gru = torch.nn.GRU(13, 9)
        x = torch.randn(11, 3, 13, requires_grad=True)
        h = torch.randn(1, 3, 9, requires_grad=True)
        prev = torch.zeros(11, 3, dtype=torch.bool)
        prev[[0, 3, 4, 10], [1, 2, 0, 1]] = True
        prev[7] = True
        seq, last = _run_gru_with_resets(gru, x, h, prev)
        carry, ys = h, []
        for t in range(len(x)):
            y, carry = gru(x[t:t+1], carry * (~prev[t]).view(1, 3, 1))
            ys.append(y)
        steps = torch.cat(ys)
        torch.testing.assert_close(seq, steps)
        torch.testing.assert_close(carry, last)
        params = [x, h, *gru.parameters()]
        full_grad = torch.autograd.grad(seq.square().sum(), params)
        step_grad = torch.autograd.grad(steps.square().sum(), params)
        for a, b in zip(full_grad, step_grad, strict=True):
            torch.testing.assert_close(a, b)
        self.assertEqual(full_grad[1][:, 1].abs().sum().item(), 0)

    def test_end_to_end_sequence_replay_and_resets(self):
        model = DstNativeV1ActorCritic(SMALL).eval()
        batch = [x.reshape(6, 3, -1) for x in truth_gate.adversarial_batch(18)]
        prev = torch.tensor([[1, 0, 0], [0, 0, 0], [0, 1, 0], [1, 1, 1], [0, 0, 0], [0, 0, 1]])
        priv = torch.randn(6, 3, PRIV_OBS)
        ah, ch = torch.randn(2, 3, SMALL.gru_dim)
        results = []
        with torch.no_grad():
            a, c = ah, ch
            for t in range(6):
                out = model(*(x[t] for x in batch), hx=a, critic_hx=c, priv_obs=priv[t],
                            deterministic=True, done_mask=prev[t])
                results.append(out)
                a, c = out["next_hx"], out["next_critic_hx"]
            replay = model(*batch, hx=ah, critic_hx=ch, priv_obs=priv, done_mask=prev,
                           actions=torch.stack([r["actions"] for r in results]))
        for key in ("log_prob", "entropy", "actions", "verb_probs", "value", "value_logits"):
            torch.testing.assert_close(replay[key], torch.stack([r[key] for r in results]), atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(replay["next_hx"], a)
        torch.testing.assert_close(replay["next_critic_hx"], c)

    def test_hl_gauss_original_unit_expectation_and_two_hot_roundtrip(self):
        hl = HLGauss()
        y = torch.tensor([-80., -37., -1., 0., 0.3, 5., 80.])
        torch.testing.assert_close(symexp(symlog(y)), y)
        self.assertEqual(hl.bins, 51)
        self.assertAlmostEqual(hl.sigma, 0.75 * 2 * np.log(81) / 50)
        two = hl.two_hot(y)
        torch.testing.assert_close(two.sum(-1), torch.ones_like(y))
        self.assertTrue(((two > 0).sum(-1) <= 2).all())
        torch.testing.assert_close(hl.decode(two.log()), y)
        target = hl.encode(y)
        torch.testing.assert_close(target.sum(-1), torch.ones_like(y))
        self.assertTrue((target >= 0).all())
        torch.testing.assert_close(target[0], target[-1].flip(0))
        self.assertAlmostEqual(target[3, 25].item(), 0.49501492, places=6)
        torch.testing.assert_close(hl.encode(y[[0, -1]] * 100), target[[0, -1]])
        probs = torch.zeros(51)
        probs[25], probs[-1] = 0.5, 0.5
        self.assertAlmostEqual(hl.decode(probs.log()).item(), 40., places=4)
        logits = torch.randn(len(y), 51, requires_grad=True)
        hl.loss(logits, y).backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        scalar = PrivilegedCriticNet(replace(SMALL, value_mode="scalar"))
        out = scalar(*truth_gate.adversarial_batch()[:2])
        self.assertEqual(out["value_logits"].shape, (3, 1))
        self.assertTrue(torch.isfinite(scalar.loss(out, torch.ones(3))))

    def test_heads_compute_in_float32_under_bfloat16_autocast(self):
        model = DstNativeV1ActorCritic(replace(SMALL, aux_heads=True))
        # Observe actual linear outputs before any cast in the public result.
        heads = [model.actor.verb_head, model.actor.move_head, model.actor.arg1_q,
                 model.actor.arg2_q, model.critic.value_head, *model.aux_heads.values()]
        seen = []
        for head in heads:
            hook = head.register_forward_hook(lambda m, args, out: seen.append(out.dtype))
            self.addCleanup(hook.remove)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            out = model(*truth_gate.adversarial_batch())
        self.assertEqual(seen, [torch.float32] * len(heads))
        for key in ("verb_logits", "value", "value_logits", *model.aux_heads):
            self.assertEqual(out[key].dtype, torch.float32)

    def test_cpu_and_available_fast_devices(self):
        devices = [torch.device("cpu")]
        if torch.backends.mps.is_available():
            devices.append(torch.device("mps"))
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))
        for device in devices:
            with self.subTest(device=device):
                fast = configure_torch_fast(device)
                batch = [x.to(device) for x in truth_gate.adversarial_batch()]
                model = DstNativeV1ActorCritic(SMALL).to(device)
                optimizer = make_adam_fast(model.parameters(), lr=1e-3, device=device)
                with make_autocast(device, fast):
                    out = model(*batch, validate_inputs=False)
                    loss = model.critic.loss(out, torch.ones_like(out["value"]))
                self.assertEqual(out["entropy"].dtype, torch.float32)
                self.assertEqual(out["value"].dtype, torch.float32)
                self.assertEqual(out["log_prob"].dtype, torch.float32 if device.type == "mps" else torch.float64)
                (loss + out["log_prob"].mean() - out["entropy"].mean()).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
                optimizer.step()
                x = torch.tensor([[3e38, -3e38, torch.nan]], device=device, requires_grad=True)
                lp, _, h = masked_log_probs_and_entropy(x, torch.tensor([[True, True, False]], device=device))
                (lp.sum() + h.sum()).backward()
                self.assertTrue(torch.isfinite(lp).all() and torch.isfinite(x.grad).all())


class TrainingTests(unittest.TestCase):
    def test_eval_max_lanes(self):
        for invalid in (0, -1, 1.5, True):
            with self.subTest(cap=invalid), self.assertRaisesRegex(ValueError, "eval_max_lanes"):
                PPOConfig(eval_max_lanes=invalid)

    def setUp(self):
        torch.manual_seed(42)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_gae_resets_bootstrap_and_ragged_chunks(self):
        rewards = torch.tensor([[1., 1.], [2., 2.], [3., 3.]], dtype=torch.bfloat16)
        dones = torch.tensor([[0, 0], [1, 0], [0, 1]], dtype=torch.uint8)
        values = torch.ones(3, 2)
        adv, returns = compute_gae(rewards, dones, values, torch.tensor([4., 99.]), gamma=0.5, gae_lambda=1)
        expected = torch.tensor([[2., 2.75], [2., 3.5], [5., 3.]])
        torch.testing.assert_close(returns, expected)
        torch.testing.assert_close(adv, expected - 1)
        ticks = torch.arange(10).view(5, 2)
        rollout = dict(rewards=ticks, hx=ticks + 10, critic_hx=ticks + 20)
        seen = []
        for b in recurrent_minibatches(rollout, 3, 2):
            torch.testing.assert_close(b["hx"], b["rewards"][0] + 10)
            torch.testing.assert_close(b["critic_hx"], b["rewards"][0] + 20)
            seen.extend(b["rewards"][b["valid"]].tolist())
        self.assertEqual(sorted(seen), list(range(10)))

    def test_pfsp_and_plr_are_applied_and_restorable(self):
        c = Curriculum(31)
        c.observe(SCENARIOS[0].name, 4, True, 10., 0.1)
        c.observe(SCENARIOS[1].name, 2, False, -6., 0.02)
        c.observe(SCENARIOS[1].name, 3, False, -6., 7.5)
        w = c.weights(SCENARIOS[:2])
        self.assertGreater(w[1], w[0])
        self.assertAlmostEqual(w.mean(), 1.0, places=6)
        draws = [c.sample_seed(SCENARIOS[1].name) for _ in range(500)]
        self.assertGreater(draws.count(3), 150)
        self.assertLess(draws.count(2), 10)
        self.assertLess(max(draws), 1_000_000)
        clone = Curriculum(0, c.state_dict())
        self.assertEqual([c.sample_seed(SCENARIOS[1].name) for _ in range(20)], [clone.sample_seed(SCENARIOS[1].name) for _ in range(20)])
        c.observe(SCENARIOS[1].name, 3, True, 1.5, 0.01)
        self.assertAlmostEqual(c.seeds[SCENARIOS[1].name][3].win, 0.1)
        self.assertLess(c.seeds[SCENARIOS[1].name][3].regret, 7.5)

    def test_training_seed_domain_on_observe_and_restore(self):
        cur = Curriculum(42)
        cur.observe("test", 999999, True, 1., 1.)
        original = cur.state_dict()
        for seed in (1000000, 1000001, -1, True, "4", 4., np.int64(4)):
            with self.subTest(seed=seed):
                state = cur.state_dict()
                state["seeds"]["test"][seed] = dict(state["seeds"]["test"][999999], regret=0.)
                with self.assertRaisesRegex(ValueError, "training seed"):
                    Curriculum(42, state, max_seeds_per_scenario=1)
                with self.assertRaisesRegex(ValueError, "training seed"):
                    cur.observe("test", seed, False, -1., 0.)
                self.assertEqual(cur.state_dict(), original)

    def test_weighted_mix_across_worker_budgets(self):
        names = ["spider_combat"] * 3 + ["overworld_survival"]
        for workers in (1, 2, 4):
            opts = dict(num_workers=workers, scenario_mix=names)
            configs = scenario_configs("all", 8, 42, True, opts, training=True)
            # Worker count never alters the per-lane curriculum topology: all worker counts
            # produce one packed lane_scenarios pool with the exact 6:2 scenario allocation.
            packed, = configs
            self.assertEqual(packed.num_envs, 8)
            self.assertEqual(packed.options["num_workers"], workers)
            self.assertEqual(packed.options["lane_scenarios"],
                             ["spider_combat"] * 6 + ["overworld_survival"] * 2)
            self.assertEqual([(c.spec.name, c.num_envs) for c in validation_configs("all", 8, 1000000, True, opts)],
                             [("spider_combat", 8), ("overworld_survival", 8)])
        # Verify Stage A 48-env topology is 100% invariant across W=8, 12, 14, 16.
        stage_a_lanes = None
        for workers in (8, 12, 14, 16):
            cfg, = scenario_configs("overworld", 48, 42, True,
                                    dict(num_workers=workers, scenario_mix=list(OVERWORLD_STAGE_A)),
                                    training=True)
            self.assertEqual(cfg.options["num_workers"], workers)
            if stage_a_lanes is None:
                stage_a_lanes = cfg.options["lane_scenarios"]
            else:
                self.assertEqual(cfg.options["lane_scenarios"], stage_a_lanes)
        for size, expected in [(7, [5, 2]), (3, [1, 1, 1])]:
            mix = names if size == 7 else ["spider_combat"] * 20 + ["overworld_survival", "ow_s1_tallbird"]
            packed, = scenario_configs("all", size, 42, True, dict(scenario_mix=mix), training=True)
            counts = [packed.options["lane_scenarios"].count(s) for s in dict.fromkeys(mix)]
            self.assertEqual(counts, expected)

    def test_aggregate_horizon_requires_unambiguous_outcome(self):
        opts = dict(num_workers=1, max_episode_steps=10,
                    scenario_mix=["overworld_survival"])
        shared, = scenario_configs("all", 8, 42, True, opts, training=True)
        self.assertFalse(shared.spec.combat)
        self.assertEqual(episode_outcome(shared.spec, 10, 0., real_lua=True, pool_options=opts), "survived")
        # Aggregate collapse occurs only when size < len(unique scenarios); with max_episode_steps
        # set on a mixed survival+combat collapse, outcome classification is rejected.
        opts["scenario_mix"] = ["overworld_survival", "spider_combat"]
        with self.assertRaisesRegex(ValueError, "max_episode_steps"):
            scenario_configs("all", 1, 42, True, opts, training=True)
        packed, = scenario_configs("all", 8, 42, True, dict(opts, num_workers=1), training=True)
        self.assertEqual(packed.options["lane_scenarios"],
                         ["overworld_survival"] * 4 + ["spider_combat"] * 4)
        del opts["max_episode_steps"]
        shared, = scenario_configs("all", 1, 42, True, opts, training=True)
        for steps, expected in [(3900, "survived"), (675, "timeout")]:
            self.assertEqual(episode_outcome(shared.spec, steps, 0., real_lua=True, pool_options=opts), expected)

    def test_real_lua_worker_budget_and_distinct_curriculum(self):
        names = ["ow_s1_spider_zero_hit", "ow_s1_tallbird", "ow_s2_forage_scavenge"]
        cfg = PPOConfig(num_envs=16, real_lua=True, pool_options=dict(num_workers=12, scenario_mix=names))
        with patch.object(MultiScenarioPool, "from_configs", side_effect=lambda configs, _: configs):
            packed, = _make_pool(cfg)
            self.assertEqual(packed.num_envs, 16)
            self.assertEqual(packed.options["num_workers"], 12)
            self.assertEqual(list(dict.fromkeys(packed.options["lane_scenarios"])), names)
            # Fewer workers than scenarios keeps the exact same lane_scenarios topology!
            packed_w2, = _make_pool(replace(cfg, pool_options=dict(num_workers=2, scenario_mix=names)))
            self.assertEqual(packed_w2.options["lane_scenarios"], packed.options["lane_scenarios"])
            self.assertEqual(packed_w2.options["num_workers"], 2)
            # Only fewer lanes than scenarios collapses into an aggregate mix.
            shared, = _make_pool(replace(cfg, num_envs=2,
                                         pool_options=dict(num_workers=12, scenario_mix=names)))
            self.assertEqual(shared.options["scenario_mix"], names)
            self.assertEqual(shared.options["num_workers"], 2)
            shard, = _make_pool(replace(cfg, shard="all", pool_options=dict(shard="caves", num_workers=12)))
            self.assertEqual((shard.spec.name, shard.num_envs), ("caves_mix", 16))
            self.assertNotIn("scenario_mix", shard.options)
        cur = Curriculum(42)
        specs = [replace(SCENARIOS[0], name=n, combat=True) for n in names]
        for i, s in enumerate(specs):
            cur.observe(s.name, 42, i == 0, 1., .5)
        self.assertEqual(set(cur.seeds), set(names))
        self.assertEqual(set(cur.scenarios), set(names))
        weights = cur.weights(specs)
        self.assertLess(weights[0], weights[1])

    def test_guardian_training_rejects_wrong_bank_before_worker_launch(self):
        path = self.root / "worlds.json"
        opts = dict(scenario_mix=["ancient_guardian"], arena_bank_path=str(path))
        for split, training in (("train", True), ("val", False)):
            path.write_text(json.dumps(dict(schema="dst_guardian_rooms_v2", split=split, rooms=[{}])))
            configs = scenario_configs("caves", 4, 42, True, opts, training=training)
            self.assertEqual(configs[0].spec.name, "ancient_guardian")
            with self.assertRaisesRegex(ValueError, "Guardian"):
                scenario_configs("caves", 4, 42, True, opts, training=not training)
        with self.assertRaisesRegex(ValueError, "locked test"):
            scenario_configs("caves", 4, 42, True,
                             dict(opts, arena_bank_path=str(self.root / "test.json")), training=True)
        with self.assertRaisesRegex(ValueError, "separate worldgen"):
            scenario_configs("caves", 4, 42, True,
                             dict(opts, scenario_mix=["ancient_guardian", "caves_survival"]), training=True)

    def test_shard_conflicts_before_pool_creation(self):
        with patch.object(MultiScenarioPool, "from_configs") as create:
            for shard, opts in [("overworld", {"shard": "caves"}), ("all", {"shard": "bad"}),
                                ("overworld", {"scenario_mix": ["cv_s2_depthworm_wave", "ancient_guardian"]}),
                                ("caves", {"scenario_mix": ["ow_s1_tallbird", "overworld_survival"]}),
                                ("all", {"shard": "caves", "scenario_mix": ["spider_combat"]}),
                                ("all", {"scenario_mix": ["custom_cross_scenario"]})]:
                with self.subTest(shard=shard, opts=opts), self.assertRaisesRegex(ValueError, "shard"):
                    train_ppo(PPOConfig(real_lua=True, shard=shard, pool_options=opts))
                with self.assertRaisesRegex(ValueError, "shard"):
                    validation_configs(shard, 1, 1000000, True, opts)
            create.assert_not_called()
        with MultiScenarioPool.for_shard("overworld", 2) as ow_pool:
            with self.assertRaisesRegex(ValueError, "conflict with shard"):
                train_ppo(PPOConfig(shard="caves", num_envs=2, total_steps=4, rollout_len=2,
                                    bptt_len=2, num_minibatches=1, ppo_epochs=1, eval_steps=1,
                                    eval_episodes=1, device="cpu", out_dir=self.root, model=SMALL),
                          pool=ow_pool)
        configs = validation_configs("all", 1, 1000000, True,
                                     {"scenario_mix": ["ancient_guardian", "cv_s2_forage_caves"]})
        self.assertEqual([c.spec.shard for c in configs], ["caves", "caves"])

    def test_real_lua_supplied_pool_resolves_option_shard_and_blocks_mismatch(self):
        # F-009: DstNativePool(real_lua=True, options={"shard": "caves"}) must resolve its
        # ScenarioSpec from the same options Rust uses, so _train rejects overworld mismatches.
        cfg_caves = PoolConfig(2, real_lua=True, options={"shard": "caves"})
        self.assertEqual((cfg_caves.spec.shard, cfg_caves.spec.name, cfg_caves.spec.scenario_id),
                         ("caves", "caves_mix", 2))
        cfg_named = PoolConfig(2, real_lua=True, options={"scenario_mix": ["ancient_guardian"]})
        self.assertEqual((cfg_named.spec.shard, cfg_named.spec.name, cfg_named.spec.scenario_id),
                         ("caves", "ancient_guardian", 2))
        with self.assertRaisesRegex(ValueError, "effective native shard"):
            PoolConfig(2, SCENARIOS[1], real_lua=True, options={"shard": "caves"})
        with self.assertRaisesRegex(ValueError, "effective native shard"):
            PoolConfig(2, ScenarioSpec(0, "custom_cross_scenario", "caves", True), real_lua=True,
                       options={"scenario_mix": ["custom_cross_scenario"]})
        with self.assertRaisesRegex(ValueError, "effective native shard"):
            PoolConfig(2, ScenarioSpec(0, "mislabeled_caves", "caves", True))
        with self.assertRaisesRegex(ValueError, "effective native shard"):
            PoolConfig(2, ScenarioSpec(2, "mislabeled_overworld", "overworld", False), real_lua=True)
        ok_cross = PoolConfig(2, ScenarioSpec(2, "custom_cross_scenario", "caves", True), real_lua=True,
                              options={"scenario_mix": ["custom_cross_scenario"]})
        self.assertEqual((ok_cross.spec.shard, ok_cross.spec.scenario_id), ("caves", 2))
        with self.assertRaisesRegex(ValueError, "cannot span both overworld and caves"):
            PoolConfig(2, real_lua=True, options={"scenario_mix": ["spider_combat", "ancient_guardian"]})
        with self.assertRaisesRegex(ValueError, "require real_lua=True"):
            PoolConfig(2, real_lua=False, options={"shard": "caves"})

        lib = ct.CDLL(str(library_path()))
        outcomes_buf = (ct.c_uint8 * 4)(4, 4, 4, 4)
        def create(raw):
            opts = json.loads(raw)
            return lib.dst_pool_create(opts["num_envs"], opts["scenario"], opts["seed"])
        lib.dst_pool_create_with_config = Mock(side_effect=create)
        lib.dst_pool_outcomes_ptr = Mock(return_value=ct.addressof(outcomes_buf))
        with patch.object(ct, "CDLL", return_value=lib):
            with DstNativePool(num_envs=2, real_lua=True, options={"shard": "caves"}) as caves_pool:
                self.assertEqual([s.shard for s in caves_pool.scenarios], ["caves", "caves"])
                with self.assertRaisesRegex(ValueError, "conflict with shard"):
                    train_ppo(PPOConfig(shard="overworld", real_lua=True, num_envs=2, total_steps=4,
                                        rollout_len=2, bptt_len=2, num_minibatches=1, ppo_epochs=1,
                                        eval_steps=1, eval_episodes=1, device="cpu",
                                        out_dir=self.root, model=SMALL),
                              pool=caves_pool)

    def test_mixed_shard_scenario_mix_preserves_all_and_rejects_single_pool_collapse(self):
        # F-028: shard="all" with scenarios from both overworld and caves must give each lane its
        # real shard, preserve effective_shard="all" in checkpoints, and never collapse into one pool.
        mix = ["spider_combat", "ancient_guardian"]
        train_cfgs = scenario_configs("all", 4, 42, True, {"scenario_mix": mix}, training=True)
        self.assertEqual([(c.spec.name, c.spec.shard, c.spec.scenario_id) for c in train_cfgs],
                         [("spider_combat", "overworld", 0), ("ancient_guardian", "caves", 2)])
        val_cfgs = validation_configs("all", 2, 1000000, True, {"scenario_mix": mix})
        self.assertEqual([(c.spec.name, c.spec.shard, c.spec.scenario_id) for c in val_cfgs],
                         [("spider_combat", "overworld", 0), ("ancient_guardian", "caves", 2)])
        with self.assertRaisesRegex(ValueError, "cannot collapse into a single native pool"):
            scenario_configs("all", 1, 42, True, {"scenario_mix": mix}, training=True)
        with self.assertRaisesRegex(ValueError, "num_workers=1 is smaller than the 2 required native pools"):
            scenario_configs("all", 4, 42, True, {"num_workers": 1, "scenario_mix": mix}, training=True)
        with self.assertRaisesRegex(ValueError, "unambiguous shard"):
            scenario_configs("all", 6, 42, True,
                             {"scenario_mix": [*mix, "custom_cross_scenario"]}, training=True)

        cfg = PPOConfig(shard="all", real_lua=True, pool_options={"scenario_mix": mix},
                        num_envs=4, total_steps=8, rollout_len=2, bptt_len=2, num_minibatches=1,
                        ppo_epochs=1, eval_steps=1, eval_episodes=1, device="cpu",
                        out_dir=self.root / "mixed_all", model=SMALL)
        lib = ct.CDLL(str(library_path()))
        outcomes_buf = (ct.c_uint8 * 8)(*([4] * 8))
        def create(raw):
            opts = json.loads(raw)
            return lib.dst_pool_create(opts["num_envs"], opts["scenario"], opts["seed"])
        lib.dst_pool_create_with_config = Mock(side_effect=create)
        lib.dst_pool_outcomes_ptr = Mock(return_value=ct.addressof(outcomes_buf))
        with patch.object(ct, "CDLL", return_value=lib), contextlib.redirect_stdout(io.StringIO()):
            _, state = train_ppo(cfg)
        self.assertEqual(state["shard"], "all")
        self.assertEqual(load_checkpoint(cfg.out_dir / "latest.pt")[1]["shard"], "all")
        report = json.loads((cfg.out_dir / "eval-000000008" / "report.json").read_text())
        self.assertEqual(
            {ep["scenario"] for ep in report["episodes"]},
            {"overworld_survival", "spider_combat", "caves_survival", "ancient_guardian"},
        )

    def test_resolved_checkpoint_shard_and_resume(self):
        cfg = PPOConfig(shard="all", real_lua=True, pool_options={"shard": "caves"},
                        num_envs=2, total_steps=4, rollout_len=2, bptt_len=2, num_minibatches=1,
                        ppo_epochs=1, eval_steps=1, eval_episodes=1, device="cpu", out_dir=self.root, model=SMALL)
        lib = ct.CDLL(str(library_path()))
        outcomes_buf = (ct.c_uint8 * 4)(4, 4, 4, 4)
        def create(raw):
            opts = json.loads(raw)
            return lib.dst_pool_create(opts["num_envs"], opts["scenario"], opts["seed"])
        lib.dst_pool_create_with_config = Mock(side_effect=create)
        lib.dst_pool_outcomes_ptr = Mock(return_value=ct.addressof(outcomes_buf))
        with patch.object(ct, "CDLL", return_value=lib), contextlib.redirect_stdout(io.StringIO()):
            train_ppo(cfg)
            checkpoint = self.root / "latest.pt"
            self.assertEqual(load_checkpoint(checkpoint)[1]["shard"], "caves")
            resume = replace(cfg, resume=checkpoint, total_steps=8)
            with self.assertRaisesRegex(ValueError, "resume shard mismatch"):
                train_ppo(replace(resume, pool_options={"shard": "overworld"}))
            self.assertEqual(train_ppo(resume)[1]["steps"], 8)

    def test_seed_cap_and_numeric_checkpoint_restore(self):
        cur = Curriculum(42, max_seeds_per_scenario=2)
        key = SCENARIOS[1].name
        for seed, regret in enumerate([3., 1., 2.]):
            cur.observe(key, seed, True, 1., regret)
        cur.observe(key, 2, True, 1., 2.)
        self.assertEqual(set(cur.seeds[key]), {0, 2})
        saved = cur.state_dict()
        for field in ("seeds", "scenarios"):
            saved[field][1] = saved[field].pop(key)
        restored = Curriculum(7, saved, max_seeds_per_scenario=1)
        self.assertEqual(set(restored.seeds[key]), {0})
        self.assertEqual(restored.scenarios[key].episodes, 4)

    def test_behavior_pass_supersedes_equal_return_standoff_failure(self):
        report = dict(health_pass=True, passed=False, standoff={"passed": 23},
                      overall=dict(win_rate=1., avg_return=3.024, avg_dmg_taken=2., avg_dmg_first_5s=1.,
                                   avg_hits_taken=1., clean_win_rate=.5, death_rate=0.),
                      buried_verbs=[], spammed_verbs=[])
        better = dict(report, passed=True, standoff={"passed": 32})
        self.assertGreater(checkpoint_score(better), checkpoint_score(report))
        report["overall"] = dict(report["overall"], avg_return=10)
        self.assertGreater(checkpoint_score(better), checkpoint_score(report))
        for metric, value in (("clean_win_rate", 1.), ("avg_dmg_taken", 1.), ("avg_dmg_first_5s", 0.)):
            safer = dict(report, overall=dict(report["overall"], avg_return=1., **{metric: value}))
            self.assertGreater(checkpoint_score(safer), checkpoint_score(report))
        failed = dict(report, overall=dict(report["overall"], win_rate=0., clean_win_rate=0.))
        progress = dict(failed, overall=dict(failed["overall"], avg_return=11., avg_dmg_taken=4.))
        self.assertGreater(checkpoint_score(progress), checkpoint_score(failed))
        self.assertLess(checkpoint_score(progress), checkpoint_score(report))

    def test_kl_stop_and_single_pool_training(self):
        cfg = PPOConfig(num_envs=2, rollout_len=4, bptt_len=2, num_minibatches=1,
                        ppo_epochs=3, target_kl=1e-9, model=SMALL, device="cpu")
        model = DstNativeV1ActorCritic(SMALL)
        ao = make_adam_fast(model.actor_parameters(), cfg.lr)
        co = make_adam_fast(model.critic.parameters(), cfg.lr * 1.5)
        with DstNativePool(num_envs=2) as pool:
            collector = RolloutCollector(pool, model, cfg, Curriculum(42))
            rollout = collector.collect(4)
            metrics = ppo_update(model, rollout, ao, co, cfg, 0, False)
            self.assertTrue(metrics["early_stop"])
            self.assertEqual(metrics["minibatches"], 1)
            self.assertGreater(metrics["last_kl"], cfg.target_kl)
            self.assertIsNotNone(collector.hx)
            self.assertNotIn("priv", rollout)
            self.assertAlmostEqual(co.param_groups[0]["lr"], ao.param_groups[0]["lr"] * 1.5)
            mid = schedule(cfg, 0.5)
            self.assertAlmostEqual(mid["actor_lr"], cfg.lr / 2)
            self.assertGreater(mid["ent_verb_coef"] / cfg.ent_verb, mid["ent_move_coef"] / cfg.ent_move)
            self.assertGreater(mid["ent_move_coef"] / cfg.ent_move, mid["ent_arg_coef"] / cfg.ent_arg)

    def test_critic_and_actor_auxiliary_training_on_privileged_labels(self):
        cfg = PPOConfig(num_envs=2, rollout_len=4, bptt_len=4, num_minibatches=1,
                        ppo_epochs=1, model=replace(SMALL, aux_heads=True), device="cpu")
        model = DstNativeV1ActorCritic(cfg.model)
        ao = make_adam_fast(model.actor_parameters(), cfg.lr)
        co = make_adam_fast(model.critic.parameters(), cfg.lr * 1.5)
        with DstNativePool(num_envs=2) as pool:
            collector = RolloutCollector(pool, model, cfg, Curriculum(42))
            labels = np.zeros((2, PRIV_OBS), np.float32)
            labels[:, 0] = 0.5
            labels[:, 16] = 0.9
            labels.setflags(write=False)
            with patch.object(DstNativePool, "priv_obs", property(lambda self: labels)):
                rollout = collector.collect(4)
            self.assertEqual(rollout["priv"].shape, (4, 2, PRIV_OBS))
        metrics = ppo_update(model, rollout, ao, co, cfg, 0, False)
        self.assertGreater(metrics["aux_loss"], 0)
        for head in (model.aux_heads["hp_frac"], model.critic.priv_global, model.critic.priv_ent):
            self.assertGreater(head.weight.grad.norm().item(), 0)

    def test_native_ppo_two_updates_reports_sidecars_and_resume(self):
        cfg = PPOConfig(shard="all", num_envs=4, total_steps=40, rollout_len=5, bptt_len=3,
                        ppo_epochs=2, num_minibatches=2, eval_steps=4, eval_episodes=1, eval_every=1,
                        device="cpu", out_dir=self.root, model=replace(SMALL, aux_heads=True))
        initial = DstNativeV1ActorCritic(cfg.model)
        with contextlib.redirect_stdout(io.StringIO()) as logs:
            model, state = train_ppo(cfg)
        self.assertEqual(state["steps"], 40)
        self.assertEqual(state["update"], 2)
        self.assertIn("[Table 4]", logs.getvalue())
        for net in ("actor", "critic"):
            self.assertTrue(any(not torch.equal(x, y) for x, y in zip(
                getattr(initial, net).parameters(), getattr(model, net).parameters())))
        checkpoint = self.root / "latest.pt"
        self.assertTrue((self.root / "best.pt").is_file())
        data = torch.load(checkpoint, weights_only=True)
        self.assertEqual(data["obs_spec"], OBS_SPEC)
        self.assertTrue(data["aux_state_dict"])
        self.assertFalse(any("priv" in k or "aux" in k for k in data["actor_state_dict"]))
        self.assertTrue(data["actor_opt"]["state"])
        self.assertTrue(data["critic_opt"]["state"])
        actor = load_actor(checkpoint)
        restored, saved = load_checkpoint(checkpoint, expected_config=cfg.model)
        self.assertEqual(saved, state)
        for p, q in zip(restored.parameters(), model.parameters(), strict=True):
            self.assertTrue(torch.equal(p, q))
        for p, q in zip(actor.parameters(), model.actor.parameters(), strict=True):
            self.assertTrue(torch.equal(p, q))
        rows = [json.loads(line) for line in (self.root / "metrics.jsonl").read_text().splitlines()]
        self.assertEqual([r["steps"] for r in rows], [20, 40])
        for row in rows:
            self.assertGreater(row["aux_loss"], 0)
            self.assertEqual(row["validation"]["action_ok_rate"], 1)
            folder = self.root / f"eval-{row['steps']:09d}"
            self.assertTrue((folder / "report.json").is_file())
            self.assertTrue((folder / "behavior.txt").is_file())
            self.assertEqual(len(list(folder.glob("*.rl.jsonl*"))), 4)
        self.assertFalse(list(self.root.rglob("*.tmp")))
        # An interrupted update may have advanced latest.pt but not best.pt.
        phantom_score = (True, True, 2.) + (0.,) * 9
        data["training_state"]["best_score"] = phantom_score
        torch.save(data, checkpoint)
        with contextlib.redirect_stdout(io.StringIO()):
            _, resumed = train_ppo(replace(cfg, resume=checkpoint, total_steps=60))
        self.assertNotEqual(resumed["best_score"], phantom_score)
        with self.assertRaisesRegex(ValueError, "fresh output"):
            train_ppo(cfg)
        self.assertEqual((resumed["update"], resumed["steps"]), (3, 60))
        updated = torch.load(checkpoint, weights_only=True)
        for opt in ("actor_opt", "critic_opt"):
            self.assertGreater(updated[opt]["state"][0]["step"], data[opt]["state"][0]["step"])

    def test_schema_lock_and_atomic_failure(self):
        path = self.root / "model.pt"
        model = DstNativeV1ActorCritic(SMALL)
        save_checkpoint(path, model)
        before = path.read_bytes()
        with patch("os.replace", side_effect=OSError("interrupted write")), self.assertRaises(OSError):
            save_checkpoint(path, model)
        self.assertEqual(before, path.read_bytes())
        self.assertFalse(path.with_suffix(".pt.tmp").exists())
        with self.assertRaises(ValueError):
            load_checkpoint(path, expected_config=replace(SMALL, n_heads=8))
        original = torch.load(path, weights_only=True)
        for key, bad in (("schema_version", "combat_v2"), ("obs_spec", (1, 9, 9)),
                         ("obs_spec", (*OBS_SPEC[:-1], 2249)), ("model_config", {"d_model": 32})):
            torch.save({**original, key: bad}, path)
            with self.assertRaises(ValueError):
                load_checkpoint(path)
        malformed = asdict(SMALL)
        malformed["n_layers"] = 2
        torch.save(dict(original, model_config=malformed), path)
        with self.assertRaises(RuntimeError):
            load_actor(path)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(47)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_four_tables_deterministic_and_cli(self):
        model = DstNativeV1ActorCritic(SMALL)
        kwargs = dict(episodes_per_scenario=2, max_steps=6, worst_k=1)
        report = evaluate_policy(model, **kwargs)
        self.assertTrue(model.training)
        self.assertEqual(report, evaluate_policy(model, **kwargs))
        self.assertEqual(report["overall"]["truncated"], 8)
        self.assertEqual(report["overall"]["steps"], 48)
        self.assertEqual(sum(v["count"] for v in report["verb_census"]), 48)
        self.assertTrue(report["health_pass"])
        self.assertFalse(report["passed"])
        self.assertEqual(report["standoff"]["total"], 32)
        self.assertEqual(len(report["tiers"]), 4)
        self.assertTrue(all(len(rows) == 1 for rows in report["worst_episodes"].values()))
        text = format_behavior_runner_report(report)
        for n in range(1, 5):
            self.assertIn(f"[Table {n}]", text)
        path, dest = self.root / "eval.pt", self.root / "result.json"
        save_checkpoint(path, model)
        with contextlib.redirect_stdout(io.StringIO()) as logs:
            eval_main(["--checkpoint", str(path), "--shard", "caves", "--device", "cpu",
                       "--episodes-per-scenario", "1", "--max-steps", "4",
                       "--telemetry-dir", str(self.root), "--out", str(dest)])
        self.assertIn("Ancient".lower(), logs.getvalue())
        self.assertEqual(len(json.loads(dest.read_text())["exported_replays"]), 2)
        with self.assertRaises(ValueError):
            evaluate_policy(model, seed=2_000_000, max_steps=1)

    def test_verb_alarms_health_and_stratified_worst(self):
        census = VerbCensus()
        a = np.zeros((80, 4), dtype=np.uint8)
        a[:, 1] = 3
        logits = np.zeros((80, 9))
        logits[:, 8] = -7
        mask = np.ones_like(logits, dtype=np.uint8)
        mask[:, 6] = 0
        census.observe(a, mask, logits)
        rows, buried, spammed = census.report()
        self.assertEqual(len(rows), 9)
        self.assertEqual(buried, ["CRAFT"])
        self.assertEqual(spammed, ["INV_EQUIP"])
        eps = [dict(scenario=s.name, seed=seed, steps=20, won=seed == 2,
                    outcome="victory" if seed == 2 else "death",
                    damage_taken=1, damage_first_5s=1, hp_drops=1, armor_lost=0., food_lost=0., last_visible_hp=50.,
                    **{"return": float(seed)}) for seed in (1, 2) for s in SCENARIOS[:2]]
        report = build_report(eps, census, {"passed": 32, "total": 32}, spec=OBS_SPEC,
                              worst_k=1, illegal=1, takeovers=1)
        self.assertFalse(report["health_pass"])
        self.assertFalse(report["passed"])
        for worst in report["worst_episodes"].values():
            self.assertEqual(worst[0]["seed"], 1)

    def test_auto_reset_terminal_classification(self):
        self.assertEqual(episode_outcome(SCENARIOS[1], 60, 5.272), "victory")
        self.assertEqual(episode_outcome(SCENARIOS[1], 900, 0), "timeout")
        self.assertEqual(episode_outcome(SCENARIOS[0], 900, 0), "survived")
        self.assertEqual(episode_outcome(SCENARIOS[0], 10, 0), "unknown")
        self.assertEqual(episode_outcome(SCENARIOS[0], 900, -5.1), "death")

    def test_real_lua_validation_configs(self):
        options = dict(scenario_mix=["spider_combat", "ow_s1_tallbird", "spider_combat"],
                       max_episode_steps=1300)
        configs = validation_configs("all", 2, 1000000, True, options)
        self.assertEqual([c.spec.name for c in configs], ["spider_combat", "ow_s1_tallbird"])
        for config in configs:
            self.assertEqual(config.options["scenario_mix"], [config.spec.name])
            self.assertEqual(config.options["max_episode_steps"], 1300)
        caves, = validation_configs("all", 2, 1000000, True, {"shard": "caves"})
        self.assertEqual((caves.spec.shard, caves.spec.name), ("caves", "caves_mix"))

    def test_actor_only_checkpoint(self):
        path = self.root / "actor-only.pt"
        model = DstNativeV1ActorCritic()
        save_checkpoint(path, model, training_state={"steps": 12})
        loaded, state = load_checkpoint(path, load_critic=False)
        self.assertIsNone(loaded.critic)
        self.assertEqual(state["steps"], 12)
        for a, b in zip(model.actor.parameters(), loaded.actor.parameters()):
            torch.testing.assert_close(a, b)

    def test_real_lua_terminal_classification(self):
        for reward, expected in [(-3., "death"), (-2., "death"), (1.5, "victory"),
                                 (3., "victory"), (4., "victory"), (-1., "timeout")]:
            self.assertEqual(episode_outcome(SCENARIOS[1], 675, reward, real_lua=True), expected)
        self.assertEqual(episode_outcome(SCENARIOS[0], 15, -.1, horizon=15, real_lua=True), "survived")
        self.assertEqual(episode_outcome(SCENARIOS[0], 15, 3., real_lua=True), "victory")
        self.assertEqual(episode_outcome(SCENARIOS[1], 15, 3.), "unknown")

    def test_early_real_lua_rewards_and_failed_scavenge(self):
        for reward, expected in [(-1.6, "death"), (1.7, "victory"), (0., "victory")]:
            self.assertEqual(episode_outcome(SCENARIOS[1], 1, reward, real_lua=True), expected)
        options = dict(scenario_mix=["ow_s2_forage_scavenge"], max_episode_steps=1)
        config, = validation_configs("overworld", 1, 1000000, True, options)
        self.assertTrue(config.spec.combat)
        with DstNativePool(num_envs=1, scenario=0) as native:
            batch = native.reset()
        batch[0][0, 44] = 1
        pool = Mock(scenarios=[config.spec], num_envs=1, priv_obs=None,
                    outcomes=np.array([4], np.uint8), step_damage=np.zeros(1, np.float32),
                    ticks_per_step=2)
        pool.reset.return_value = batch
        pool.step.return_value = (*batch, np.array([-.101]), np.array([1]))
        episodes, _ = _evaluate_batch(DstNativeV1ActorCritic(SMALL), pool, np.array([1000000]),
                                      1, None, None, options, True)
        self.assertEqual(episodes[0]["outcome"], "timeout")
        self.assertFalse(episodes[0]["won"])
        cur = Curriculum(42)
        cfg = PPOConfig(num_envs=1, real_lua=True, pool_options=options)
        RolloutCollector(pool, DstNativeV1ActorCritic(SMALL), cfg, cur).collect(1)
        self.assertEqual(cur.scenarios[config.spec.name].win, 0.)
        # Missing outcomes on real_lua must fail fast instead of falling back to reward heuristics.
        no_out = Mock(scenarios=[config.spec], num_envs=1, priv_obs=None, outcomes=None,
                      step_damage=np.zeros(1, np.float32), ticks_per_step=2)
        no_out.reset.return_value = batch
        no_out.step.return_value = (*batch, np.array([-.101]), np.array([1]))
        with self.assertRaisesRegex(RuntimeError, "pool.outcomes"):
            _evaluate_batch(DstNativeV1ActorCritic(SMALL), no_out, np.array([1000000]),
                            1, None, None, options, True)
        with self.assertRaisesRegex(RuntimeError, "pool.outcomes"):
            RolloutCollector(no_out, DstNativeV1ActorCritic(SMALL), cfg, Curriculum(42)).collect(1)
        # Missing step_damage must also fail fast in both evaluation and rollout collection.
        no_dmg = Mock(scenarios=[config.spec], num_envs=1, priv_obs=None,
                      outcomes=np.array([4], np.uint8), step_damage=None, ticks_per_step=2)
        no_dmg.reset.return_value = batch
        no_dmg.step.return_value = (*batch, np.array([-.101]), np.array([1]))
        with self.assertRaisesRegex(RuntimeError, "pool.step_damage"):
            _evaluate_batch(DstNativeV1ActorCritic(SMALL), no_dmg, np.array([1000000]),
                            1, None, None, options, True)
        with self.assertRaisesRegex(RuntimeError, "pool.step_damage"):
            RolloutCollector(no_dmg, DstNativeV1ActorCritic(SMALL), cfg, Curriculum(42))

    def test_authoritative_grading_before_lane_reset(self):
        model = DstNativeV1ActorCritic(SMALL)
        with DstNativePool(num_envs=1) as native:
            batch = native.reset()
        cfg = PPOConfig(num_envs=1, real_lua=True, pool_options={"max_episode_steps": 1})
        pool = Mock(scenarios=[SCENARIOS[1]], num_envs=1, priv_obs=None,
                    outcomes=np.zeros(1, np.uint8), step_damage=np.zeros(1, np.float32),
                    ticks_per_step=2)
        def reset(*args, **kwargs):
            pool.outcomes.fill(0)
            return batch
        pool.reset.side_effect = reset
        def step(actions):
            pool.outcomes[0] = code
            return (*batch, np.array([reward], np.float32), np.ones(1, np.uint8))
        pool.step.side_effect = step
        def evaluate():
            return _evaluate_batch(model, pool, np.array([1000000]), 1, None, None, cfg.pool_options, True)[0][0]
        for code, reward, expected in [(4, -2.601, "timeout"), (1, 1.399, "victory"),
                                       (2, 2., "death"), (3, -3., "survived")]:
            self.assertEqual(evaluate()["outcome"], expected)
            cur = Curriculum(42)
            RolloutCollector(pool, model, cfg, cur).collect(1)
            self.assertEqual(cur.scenarios["spider_combat"].win, float(expected in ("victory", "survived")))
        for code in (0, 255):
            with self.assertRaisesRegex(ValueError, "terminal outcome code"):
                evaluate()
            with self.assertRaisesRegex(ValueError, "terminal outcome code"):
                RolloutCollector(pool, model, cfg, Curriculum(42)).collect(1)

    def test_shard_native_timeouts_separate_survival_and_scavenge(self):
        config, = validation_configs("all", 1, 1000000, True, {"shard": "overworld"})
        for steps, expected in [(1350, "timeout"), (3900, "survived"), (2500, "death")]:
            self.assertEqual(episode_outcome(config.spec, steps, -.101, real_lua=True), expected)

    def test_recorder_shard_override_and_cross_shard_inference(self):
        cross = "custom_cross_scenario"
        for scenario, override, expected in [(cross, "overworld", "overworld"), (cross, None, "caves"),
                                             ("ow_s1_tallbird", None, None), ("spider_combat", None, None)]:
            argv = ["--checkpoint", "model.pt", "--scenarios", scenario, "--out-dir", str(self.root),
                    "--scripts-zip", "scripts.zip", "--device", "cpu"]
            if override:
                argv.extend(["--shard", override])
            with patch.object(record_replay, "load_checkpoint", return_value=(Mock(), {"shard": "caves"})), \
                    patch.object(record_replay, "_recorder", side_effect=StopIteration) as recorder, \
                    contextlib.redirect_stdout(io.StringIO()), self.assertRaises(StopIteration):
                record_replay.main(argv)
            command, = recorder.call_args.args
            self.assertEqual(command.count("--shard"), int(expected is not None))
            if expected:
                self.assertEqual(command[command.index("--shard") + 1], expected)

    def test_cross_shard_recorder_requires_unambiguous_shard(self):
        argv = ["--checkpoint", "model.pt", "--scenarios", "custom_cross_scenario",
                "--out-dir", str(self.root), "--scripts-zip", "scripts.zip", "--device", "cpu"]
        for state in ({}, {"shard": "all"}, {"shard": "bad"}):
            with patch.object(record_replay, "load_checkpoint", return_value=(Mock(), state)), \
                    patch.object(record_replay, "_recorder", side_effect=StopIteration) as recorder, \
                    contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, "--shard"):
                    record_replay.main(argv)
                recorder.assert_not_called()
                with self.assertRaises(StopIteration):
                    record_replay.main(argv + ["--shard", "caves"])
                command, = recorder.call_args.args
                self.assertEqual(command[command.index("--shard") + 1], "caves")

    def test_all_55_scenarios_have_tier_targets_durations_and_shards(self):
        self.assertEqual(len(ALL_REAL_LUA_SCENARIOS), 55)
        self.assertEqual(len(set(ALL_REAL_LUA_SCENARIOS)), 55)
        self.assertEqual(len(OVERWORLD_STAGE_A), 14)
        self.assertEqual(len(OVERWORLD_STAGE_B), 15)
        self.assertEqual(len(OVERWORLD_SCENARIOS), 29)
        self.assertEqual(len(CAVES_STAGE_A), 11)
        self.assertEqual(len(CAVES_STAGE_B), 11)
        self.assertEqual(len(CAVES_SCENARIOS), 22)
        self.assertEqual(stage_scenarios("overworld", "full"), OVERWORLD_SCENARIOS)
        self.assertEqual(stage_scenarios("caves", "full"), CAVES_SCENARIOS)
        self.assertEqual(stage_scenarios("all", "stage_a"), OVERWORLD_STAGE_A + CAVES_STAGE_A)
        for name in ALL_REAL_LUA_SCENARIOS:
            self.assertIn(name, TIER_TARGETS, f"missing TIER_TARGETS for {name}")
            self.assertIn(name, SCENARIO_DURATIONS, f"missing SCENARIO_DURATIONS for {name}")
            self.assertIn(scenario_shard(name), ("overworld", "caves"))

    def test_grad_accum_matches_single_minibatch_gradients(self):
        # F-012: Exercise active non-uniform risk supervision, padded recurrent spans (T=5, bptt=4),
        # uneven lane count (N=5), and grad_accum_steps > mb_lanes, comparing pre-step gradients directly.
        cfg_1 = PPOConfig(num_envs=5, rollout_len=5, bptt_len=4, num_minibatches=1,
                          grad_accum_steps=1, ppo_epochs=1, target_kl=10.0,
                          model=replace(SMALL, aux_heads=True), device="cpu")
        torch.manual_seed(101)
        base = DstNativeV1ActorCritic(cfg_1.model)
        with DstNativePool(num_envs=5) as pool:
            rollout = RolloutCollector(pool, base, cfg_1, Curriculum(42)).collect(5)
        # Inject non-uniform active risk labels across completed wins, deaths, and uneven damage.
        dmg = np.array([
            [5.0, 0.0, 12.0, 0.0, 3.0],
            [0.0, 40.0, 0.0, 20.0, 0.0],
            [18.0, 10.0, 0.0, 0.0, 25.0],
            [0.0, 0.0, 30.0, 15.0, 0.0],
            [7.0, 0.0, 0.0, 0.0, 10.0],
        ], dtype=np.float32)
        completed = [(1, 1, 10, 2, -3.0, "death"), (2, 0, 11, 3, 4.0, "victory"),
                     (4, 3, 12, 5, -1.0, "timeout")]
        for k, v in compute_risk_targets(5, 5, completed, dmg, horizon=3).items():
            rollout[k] = torch.from_numpy(v)
        self.assertTrue(rollout["risk_win_valid"].any())
        self.assertTrue(rollout["risk_death_valid"].any())
        self.assertTrue(rollout["risk_dmg_valid"].any())

        def run_with(accum):
            m = DstNativeV1ActorCritic(cfg_1.model)
            m.load_state_dict(base.state_dict())
            ao = make_adam_fast(m.actor_parameters(), cfg_1.lr)
            co = make_adam_fast(m.critic.parameters(), cfg_1.lr * 1.5)
            captured = []
            orig_step = ao.step
            def capture_step(*args, **kwargs):
                captured.append([p.grad.detach().clone() for p in m.parameters() if p.grad is not None])
                return orig_step(*args, **kwargs)
            ao.step = capture_step
            torch.manual_seed(777)
            res = ppo_update(m, rollout, ao, co, replace(cfg_1, grad_accum_steps=accum), 0.25, False)
            return res, captured[0], m

        r1, g1, m1 = run_with(1)
        self.assertGreater(r1["risk_loss"], 0.0)
        for accum in (2, 3, 8, 12):
            with self.subTest(grad_accum_steps=accum):
                rk, gk, mk = run_with(accum)
                for key in ("actor_loss", "critic_loss", "aux_loss", "risk_loss", "approx_kl"):
                    self.assertAlmostEqual(r1[key], rk[key], places=5, msg=key)
                self.assertEqual(len(g1), len(gk))
                for ga, gb in zip(g1, gk, strict=True):
                    torch.testing.assert_close(ga, gb, atol=1e-5, rtol=1e-5)
                for p1, pk in zip(m1.parameters(), mk.parameters(), strict=True):
                    torch.testing.assert_close(p1, pk, atol=1e-5, rtol=1e-5)

    def test_risk_labels_never_perturb_clipped_policy_gradients(self):
        # F-008: Risk head gradient clipping must be strictly isolated from policy+aux clipping.
        cfg = PPOConfig(num_envs=4, rollout_len=4, bptt_len=4, num_minibatches=1,
                        ppo_epochs=1, target_kl=10.0, max_grad_norm=1e-4,
                        model=replace(SMALL, aux_heads=True), device="cpu")
        torch.manual_seed(202)
        base = DstNativeV1ActorCritic(cfg.model)
        with DstNativePool(num_envs=4) as pool:
            rollout_a = RolloutCollector(pool, base, cfg, Curriculum(42)).collect(4)
        rollout_b = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in rollout_a.items()}
        rollout_a["risk_win_valid"].fill_(True)
        rollout_a["risk_death_valid"].fill_(True)
        rollout_a["risk_dmg_valid"].fill_(True)
        rollout_a["risk_win_target"].fill_(1.0)
        rollout_a["risk_death_target"].fill_(0.0)
        rollout_a["risk_dmg_target"].fill_(0.0)
        rollout_b["risk_win_valid"].fill_(True)
        rollout_b["risk_death_valid"].fill_(True)
        rollout_b["risk_dmg_valid"].fill_(True)
        rollout_b["risk_win_target"].fill_(0.0)
        rollout_b["risk_death_target"].fill_(1.0)
        rollout_b["risk_dmg_target"].fill_(2.0)

        def run(rollout):
            m = DstNativeV1ActorCritic(cfg.model)
            m.load_state_dict(base.state_dict())
            ao = make_adam_fast(m.actor_parameters(), cfg.lr)
            co = make_adam_fast(m.critic.parameters(), cfg.lr * 1.5)
            torch.manual_seed(55)
            ppo_update(m, rollout, ao, co, cfg, 0.0, False)
            return m

        ma, mb = run(rollout_a), run(rollout_b)
        for pa, pb in zip(ma.policy_parameters(), mb.policy_parameters(), strict=True):
            self.assertTrue(torch.equal(pa, pb), "risk labels perturbed clipped policy parameters")
        self.assertTrue(any(
            not torch.equal(pa, pb)
            for pa, pb in zip(ma.risk_parameters(), mb.risk_parameters(), strict=True)
        ))

    def test_terminal_nonfatal_damage_recorded_in_risk_targets(self):
        # F-003 & F-016: Simultaneous victory + nonfatal HP damage captured via pool.step_damage
        # in both PPO risk targets AND evaluation/behavior-runner zero-hit tier gates.
        model = DstNativeV1ActorCritic(SMALL)
        with DstNativePool(num_envs=1) as native:
            batch = native.reset()
        spec = ScenarioSpec(1, "ow_s1_spider_zero_hit", "overworld", True)
        cfg = PPOConfig(num_envs=1, real_lua=True, pool_options={"max_episode_steps": 1})
        pool = Mock(scenarios=[spec], num_envs=1, priv_obs=None,
                    outcomes=np.array([1], np.uint8), step_damage=np.array([37.5], np.float32),
                    ticks_per_step=2)
        pool.reset.return_value = batch
        pool.step.return_value = (*batch, np.array([3.5], np.float32), np.array([1], np.uint8))
        rollout = RolloutCollector(pool, model, cfg, Curriculum(42)).collect(1)
        self.assertTrue(bool(rollout["risk_dmg_valid"][0, 0]))
        self.assertAlmostEqual(float(rollout["risk_dmg_target"][0, 0]), 37.5 / 150.0, places=5)
        self.assertAlmostEqual(float(rollout["risk_win_target"][0, 0]), 1.0, places=5)
        self.assertAlmostEqual(float(rollout["risk_death_target"][0, 0]), 0.0, places=5)
        episodes, census = _evaluate_batch(model, pool, np.array([1000000], np.uint64), 1,
                                           None, None, cfg.pool_options, True)
        self.assertEqual(episodes[0]["outcome"], "victory")
        self.assertTrue(episodes[0]["won"])
        self.assertAlmostEqual(episodes[0]["damage_taken"], 37.5, places=5)
        self.assertEqual(episodes[0]["hp_drops"], 1)
        report = build_report(episodes, census, {"passed": 32, "total": 32}, spec=OBS_SPEC)
        self.assertFalse(report["tiers"]["ow_s1_spider_zero_hit"]["passed"])
        self.assertFalse(report["passed"])

    def test_risk_horizon_scales_with_ticks_per_step(self):
        # F-007: 5-second horizon requires exact divisor of 150 ticks and matches supplied pool cadence.
        self.assertEqual(risk_horizon_steps(1), 150)
        self.assertEqual(risk_horizon_steps(2), 75)
        self.assertEqual(risk_horizon_steps(3), 50)
        self.assertEqual(risk_horizon_steps(6), 25)
        for bad in (4, 7, 60):
            with self.assertRaisesRegex(ValueError, "dividing 150"):
                risk_horizon_steps(bad)
        model = DstNativeV1ActorCritic(SMALL)
        with DstNativePool(num_envs=1, options={"ticks_per_step": 6}) as pool6:
            self.assertEqual(pool6.ticks_per_step, 6)
            collector = RolloutCollector(pool6, model, PPOConfig(num_envs=1), Curriculum(42))
            self.assertEqual(collector.risk_horizon, 25)
            with self.assertRaisesRegex(ValueError, "disagrees"):
                RolloutCollector(pool6, model, PPOConfig(num_envs=1, pool_options={"ticks_per_step": 2}),
                                 Curriculum(42))
        with DstNativePool(num_envs=1, options={"ticks_per_step": 2}) as p2, \
                DstNativePool(num_envs=1, options={"ticks_per_step": 6}) as p6:
            with self.assertRaisesRegex(ValueError, "ticks_per_step"):
                MultiScenarioPool([p2, p6])

    def test_configure_torch_fast_supports_legacy_and_modern_cuda_tf32_apis(self):
        legacy_cuda = SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False))
        legacy_cudnn = SimpleNamespace(benchmark=False, allow_tf32=False)
        with patch.object(torch.backends, "cuda", legacy_cuda), \
                patch.object(torch.backends, "cudnn", legacy_cudnn), \
                patch.object(torch.cuda, "is_bf16_supported", return_value=True):
            self.assertTrue(configure_torch_fast(torch.device("cuda")))
        self.assertTrue(legacy_cuda.matmul.allow_tf32)
        self.assertTrue(legacy_cudnn.benchmark)
        self.assertTrue(legacy_cudnn.allow_tf32)
        modern_cuda = SimpleNamespace(matmul=SimpleNamespace(fp32_precision="ieee"))
        modern_cudnn = SimpleNamespace(benchmark=False, conv=SimpleNamespace(fp32_precision="ieee"))
        with patch.object(torch.backends, "cuda", modern_cuda), \
                patch.object(torch.backends, "cudnn", modern_cudnn), \
                patch.object(torch.cuda, "is_bf16_supported", return_value=False):
            self.assertFalse(configure_torch_fast(torch.device("cuda")))
        self.assertEqual(modern_cuda.matmul.fp32_precision, "tf32")
        self.assertTrue(modern_cudnn.benchmark)
        self.assertEqual(modern_cudnn.conv.fp32_precision, "tf32")

    def test_compile_flag_validation_split_backward_and_compiled_parity(self):
        with self.assertRaisesRegex(ValueError, "compile must be a bool"):
            PPOConfig(compile="yes")
        self.assertEqual(list(PPOConfig.__dataclass_fields__)[-1], "compile")
        for bad_dev in (torch.device("mps"), torch.device("cpu")):
            with self.assertRaisesRegex(ValueError, "only supported on CUDA"):
                _check_compile_device(bad_dev, True)
            _check_compile_device(bad_dev, False)
        _check_compile_device(torch.device("cuda"), True)
        with patch("sim.native_train.ppo.train_ppo") as run:
            ppo_main(["--device", "cuda", "--compile", "--num-envs", "2", "--total-steps", "4",
                      "--rollout-len", "2", "--bptt-len", "2", "--num-minibatches", "1"])
        self.assertTrue(run.call_args.args[0].compile)

        # Verify split-backward gradient parity, uint8 done-mask staging, GRU cell sync, and
        # (on CUDA) fullgraph CUDA-Graph rollout + compiled Triton PPO in TF32 and BF16.
        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))
        for dev in devices:
            with self.subTest(device=dev):
                bf16 = configure_torch_fast(dev)
                use_compile = dev.type == "cuda"
                torch.manual_seed(303)
                cfg = PPOConfig(num_envs=4, rollout_len=4, bptt_len=4, num_minibatches=1,
                                grad_accum_steps=2, ppo_epochs=1, target_kl=10.0,
                                model=replace(SMALL, aux_heads=True), device=str(dev),
                                compile=use_compile)
                base = DstNativeV1ActorCritic(cfg.model).to(dev)

                # 1) Warm up / capture actor-only rollout first, then verify stochastic RNG
                #    advances across post-capture replays with identical inputs and no reseeding,
                #    and verify in-place actor weight updates take effect immediately.
                rollout_fn = _build_rollout_step_fn(base, dev, compiled=use_compile)
                base.eval()
                obs0, ids0, masks0 = (x.to(dev) for x in truth_gate.adversarial_batch(4))
                priv_a = torch.randn(4, PRIV_OBS, device=dev)
                priv_b = priv_a + 10.0
                hx0 = torch.zeros(4, SMALL.gru_dim, device=dev)
                done0 = torch.tensor([False, True, False, False], device=dev)
                seen_actions = []
                with torch.no_grad():
                    for _ in range(3):
                        if dev.type == "cuda":
                            torch.compiler.cudagraph_mark_step_begin()
                        with make_autocast(dev, bf16):
                            rollout_fn(obs0, ids0, masks0, hx0, done0)
                    replay_graph_ids = set()
                    for _ in range(6):
                        if dev.type == "cuda":
                            torch.compiler.cudagraph_mark_step_begin()
                        with make_autocast(dev, bf16):
                            act, lp, nhx = rollout_fn(obs0, ids0, masks0, hx0, done0)
                        if dev.type == "cuda":
                            from torch._inductor import cudagraph_trees
                            dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
                            mgr = cudagraph_trees.get_container(dev_idx).tree_manager
                            self.assertIsNotNone(mgr)
                            self.assertEqual(type(mgr.current_node).__name__, "CUDAGraphNode")
                            replay_graph_ids.add(getattr(mgr.current_node, "id", None))
                        seen_actions.append(act.clone().cpu())
                        self.assertTrue(torch.isfinite(lp).all() and torch.isfinite(nhx).all())
                    if dev.type == "cuda":
                        self.assertEqual(len(replay_graph_ids), 1)
                    # Verify critic value sensitivity to priv_obs and query-0-only final layer parity.
                    with make_autocast(dev, bf16):
                        val_a = base.critic(obs0, ids0, priv_a, hx0, done0)["value"]
                        val_b = base.critic(obs0, ids0, priv_b, hx0, done0)["value"]
                self.assertTrue(any(not torch.equal(seen_actions[0], a) for a in seen_actions[1:]),
                                "compiled rollout repeated identical stochastic actions after capture")
                self.assertGreater((val_a - val_b).abs().max().item(), 1e-4)

                # In-place weight updates (as performed by Adam) must take effect immediately on
                # the already-compiled actor rollout function (including CUDA Graphs).
                with torch.no_grad():
                    torch.manual_seed(909)
                    if dev.type == "cuda":
                        torch.compiler.cudagraph_mark_step_begin()
                    with make_autocast(dev, bf16):
                        _, lp_before, _ = rollout_fn(obs0, ids0, masks0, hx0, done0)
                    lp_before = lp_before.clone()
                    delta = torch.linspace(-0.5, 0.5, base.actor.verb_head.bias.numel(), device=dev)
                    base.actor.verb_head.bias.add_(delta)
                    torch.manual_seed(909)
                    if dev.type == "cuda":
                        torch.compiler.cudagraph_mark_step_begin()
                    with make_autocast(dev, bf16):
                        act_u, lp_updated, _ = rollout_fn(obs0, ids0, masks0, hx0, done0)
                        lp_eager = base.actor(obs0, ids0, masks0, hx0, act_u.clone(), False, done0,
                                              False, False, False)["log_prob"]
                    lp_updated = lp_updated.clone()
                    base.actor.verb_head.bias.sub_(delta)
                torch.testing.assert_close(lp_updated, lp_eager, atol=1e-2 if bf16 else 1e-4, rtol=1e-2 if bf16 else 1e-4)
                self.assertGreater((lp_updated - lp_before).abs().max().item(), 1e-3)

                # load_state_dict(..., assign=True) must keep _gru_cell_params synchronized with self.gru.
                assigned = DstNativeV1ActorCritic(cfg.model).to(dev)
                shifted = {k: v.detach().clone() + 0.05 for k, v in base.state_dict().items()}
                assigned.load_state_dict(shifted, assign=True)
                self.assertIs(assigned.actor._gru_cell_params[0], assigned.actor.gru.weight_ih_l0)
                self.assertIs(assigned.critic._gru_cell_params[0], assigned.critic.gru.weight_ih_l0)

                # 2) End-to-end compiled RolloutCollector (back-to-back calls verify pinned-buffer
                #    safety and uint8 done-mask preservation) + independent joint-backward reference
                #    vs split eager and compiled ppo_update (FP32, plus production BF16 on CUDA).
                with DstNativePool(num_envs=4) as pool:
                    collector = RolloutCollector(pool, base, cfg, Curriculum(42))
                    collector.collect(2)
                    rollout = collector.collect(4)
                self.assertEqual(rollout["dones"].dtype, torch.uint8)
                self.assertTrue(torch.equal(rollout["dones"][:-1].bool(), rollout["prev_done"][1:]))
                rollout["prev_done"][2, 1] = True  # exercise mid-BPTT GRU reset path
                rollout["priv"] = torch.randn(4, 4, PRIV_OBS, device=dev)
                # Inject deterministic, non-uniform risk supervision so risk_head gradients are active.
                rollout["risk_win_valid"] = torch.tensor(
                    [[True, False, True, False], [False, True, True, False],
                     [True, True, False, True], [False, True, False, True]], device=dev)
                rollout["risk_win_target"] = torch.tensor(
                    [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0],
                     [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], device=dev)
                rollout["risk_death_valid"] = torch.tensor(
                    [[True, True, False, True], [True, False, True, True],
                     [False, True, True, False], [True, False, True, True]], device=dev)
                rollout["risk_death_target"] = torch.tensor(
                    [[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 1.0],
                     [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], device=dev)
                rollout["risk_dmg_valid"] = rollout["risk_death_valid"].clone()
                rollout["risk_dmg_target"] = torch.tensor(
                    [[0.0, 12.5, 0.0, 4.0], [28.0, 0.0, 3.0, 19.0],
                     [0.0, 7.5, 15.0, 0.0], [2.0, 0.0, 31.0, 6.0]], device=dev) / 150.0
                self.assertGreater(rollout["risk_win_target"][rollout["risk_win_valid"]].sum().item(), 0.0)
                self.assertGreater(rollout["risk_death_target"][rollout["risk_death_valid"]].sum().item(), 0.0)
                self.assertGreater(rollout["risk_dmg_target"][rollout["risk_dmg_valid"]].sum().item(), 0.0)

                def run_joint_reference(use_bf16):
                    m = DstNativeV1ActorCritic(cfg.model).to(dev)
                    m.load_state_dict(base.state_dict())
                    m.train()
                    rates = schedule(cfg, 0.1)
                    torch.manual_seed(555)
                    mb, = list(recurrent_minibatches(rollout, cfg.bptt_len, cfg.num_minibatches))
                    denom, aux_denoms, risk_denoms = _microbatch_denoms(mb, m.config.aux_heads)
                    valid = mb["valid"]
                    weight = mb["weights"] * valid
                    with make_autocast(dev, use_bf16):
                        out = m(mb["obs"], mb["ids"], mb["masks"], mb["hx"], mb["actions"],
                                priv_obs=mb.get("priv"), critic_hx=mb["critic_hx"],
                                done_mask=mb["prev_done"], validate_inputs=False)
                    logratio = out["log_prob"] - mb["log_prob"]
                    ratio = logratio.exp()
                    kl = ((logratio.detach().expm1() - logratio.detach()) * valid).sum() / denom
                    clipped = ratio.clamp(1 - cfg.clip_coef, 1 + cfg.clip_coef)
                    objective = torch.minimum(ratio * mb["adv"], clipped * mb["adv"])
                    entropy = (out["ent_verb"] * rates["ent_verb_coef"]
                               + out["ent_move_reg"] * rates["ent_move_coef"]
                               + out["ent_arg_reg"] * rates["ent_arg_coef"])
                    actor_loss = -((objective + entropy) * weight).sum() / denom
                    aux_loss = _aux_loss(out, mb, aux_denoms)
                    risk_loss = _risk_loss(out, mb, risk_denoms)
                    critic_loss = (m.critic.loss(out, mb["returns"], reduction="none") * weight).sum() / denom
                    (actor_loss + cfg.aux_coef * aux_loss + risk_loss + critic_loss).backward()
                    for params in (m.policy_parameters(), m.risk_parameters(), m.critic.parameters()):
                        torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm, error_if_nonfinite=True)
                    grads = {name: p.grad.detach().float().clone()
                             for name, p in m.named_parameters() if p.grad is not None}
                    return dict(actor_loss=actor_loss.item(), critic_loss=critic_loss.item(),
                                aux_loss=aux_loss.item(), risk_loss=risk_loss.item(),
                                approx_kl=kl.item()), grads

                def run_update(compiled, use_bf16):
                    m = DstNativeV1ActorCritic(cfg.model).to(dev)
                    m.load_state_dict(base.state_dict())
                    ao = make_adam_fast(m.actor_parameters(), cfg.lr, device=dev)
                    co = make_adam_fast(m.critic.parameters(), cfg.lr * 1.5, device=dev)
                    afn = (torch.compile(m.actor._encode_trunk, mode="default", fullgraph=True)
                           if compiled else None)
                    cfn = (torch.compile(m.critic._encode_trunk, mode="default", fullgraph=True)
                           if compiled else None)
                    grads = {}
                    orig_a_step, orig_c_step = ao.step, co.step
                    def snap_a(*a, **kw):
                        for name, p in m.named_parameters():
                            if p.grad is not None and not name.startswith("critic."):
                                grads[name] = p.grad.detach().float().clone()
                        return orig_a_step(*a, **kw)
                    def snap_c(*a, **kw):
                        for name, p in m.named_parameters():
                            if p.grad is not None and name.startswith("critic."):
                                grads[name] = p.grad.detach().float().clone()
                        return orig_c_step(*a, **kw)
                    ao.step, co.step = snap_a, snap_c
                    torch.manual_seed(555)
                    res = ppo_update(m, rollout, ao, co, cfg, 0.1, use_bf16,
                                     actor_trunk_fn=afn, critic_trunk_fn=cfn)
                    return res, grads, m

                modes = [(False, 5e-3, 3) if dev.type == "cuda" else (False, 1e-4, 4)]
                if bf16:
                    modes.append((True, 2e-2, 2))
                for use_bf16, tol, places in modes:
                    res_ref, g_ref = run_joint_reference(use_bf16)
                    self.assertGreater(res_ref["risk_loss"], 0.0)
                    risk_names = [n for n, _ in base.named_parameters() if n.startswith("actor.risk_head.")]
                    self.assertGreater(len(risk_names), 0)
                    for rname in risk_names:
                        self.assertIn(rname, g_ref)
                        self.assertGreater(g_ref[rname].abs().max().item(), 0.0)
                    res_e, g_e, m_check = run_update(False, use_bf16)
                    runs = [("split_eager", res_e, g_e)]
                    if use_compile:
                        res_c, g_c, m_check = run_update(True, use_bf16)
                        runs.append(("split_compiled", res_c, g_c))
                    for label, res_got, g_got in runs:
                        for key in ("actor_loss", "critic_loss", "aux_loss", "risk_loss", "approx_kl"):
                            self.assertAlmostEqual(res_ref[key], res_got[key], places=places,
                                                   msg=f"{label} bf16={use_bf16} {key}")
                        self.assertEqual(set(g_ref), set(g_got))
                        for name, gref in g_ref.items():
                            torch.testing.assert_close(gref, g_got[name], atol=tol, rtol=tol,
                                                       msg=f"{label} bf16={use_bf16} {name}")
                # Checkpoint keys must stay 100% unwrapped (zero _orig_mod. prefix).
                ckpt = Path(self.tmp.name) / f"compiled_{dev.type}.pt"
                save_checkpoint(ckpt, m_check, training_state={"shard": "overworld", "steps": 16, "update": 1})
                for sd_name, sd in (("actor", m_check.actor.state_dict()),
                                    ("critic", m_check.critic.state_dict()),
                                    ("aux", m_check.aux_heads.state_dict())):
                    self.assertTrue(all("_orig_mod" not in k for k in sd), f"{sd_name} leaked _orig_mod")
                reloaded, state = load_checkpoint(ckpt, dev)
                self.assertEqual(state["steps"], 16)
                for p1, p2 in zip(m_check.parameters(), reloaded.parameters(), strict=True):
                    torch.testing.assert_close(p1, p2, atol=0, rtol=0)

    def test_stage_preset_resolves_effective_shard_before_expanding(self):
        # F-009: --shard all --stage stage_a with pool_options={"shard": "caves"} expands only Caves Stage A.
        ckpt = self.root / "stage_eval.pt"
        save_checkpoint(ckpt, DstNativeV1ActorCritic(SMALL))
        with patch("sim.native_train.eval.evaluate_policy", return_value={"passed": False}) as ev, \
                patch("sim.native_train.eval.write_report"), \
                patch("sim.native_train.eval.format_behavior_runner_report", return_value="ok"), \
                contextlib.redirect_stdout(io.StringIO()):
            eval_main(["--checkpoint", str(ckpt), "--shard", "all", "--stage", "stage_a",
                       "--real-lua", "--pool-options", '{"shard":"caves"}'])
        self.assertEqual(ev.call_args.kwargs["pool_options"]["scenario_mix"], list(CAVES_STAGE_A))
        with patch("sim.native_train.ppo.train_ppo") as tr:
            ppo_main(["--shard", "all", "--stage", "stage_a", "--real-lua",
                      "--pool-options", '{"shard":"caves"}'])
        cfg = tr.call_args.args[0]
        self.assertEqual(list(cfg.pool_options["scenario_mix"]), list(CAVES_STAGE_A))
        self.assertEqual(list(cfg.eval_pool_options["scenario_mix"]), list(CAVES_STAGE_A))

    def test_recorder_protocol_error_reaps_child_and_reports_stderr(self):
        script = ("import sys, time; sys.stderr.write('x'*100000 + 'bad frame\\n'); "
                  "print('malformed', flush=True); time.sleep(30)")
        with self.assertRaisesRegex(RuntimeError, "bad frame"):
            with record_replay._recorder([sys.executable, "-c", script]) as proc:
                json.loads(proc.stdout.readline())
        self.assertIsNotNone(proc.returncode)
        self.assertTrue(proc.stdin.closed)

    def test_verify_pair_requires_steps_and_tolerates_roundoff(self):
        path = self.root / "sample.dstreplay"
        with self.assertRaisesRegex(ValueError, "at least one"):
            record_replay.verify_pair(path, {"steps": 0})
        path.write_bytes(b"DSTRPL01")
        sidecar = path.with_suffix(".rl.jsonl")
        header = dict(type="header", schema=record_replay.TELEMETRY_SCHEMA, version=1)
        row = dict(type="step", step=0, tick=0, policy=dict(cum_reward=100.0005))
        sidecar.write_text(json.dumps(header) + "\n" + json.dumps(row) + "\n")
        result = {"steps": 1, "return": 100., "replay": path, "telemetry": sidecar}
        record_replay.verify_pair(path, result)
        # Also verify compact v2 gzip and zstd sidecars pass verify_pair.
        import gzip as _gzip
        gz_sidecar = path.with_suffix(".rl.jsonl.gz")
        header_v2 = dict(type="header", schema=record_replay.TELEMETRY_SCHEMA, version=2)
        with _gzip.open(gz_sidecar, "wt", encoding="utf-8") as gz_f:
            gz_f.write(json.dumps(header_v2) + "\n" + json.dumps(row) + "\n")
        record_replay.verify_pair(path, {"steps": 1, "return": 100., "replay": path, "telemetry": gz_sidecar})
        result["return"] = 100.1
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            record_replay.verify_pair(path, result)

    def test_evaluation_null_and_invalid_ticks(self):
        model = DstNativeV1ActorCritic(SMALL)
        with patch.object(MultiScenarioPool, "from_configs") as create:
            for invalid in (0, 61, True, "2", 2.0):
                with self.assertRaisesRegex(ValueError, "ticks_per_step"):
                    evaluate_policy(model, pool_options={"ticks_per_step": invalid})
            create.assert_not_called()
        with patch.object(MultiScenarioPool, "from_configs", wraps=MultiScenarioPool.from_configs) as create:
            evaluate_policy(model, episodes_per_scenario=1, max_steps=2, telemetry_dir=self.root,
                            pool_options={"ticks_per_step": None})
            for config in create.call_args.args[0]:
                self.assertEqual(config.options["ticks_per_step"], 2)
        paths = list(self.root.glob("*.rl.jsonl*"))
        self.assertEqual(len(paths), 4)
        for path in paths:
            header, *steps = read_telemetry_lines(path)
            self.assertEqual(header["ticks_per_step"], 2)
            self.assertEqual([s["tick"] for s in steps], [0, 2])

    def test_evaluation_tick_interval_and_sidecar_publication(self):
        model = DstNativeV1ActorCritic(SMALL)
        with DstNativePool(num_envs=1) as pool:
            episodes, _ = _evaluate_batch(model, pool, np.array([1000000], np.uint64), 3,
                                          self.root, 0, {"ticks_per_step": 4}, False)
        path = Path(episodes[0]["telemetry"])
        header, *rows = read_telemetry_lines(path)
        self.assertEqual(header["ticks_per_step"], 4)
        self.assertEqual([row["tick"] for row in rows], [0, 4, 8])
        original = path.read_bytes()
        with self.assertRaises(FileExistsError):
            export_episode_telemetry(path, rows[:1])
        self.assertEqual(path.read_bytes(), original)
        for invalid in (True, 0, 61, 1.5, "2"):
            with self.assertRaisesRegex(ValueError, "ticks_per_step"):
                export_episode_telemetry(path, rows, ticks_per_step=invalid, overwrite=True)
        export_episode_telemetry(path, rows[:1], overwrite=True)
        self.assertEqual(len(read_telemetry_lines(path)), 2)
        self.assertEqual(list(self.root.iterdir()), [path])

    def test_viewer_sidecar_units_masks_and_order(self):
        with DstNativePool(num_envs=1, scenario=0) as pool:
            obs, ids, masks = (a[0].copy() for a in pool.reset())
        # F-007: Populate distinct sentinels across all three ray bands (clr8, light8, web8)
        # so an off-by-one ray slice can never pass accidentally.
        obs[SELF_END - 24:SELF_END - 16] = np.linspace(0.11, 0.18, 8, dtype=np.float32)
        obs[SELF_END - 16:SELF_END - 8] = np.linspace(0.21, 0.28, 8, dtype=np.float32)
        obs[SELF_END - 8:SELF_END] = np.linspace(0.31, 0.38, 8, dtype=np.float32)
        args = dict(obs=obs, ids=ids, masks=masks, action=[0, 8, 0, 0], reward=0.2, cum_reward=0.2,
                    value=1.25, entropy=0., log_prob=0., move_probs=np.eye(9)[0], verb_probs=np.eye(9)[8])
        row = telemetry_step(step=0, **args)
        row2 = telemetry_step(step=1, **args)
        path = export_episode_telemetry(self.root / "run.dstreplay", [row, row2], seed=7, checkpoint_step=10)
        self.assertEqual(path.name, f"run{default_telemetry_suffix()}")
        header, a, b = read_telemetry_lines(path)
        self.assertEqual((header["type"], header["schema"], header["version"]),
                         ("header", "dst_native_v1_telemetry", 2))
        self.assertEqual((a["tick"], b["tick"], b["step"]), (0, 2, 1))
        self.assertEqual(a["action"]["verb"], 8)
        self.assertEqual(a["policy"]["reward"], 0.2)
        self.assertEqual(a["policy"]["verb_probs"], args["verb_probs"].tolist())
        self.assertEqual(a["rays"]["clr8"], obs[SELF_END - 24:SELF_END - 16].tolist())
        self.assertEqual(a["rays"]["light8"], obs[SELF_END - 16:SELF_END - 8].tolist())
        self.assertEqual(a["rays"]["web8"], obs[SELF_END - 8:SELF_END].tolist())
        self.assertEqual(a["masks"]["verb_mask"], masks[9:18].tolist())
        self.assertEqual(a["masks"]["legal_counts"][7], int(masks[1202:2226].sum()))
        self.assertEqual(a["task"]["mode"], 3)
        self.assertAlmostEqual(a["vision"]["vis_radius"], float(obs[27]) * 20)
        self.assertEqual(a["entities_obs"][0]["dx"], float(obs[INV_END + 1]) * 32)
        self.assertEqual(a["recipes"][0]["name_hash"], int(ids[96]))
        self.assertTrue(a["recipes"][0]["can_build"])
        # Compact v2: no duplicate top-level copies & unchanged recipes omitted on step 1.
        self.assertNotIn("reward", a)
        self.assertNotIn("clr8", a)
        self.assertNotIn("recipes", b)
        self.assertNotIn("priv", json.dumps([header, a, b]))
        # Verify explicit .rl.jsonl.gz and .rl.jsonl paths round-trip cleanly too.
        gz_path = export_episode_telemetry(self.root / "run_gz.rl.jsonl.gz", [row, row2], seed=7)
        self.assertEqual(gz_path.name, "run_gz.rl.jsonl.gz")
        self.assertEqual(len(read_telemetry_lines(gz_path)), 3)
        plain_path = export_episode_telemetry(self.root / "run_plain.rl.jsonl", [row, row2], seed=7)
        self.assertEqual(plain_path.name, "run_plain.rl.jsonl")
        self.assertEqual(len(read_telemetry_lines(plain_path)), 3)
        # P2 #6: Bounded streaming reader trips cleanly on .zst, .gz, and plain files exceeding cap.
        for bounded_path in (path, gz_path, plain_path):
            with self.assertRaisesRegex(ValueError, "decompressed limit"):
                read_telemetry_lines(bounded_path, max_bytes=64)
        before = path.read_bytes()
        for bad in ([row, row], [row2, row], [dict(row, entropy=float("nan"))], []):
            with self.assertRaises(ValueError):
                export_episode_telemetry(path, bad)
            self.assertEqual(path.read_bytes(), before)
        with self.assertRaises(ValueError):
            telemetry_step(step=1, **dict(args, move_probs=np.zeros(9)))

    def test_critic_query_first_matches_full_attention_and_gradients(self):
        torch.manual_seed(17)
        cfg = ModelConfig(d_model=32, n_layers=2, n_heads=4, gru_dim=32)
        critic = DstNativeV1ActorCritic(cfg).critic
        obs, ids, _ = truth_gate.adversarial_batch(4)
        priv = torch.randn(4, PRIV_OBS)
        # Reference: run all layers with full AttentionBlock.forward and slice token 0.
        tokens_ref, bias_ref = critic._tokens(obs, ids)
        g_tok = critic.priv_global(priv[:, :16])
        e_tok = critic.priv_ent(priv[:, 16:].reshape(-1, 32, 16))
        tokens_ref = torch.cat((tokens_ref[:, :1] + g_tok[:, None],
                                tokens_ref[:, 1:33] + e_tok, tokens_ref[:, 33:]), dim=1)
        for block in critic.layers:
            tokens_ref = block(tokens_ref, bias_ref)
        ref_out = critic.norm(tokens_ref[:, :1].float())
        fast_out = critic._encode_trunk(obs, ids, priv)
        self.assertEqual(fast_out.shape, (4, 1, cfg.d_model))
        torch.testing.assert_close(fast_out, ref_out, atol=1e-5, rtol=1e-5)
        # Gradient parity through shared qkv/out/ffn weights.
        critic.zero_grad()
        ref_out.square().mean().backward()
        ref_grads = [p.grad.clone() if p.grad is not None else None for p in critic.parameters()]
        critic.zero_grad()
        critic._encode_trunk(obs, ids, priv).square().mean().backward()
        for p, rg in zip(critic.parameters(), ref_grads, strict=True):
            if rg is None:
                self.assertIsNone(p.grad)
            else:
                torch.testing.assert_close(p.grad, rg, atol=1e-5, rtol=1e-5)

    def test_deferred_batched_critic_matches_stepwise_critic(self):
        torch.manual_seed(29)
        cfg = PPOConfig(num_envs=4, rollout_len=5, bptt_len=3, num_minibatches=1,
                        device="cpu", model=SMALL)
        model = DstNativeV1ActorCritic(SMALL)
        with DstNativePool(num_envs=4) as pool:
            collector = RolloutCollector(pool, model, cfg, Curriculum(42))
            rollout = collector.collect(5)
            # Re-run critic step-by-step on the exact collected rollout tensors + resets.
            chx = torch.zeros(4, SMALL.gru_dim)
            for t in range(5):
                torch.testing.assert_close(rollout["critic_hx"][t], chx, atol=1e-5, rtol=1e-5)
                cout = model.critic(rollout["obs"][t], rollout["ids"][t], rollout.get("priv")[t]
                                    if "priv" in rollout else None, chx, rollout["prev_done"][t])
                torch.testing.assert_close(rollout["values"][t], cout["value"], atol=1e-5, rtol=1e-5)
                chx = cout["next_hx"]
            torch.testing.assert_close(collector.critic_hx, chx, atol=1e-5, rtol=1e-5)
            for key in ("t_fwd", "t_step", "t_reset", "t_critic"):
                self.assertIn(key, collector.last_timings)
                self.assertGreaterEqual(collector.last_timings[key], 0.0)

    def test_step_masked_next_seeds_lane_packing_and_no_eval_telemetry(self):
        from .env import _pack_real_lua_configs
        # 1. Synthetic pool supports masked step & next_seeds natively.
        with DstNativePool(num_envs=2, scenario=1, options={"max_episode_steps": 2}) as pool:
            self.assertTrue(pool.supports_masked_step)
            self.assertTrue(pool.supports_next_seeds)
            obs0, _, _ = pool.reset(seeds=np.array([11, 22], dtype=np.uint64))
            actions = np.zeros((2, 4), dtype=np.uint8)
            obs1, _, _, rew1, done1 = pool.step(actions, active_mask=np.array([0, 1], dtype=np.uint8))
            np.testing.assert_array_equal(obs1[0], obs0[0])
            self.assertEqual((float(rew1[0]), int(done1[0])), (0.0, 0))
            with self.assertRaisesRegex(ValueError, "mutually exclusive"):
                pool.step(actions, active_mask=np.ones(2, np.uint8), next_seeds=np.array([1, 2], np.uint64))
            with self.assertRaisesRegex(ValueError, "binary"):
                pool.step(actions, active_mask=np.array([2, 1], dtype=np.uint8))
            # Step with next_seeds until lane 1 hits max_episode_steps=2 and auto-resets.
            next_seeds = np.array([701, 702], dtype=np.uint64)
            obs2, _, _, _, done2 = pool.step(actions, next_seeds=next_seeds)
            self.assertEqual(int(done2[1]), 1)
            obs_ref, _, _ = pool.reset(env_mask=np.array([0, 1], dtype=np.uint8), seeds=next_seeds)
            np.testing.assert_array_equal(obs2[1], obs_ref[1])

        # 2. _pack_real_lua_configs merges same-shard fixed-scenario configs, respects explicit
        #    singleton scenario_mix over ScenarioSpec aliases (F-002), distributes a single global
        #    worker budget across shards (F-003), and splits before the 64 KiB JSON ABI cap (F-004).
        from .env import MAX_CONSTRUCTOR_JSON_BYTES, _constructor_json
        ow_cfgs = validation_configs(
            "overworld", 4, 1_000_000, True,
            {"scenario_mix": ["ow_s1_spider_zero_hit", "ow_s1_tallbird", "ow_s1_beefalo"], "num_workers": 6},
        )
        packed = _pack_real_lua_configs(ow_cfgs, pack_workers=6)
        self.assertEqual(len(packed), 1)
        self.assertEqual(packed[0].num_envs, 12)
        self.assertEqual(packed[0].options["num_workers"], 6)
        self.assertEqual(packed[0].options["lane_scenarios"],
                         ["ow_s1_spider_zero_hit"] * 4 + ["ow_s1_tallbird"] * 4 + ["ow_s1_beefalo"] * 4)

        # F-002: ScenarioSpec alias whose name differs from explicit singleton scenario_mix.
        alias_cfgs = [
            PoolConfig(1, SCENARIOS[1], 42, True, {"scenario_mix": ["ow_s1_spider_zero_hit"]}),
            PoolConfig(1, SCENARIOS[1], 42, True, {"scenario_mix": ["ow_s1_tentacle_solo"]}),
        ]
        packed_alias = _pack_real_lua_configs(alias_cfgs)
        self.assertEqual(len(packed_alias), 1)
        self.assertEqual(packed_alias[0].options["lane_scenarios"],
                         ["ow_s1_spider_zero_hit", "ow_s1_tentacle_solo"])

        # F-003: Single global worker budget split across multiple shards (total == 4, not 8).
        mixed_cfgs = validation_configs(
            "all", 4, 1_000_000, True,
            {"scenario_mix": ["ow_s1_tallbird", "ow_s1_beefalo", "cv_s1_bat_group", "cv_s1_slurper"],
             "num_workers": 4},
        )
        packed_mixed = _pack_real_lua_configs(mixed_cfgs, pack_workers=4)
        self.assertEqual([c.spec.shard for c in packed_mixed], ["overworld", "caves"])
        self.assertEqual([c.num_envs for c in packed_mixed], [8, 8])
        self.assertEqual([c.options["num_workers"] for c in packed_mixed], [2, 2])
        self.assertEqual(sum(c.options["num_workers"] for c in packed_mixed), 4)
        with self.assertRaisesRegex(ValueError, "num_workers"):
            _pack_real_lua_configs(mixed_cfgs, pack_workers=1)

        # F-004: Oversized packed JSON (> 65,536 bytes) splits into valid constructor chunks.
        huge_cfgs = [
            PoolConfig(1536, SCENARIOS[1], 42, True, {"scenario_mix": ["ow_s1_spider_zero_hit"]}),
            PoolConfig(1536, SCENARIOS[1], 42, True, {"scenario_mix": ["ow_s1_tentacle_solo"]}),
        ]
        packed_huge = _pack_real_lua_configs(huge_cfgs)
        self.assertEqual(len(packed_huge), 2)
        for c in packed_huge:
            self.assertLessEqual(len(_constructor_json(c)), MAX_CONSTRUCTOR_JSON_BYTES)

        # F-005: MultiScenarioPool.from_configs does not silently repack caller configs.
        with patch.object(DstNativePool, "from_config", side_effect=lambda cfg, _: cfg) as mk:
            with patch.object(MultiScenarioPool, "__init__", return_value=None):
                MultiScenarioPool.from_configs(alias_cfgs)
        self.assertEqual(mk.call_count, 2)

        # 3. eval_telemetry=False skips .rl.jsonl sidecars and logs split timers.
        cfg = PPOConfig(shard="overworld", num_envs=2, total_steps=8, rollout_len=4, bptt_len=2,
                        ppo_epochs=1, num_minibatches=1, eval_every=1, eval_episodes=1, eval_steps=3,
                        eval_telemetry=False, eval_max_lanes=1, device="cpu", out_dir=self.root / "fast_eval", model=SMALL)
        with contextlib.redirect_stdout(io.StringIO()):
            train_ppo(cfg)
        row = json.loads((self.root / "fast_eval" / "metrics.jsonl").read_text().splitlines()[-1])
        for key in ("t_rollout", "t_update", "t_eval", "t_fwd", "t_step", "t_reset", "t_critic"):
            self.assertIn(key, row)
        eval_dir = self.root / "fast_eval" / f"eval-{row['steps']:09d}"
        self.assertTrue((eval_dir / "report.json").is_file())
        self.assertEqual(list(eval_dir.glob("*.rl.jsonl*")), [])

    def test_early_kl_stops_before_critic_backward(self):
        torch.manual_seed(73)
        cfg = PPOConfig(num_envs=4, rollout_len=4, bptt_len=4, num_minibatches=1,
                        grad_accum_steps=2, ppo_epochs=2, target_kl=1e-6, lr=0.05,
                        device="cpu", model=SMALL)
        model = DstNativeV1ActorCritic(SMALL)
        actor_opt = torch.optim.Adam(model.actor_parameters(), lr=cfg.lr)
        critic_opt = torch.optim.Adam(model.critic.parameters(), lr=cfg.lr)
        with DstNativePool(num_envs=4) as pool:
            rollout = RolloutCollector(pool, model, cfg, Curriculum(42)).collect(4)
        # Keep an identical clone to verify multi-chunk early-stop last_kl matches single-chunk exact KL (F-007).
        ref_model = DstNativeV1ActorCritic(SMALL)
        ref_model.load_state_dict(model.state_dict())
        ref_aopt = torch.optim.Adam(ref_model.actor_parameters(), lr=cfg.lr)
        ref_copt = torch.optim.Adam(ref_model.critic.parameters(), lr=cfg.lr)
        torch.manual_seed(555)
        ref_metrics = ppo_update(ref_model, rollout, ref_aopt, ref_copt,
                                 replace(cfg, grad_accum_steps=1), 0.0, False)
        # First epoch updates actor (on-policy KL=0); second epoch has KL >> 1e-6 on chunk 0
        # and must abort BEFORE calling model.critic on epoch 2, while reporting exact full-minibatch last_kl.
        critic_calls = 0
        orig_critic = model.critic.forward

        def counted_critic(*args, **kwargs):
            nonlocal critic_calls
            critic_calls += 1
            return orig_critic(*args, **kwargs)

        torch.manual_seed(555)
        with patch.object(model.critic, "forward", side_effect=counted_critic):
            metrics = ppo_update(model, rollout, actor_opt, critic_opt, cfg, 0.0, False)
        self.assertTrue(metrics["early_stop"])
        self.assertEqual(metrics["minibatches"], 1)
        # Only the 2 microbatch chunks of epoch 1 ran critic; epoch 2 stopped before chunk 0 critic.
        self.assertEqual(critic_calls, 2)
        self.assertAlmostEqual(metrics["last_kl"], ref_metrics["last_kl"], places=5)

    def test_r2_eval_finiteness_model_mode_and_synthetic_workers(self):
        from sim.native_train.eval import _build_eval_actor_fn
        # F-012: Synthetic pools explicitly reject num_workers instead of silently discarding it.
        for training in (False, True):
            with self.assertRaisesRegex(ValueError, "num_workers requires real_lua=True"):
                scenario_configs("overworld", 2, 42, False, {"num_workers": 2}, training=training)

        # F-010: Failed packing / insufficient worker budget leaves model.training untouched.
        model = DstNativeV1ActorCritic(SMALL)
        model.train(True)
        with self.assertRaisesRegex(ValueError, "num_workers"):
            evaluate_policy(
                model, shard="all", episodes_per_scenario=1, max_steps=1, real_lua=True,
                pool_options={"scenario_mix": ["spider_combat", "ancient_guardian"], "num_workers": 1},
            )
        self.assertTrue(model.training)

        # F-009: Non-finite movement head with finite verb_logits (selecting verb 0) must be
        # rejected in both actor-only paths (default & compiled/actor_fn) and telemetry-enabled eval.
        bad = DstNativeV1ActorCritic(SMALL)
        with torch.no_grad():
            bad.actor.verb_head.weight.zero_()
            bad.actor.verb_head.bias.zero_()
            bad.actor.verb_head.bias[0] = 10.0  # force deterministic verb 0 (NONE) with finite verb_logits
            bad.actor.move_head.bias.fill_(float("nan"))
        with self.assertRaisesRegex(ValueError, "non-finite validation policy output"):
            evaluate_policy(bad, shard="overworld", episodes_per_scenario=1, max_steps=1, telemetry_dir=None)
        actor_fn = _build_eval_actor_fn(bad.actor, torch.device("cpu"), False)
        with self.assertRaisesRegex(ValueError, "non-finite validation policy output"):
            evaluate_policy(bad, shard="overworld", episodes_per_scenario=1, max_steps=1,
                            telemetry_dir=None, actor_fn=actor_fn)
        with self.assertRaisesRegex(ValueError, "non-finite validation policy output"):
            evaluate_policy(bad, shard="overworld", episodes_per_scenario=1, max_steps=1,
                            telemetry_dir=self.root / "bad_tel")

    def test_charlie_telemetry_env_eval_and_behavior_runner_aggregation(self):
        # 1. Native single-pool & MultiScenarioPool expose read-only uint32 step_charlie_hits
        #    and reject overlapping input buffers.
        with DstNativePool(num_envs=2) as pool:
            ch = pool.step_charlie_hits
            self.assertIsNotNone(ch)
            self.assertEqual(ch.shape, (2,))
            self.assertEqual(ch.dtype, np.uint32)
            self.assertFalse(ch.flags.writeable)
            np.testing.assert_array_equal(ch, [0, 0])
        with MultiScenarioPool.for_shard("overworld", 4) as mpool:
            ch = mpool.step_charlie_hits
            self.assertIsNotNone(ch)
            self.assertEqual(ch.shape, (4,))
            self.assertEqual(ch.dtype, np.uint32)
            self.assertFalse(ch.flags.writeable)
            np.testing.assert_array_equal(ch, [0, 0, 0, 0])
            # Overlap protection against _step_charlie_hits
            alias = np.frombuffer(memoryview(mpool._step_charlie_hits), dtype=np.uint8)[:4]
            with self.assertRaisesRegex(ValueError, "overlaps"):
                mpool.reset(env_mask=alias)

        # 2. Older shared library lacking dst_pool_step_charlie_hits_ptr falls back to None
        #    (never fabricating zeros!).
        real_lib = ct.CDLL(str(library_path()))
        legacy_lib = SimpleNamespace()
        for name in ("obs_spec", "create", "destroy", "obs_ptr", "id_ptr", "mask_ptr",
                     "step", "reset", "step_damage_ptr"):
            setattr(legacy_lib, "dst_pool_" + name, getattr(real_lib, "dst_pool_" + name))
        with patch.object(ct, "CDLL", return_value=legacy_lib):
            with DstNativePool(num_envs=2) as old_pool:
                self.assertIsNone(old_pool.step_charlie_hits)

        # 3. _evaluate_batch accumulates Charlie hits before terminal retirement, skips
        #    inactive masked lanes, and build_report aggregates overall + per-scenario metrics.
        model = DstNativeV1ActorCritic(SMALL)
        with DstNativePool(num_envs=4) as native:
            batch = native.reset()
        pool = Mock(
            scenarios=[SCENARIOS[1], SCENARIOS[1], SCENARIOS[3], SCENARIOS[3]],
            ticks_per_step=2,
            supports_masked_step=True,
            outcomes=np.array([1, 1, 2, 1], np.uint8),
        )
        pool.reset.return_value = batch
        ends = np.array([2, 1, 2, 2])

        def step(actions, *, active_mask):
            t = pool.step.call_count
            np.testing.assert_array_equal(active_mask, t <= ends)
            pool.step_damage = np.zeros(4, np.float32)
            # Lane 0: clean safe win (0 charlie); Lane 1: struck win on terminal step 1 (1 charlie),
            #         must ignore bogus 99 on inactive step 2!
            # Lane 2: death with 2 charlie hits across steps 1 & 2;
            # Lane 3: struck win on step 2 (1 charlie on terminal step).
            if t == 1:
                pool.step_charlie_hits = np.array([0, 1, 1, 0], np.uint32)
            else:
                pool.step_charlie_hits = np.array([0, 99, 1, 1], np.uint32)
            return (*batch, np.ones(4, np.float32), (ends == t).astype(np.uint8))

        pool.step.side_effect = step
        episodes, census = _evaluate_batch(
            model, pool, np.arange(1_000_000, 1_000_004, dtype=np.uint64),
            2, None, None, {"ticks_per_step": 2}, True,
        )
        self.assertEqual([e["charlie_hits"] for e in episodes], [0, 1, 2, 1])
        self.assertEqual([e["charlie_telemetry_available"] for e in episodes], [True] * 4)
        report = build_report(episodes, census, {"passed": 32, "total": 32}, spec=OBS_SPEC, backend="real_lua")
        ov = report["overall"]
        self.assertTrue(ov["charlie_telemetry_available"])
        self.assertEqual(ov["charlie_hits"], 4)
        self.assertEqual(ov["charlie_episodes"], 3)
        self.assertEqual(ov["safe_wins"], 1)
        self.assertAlmostEqual(ov["safe_win_rate"], 0.25)
        self.assertEqual(ov["struck_wins"], 2)
        sp = report["tiers"]["spider_combat"]
        self.assertEqual((sp["charlie_hits"], sp["charlie_episodes"], sp["safe_wins"], sp["struck_wins"]),
                         (1, 1, 1, 1))
        self.assertAlmostEqual(sp["safe_win_rate"], 0.5)
        ag = report["tiers"]["ancient_guardian"]
        self.assertEqual((ag["charlie_hits"], ag["charlie_episodes"], ag["safe_wins"], ag["struck_wins"]),
                         (3, 2, 0, 1))
        self.assertAlmostEqual(ag["safe_win_rate"], 0.0)
        tables = format_behavior_runner_report(report)
        self.assertIn("Charlie hits 4 (3 eps)", tables)
        self.assertIn("Safe wins 25.0% (1/4)", tables)
        self.assertIn("Struck wins 2", tables)

        # 4. When Charlie telemetry is unavailable, do NOT emit misleading zeros for
        #    charlie_hits / charlie_episodes / safe_wins / safe_win_rate / struck_wins.
        pool_no_tel = Mock(
            scenarios=[SCENARIOS[1], SCENARIOS[3]],
            ticks_per_step=2,
            supports_masked_step=False,
            outcomes=np.array([1, 1], np.uint8),
            step_damage=np.zeros(2, np.float32),
            step_charlie_hits=None,
        )
        with DstNativePool(num_envs=2) as native2:
            batch2 = native2.reset()
        pool_no_tel.reset.return_value = batch2
        pool_no_tel.step.return_value = (*batch2, np.ones(2, np.float32), np.ones(2, np.uint8))
        eps_nt, census_nt = _evaluate_batch(
            model, pool_no_tel, np.arange(1_000_010, 1_000_012, dtype=np.uint64),
            1, None, None, {"ticks_per_step": 2}, True,
        )
        self.assertEqual([e["charlie_telemetry_available"] for e in eps_nt], [False, False])
        self.assertEqual([e["charlie_hits"] for e in eps_nt], [None, None])
        rep_nt = build_report(eps_nt, census_nt, {"passed": 32, "total": 32}, spec=OBS_SPEC, backend="real_lua")
        for bucket in (rep_nt["overall"], *rep_nt["tiers"].values()):
            self.assertIs(bucket["charlie_telemetry_available"], False)
            for key in ("charlie_hits", "charlie_episodes", "safe_wins", "safe_win_rate", "struck_wins"):
                self.assertIsNone(bucket[key], f"{key} must be None when telemetry is unavailable")
        tables_nt = format_behavior_runner_report(rep_nt)
        self.assertNotIn("Charlie hits", tables_nt)
        self.assertNotIn("Safe wins", tables_nt)

    def test_charlie_penalty_training_only_and_raw_returns_untouched(self):
        model = DstNativeV1ActorCritic(SMALL)
        with DstNativePool(num_envs=2) as native:
            batch = native.reset()
        pool = Mock(
            scenarios=[SCENARIOS[1], SCENARIOS[1]],
            num_envs=2,
            priv_obs=None,
            outcomes=np.array([1, 1], np.uint8),
            step_damage=np.zeros(2, np.float32),
            step_charlie_hits=np.array([2, 0], np.uint32),
            ticks_per_step=2,
            supports_next_seeds=False,
        )
        pool.reset.return_value = batch
        pool.step.return_value = (*batch, np.array([3.0, 1.5], np.float32), np.array([1, 1], np.uint8))

        cur_zero = Curriculum(42)
        cfg_zero = PPOConfig(num_envs=2, rollout_len=1, bptt_len=1, charlie_penalty=0.0,
                             device="cpu", model=SMALL)
        torch.manual_seed(11)
        r_zero = RolloutCollector(pool, model, cfg_zero, cur_zero).collect(1)

        cur_one = Curriculum(42)
        cfg_one = PPOConfig(num_envs=2, rollout_len=1, bptt_len=1, charlie_penalty=1.0,
                            device="cpu", model=SMALL)
        torch.manual_seed(11)
        r_one = RolloutCollector(pool, model, cfg_one, cur_one).collect(1)

        cur_pen = Curriculum(42)
        cfg_pen = PPOConfig(num_envs=2, rollout_len=1, bptt_len=1, charlie_penalty=4.0,
                            device="cpu", model=SMALL)
        torch.manual_seed(11)
        r_pen = RolloutCollector(pool, model, cfg_pen, cur_pen).collect(1)

        # GAE training rewards subtract charlie_penalty * step_charlie_hits (lane 0: 3.0 - 8.0 = -5.0).
        self.assertAlmostEqual(float(r_zero["rewards"][0, 0]), 3.0, places=5)
        self.assertAlmostEqual(float(r_one["rewards"][0, 0]), 1.0, places=5)
        self.assertAlmostEqual(float(r_pen["rewards"][0, 0]), -5.0, places=5)
        self.assertAlmostEqual(float(r_pen["rewards"][0, 1]), 1.5, places=5)
        self.assertAlmostEqual(float(r_pen["returns"][0, 0]), -5.0, places=5)
        self.assertAlmostEqual(float(r_pen["raw_rewards"][0, 0]), 3.0, places=5)
        self.assertEqual(int(r_pen["charlie_hits"][0, 0]), 2)
        # Raw episode returns AND prioritized seed replay regrets MUST be identical under
        # charlie_penalty=0.0 vs 1.0 vs 4.0!
        for cur_other in (cur_one, cur_pen):
            self.assertAlmostEqual(cur_other.scenarios["spider_combat"].returns,
                                   cur_zero.scenarios["spider_combat"].returns, places=6)
            self.assertAlmostEqual(cur_other.scenarios["spider_combat"].regret,
                                   cur_zero.scenarios["spider_combat"].regret, places=6)
            self.assertEqual(set(cur_other.seeds["spider_combat"]),
                             set(cur_zero.seeds["spider_combat"]))
            for seed, stats in cur_zero.seeds["spider_combat"].items():
                self.assertAlmostEqual(cur_other.seeds["spider_combat"][seed].regret,
                                       stats.regret, places=6)

        # Missing step_charlie_hits with charlie_penalty > 0 fails fast.
        pool.step_charlie_hits = None
        with self.assertRaisesRegex(RuntimeError, "step_charlie_hits"):
            RolloutCollector(pool, model, cfg_pen, Curriculum(42)).collect(1)

    def test_zero_charlie_promotion_gate_blocks_unsafe_first_eval_and_promotes_safe(self):
        from .ppo import _eval_suite_signature, is_promotion_eligible, main as ppo_main

        def fake_report(charlie_hits: int, *, health_pass: bool = True, avail: bool = True,
                        win_rate: float = 1.0, truncated: int = 0, backend: str = "real_lua"):
            return dict(
                label="fake", backend=backend, split="validation_seeds", deterministic=True,
                schema_version="dst_native_v1.2", obs_spec=list(OBS_SPEC), health_pass=health_pass,
                overall=dict(
                    n=2, steps=10, win_rate=win_rate, avg_return=5.0, clean_win_rate=win_rate,
                    avg_dmg_first_5s=0.0, death_rate=0.0, truncated=truncated, avg_dmg_taken=0.0,
                    avg_hits_taken=0.0, avg_armor_lost=0.0, avg_food_lost=0.0, avg_hp_last_seen=150.0,
                    avg_steps=5.0, illegal_action_attempts=0, action_ok_rate=1.0, takeover_rate=0.0,
                    nonfinite_observations=0,
                    charlie_hits=(charlie_hits if avail else None),
                    charlie_episodes=(int(charlie_hits > 0) if avail else None),
                    safe_wins=((2 if charlie_hits == 0 else 0) if avail else None),
                    safe_win_rate=((1.0 if charlie_hits == 0 else 0.0) if avail else None),
                    struck_wins=((0 if charlie_hits == 0 else 2) if avail else None),
                    charlie_telemetry_available=avail,
                ),
                verb_census=[], buried_verbs=[], spammed_verbs=[], tiers={},
                standoff={"passed": 32, "total": 32}, worst_episodes={}, episodes=[],
                passed=health_pass and avail and charlie_hits == 0 and truncated == 0,
                exported_replays=[],
            )

        # Direct gate semantics: fail-closed when telemetry unavailable, block truncated evals,
        # and preserve checkpoint_score tuple width invariance.
        r_unsafe = fake_report(1)
        r_unhealthy = fake_report(0, health_pass=False)
        r_trunc = fake_report(0, truncated=1)
        r_safe = fake_report(0)
        r_no_tel = fake_report(0, avail=False)
        self.assertEqual(len(checkpoint_score(r_safe)), 12)
        self.assertEqual(is_promotion_eligible(r_unsafe, real_lua=True, require_zero_charlie=None), (False, True))
        self.assertEqual(is_promotion_eligible(r_unhealthy, real_lua=True, require_zero_charlie=None), (False, True))
        self.assertEqual(is_promotion_eligible(r_trunc, real_lua=True, require_zero_charlie=None), (False, True))
        self.assertEqual(is_promotion_eligible(r_safe, real_lua=True, require_zero_charlie=None), (True, True))
        self.assertEqual(is_promotion_eligible(r_unsafe, real_lua=False, require_zero_charlie=None), (True, False))
        self.assertEqual(is_promotion_eligible(r_trunc, real_lua=False, require_zero_charlie=None), (True, False))
        # Fail-closed when telemetry unavailable under real_lua default OR explicit True!
        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf):
            self.assertEqual(is_promotion_eligible(r_no_tel, real_lua=True, require_zero_charlie=None), (False, True))
            self.assertEqual(is_promotion_eligible(r_no_tel, real_lua=True, require_zero_charlie=True), (False, True))
        self.assertIn("Charlie telemetry is unavailable", err_buf.getvalue())
        # Explicit --no-require-zero-charlie-best remains available for diagnostics.
        self.assertEqual(is_promotion_eligible(r_unsafe, real_lua=True, require_zero_charlie=False), (True, False))
        self.assertEqual(is_promotion_eligible(r_no_tel, real_lua=True, require_zero_charlie=False), (True, False))

        # End-to-end training loop:
        # eval 1: 0 Charlie strikes + 1 truncated episode -> NO best.pt (latest.pt saved);
        # eval 2: 0 Charlie strikes + missing telemetry -> STILL NO best.pt;
        # eval 3: 2 Charlie strikes -> STILL NO best.pt;
        # eval 4: 0 Charlie strikes + health_pass=False -> STILL NO best.pt;
        # eval 5: 0 Charlie strikes + 0 truncated + health_pass=True -> best.pt promoted!
        reports = iter([
            fake_report(0, truncated=1, win_rate=1.0, backend="SimPool"),
            fake_report(0, avail=False, win_rate=1.0, backend="SimPool"),
            fake_report(2, win_rate=1.0, backend="SimPool"),
            fake_report(0, health_pass=False, win_rate=1.0, backend="SimPool"),
            fake_report(0, health_pass=True, truncated=0, win_rate=0.5, backend="SimPool"),
        ])
        out_dir = self.root / "zero_charlie_gate"
        cfg = PPOConfig(
            shard="overworld", num_envs=2, total_steps=20, rollout_len=2, bptt_len=2,
            ppo_epochs=1, num_minibatches=1, eval_every=1, eval_episodes=1, eval_steps=1,
            eval_telemetry=False, require_zero_charlie_best=True,
            device="cpu", out_dir=out_dir, model=SMALL,
        )
        seen_best_exists = []
        seen_latest_exists = []

        def fake_eval(*args, **kwargs):
            seen_best_exists.append((out_dir / "best.pt").exists())
            seen_latest_exists.append((out_dir / "latest.pt").exists())
            return next(reports)

        with patch("sim.native_train.ppo.evaluate_policy", side_effect=fake_eval), \
                patch("sim.native_train.ppo.format_behavior_runner_report", return_value="ok"), \
                contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            _, state = train_ppo(cfg)

        # Before evals 1..5 best.pt is absent (even though latest.pt exists after eval 1!);
        # after safe eval 5 best.pt is promoted with verified promotion_policy metadata!
        self.assertEqual(seen_best_exists, [False, False, False, False, False])
        self.assertEqual(seen_latest_exists, [False, True, True, True, True])
        self.assertTrue((out_dir / "latest.pt").is_file())
        self.assertTrue((out_dir / "best.pt").is_file())
        self.assertIsNotNone(state["best_score"])
        self.assertEqual(
            state["promotion_policy"],
            dict(
                require_zero_charlie_best=True,
                best_verified_zero_charlie=True,
                best_charlie_hits=0,
                best_truncated=0,
                best_eval_backend="SimPool",
                best_eval_suite=_eval_suite_signature(cfg, "overworld"),
            ),
        )
        rows = [json.loads(line) for line in (out_dir / "metrics.jsonl").read_text().splitlines()]
        self.assertEqual([r["promotion_eligible"] for r in rows], [False, False, False, False, True])
        self.assertEqual([r["new_best"] for r in rows], [False, False, False, False, True])

        # CLI flags parse cleanly (omitted warmup flags remain None for resume restoration).
        with patch("sim.native_train.ppo.train_ppo") as mock_train:
            ppo_main(["--charlie-penalty", "2.5", "--require-zero-charlie-best",
                      "--critic-warmup-updates", "3", "--actor-lr-ramp-updates", "4"])
            c1 = mock_train.call_args.args[0]
            self.assertAlmostEqual(c1.charlie_penalty, 2.5)
            self.assertIs(c1.require_zero_charlie_best, True)
            self.assertEqual(c1.critic_warmup_updates, 3)
            self.assertEqual(c1.actor_lr_ramp_updates, 4)
            ppo_main(["--no-require-zero-charlie-best"])
            c2 = mock_train.call_args.args[0]
            self.assertIs(c2.require_zero_charlie_best, False)
            self.assertIsNone(c2.critic_warmup_updates)
            self.assertIsNone(c2.actor_lr_ramp_updates)

    def test_resume_blocks_unsafe_existing_best_migration(self):
        def mk_report(charlie_hits: int, *, truncated: int = 0, backend: str = "SimPool"):
            return dict(
                label="fake", backend=backend, split="validation_seeds", deterministic=True,
                schema_version="dst_native_v1.2", obs_spec=list(OBS_SPEC), health_pass=True,
                overall=dict(
                    n=2, steps=10, win_rate=1.0, avg_return=5.0, clean_win_rate=1.0,
                    avg_dmg_first_5s=0.0, death_rate=0.0, truncated=truncated, avg_dmg_taken=0.0,
                    avg_hits_taken=0.0, avg_armor_lost=0.0, avg_food_lost=0.0, avg_hp_last_seen=150.0,
                    avg_steps=5.0, illegal_action_attempts=0, action_ok_rate=1.0, takeover_rate=0.0,
                    nonfinite_observations=0, charlie_hits=charlie_hits,
                    charlie_episodes=int(charlie_hits > 0),
                    safe_wins=2 if charlie_hits == 0 else 0,
                    safe_win_rate=1.0 if charlie_hits == 0 else 0.0,
                    struck_wins=0 if charlie_hits == 0 else 2,
                    charlie_telemetry_available=True,
                ),
                verb_census=[], buried_verbs=[], spammed_verbs=[], tiers={},
                standoff={"passed": 32, "total": 32}, worst_episodes={}, episodes=[],
                passed=(charlie_hits == 0 and truncated == 0), exported_replays=[],
            )

        # Phase 1: Train with zero-Charlie enforcement disabled -> promotes an unsafe best.pt!
        out_dir = self.root / "unsafe_migration"
        cfg_unsafe = PPOConfig(
            shard="overworld", num_envs=2, total_steps=4, rollout_len=2, bptt_len=2,
            ppo_epochs=1, num_minibatches=1, eval_every=1, eval_episodes=1, eval_steps=1,
            eval_telemetry=False, require_zero_charlie_best=False,
            device="cpu", out_dir=out_dir, model=SMALL,
        )
        with patch("sim.native_train.ppo.evaluate_policy", return_value=mk_report(2)), \
                patch("sim.native_train.ppo.format_behavior_runner_report", return_value="ok"), \
                contextlib.redirect_stdout(io.StringIO()):
            _, st1 = train_ppo(cfg_unsafe)
        self.assertTrue((out_dir / "best.pt").is_file())
        self.assertIs(st1["promotion_policy"]["best_verified_zero_charlie"], False)
        self.assertEqual(st1["promotion_policy"]["best_charlie_hits"], 2)

        # Phase 2a: Resuming in-place with zero-Charlie enforcement enabled MUST fail fast!
        cfg_strict_resume = replace(
            cfg_unsafe, total_steps=8, resume=out_dir / "latest.pt", require_zero_charlie_best=True,
        )
        with self.assertRaisesRegex(ValueError, "fresh --out-dir.*--init-actor.*--no-require-zero-charlie-best"):
            train_ppo(cfg_strict_resume)

        # Phase 2b: Legacy best.pt with no promotion_policy metadata at all MUST also fail fast!
        legacy_dir = self.root / "legacy_migration"
        legacy_dir.mkdir()
        for fname in ("latest.pt", "best.pt"):
            ckpt = torch.load(out_dir / fname, weights_only=True)
            ckpt["training_state"].pop("promotion_policy", None)
            torch.save(ckpt, legacy_dir / fname)
        with self.assertRaisesRegex(ValueError, "verified zero-Charlie"):
            train_ppo(replace(cfg_strict_resume, out_dir=legacy_dir, resume=legacy_dir / "latest.pt"))

        # Phase 2c: Resuming into a FRESH --out-dir succeeds and promotes only after a verified safe eval!
        fresh_dir = self.root / "fresh_after_unsafe"
        with patch("sim.native_train.ppo.evaluate_policy", return_value=mk_report(0)), \
                patch("sim.native_train.ppo.format_behavior_runner_report", return_value="ok"), \
                contextlib.redirect_stdout(io.StringIO()):
            _, st_fresh = train_ppo(replace(cfg_strict_resume, out_dir=fresh_dir))
        self.assertTrue((fresh_dir / "best.pt").is_file())
        self.assertIs(st_fresh["promotion_policy"]["best_verified_zero_charlie"], True)
        self.assertEqual(st_fresh["promotion_policy"]["best_charlie_hits"], 0)
        self.assertEqual(st_fresh["promotion_policy"]["best_truncated"], 0)

        # Phase 2d: Resuming in-place from a VERIFIED zero-Charlie best.pt succeeds!
        with patch("sim.native_train.ppo.evaluate_policy", return_value=mk_report(1)), \
                patch("sim.native_train.ppo.format_behavior_runner_report", return_value="ok"), \
                contextlib.redirect_stdout(io.StringIO()):
            _, st_verified = train_ppo(
                replace(cfg_strict_resume, out_dir=fresh_dir, resume=fresh_dir / "latest.pt", total_steps=12)
            )
        self.assertIs(st_verified["promotion_policy"]["best_verified_zero_charlie"], True)
        self.assertEqual(st_verified["promotion_policy"]["best_charlie_hits"], 0)
        self.assertEqual(st_verified["promotion_policy"]["best_eval_backend"], "SimPool")

    def test_resume_rejects_synthetic_to_real_best_backend_provenance(self):
        from .ppo import _is_verified_zero_charlie_policy

        # Direct helper checks for expected_eval_backend provenance.
        sim_policy = dict(
            require_zero_charlie_best=True,
            best_verified_zero_charlie=True,
            best_charlie_hits=0,
            best_truncated=0,
            best_eval_backend="SimPool",
        )
        lua_policy = dict(sim_policy, best_eval_backend="real_lua")
        legacy_policy = {k: v for k, v in sim_policy.items() if k != "best_eval_backend"}
        self.assertTrue(_is_verified_zero_charlie_policy(sim_policy))
        self.assertTrue(_is_verified_zero_charlie_policy(sim_policy, expected_eval_backend="SimPool"))
        self.assertFalse(_is_verified_zero_charlie_policy(sim_policy, expected_eval_backend="real_lua"))
        self.assertTrue(_is_verified_zero_charlie_policy(lua_policy, expected_eval_backend="real_lua"))
        self.assertFalse(_is_verified_zero_charlie_policy(lua_policy, expected_eval_backend="SimPool"))
        self.assertTrue(_is_verified_zero_charlie_policy(legacy_policy))
        self.assertFalse(_is_verified_zero_charlie_policy(legacy_policy, expected_eval_backend="real_lua"))
        self.assertFalse(_is_verified_zero_charlie_policy(legacy_policy, expected_eval_backend="SimPool"))

        def mk_report(backend: str, *, charlie_hits: int = 0, win_rate: float = 1.0):
            return dict(
                label="fake", backend=backend, split="validation_seeds", deterministic=True,
                schema_version="dst_native_v1.2", obs_spec=list(OBS_SPEC), health_pass=True,
                overall=dict(
                    n=2, steps=10, win_rate=win_rate, avg_return=5.0, clean_win_rate=win_rate,
                    avg_dmg_first_5s=0.0, death_rate=0.0, truncated=0, avg_dmg_taken=0.0,
                    avg_hits_taken=0.0, avg_armor_lost=0.0, avg_food_lost=0.0, avg_hp_last_seen=150.0,
                    avg_steps=5.0, illegal_action_attempts=0, action_ok_rate=1.0, takeover_rate=0.0,
                    nonfinite_observations=0, charlie_hits=charlie_hits,
                    charlie_episodes=int(charlie_hits > 0),
                    safe_wins=2 if charlie_hits == 0 else 0,
                    safe_win_rate=1.0 if charlie_hits == 0 else 0.0,
                    struck_wins=0 if charlie_hits == 0 else 2,
                    charlie_telemetry_available=True,
                ),
                verb_census=[], buried_verbs=[], spammed_verbs=[], tiers={},
                standoff={"passed": 32, "total": 32}, worst_episodes={}, episodes=[],
                passed=(charlie_hits == 0), exported_replays=[],
            )

        with DstNativePool(num_envs=2) as native:
            sample_batch = native.reset()

        def mk_mock_real_pool():
            pool = Mock(
                scenarios=[SCENARIOS[1], SCENARIOS[1]],
                num_envs=2,
                priv_obs=None,
                outcomes=np.array([1, 1], np.uint8),
                step_damage=np.zeros(2, np.float32),
                step_charlie_hits=np.zeros(2, np.uint32),
                ticks_per_step=2,
                supports_next_seeds=False,
            )
            pool.reset.return_value = sample_batch
            pool.step.return_value = (*sample_batch, np.ones(2, np.float32), np.array([1, 1], np.uint8))
            return pool

        # 1. Produce a verified SimPool best.pt with explicit require_zero_charlie_best=True.
        sim_dir = self.root / "simpool_verified_best"
        cfg_sim = PPOConfig(
            shard="overworld", num_envs=2, total_steps=4, rollout_len=2, bptt_len=2,
            ppo_epochs=1, num_minibatches=1, eval_every=1, eval_episodes=1, eval_steps=1,
            eval_telemetry=False, real_lua=False, require_zero_charlie_best=True,
            device="cpu", out_dir=sim_dir, model=SMALL,
        )
        with patch("sim.native_train.ppo.evaluate_policy", return_value=mk_report("SimPool")), \
                patch("sim.native_train.ppo.format_behavior_runner_report", return_value="ok"), \
                contextlib.redirect_stdout(io.StringIO()):
            _, st_sim = train_ppo(cfg_sim)
        self.assertTrue((sim_dir / "best.pt").is_file())
        self.assertEqual(st_sim["promotion_policy"]["best_eval_backend"], "SimPool")
        best_ckpt = torch.load(sim_dir / "best.pt", weights_only=True)
        self.assertEqual(best_ckpt["training_state"]["promotion_policy"]["best_eval_backend"], "SimPool")

        # 2. Resuming that synthetic SimPool output dir under real_lua=True MUST fail fast!
        for req_flag in (None, True):
            cfg_real_resume = replace(
                cfg_sim, total_steps=8, resume=sim_dir / "latest.pt",
                real_lua=True, require_zero_charlie_best=req_flag,
            )
            with self.assertRaisesRegex(
                ValueError,
                r"SimPool.*real_lua.*--out-dir.*--init-actor",
            ):
                train_ppo(cfg_real_resume, pool=mk_mock_real_pool())

        # 3. Resuming the synthetic SimPool output dir under real_lua=False succeeds and
        #    carries forward best_eval_backend="SimPool" in latest.pt even when best.pt is kept.
        with patch("sim.native_train.ppo.evaluate_policy", return_value=mk_report("SimPool", charlie_hits=1)), \
                patch("sim.native_train.ppo.format_behavior_runner_report", return_value="ok"), \
                contextlib.redirect_stdout(io.StringIO()):
            _, st_sim_resumed = train_ppo(
                replace(cfg_sim, total_steps=8, resume=sim_dir / "latest.pt")
            )
        self.assertEqual(st_sim_resumed["promotion_policy"]["best_eval_backend"], "SimPool")
        self.assertIs(st_sim_resumed["promotion_policy"]["best_verified_zero_charlie"], True)

        # 4. A real_lua-backed verified best.pt resumes cleanly under real_lua=True and carries
        #    forward best_eval_backend="real_lua", while rejecting real_lua=False strict resume.
        lua_dir = self.root / "real_lua_verified_best"
        cfg_lua = PPOConfig(
            shard="overworld", num_envs=2, total_steps=4, rollout_len=2, bptt_len=2,
            ppo_epochs=1, num_minibatches=1, eval_every=1, eval_episodes=1, eval_steps=1,
            eval_telemetry=False, real_lua=True, require_zero_charlie_best=None,
            device="cpu", out_dir=lua_dir, model=SMALL,
        )
        with patch("sim.native_train.ppo.evaluate_policy", return_value=mk_report("real_lua")), \
                patch("sim.native_train.ppo.format_behavior_runner_report", return_value="ok"), \
                contextlib.redirect_stdout(io.StringIO()):
            _, st_lua = train_ppo(cfg_lua, pool=mk_mock_real_pool())
        self.assertEqual(st_lua["promotion_policy"]["best_eval_backend"], "real_lua")
        self.assertIs(st_lua["promotion_policy"]["best_verified_zero_charlie"], True)

        # Resume real_lua verified best.pt cleanly under real_lua=True (eval_every=10 -> best.pt kept).
        with contextlib.redirect_stdout(io.StringIO()):
            _, st_lua_resumed = train_ppo(
                replace(cfg_lua, total_steps=8, eval_every=10, resume=lua_dir / "latest.pt"),
                pool=mk_mock_real_pool(),
            )
        self.assertEqual(st_lua_resumed["promotion_policy"]["best_eval_backend"], "real_lua")
        self.assertIs(st_lua_resumed["promotion_policy"]["best_verified_zero_charlie"], True)
        latest_lua = torch.load(lua_dir / "latest.pt", weights_only=True)
        self.assertEqual(latest_lua["training_state"]["promotion_policy"]["best_eval_backend"], "real_lua")

        # Cross-backend real_lua -> SimPool resume with strict gate also rejects cleanly.
        with self.assertRaisesRegex(ValueError, r"real_lua.*SimPool.*--out-dir.*--init-actor"):
            train_ppo(
                replace(cfg_lua, total_steps=12, real_lua=False, require_zero_charlie_best=True,
                        resume=lua_dir / "latest.pt"),
            )

    def test_resume_rejects_changed_validation_suite_same_backend(self):
        from .ppo import _eval_suite_signature, _is_verified_zero_charlie_policy

        def mk_report(backend: str = "real_lua", *, charlie_hits: int = 0, win_rate: float = 1.0):
            return dict(
                label="fake", backend=backend, split="validation_seeds", deterministic=True,
                schema_version="dst_native_v1.2", obs_spec=list(OBS_SPEC), health_pass=True,
                overall=dict(
                    n=2, steps=10, win_rate=win_rate, avg_return=5.0, clean_win_rate=win_rate,
                    avg_dmg_first_5s=0.0, death_rate=0.0, truncated=0, avg_dmg_taken=0.0,
                    avg_hits_taken=0.0, avg_armor_lost=0.0, avg_food_lost=0.0, avg_hp_last_seen=150.0,
                    avg_steps=5.0, illegal_action_attempts=0, action_ok_rate=1.0, takeover_rate=0.0,
                    nonfinite_observations=0, charlie_hits=charlie_hits,
                    charlie_episodes=int(charlie_hits > 0),
                    safe_wins=2 if charlie_hits == 0 else 0,
                    safe_win_rate=1.0 if charlie_hits == 0 else 0.0,
                    struck_wins=0 if charlie_hits == 0 else 2,
                    charlie_telemetry_available=True,
                ),
                verb_census=[], buried_verbs=[], spammed_verbs=[], tiers={},
                standoff={"passed": 32, "total": 32}, worst_episodes={}, episodes=[],
                passed=(charlie_hits == 0), exported_replays=[],
            )

        with DstNativePool(num_envs=2) as native:
            sample_batch = native.reset()

        def mk_mock_real_pool():
            pool = Mock(
                scenarios=[SCENARIOS[1], SCENARIOS[1]],
                num_envs=2,
                priv_obs=None,
                outcomes=np.array([1, 1], np.uint8),
                step_damage=np.zeros(2, np.float32),
                step_charlie_hits=np.zeros(2, np.uint32),
                ticks_per_step=2,
                supports_next_seeds=False,
            )
            pool.reset.return_value = sample_batch
            pool.step.return_value = (*sample_batch, np.ones(2, np.float32), np.array([1, 1], np.uint8))
            return pool

        stage_a_dir = self.root / "stage_a_verified"
        cfg_stage_a = PPOConfig(
            shard="overworld", num_envs=2, total_steps=4, rollout_len=2, bptt_len=2,
            ppo_epochs=1, num_minibatches=1, eval_every=1, eval_episodes=1, eval_steps=1,
            eval_telemetry=False, real_lua=True, require_zero_charlie_best=None,
            pool_options={"scenario_mix": list(OVERWORLD_STAGE_A)},
            eval_pool_options={"scenario_mix": list(OVERWORLD_STAGE_A), "num_workers": 2},
            device="cpu", out_dir=stage_a_dir, model=SMALL,
        )
        sig_stage_a = _eval_suite_signature(cfg_stage_a, "overworld")
        # Parallelism / telemetry toggles must not alter the canonical suite signature.
        self.assertEqual(
            sig_stage_a,
            _eval_suite_signature(
                replace(
                    cfg_stage_a,
                    eval_max_lanes=1,
                    eval_telemetry=True,
                    eval_pool_options={"scenario_mix": list(OVERWORLD_STAGE_A), "num_workers": 8},
                ),
                "overworld",
            ),
        )
        # Direct helper checks on expected_eval_suite.
        cfg_full = replace(
            cfg_stage_a,
            total_steps=8,
            resume=stage_a_dir / "latest.pt",
            pool_options={"scenario_mix": list(OVERWORLD_SCENARIOS)},
            eval_pool_options={"scenario_mix": list(OVERWORLD_SCENARIOS)},
        )
        sig_full = _eval_suite_signature(cfg_full, "overworld")
        self.assertNotEqual(sig_stage_a, sig_full)
        policy_a = dict(
            require_zero_charlie_best=True,
            best_verified_zero_charlie=True,
            best_charlie_hits=0,
            best_truncated=0,
            best_eval_backend="real_lua",
            best_eval_suite=sig_stage_a,
        )
        self.assertTrue(_is_verified_zero_charlie_policy(
            policy_a, expected_eval_backend="real_lua", expected_eval_suite=sig_stage_a
        ))
        self.assertFalse(_is_verified_zero_charlie_policy(
            policy_a, expected_eval_backend="real_lua", expected_eval_suite=sig_full
        ))
        policy_no_suite = {k: v for k, v in policy_a.items() if k != "best_eval_suite"}
        self.assertFalse(_is_verified_zero_charlie_policy(
            policy_no_suite, expected_eval_backend="real_lua", expected_eval_suite=sig_stage_a
        ))

        # 1. Produce a verified Stage A best.pt on real_lua=True.
        with patch("sim.native_train.ppo.evaluate_policy", return_value=mk_report("real_lua")), \
                patch("sim.native_train.ppo.format_behavior_runner_report", return_value="ok"), \
                contextlib.redirect_stdout(io.StringIO()):
            _, st_a = train_ppo(cfg_stage_a, pool=mk_mock_real_pool())
        self.assertTrue((stage_a_dir / "best.pt").is_file())
        self.assertEqual(st_a["promotion_policy"]["best_eval_suite"], sig_stage_a)
        best_ckpt = torch.load(stage_a_dir / "best.pt", weights_only=True)
        self.assertEqual(best_ckpt["training_state"]["promotion_policy"]["best_eval_suite"], sig_stage_a)

        # 2. Same-backend Stage A -> Full suite resume in the same --out-dir MUST fail fast!
        with self.assertRaisesRegex(ValueError, r"validation suite mismatch"):
            train_ppo(cfg_full, pool=mk_mock_real_pool())

        # 3. Same-backend changed eval_episodes (1 -> 2) or eval_steps (1 -> 2) MUST fail fast!
        for changed in (
            dict(eval_episodes=2),
            dict(eval_steps=2),
            dict(eval_pool_options={"scenario_mix": list(OVERWORLD_STAGE_A), "rtt_mean_ms": 50.0}),
        ):
            with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, r"validation suite mismatch"):
                train_ppo(
                    replace(cfg_stage_a, total_steps=8, resume=stage_a_dir / "latest.pt", **changed),
                    pool=mk_mock_real_pool(),
                )

        # 4. Same-backend Guardian arena_bank_path change AND in-place overwrite MUST fail fast!
        bank_a = self.root / "bank_a.json"
        bank_b = self.root / "bank_b.json"
        bank_a.write_text(json.dumps(dict(schema="dst_guardian_rooms_v2", split="val", rooms=[{"id": 1}])))
        bank_b.write_text(json.dumps(dict(schema="dst_guardian_rooms_v2", split="val", rooms=[{"id": 2}])))
        bank_dir = self.root / "bank_inplace_verified"
        cfg_bank_a = PPOConfig(
            shard="caves", num_envs=2, total_steps=4, rollout_len=2, bptt_len=2,
            ppo_epochs=1, num_minibatches=1, eval_every=1, eval_episodes=1, eval_steps=1,
            eval_telemetry=False, real_lua=True, require_zero_charlie_best=None,
            eval_pool_options={"scenario_mix": ["ancient_guardian"], "arena_bank_path": str(bank_a)},
            device="cpu", out_dir=bank_dir, model=SMALL,
        )
        cfg_bank_b = replace(
            cfg_bank_a,
            eval_pool_options={"scenario_mix": ["ancient_guardian"], "arena_bank_path": str(bank_b)},
        )
        self.assertNotEqual(
            _eval_suite_signature(cfg_bank_a, "caves"),
            _eval_suite_signature(cfg_bank_b, "caves"),
        )
        # End-to-end verified best.pt with bank_a, then overwrite bank_a IN PLACE -> resume must reject!
        def mk_mock_caves_pool():
            pool = mk_mock_real_pool()
            pool.scenarios = [SCENARIOS[3], SCENARIOS[3]]
            return pool

        with patch("sim.native_train.ppo.evaluate_policy", return_value=mk_report("real_lua")), \
                patch("sim.native_train.ppo.format_behavior_runner_report", return_value="ok"), \
                contextlib.redirect_stdout(io.StringIO()):
            _, st_bank = train_ppo(cfg_bank_a, pool=mk_mock_caves_pool())
        self.assertTrue((bank_dir / "best.pt").is_file())
        self.assertIsNotNone(st_bank["promotion_policy"]["best_eval_suite"]["configs"][0]["arena_bank_sha256"])
        # Overwrite the exact same bank_a path in place with different room contents!
        bank_a.write_text(json.dumps(dict(schema="dst_guardian_rooms_v2", split="val", rooms=[{"id": 999}])))
        with self.assertRaisesRegex(ValueError, r"validation suite mismatch"):
            train_ppo(
                replace(cfg_bank_a, total_steps=8, resume=bank_dir / "latest.pt"),
                pool=mk_mock_caves_pool(),
            )

        # 4b. scripts_zip contents and data_dir path changes MUST change _eval_suite_signature
        #     both when passed explicitly AND when resolved via DST_SCRIPTS_ZIP / DST_DATA_DIR!
        import os as _os
        sz_file = self.root / "scripts.zip"
        sz_file.write_bytes(b"PK\x03\x04version-1")
        dd_a = self.root / "data_a"
        dd_b = self.root / "data_b"
        cfg_assets = replace(
            cfg_stage_a,
            eval_pool_options={
                "scenario_mix": list(OVERWORLD_STAGE_A),
                "scripts_zip": str(sz_file),
                "data_dir": str(dd_a),
            },
        )
        sig_assets_1 = _eval_suite_signature(cfg_assets, "overworld")
        self.assertIsNotNone(sig_assets_1["configs"][0]["scripts_zip"]["sha256"])
        self.assertEqual(sig_assets_1["configs"][0]["data_dir"], str(dd_a.resolve()))
        # Overwrite scripts_zip in place -> signature must change!
        sz_file.write_bytes(b"PK\x03\x04version-2")
        sig_assets_2 = _eval_suite_signature(cfg_assets, "overworld")
        self.assertNotEqual(sig_assets_1, sig_assets_2)
        # Change data_dir path -> signature must change!
        sig_assets_3 = _eval_suite_signature(
            replace(
                cfg_stage_a,
                eval_pool_options={
                    "scenario_mix": list(OVERWORLD_STAGE_A),
                    "scripts_zip": str(sz_file),
                    "data_dir": str(dd_b),
                },
            ),
            "overworld",
        )
        self.assertNotEqual(sig_assets_2, sig_assets_3)

        # End-to-end resume when scripts_zip / data_dir are OMITTED from eval_pool_options
        # and resolved via DST_SCRIPTS_ZIP / DST_DATA_DIR!
        env_dir = self.root / "env_assets_verified"
        env_sz = self.root / "env_scripts.zip"
        env_sz.write_bytes(b"PK\x03\x04env-v1")
        cfg_env_assets = replace(cfg_stage_a, out_dir=env_dir)
        with patch.dict(_os.environ, {"DST_SCRIPTS_ZIP": str(env_sz), "DST_DATA_DIR": str(dd_a)}), \
                patch("sim.native_train.ppo.evaluate_policy", return_value=mk_report("real_lua")), \
                patch("sim.native_train.ppo.format_behavior_runner_report", return_value="ok"), \
                contextlib.redirect_stdout(io.StringIO()):
            _, st_env = train_ppo(cfg_env_assets, pool=mk_mock_real_pool())
        self.assertEqual(
            st_env["promotion_policy"]["best_eval_suite"]["configs"][0]["scripts_zip"]["path"],
            str(env_sz.resolve()),
        )
        self.assertEqual(
            st_env["promotion_policy"]["best_eval_suite"]["configs"][0]["data_dir"],
            str(dd_a.resolve()),
        )
        # Switching DST_DATA_DIR on resume MUST fail fast!
        with patch.dict(_os.environ, {"DST_SCRIPTS_ZIP": str(env_sz), "DST_DATA_DIR": str(dd_b)}):
            with self.assertRaisesRegex(ValueError, r"validation suite mismatch"):
                train_ppo(
                    replace(cfg_env_assets, total_steps=8, resume=env_dir / "latest.pt"),
                    pool=mk_mock_real_pool(),
                )
        # Overwriting the DST_SCRIPTS_ZIP archive in place on resume MUST fail fast!
        env_sz.write_bytes(b"PK\x03\x04env-v2")
        with patch.dict(_os.environ, {"DST_SCRIPTS_ZIP": str(env_sz), "DST_DATA_DIR": str(dd_a)}):
            with self.assertRaisesRegex(ValueError, r"validation suite mismatch"):
                train_ppo(
                    replace(cfg_env_assets, total_steps=8, resume=env_dir / "latest.pt"),
                    pool=mk_mock_real_pool(),
                )

        # 4c. Mid-run mutation during periodic evaluate_policy MUST block best.pt promotion!
        mut_dir = self.root / "midrun_mutated_bank"
        mut_bank = self.root / "mut_bank.json"
        mut_bank.write_text(json.dumps(dict(schema="dst_guardian_rooms_v2", split="val", rooms=[{"id": 1}])))
        cfg_mut = replace(
            cfg_bank_a,
            out_dir=mut_dir,
            eval_pool_options={"scenario_mix": ["ancient_guardian"], "arena_bank_path": str(mut_bank)},
        )

        def mutate_during_eval(*args, **kwargs):
            mut_bank.write_text(json.dumps(dict(schema="dst_guardian_rooms_v2", split="val", rooms=[{"id": 2}])))
            return mk_report("real_lua")

        err_buf = io.StringIO()
        with patch("sim.native_train.ppo.evaluate_policy", side_effect=mutate_during_eval), \
                patch("sim.native_train.ppo.format_behavior_runner_report", return_value="ok"), \
                contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(err_buf):
            _, st_mut = train_ppo(cfg_mut, pool=mk_mock_caves_pool())
        self.assertFalse((mut_dir / "best.pt").exists())
        self.assertIsNone(st_mut["best_score"])
        self.assertIsNone(st_mut["promotion_policy"]["best_eval_suite"])
        self.assertIn("mutated mid-run", err_buf.getvalue())

        # 5. Missing best_eval_suite on an older verified checkpoint fails closed under strict resume.
        no_suite_dir = self.root / "stage_a_missing_suite"
        no_suite_dir.mkdir()
        for fname in ("latest.pt", "best.pt"):
            ck = torch.load(stage_a_dir / fname, weights_only=True)
            ck["training_state"]["promotion_policy"].pop("best_eval_suite", None)
            torch.save(ck, no_suite_dir / fname)
        with self.assertRaisesRegex(ValueError, r"best_eval_suite"):
            train_ppo(
                replace(cfg_stage_a, total_steps=8, out_dir=no_suite_dir, resume=no_suite_dir / "latest.pt"),
                pool=mk_mock_real_pool(),
            )

        # 6. Same-backend matching suite resume (even with changed num_workers & eval_max_lanes)
        #    succeeds and carries best_eval_suite forward in latest.pt even when best.pt is kept!
        with contextlib.redirect_stdout(io.StringIO()):
            _, st_resumed = train_ppo(
                replace(
                    cfg_stage_a,
                    total_steps=8,
                    eval_every=10,
                    eval_max_lanes=1,
                    eval_pool_options={"scenario_mix": list(OVERWORLD_STAGE_A), "num_workers": 4},
                    resume=stage_a_dir / "latest.pt",
                ),
                pool=mk_mock_real_pool(),
            )
        self.assertEqual(st_resumed["promotion_policy"]["best_eval_suite"], sig_stage_a)
        latest_ckpt = torch.load(stage_a_dir / "latest.pt", weights_only=True)
        self.assertEqual(latest_ckpt["training_state"]["promotion_policy"]["best_eval_suite"], sig_stage_a)

        # 7. Non-zero-charlie resume also rejects changed validation suite when best_eval_suite is recorded.
        sim_dir = self.root / "sim_suite_mismatch"
        cfg_sim = PPOConfig(
            shard="overworld", num_envs=2, total_steps=4, rollout_len=2, bptt_len=2,
            ppo_epochs=1, num_minibatches=1, eval_every=1, eval_episodes=1, eval_steps=1,
            eval_telemetry=False, real_lua=False, require_zero_charlie_best=False,
            device="cpu", out_dir=sim_dir, model=SMALL,
        )
        with patch("sim.native_train.ppo.evaluate_policy", return_value=mk_report("SimPool")), \
                patch("sim.native_train.ppo.format_behavior_runner_report", return_value="ok"), \
                contextlib.redirect_stdout(io.StringIO()):
            train_ppo(cfg_sim)
        with self.assertRaisesRegex(ValueError, r"validation suite mismatch"):
            train_ppo(replace(cfg_sim, total_steps=8, eval_episodes=2, resume=sim_dir / "latest.pt"))

    def test_rollout_charlie_hits_none_when_telemetry_unavailable(self):
        model = DstNativeV1ActorCritic(SMALL)
        with DstNativePool(num_envs=2) as native:
            batch = native.reset()

        # 1. Unavailable telemetry (step_charlie_hits=None) with charlie_penalty=0.0:
        #    rollout records charlie_telemetry_available=False and metrics.jsonl emits None.
        pool_none = Mock(
            scenarios=[SCENARIOS[1], SCENARIOS[1]],
            num_envs=2,
            priv_obs=None,
            outcomes=np.array([1, 1], np.uint8),
            step_damage=np.zeros(2, np.float32),
            step_charlie_hits=None,
            ticks_per_step=2,
            supports_next_seeds=False,
        )
        pool_none.reset.return_value = batch
        pool_none.step.return_value = (*batch, np.ones(2, np.float32), np.array([0, 1], np.uint8))

        cfg_none = PPOConfig(
            shard="overworld", num_envs=2, total_steps=4, rollout_len=2, bptt_len=2,
            ppo_epochs=1, num_minibatches=1, eval_every=10, eval_episodes=1, eval_steps=1,
            eval_telemetry=False, charlie_penalty=0.0, device="cpu",
            out_dir=self.root / "rollout_charlie_none", model=SMALL,
        )
        rollout_none = RolloutCollector(pool_none, model, cfg_none, Curriculum(42)).collect(2)
        self.assertIs(rollout_none["charlie_telemetry_available"], False)
        with contextlib.redirect_stdout(io.StringIO()):
            train_ppo(cfg_none, pool=pool_none)
        row_none = json.loads((cfg_none.out_dir / "metrics.jsonl").read_text().splitlines()[-1])
        self.assertIn("rollout_charlie_hits", row_none)
        self.assertIsNone(row_none["rollout_charlie_hits"])

        # 2. Partial unavailability (step 1 has counts, step 2 returns None) -> False / None.
        pool_partial = Mock(
            scenarios=[SCENARIOS[1], SCENARIOS[1]],
            num_envs=2,
            priv_obs=None,
            outcomes=np.array([1, 1], np.uint8),
            step_damage=np.zeros(2, np.float32),
            ticks_per_step=2,
            supports_next_seeds=False,
        )
        pool_partial.reset.return_value = batch

        def partial_step(actions):
            if pool_partial.step.call_count == 1:
                pool_partial.step_charlie_hits = np.array([1, 0], np.uint32)
            else:
                pool_partial.step_charlie_hits = None
            return (*batch, np.ones(2, np.float32), np.array([0, 0], np.uint8))

        pool_partial.step.side_effect = partial_step
        rollout_partial = RolloutCollector(pool_partial, model, cfg_none, Curriculum(42)).collect(2)
        self.assertIs(rollout_partial["charlie_telemetry_available"], False)

        # 3. Available telemetry -> charlie_telemetry_available=True and exact int sum in metrics.jsonl.
        pool_avail = Mock(
            scenarios=[SCENARIOS[1], SCENARIOS[1]],
            num_envs=2,
            priv_obs=None,
            outcomes=np.array([1, 1], np.uint8),
            step_damage=np.zeros(2, np.float32),
            step_charlie_hits=np.array([1, 2], np.uint32),
            ticks_per_step=2,
            supports_next_seeds=False,
        )
        pool_avail.reset.return_value = batch
        pool_avail.step.return_value = (*batch, np.ones(2, np.float32), np.array([0, 1], np.uint8))

        cfg_avail = replace(cfg_none, out_dir=self.root / "rollout_charlie_avail")
        rollout_avail = RolloutCollector(pool_avail, model, cfg_avail, Curriculum(42)).collect(2)
        self.assertIs(rollout_avail["charlie_telemetry_available"], True)
        with contextlib.redirect_stdout(io.StringIO()):
            train_ppo(cfg_avail, pool=pool_avail)
        row_avail = json.loads((cfg_avail.out_dir / "metrics.jsonl").read_text().splitlines()[-1])
        self.assertIs(type(row_avail["rollout_charlie_hits"]), int)
        self.assertEqual(row_avail["rollout_charlie_hits"], 6)

    def test_critic_warmup_freezes_actor_bit_exact_and_ramps_actor_lr(self):
        import hashlib

        def state_sha(module) -> str:
            h = hashlib.sha256()
            for k in sorted(module.state_dict()):
                h.update(k.encode())
                h.update(module.state_dict()[k].detach().cpu().contiguous().numpy().tobytes())
            return h.hexdigest()

        # Prepare a saved actor checkpoint (with deliberately negative survival verb bias to
        # confirm enforce_survival_bias_floor is ALSO skipped during critic warmup!).
        torch.manual_seed(99)
        src_model = DstNativeV1ActorCritic(replace(SMALL, aux_heads=True))
        with torch.no_grad():
            src_model.actor.verb_head.bias[4] = -5.0  # below survival bias floor!
        src_path = self.root / "src_actor.pt"
        save_checkpoint(src_path, src_model, training_state={"shard": "overworld"})
        expected_actor_sha = state_sha(src_model.actor)
        probe_batch = truth_gate.adversarial_batch(2)
        with torch.no_grad():
            src_model.actor.eval()
            ref_out = src_model.actor(*probe_batch, deterministic=True, validate_inputs=False)

        # Phase 1: Run 1 update with critic_warmup_updates=2, actor_lr_ramp_updates=2 (mid-warmup!).
        out_dir = self.root / "warmup_run"
        cfg_w = PPOConfig(
            shard="overworld", num_envs=2, total_steps=4, rollout_len=2, bptt_len=2,
            ppo_epochs=2, num_minibatches=1, eval_every=10, eval_episodes=1, eval_steps=1,
            eval_telemetry=False, critic_warmup_updates=2, actor_lr_ramp_updates=2,
            lr=1e-3, init_actor=src_path, device="cpu", out_dir=out_dir,
            model=replace(SMALL, aux_heads=True),
        )
        # Capture fresh critic & aux SHAs right before update 1.
        torch.manual_seed(cfg_w.seed)
        fresh_ref = DstNativeV1ActorCritic(cfg_w.model)
        fresh_critic_sha = state_sha(fresh_ref.critic)
        fresh_aux_sha = state_sha(fresh_ref.aux_heads)

        with contextlib.redirect_stdout(io.StringIO()):
            model_w1, state_w1 = train_ppo(cfg_w)
        self.assertEqual(state_w1["update"], 1)
        self.assertEqual(state_sha(model_w1.actor), expected_actor_sha)
        self.assertEqual(state_sha(model_w1.aux_heads), fresh_aux_sha)
        self.assertNotEqual(state_sha(model_w1.critic), fresh_critic_sha)

        # Phase 1b: Conflicting explicit warmup/ramp flags while active (update 1 < 4) MUST fail fast!
        for bad_kwargs in (
            dict(critic_warmup_updates=0),
            dict(critic_warmup_updates=1),
            dict(actor_lr_ramp_updates=0),
            dict(actor_lr_ramp_updates=3),
        ):
            with self.assertRaisesRegex(ValueError, "conflict while warmup/ramp is active"):
                train_ppo(replace(cfg_w, total_steps=8, init_actor=None,
                                  resume=out_dir / "latest.pt", **bad_kwargs))

        # Phase 1c: Omitting warmup/ramp flags on resume (None, None) MUST restore saved (2, 2)
        #           and keep actor bit-exact frozen through update 2!
        cfg_resume_omitted = PPOConfig(
            shard="overworld", num_envs=2, total_steps=8, rollout_len=2, bptt_len=2,
            ppo_epochs=2, num_minibatches=1, eval_every=10, eval_episodes=1, eval_steps=1,
            eval_telemetry=False, lr=1e-3, resume=out_dir / "latest.pt",
            device="cpu", out_dir=out_dir, model=replace(SMALL, aux_heads=True),
        )
        with contextlib.redirect_stdout(io.StringIO()):
            model_w, state_w = train_ppo(cfg_resume_omitted)

        # Actor weights + deterministic output + aux_heads MUST remain 100% bit-identical through update 2!
        self.assertEqual(state_sha(model_w.actor), expected_actor_sha)
        self.assertEqual(state_sha(model_w.aux_heads), fresh_aux_sha)
        with torch.no_grad():
            model_w.actor.eval()
            after_out = model_w.actor(*probe_batch, deterministic=True, validate_inputs=False)
        for k in ("actions", "verb_logits", "log_prob", "next_hx"):
            self.assertTrue(torch.equal(ref_out[k], after_out[k]), f"actor output {k} drifted during warmup")
        # Warmup metadata stored in training_state & metrics.jsonl.
        self.assertEqual(state_w["warmup"]["critic_warmup_updates"], 2)
        self.assertEqual(state_w["warmup"]["actor_lr_ramp_updates"], 2)
        self.assertEqual(state_w["warmup"]["completed_warmup_updates"], 2)
        self.assertEqual(state_w["warmup"]["completed_ramp_updates"], 0)
        rows = [json.loads(line) for line in (out_dir / "metrics.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 2)
        for r in rows:
            self.assertTrue(r["critic_warmup"])
            self.assertEqual(r["actor_lr"], 0.0)
            self.assertGreater(r["critic_lr"], 0.0)
            self.assertEqual(r["actor_loss"], 0.0)
            self.assertEqual(r["aux_loss"], 0.0)
            self.assertFalse(r["early_stop"])

        # Phase 2: Resume with omitted flags for updates 3 & 4 -> restores ramp & ramps actor LR (0.5, 1.0)!
        with contextlib.redirect_stdout(io.StringIO()):
            model_r, state_r = train_ppo(replace(cfg_resume_omitted, total_steps=16))
        self.assertNotEqual(state_sha(model_r.actor), expected_actor_sha)
        self.assertEqual(state_r["warmup"]["completed_ramp_updates"], 2)
        all_rows = [json.loads(line) for line in (out_dir / "metrics.jsonl").read_text().splitlines()]
        self.assertEqual(len(all_rows), 4)
        self.assertAlmostEqual(all_rows[2]["actor_lr_scale"], 0.5, places=6)
        self.assertAlmostEqual(all_rows[3]["actor_lr_scale"], 1.0, places=6)
        self.assertFalse(all_rows[2]["critic_warmup"])
        self.assertFalse(all_rows[3]["critic_warmup"])
        # Critic LR remains independent of actor LR ramp (3x actor_lr when actor_lr_scale == 0.5).
        self.assertAlmostEqual(all_rows[2]["critic_lr"], all_rows[2]["actor_lr"] * 3.0, places=7)
        self.assertAlmostEqual(all_rows[3]["critic_lr"], all_rows[3]["actor_lr"] * 1.5, places=7)

        # Phase 3: Once warmup/ramp has completed (update 4 == 4), explicit (0, 0) on resume is allowed.
        with contextlib.redirect_stdout(io.StringIO()):
            _, state_done = train_ppo(
                replace(cfg_resume_omitted, total_steps=20, critic_warmup_updates=0, actor_lr_ramp_updates=0)
            )
        self.assertEqual(state_done["update"], 5)
        self.assertFalse(state_done["warmup"]["critic_warmup_active"])
        self.assertAlmostEqual(state_done["warmup"]["actor_lr_scale"], 1.0, places=6)


class LiveServeAndEncoderTests(unittest.TestCase):
    """Verify libdst_rl C-ABI client snapshot encoder and loopback serve.py HTTP server."""

    @staticmethod
    def _sample_snapshot(*, crowded: bool = True) -> dict:
        entities = []
        if crowded:
            for i in range(36):
                entities.append({
                    "guid": 100 + i,
                    "prefab": "rocks",
                    "x": 2.0 + i * 0.25,
                    "z": 0.0,
                    "phys_radius": 0.25,
                    "is_inventoryitem": True,
                    "has_inventoryitem_tag": True,
                    "primary_action": "PICKUP",
                })
            for k in range(4):
                entities.append({
                    "guid": 400 + k,
                    "prefab": "pillar_ruins",
                    "x": 10.0 + k * 1.5,
                    "z": 3.0,
                    "phys_radius": 2.35,
                    "is_obstacle": True,
                    "is_charge_barrier": True,
                })
            for k in range(6):
                entities.append({
                    "guid": 500 + k,
                    "prefab": "ruins_cavein_obstacle",
                    "x": 12.0 + k * 1.2,
                    "z": -3.0,
                    "phys_radius": 1.0,
                    "is_obstacle": True,
                    "is_charge_barrier": True,
                })
        entities.append({
            "guid": 999,
            "prefab": "spider",
            "anim": "atk",
            "anim_frame": 6,
            "x": 5.5,
            "z": -1.0,
            "vx": -2.0,
            "vz": 0.0,
            "rot_deg": 180.0,
            "phys_radius": 0.5,
            "moving": True,
            "attacking": True,
            "has_combat": True,
            "is_hostile": True,
            "is_aggroed": True,
            "is_monster": True,
            "primary_action": "ATTACK",
        })
        return {
            "tick": 30,
            "task": {"mode": 0, "waypoint": [6.0, 0.0], "designated_guids": [999]},
            "player": {
                "guid": 1,
                "x": 0.0,
                "y": 0.0,
                "z": 0.0,
                "vx": 0.5,
                "vz": 0.0,
                "rot_deg": 0.0,
                "hp": 140.0,
                "hp_max": 150.0,
                "hunger": 120.0,
                "hunger_max": 150.0,
                "sanity": 180.0,
                "sanity_max": 200.0,
                "wet_pct": 0.0,
                "temperature": 25.0,
                "alive": True,
                "is_ghost": False,
                "free_main_slots": 13,
                "in_light": True,
                "light_val": 1.0,
            },
            "world": {
                "is_day": True,
                "is_dusk": False,
                "is_night": False,
                "time_in_phase": 0.3,
                "cycles": 1,
                "is_caves": False,
                "season_index": 0,
                "is_raining": False,
                "clr8": [20.0] * 8,
                "light8": [1.0] * 8,
                "web8": [1.0] * 8,
            },
            "inv": [
                {
                    "slot": 0,
                    "guid": 10,
                    "prefab": "lantern",
                    "pct": 0.5,
                    "is_equippable": True,
                    "equip_slot": "hands",
                    "light_active": True,
                    "light_radius": 4.0,
                    "accepts_fuel_tags": ["CAVE"],
                    "equip_action": "UNEQUIP",
                    "use_action": "TURNOFF",
                },
                {
                    "slot": 3,
                    "guid": 11,
                    "prefab": "lightbulb",
                    "count": 4,
                    "max_stack": 40,
                    "pct": 0.9,
                    "is_edible": True,
                    "food_type": "VEGGIE",
                    "eat_hp": 1.0,
                    "fuel_tag": "CAVE",
                    "fuel_value": 90.0,
                    "use_action": "EAT",
                },
            ],
            "entities": entities,
            "recipes": [
                {
                    "name": "torch",
                    "can_build": True,
                    "knows_recipe": True,
                    "sortkey": 1.0,
                    "num_ingredients": 2,
                    "is_light_or_fire": True,
                }
            ],
        }

    def test_client_snapshot_encoder_bit_exact_and_fail_closed(self):
        from sim.native_train import IDS, MASKS, OBS
        from sim.native_train.serve import ClientSnapshotEncoder

        enc = ClientSnapshotEncoder()
        snap = self._sample_snapshot(crowded=True)
        obs1, ids1, masks1, meta1 = enc.encode(snap)
        self.assertEqual(obs1.shape, (OBS,))
        self.assertEqual(ids1.shape, (IDS,))
        self.assertEqual(masks1.shape, (MASKS,))
        self.assertTrue(np.isfinite(obs1).all())
        self.assertTrue(np.isin(masks1, (0, 1)).all())
        self.assertEqual(len(meta1["entities"]), 32)
        guids = [e["guid"] for e in meta1["entities"]]
        self.assertIn(999, guids)
        self.assertEqual(sum(1 for e in meta1["entities"] if e["prefab"] == "pillar_ruins"), 4)
        self.assertEqual(sum(1 for e in meta1["entities"] if e["prefab"] == "ruins_cavein_obstacle"), 4)
        self.assertEqual(meta1["inv_apply_inv_actions"].get("3,0"), "ADDFUEL")

        # Reversing candidate order MUST produce bit-identical obs, ids, masks, and dispatch order.
        snap_rev = dict(snap, entities=list(reversed(snap["entities"])))
        obs2, ids2, masks2, meta2 = enc.encode(snap_rev)
        np.testing.assert_array_equal(obs1.view(np.uint32), obs2.view(np.uint32))
        np.testing.assert_array_equal(ids1, ids2)
        np.testing.assert_array_equal(masks1, masks2)
        self.assertEqual(meta1, meta2)

        # Malformed snapshot fails closed.
        with self.assertRaises(ValueError):
            enc.encode({"task": {"mode": 9}, "player": {"x": 0.0, "z": 0.0}})
        with self.assertRaises(ValueError):
            enc.encode(b"{invalid")

    def test_serve_http_endpoints_and_telemetry_export(self):
        import threading
        import urllib.error
        import urllib.request
        from sim.native_train import MASKS, OBS, SCHEMA_VERSION
        from sim.native_train.replay_io import read_telemetry_lines
        from sim.native_train.serve import create_server

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            ckpt = td_path / "test_ckpt.pt"
            model = DstNativeV1ActorCritic(ModelConfig(d_model=64, n_layers=1, n_heads=2, gru_dim=64))
            save_checkpoint(ckpt, model, training_state={"step": 1234})

            # Non-loopback bind is strictly rejected.
            with self.assertRaises(ValueError):
                create_server(ckpt, host="0.0.0.0", port=0, device="cpu")

            tel_dir = td_path / "telemetry"
            server = create_server(
                ckpt,
                host="127.0.0.1",
                port=0,
                shard="overworld",
                device="cpu",
                deterministic=True,
                telemetry_dir=tel_dir,
            )
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"http://127.0.0.1:{port}"

                # 1. GET /health
                with urllib.request.urlopen(f"{base}/health", timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    health = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(health["ok"])
                self.assertEqual(health["schema_version"], SCHEMA_VERSION)
                self.assertEqual(health["obs_dim"], OBS)
                self.assertEqual(health["mask_dim"], MASKS)
                self.assertTrue(health["libdst_rl_loaded"])
                self.assertEqual(len(health["checkpoint_sha256"]), 64)

                # 2. Browser Origin header rejected with 403
                req_origin = urllib.request.Request(f"{base}/health", headers={"Origin": "https://evil.example"})
                with self.assertRaises(urllib.error.HTTPError) as ctx_err:
                    urllib.request.urlopen(req_origin, timeout=5)
                self.assertEqual(ctx_err.exception.code, 403)

                # 3. POST /act (2 steps)
                snap = self._sample_snapshot(crowded=False)
                snap["session"] = "s1"
                snap["activation_id"] = "act1"
                for step_i in range(2):
                    snap["tick"] = step_i * 3
                    raw = json.dumps(snap).encode("utf-8")
                    req = urllib.request.Request(
                        f"{base}/act", data=raw, method="POST", headers={"Content-Type": "application/json"}
                    )
                    with urllib.request.urlopen(req, timeout=5) as resp:
                        self.assertEqual(resp.status, 200)
                        out = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(out["ok"])
                    self.assertEqual(out["step"], step_i)
                    self.assertIn("action", out)
                    self.assertIn("dispatch", out)
                    self.assertIn("rl_policy", out)
                    self.assertIn("telemetry", out)
                    self.assertIn("policy", out["telemetry"])
                    self.assertIn("value", out["rl_policy"])
                    self.assertIn("entropy", out["rl_policy"])
                    self.assertIn("top_probs", out["rl_policy"])
                    self.assertGreaterEqual(out["latency_ms"], 0.0)
                self.assertIsNotNone(server.service.warmup_thread_id)
                self.assertEqual(
                    server.service.warmup_thread_id,
                    server.service.last_infer_thread_id,
                    "HTTP /act inference must run on the exact same persistent worker thread as warmup",
                )
                self.assertNotEqual(server.service.warmup_thread_id, threading.get_ident())

                # 4. POST /reset flushes compact .rl.jsonl.zst sidecar & resets hidden state
                req_rst = urllib.request.Request(
                    f"{base}/reset",
                    data=json.dumps({"session": "s1", "activation_id": "act1"}).encode("utf-8"),
                    method="POST",
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req_rst, timeout=5) as resp:
                    rst = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(rst["ok"])
                self.assertEqual(len(rst["flushed_telemetry"]), 1)
                tel_path = Path(rst["flushed_telemetry"][0])
                self.assertTrue(tel_path.is_file())
                rows = read_telemetry_lines(tel_path)
                self.assertEqual(rows[0]["type"], "header")
                self.assertEqual(len(rows), 3)  # header + 2 steps

                # 5. Malformed JSON rejected with 400
                req_bad = urllib.request.Request(
                    f"{base}/act",
                    data=b'{"player":{"x":0,"z":0},"task":{"mode":99}}',
                    method="POST",
                    headers={"Content-Type": "application/json"},
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx_bad:
                    urllib.request.urlopen(req_bad, timeout=5)
                self.assertEqual(ctx_bad.exception.code, 400)

                # 6. Duplicate/out-of-order step rejected with 409 WITHOUT mutating GRU hidden state
                seq_snap = self._sample_snapshot(crowded=False)
                seq_snap["session"] = "s_seq"
                seq_snap["activation_id"] = "a_seq"
                seq_snap["step"] = 0
                seq_snap["reset_hidden"] = True
                req_s0 = urllib.request.Request(
                    f"{base}/act",
                    data=json.dumps(seq_snap).encode("utf-8"),
                    method="POST",
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req_s0, timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                hx_before = server.service._sessions[("s_seq", "a_seq")].actor_hx.clone()

                # Duplicate step 0 (reset_hidden=False) -> 409 Conflict, GRU unchanged
                seq_dup = dict(seq_snap, step=0, reset_hidden=False)
                req_dup = urllib.request.Request(
                    f"{base}/act",
                    data=json.dumps(seq_dup).encode("utf-8"),
                    method="POST",
                    headers={"Content-Type": "application/json"},
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx_dup:
                    urllib.request.urlopen(req_dup, timeout=5)
                self.assertEqual(ctx_dup.exception.code, 409)
                self.assertTrue(
                    torch.equal(server.service._sessions[("s_seq", "a_seq")].actor_hx, hx_before)
                )

                # Duplicate reset_hidden=True, step=0 on an already-active session -> 409 Conflict, GRU unchanged
                seq_dup_rst = dict(seq_snap, step=0, reset_hidden=True)
                req_dup_rst = urllib.request.Request(
                    f"{base}/act",
                    data=json.dumps(seq_dup_rst).encode("utf-8"),
                    method="POST",
                    headers={"Content-Type": "application/json"},
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx_dr:
                    urllib.request.urlopen(req_dup_rst, timeout=5)
                self.assertEqual(ctx_dr.exception.code, 409)
                self.assertTrue(
                    torch.equal(server.service._sessions[("s_seq", "a_seq")].actor_hx, hx_before)
                )

                # reset_hidden=True with nonzero step -> 409 Conflict
                seq_bad_rst = dict(seq_snap, step=3, reset_hidden=True)
                req_bad_rst = urllib.request.Request(
                    f"{base}/act",
                    data=json.dumps(seq_bad_rst).encode("utf-8"),
                    method="POST",
                    headers={"Content-Type": "application/json"},
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx_br:
                    urllib.request.urlopen(req_bad_rst, timeout=5)
                self.assertEqual(ctx_br.exception.code, 409)

                # 7. Empty Origin header AND non-loopback Host header rejected with 403
                import http.client

                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request("GET", "/health", headers={"Host": f"127.0.0.1:{port}", "Origin": ""})
                r_empty_orig = conn.getresponse()
                r_empty_orig.read()
                conn.close()
                self.assertEqual(r_empty_orig.status, 403)

                conn2 = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn2.request("GET", "/health", headers={"Host": "evil.example:8771"})
                r_bad_host = conn2.getresponse()
                r_bad_host.read()
                conn2.close()
                self.assertEqual(r_bad_host.status, 403)

                # 8. MAX_SESSIONS LRU cap enforced on /reset as well as /act
                from sim.native_train.serve import MAX_SESSIONS

                for i in range(MAX_SESSIONS + 5):
                    req_m = urllib.request.Request(
                        f"{base}/reset",
                        data=json.dumps({"session": f"flood_{i}", "activation_id": "a"}).encode("utf-8"),
                        method="POST",
                        headers={"Content-Type": "application/json"},
                    )
                    with urllib.request.urlopen(req_m, timeout=5) as resp:
                        body_m = json.loads(resp.read().decode("utf-8"))
                    self.assertLessEqual(body_m["active_sessions"], MAX_SESSIONS)

                # 9. Telemetry cap enforced before append & flush failure disables telemetry cleanly
                import sim.native_train.serve as serve_mod

                orig_cap = serve_mod.MAX_TELEMETRY_STEPS_PER_SESSION
                orig_flush = server.service._flush_session_locked
                try:
                    serve_mod.MAX_TELEMETRY_STEPS_PER_SESSION = 1
                    st_fail = server.service.act({**self._sample_snapshot(crowded=False), "session": "s_tf", "activation_id": "a_tf", "step": 0, "reset_hidden": True})
                    self.assertTrue(st_fail["ok"])
                    self.assertEqual(len(server.service._sessions[("s_tf", "a_tf")].telemetry_rows), 1)

                    def boom(*_args, **_kwargs):
                        raise OSError("disk full")

                    server.service._flush_session_locked = boom
                    st_fail2 = server.service.act({**self._sample_snapshot(crowded=False), "session": "s_tf", "activation_id": "a_tf", "step": 1})
                    self.assertTrue(st_fail2["ok"])
                    sess_tf = server.service._sessions[("s_tf", "a_tf")]
                    self.assertTrue(sess_tf.telemetry_disabled)
                    self.assertEqual(len(sess_tf.telemetry_rows), 0)
                finally:
                    serve_mod.MAX_TELEMETRY_STEPS_PER_SESSION = orig_cap
                    server.service._flush_session_locked = orig_flush

                # 10. Connection capacity acquired BEFORE spawning worker thread (stalled slowloris -> 503)
                import socket
                import time
                from sim.native_train.serve import NativePolicyHTTPServer

                cap_server = NativePolicyHTTPServer(
                    ("127.0.0.1", 0),
                    server.service,
                    request_timeout_s=2.0,
                    max_concurrent_requests=1,
                )
                cap_port = cap_server.server_address[1]
                cap_thread = threading.Thread(target=cap_server.serve_forever, daemon=True)
                cap_thread.start()
                stalled = socket.create_connection(("127.0.0.1", cap_port), timeout=2.0)
                try:
                    # Send partial header so worker 1 stalls waiting for rest of request
                    stalled.sendall(b"GET /health HTTP/1.1\r\n")
                    time.sleep(0.05)
                    probe = socket.create_connection(("127.0.0.1", cap_port), timeout=2.0)
                    try:
                        probe.settimeout(2.0)
                        resp_bytes = probe.recv(256)
                    finally:
                        probe.close()
                    self.assertTrue(resp_bytes.startswith(b"HTTP/1.1 503"), f"expected 503, got {resp_bytes!r}")
                finally:
                    stalled.close()
                    cap_server.shutdown()
                    cap_server.server_close()
            finally:
                server.shutdown()
                server.server_close()

    def test_serve_single_read_atomic_checkpoint_hash_and_load(self):
        import hashlib
        from unittest import mock
        from sim.native_train.serve import NativePolicyService
        import sim.native_train.serve as serve_mod

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "atomic.pt"
            model_a = DstNativeV1ActorCritic(ModelConfig(d_model=64, n_layers=1, n_heads=2, gru_dim=64))
            save_checkpoint(ckpt, model_a, training_state={"step": 111})
            expected_sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()

            real_load = serve_mod.load_checkpoint

            def overwrite_on_load(src, *args, **kwargs):
                # Overwrite the file on disk while load_checkpoint runs; single-read
                # BytesIO ensures loaded weights AND checkpoint_sha256 come from raw_bytes!
                self.assertIsInstance(src, io.BytesIO)
                ckpt.write_bytes(b"corrupted-after-read")
                return real_load(src, *args, **kwargs)

            with mock.patch.object(serve_mod, "load_checkpoint", side_effect=overwrite_on_load):
                svc = NativePolicyService(ckpt, shard="overworld", device="cpu", deterministic=True)
            try:
                self.assertEqual(svc.checkpoint_sha256, expected_sha)
                self.assertEqual(svc.training_state["step"], 111)
            finally:
                svc.close()

    def test_serve_startup_warmup_and_auto_telemetry_compression_fallback(self):
        import threading
        from unittest import mock
        from sim.native_train.replay_io import read_telemetry_lines
        import sim.native_train.replay_io as replay_io_mod
        from sim.native_train.serve import NativePolicyService

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            ckpt = td_path / "warmup_ckpt.pt"
            model = DstNativeV1ActorCritic(ModelConfig(d_model=64, n_layers=1, n_heads=2, gru_dim=64))
            save_checkpoint(ckpt, model, training_state={"step": 77})

            tel_auto = td_path / "tel_auto"
            # Simulate a fresh host missing both zstandard and zstd CLI
            with mock.patch.object(replay_io_mod, "_zstd_backend", return_value=(None, None)):
                svc = NativePolicyService(
                    ckpt,
                    shard="caves",
                    device="cpu",
                    deterministic=True,
                    telemetry_dir=tel_auto,
                    telemetry_compression="auto",
                )
                try:
                    # Startup warmup ran cleanly on a dedicated persistent worker thread
                    # without creating sessions or telemetry files
                    h = svc.health()
                    self.assertEqual(h["active_sessions"], 0)
                    self.assertGreaterEqual(h["warmup_ms"], 0.0)
                    self.assertEqual(h["telemetry_compression"], "auto")
                    self.assertEqual(h["telemetry_suffix"], ".rl.jsonl.gz")
                    self.assertEqual(list(tel_auto.iterdir()), [])
                    self.assertIsNotNone(svc.warmup_thread_id)
                    self.assertNotEqual(svc.warmup_thread_id, threading.get_ident())

                    # One /act + /reset runs on that exact same worker thread & flushes gzip telemetry
                    snap = self._sample_snapshot(crowded=False)
                    out = svc.act({**snap, "session": "s_gz", "activation_id": "a_gz", "step": 0, "reset_hidden": True})
                    self.assertTrue(out["ok"])
                    self.assertEqual(svc.last_infer_thread_id, svc.warmup_thread_id)
                    rst = svc.reset({"session": "s_gz", "activation_id": "a_gz"})
                    self.assertTrue(rst["ok"])
                    self.assertEqual(len(rst["flushed_telemetry"]), 1)
                    flushed = Path(rst["flushed_telemetry"][0])
                    self.assertTrue(flushed.name.endswith(".rl.jsonl.gz"))
                    rows = read_telemetry_lines(flushed)
                    self.assertEqual(len(rows), 2)
                finally:
                    svc.close()
                # Closing shuts down the worker cleanly and rejects subsequent act() calls
                with self.assertRaises(RuntimeError):
                    svc.act({**snap, "session": "s_after_close", "activation_id": "a_close", "step": 0})
                svc.close()  # idempotent

                # Explicit telemetry_compression="zstd" remains strict when zstd is missing
                tel_strict = td_path / "tel_strict"
                svc_strict = NativePolicyService(
                    ckpt,
                    shard="caves",
                    device="cpu",
                    deterministic=True,
                    telemetry_dir=tel_strict,
                    telemetry_compression="zstd",
                )
                try:
                    self.assertEqual(svc_strict.health()["telemetry_suffix"], ".rl.jsonl.zst")
                    svc_strict.act({**snap, "session": "s_zst", "activation_id": "a_zst", "step": 0, "reset_hidden": True})
                    with self.assertRaises(RuntimeError):
                        svc_strict.reset({"session": "s_zst", "activation_id": "a_zst"})
                finally:
                    svc_strict.close()

    def test_real_newyear_checkpoints_serve_inference_if_present(self):
        import math
        from sim.native_train import MASKS, OBS
        from sim.native_train.serve import NativePolicyService

        repo_root = Path(__file__).resolve().parents[2]
        candidates = [
            (repo_root / ".local/newyear/ow_full_ny1/best.pt", "overworld"),
            (repo_root / ".local/newyear/cv_anchor_ny/best.pt", "caves"),
        ]
        present = [(p, s) for p, s in candidates if p.is_file()]
        if not present:
            self.skipTest("No local .local/newyear checkpoints present")
        snap = self._sample_snapshot(crowded=True)
        for ckpt_path, shard in present:
            svc = NativePolicyService(ckpt_path, shard=shard, device="cpu", deterministic=True)
            try:
                h = svc.health()
                self.assertEqual(h["obs_dim"], OBS)
                self.assertEqual(h["mask_dim"], MASKS)
                out = svc.act({**snap, "session": f"real_{shard}", "activation_id": "chk"})
                self.assertTrue(out["ok"])
                self.assertIn(out["action"]["verb"], range(9))
                self.assertIn(out["action"]["move_dir"], range(9))
                self.assertTrue(math.isfinite(out["rl_policy"]["value"]))
                self.assertTrue(math.isfinite(out["rl_policy"]["entropy"]))
            finally:
                svc.close()

    def test_serve_multi_specialist_auto_routing_and_castspell(self):
        from sim.native_train.serve import NativePolicyService

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            cfg = ModelConfig(d_model=64, n_layers=1, n_heads=2, gru_dim=64)
            ow_p, cv_p, ag_p = td_path / "overworld.pt", td_path / "caves.pt", td_path / "ag.pt"
            for p, step in ((ow_p, 11), (cv_p, 22), (ag_p, 33)):
                m = DstNativeV1ActorCritic(cfg)
                save_checkpoint(p, m, training_state={"step": step})

            svc = NativePolicyService(
                ow_p,
                shard="overworld",
                device="cpu",
                deterministic=True,
                specialists={"overworld": ow_p, "caves": cv_p, "ag": ag_p},
            )
            try:
                h = svc.health()
                self.assertEqual(sorted(h["specialists"].keys()), ["ag", "caves", "overworld"])

                # Surface snapshot routes to overworld
                snap_ow = self._sample_snapshot(crowded=False)
                snap_ow["world"]["is_caves"] = False
                r_ow = svc.act({**snap_ow, "session": "s_multi", "activation_id": "a1", "step": 0, "reset_hidden": True})
                self.assertEqual(r_ow["specialist"], "overworld")
                self.assertEqual(r_ow["rl_policy"]["specialist"], "overworld")

                # Caves snapshot without AG routes to caves
                snap_cv = self._sample_snapshot(crowded=False)
                snap_cv["world"]["is_caves"] = True
                r_cv = svc.act({**snap_cv, "session": "s_multi", "activation_id": "a1", "step": 1})
                self.assertEqual(r_cv["specialist"], "caves")

                # Caves snapshot with visible living minotaur routes to ag
                snap_ag = self._sample_snapshot(crowded=False)
                snap_ag["world"]["is_caves"] = True
                snap_ag["entities"].append({
                    "guid": 7777, "prefab": "minotaur", "x": 10.0, "z": 0.0,
                    "is_hostile": True, "has_combat": True, "is_epic": True, "primary_action": "ATTACK",
                })
                r_ag = svc.act({**snap_ag, "session": "s_multi", "activation_id": "a1", "step": 2})
                self.assertEqual(r_ag["specialist"], "ag")

                # 10s AG hysteresis keeps ag active in caves right after minotaur leaves view
                r_hyst = svc.act({**snap_cv, "session": "s_multi", "activation_id": "a1", "step": 3})
                self.assertEqual(r_hyst["specialist"], "ag")

                # Explicit specialist override bypasses auto-routing
                r_ov = svc.act({**snap_cv, "session": "s_multi", "activation_id": "a1", "step": 4, "specialist": "overworld"})
                self.assertEqual(r_ov["specialist"], "overworld")

                # Literal "auto" specialist normalizes to automatic shard routing cleanly
                r_auto = svc.act({**snap_ow, "session": "s_multi", "activation_id": "a1", "step": 5, "specialist": "auto"})
                self.assertEqual(r_auto["specialist"], "overworld")

                # CASTSPELL action forwards toss_target identically to TOSS
                from sim.native_train.serve import _decode_dispatch
                disp = _decode_dispatch(
                    (0, 4, 4, 0),
                    {"inv": [{"slot": 4, "guid": 555, "prefab": "yellowstaff", "use_action": "CASTSPELL", "toss_target": [13.0, 20.0]}],
                     "entities": [], "recipes": []},
                )
                self.assertEqual(disp["action_code"], "CASTSPELL")
                self.assertEqual(disp["toss_target"], [13.0, 20.0])
            finally:
                svc.close()

    def test_distill_lua_export_and_quantization(self):
        from sim.native_train.distill_lua import (
            DEFAULT_STUDENT_CONFIG,
            _quantize_matrix_int8,
            dequantize_actor_copy,
            export_lua_weights,
        )

        # Verify single-pass RK invariant: every hot matrix in DEFAULT_STUDENT_CONFIG has K <= 194
        cfg = DEFAULT_STUDENT_CONFIG
        self.assertLessEqual(cfg.d_model * 3, 194)
        self.assertLessEqual(cfg.d_model + cfg.gru_dim, 194)
        self.assertLessEqual(cfg.gru_dim * 2, 194)

        w = torch.randn(16, 64)
        q_bytes, scales, rows, cols = _quantize_matrix_int8(w)
        self.assertEqual((rows, cols), (16, 64))
        self.assertEqual(len(q_bytes), 16 * 64)
        q_arr = torch.tensor(list(q_bytes), dtype=torch.float32).view(16, 64) - 128.0
        recon = q_arr * torch.tensor(scales, dtype=torch.float32).unsqueeze(1)
        self.assertLess((w - recon).abs().max().item(), 0.05)

        full_model = DstNativeV1ActorCritic(cfg)
        full_model.eval()
        dq = dequantize_actor_copy(full_model.actor)
        self.assertEqual(len(list(dq.parameters())), len(list(full_model.actor.parameters())))

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            ckpt_path = td_path / "student.pt"
            save_checkpoint(ckpt_path, full_model, training_state={"step": 1})
            out_lua = td_path / "native_rl_overworld_weights.lua"
            meta = export_lua_weights(
                ckpt_path,
                out_lua,
                specialist="overworld",
                global_name="DST_MCP_NativeRlOverworldWeights",
            )
            text = out_lua.read_text(encoding="utf-8")
            self.assertIn("DST_MCP_NativeRlOverworldWeights", text)
            self.assertIn(meta["weights_sha256"], text)
            self.assertGreater(meta["bytes"], 100_000)
            self.assertLess(meta["bytes"], 600_000)
            # Standalone Workshop zero-HTTP audit invariants
            for forbidden in ("QueryServer", "127.0.0.1", "localhost", "http://"):
                self.assertNotIn(forbidden, text)

    def test_sealed_and_test_guardian_banks_rejected_by_training_and_validation(self):
        from sim.native_train.env import check_guardian_bank
        from sim.native_train.ppo import PPOConfig

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sealed_dir = root / "sealed"
            sealed_dir.mkdir()
            sealed_val = sealed_dir / "val.json"
            sealed_val.write_text(json.dumps({
                "schema": "dst_guardian_rooms_v2",
                "split": "val",
                "rooms": [{"id": "a" * 64}],
            }), encoding="utf-8")

            test_split = root / "rooms_eval.json"
            test_split.write_text(json.dumps({
                "schema": "dst_guardian_rooms_v2",
                "split": "test",
                "rooms": [{"id": "b" * 64}],
            }), encoding="utf-8")

            sealed_flag = root / "rooms_flag.json"
            sealed_flag.write_text(json.dumps({
                "schema": "dst_guardian_rooms_v2",
                "split": "val",
                "sealed": True,
                "rooms": [{"id": "c" * 64}],
            }), encoding="utf-8")

            valid_val = root / "val.json"
            valid_val.write_text(json.dumps({
                "schema": "dst_guardian_rooms_v2",
                "split": "val",
                "rooms": [{"id": "d" * 64}],
            }), encoding="utf-8")

            check_guardian_bank(valid_val, "val")
            from sim.native_train.eval import validation_configs
            for blocked in (sealed_val, test_split, sealed_flag):
                with self.assertRaises(ValueError):
                    check_guardian_bank(blocked, "val")
                with self.assertRaises(ValueError):
                    PPOConfig(shard="caves", eval_pool_options={"arena_bank_path": str(blocked)})
                with self.assertRaises(ValueError):
                    PPOConfig(shard="caves", pool_options={"arena_bank_path": str(blocked)})
                # Authorized standalone locked test evaluation MUST succeed.
                check_guardian_bank(blocked, "val", allow_locked_test=True)
                cfgs = validation_configs(
                    "caves", 1, 1_500_000, True,
                    {
                        "scenario_mix": ["ancient_guardian"],
                        "arena_bank_path": str(blocked),
                        "allow_locked_test_eval": True,
                        "enable_priv_obs": False,
                    },
                )
                self.assertEqual(len(cfgs), 1)

            # Explicit Guardian lane_scenarios (both with AND without redundant pool_options.shard)
            # MUST normalize into a SINGLE 2-lane ancient_guardian config (not 4 episodes across 2 pools),
            # and resolve_effective_shard must resolve lane_scenarios consistently (rejecting conflicts
            # and narrowing `--shard all` to the lanes' actual shard)!
            from sim.native_train.eval import resolve_effective_shard
            self.assertEqual(
                resolve_effective_shard("all", {"lane_scenarios": ["ancient_guardian", "ancient_guardian"]}),
                "caves",
            )
            self.assertEqual(
                resolve_effective_shard("all", {"lane_scenarios": ["ow_s1_spider_zero_hit", "ow_s1_hound_types"]}),
                "overworld",
            )
            with self.assertRaisesRegex(ValueError, "lane_scenarios conflicts with shard 'caves'"):
                resolve_effective_shard("caves", {"lane_scenarios": ["ow_s1_spider_zero_hit"]})
            for extra in ({"shard": "caves"}, {}):
                lane_cfgs = validation_configs(
                    "caves", 2, 1_500_000, True,
                    {
                        **extra,
                        "lane_scenarios": ["ancient_guardian", "ancient_guardian"],
                        "arena_bank_path": str(valid_val),
                    },
                )
                self.assertEqual(len(lane_cfgs), 1)
                self.assertEqual(lane_cfgs[0].num_envs, 2)
                self.assertEqual(lane_cfgs[0].spec.name, "ancient_guardian")

            # Resuming a Guardian-only lane_scenarios PPO run with enable_priv_obs=True MUST accept
            # its own 13-element Guardian best.pt score!
            ag_lane_dir = valid_val.parent / "ag_lane_resume"
            ag_lane_opts = {
                "lane_scenarios": ["ancient_guardian", "ancient_guardian"],
                "arena_bank_path": str(valid_val),
                "enable_priv_obs": True,
            }
            ag_lane_cfg = PPOConfig(
                shard="caves", num_envs=2, total_steps=4, rollout_len=2, bptt_len=2,
                ppo_epochs=1, num_minibatches=1, eval_every=1, eval_episodes=2, eval_steps=1,
                eval_telemetry=False, real_lua=True, require_zero_charlie_best=False,
                device="cpu", out_dir=ag_lane_dir, model=SMALL,
                pool_options=ag_lane_opts, eval_pool_options=ag_lane_opts,
            )
            ag_report = dict(
                label="ag-lane", backend="real_lua", split="validation_seeds", deterministic=True,
                schema_version="dst_native_v1.2", obs_spec=list(OBS_SPEC), health_pass=True,
                overall=dict(
                    n=2, steps=10, win_rate=0.0, avg_return=1.0, clean_win_rate=0.0,
                    avg_dmg_first_5s=0.0, death_rate=1.0, truncated=0, avg_dmg_taken=50.0,
                    avg_hits_taken=1.0, avg_armor_lost=0.0, avg_food_lost=0.0, avg_hp_last_seen=0.0,
                    avg_steps=5.0, illegal_action_attempts=0, action_ok_rate=1.0, takeover_rate=0.0,
                    nonfinite_observations=0, charlie_hits=0, charlie_episodes=0,
                    safe_wins=0, safe_win_rate=0.0, struck_wins=0,
                    charlie_telemetry_available=True, avg_guardian_preterminal_depletion=0.25,
                ),
                verb_census=[], buried_verbs=[], spammed_verbs=[], tiers={},
                standoff={"passed": 32, "total": 32}, worst_episodes={}, episodes=[],
                passed=False, exported_replays=[],
            )
            with DstNativePool(num_envs=2) as shape_p:
                sb = shape_p.reset()
            mock_ag_pool = Mock(
                scenarios=[SCENARIOS[2], SCENARIOS[2]],
                num_envs=2,
                priv_obs=None,
                outcomes=np.array([2, 2], np.uint8),
                step_damage=np.zeros(2, np.float32),
                step_charlie_hits=np.zeros(2, np.uint32),
                ticks_per_step=2,
                supports_next_seeds=False,
            )
            mock_ag_pool.reset.return_value = sb
            mock_ag_pool.step.return_value = (*sb, np.zeros(2, np.float32), np.array([1, 1], np.uint8))
            with patch("sim.native_train.ppo.evaluate_policy", return_value=ag_report), \
                 patch("sim.native_train.ppo.format_behavior_runner_report", return_value="ok"), \
                 contextlib.redirect_stdout(io.StringIO()):
                _, st_ag1 = train_ppo(ag_lane_cfg, pool=mock_ag_pool)
                self.assertEqual(len(st_ag1["best_score"]), 13)
                _, st_ag2 = train_ppo(
                    replace(ag_lane_cfg, total_steps=8, resume=ag_lane_dir / "latest.pt"),
                    pool=mock_ag_pool,
                )
                self.assertEqual(len(st_ag2["best_score"]), 13)
            # Fixed survival + combat lane_scenarios with max_episode_steps MUST be accepted (not ambiguous)!
            mixed_fixed_cfgs = validation_configs(
                "overworld", 2, 1_500_000, True,
                {
                    "lane_scenarios": ["overworld_survival", "spider_combat"],
                    "max_episode_steps": 100,
                },
            )
            self.assertEqual(len(mixed_fixed_cfgs), 1)
            self.assertEqual(mixed_fixed_cfgs[0].num_envs, 2)
            # Mixed Guardian + non-Guardian lane_scenarios with arena_bank_path MUST be rejected!
            with self.assertRaisesRegex(ValueError, "ancient_guardian.*separate worldgen arena pool"):
                validation_configs(
                    "caves", 2, 1_500_000, True,
                    {
                        "shard": "caves",
                        "lane_scenarios": ["ancient_guardian", "cv_s1_bat_group"],
                        "arena_bank_path": str(valid_val),
                    },
                )

            # Mutating original option dicts after constructing PPOConfig MUST NOT affect frozen config,
            # and direct mutation on cfg.eval_pool_options / cfg.pool_options MUST raise TypeError!
            caller_eval_opts = {"scenario_mix": ["ancient_guardian"], "arena_bank_path": str(valid_val)}
            caller_train_opts = {"scenario_mix": ["ancient_guardian"], "arena_bank_path": str(valid_val)}
            cfg_frozen = PPOConfig(
                shard="caves", real_lua=True,
                pool_options=caller_train_opts,
                eval_pool_options=caller_eval_opts,
            )
            caller_eval_opts["allow_locked_test_eval"] = True
            caller_eval_opts["arena_bank_path"] = str(sealed_val)
            caller_eval_opts["scenario_mix"].append("cv_s1_bat_group")
            self.assertNotIn("allow_locked_test_eval", cfg_frozen.eval_pool_options)
            self.assertEqual(cfg_frozen.eval_pool_options["arena_bank_path"], str(valid_val))
            self.assertEqual(cfg_frozen.eval_pool_options["scenario_mix"], ("ancient_guardian",))
            with self.assertRaises(TypeError):
                cfg_frozen.eval_pool_options["allow_locked_test_eval"] = True
            # Even bypassing __post_init__ via object.__setattr__ MUST be rejected at train_ppo() entry!
            tampered_cfg = replace(cfg_frozen)
            object.__setattr__(
                tampered_cfg,
                "eval_pool_options",
                {"allow_locked_test_eval": True, "arena_bank_path": str(sealed_val)},
            )
            with self.assertRaisesRegex(ValueError, "allow_locked_test_eval"):
                train_ppo(tampered_cfg)

    def test_locked_test_eval_report_distinguished_from_validation(self):
        from sim.native_train.behavior_runner import VerbCensus, build_report, format_behavior_runner_report
        from sim.native_train.eval import _is_verified_locked_test_bank, main as eval_main
        from sim.native_train import OBS_SPEC

        ep = dict(
            scenario="ow_s1_spider_zero_hit",
            seed=1_500_000,
            steps=10,
            return_=1.0,
            outcome="victory",
            won=True,
            damage_taken=0.0,
            damage_first_5s=0.0,
            hp_drops=0,
            armor_lost=0.0,
            food_lost=0.0,
            last_visible_hp=150.0,
            charlie_hits=0,
            charlie_telemetry_available=True,
        )
        ep["return"] = ep.pop("return_")
        census = VerbCensus()
        standoff = {"passed": 32, "total": 32}

        val_rep = build_report([ep], census, standoff, spec=OBS_SPEC, label="val")
        self.assertEqual(val_rep["split"], "validation_seeds")
        self.assertFalse(val_rep["locked_test"])
        self.assertNotIn("arena_bank_name", val_rep)
        self.assertIn("deterministic held-out seeds", format_behavior_runner_report(val_rep))

        locked_rep = build_report(
            [ep], census, standoff, spec=OBS_SPEC, label="locked",
            split="locked_test", locked_test=True, arena_bank_name="test.bin",
        )
        self.assertEqual(locked_rep["split"], "locked_test")
        self.assertTrue(locked_rep["locked_test"])
        self.assertEqual(locked_rep["arena_bank_name"], "test.bin")
        self.assertIn("ONE-SHOT LOCKED TEST", format_behavior_runner_report(locked_rep))

        def _make_dstca001(
            split: int,
            archetypes_by_shard: dict[int, list[int]] | None = None,
            *,
            caves_spawn: tuple[float, float, float, int] = (0.0, 0.0, 1.0, 0),
            caves_obstacle: tuple[float, float, float] | None = None,
            caves_passable_rows: range | None = None,
        ) -> bytes:
            import struct as _struct
            by_shard = (
                {0: list(range(0, 9)), 1: list(range(9, 15))}
                if archetypes_by_shard is None
                else archetypes_by_shard
            )
            records = []
            passable_full = b"\xff" * 512
            if caves_passable_rows is None:
                caves_passable = passable_full
            else:
                caves_passable = b"".join(
                    (b"\xff" * 8 if r in caves_passable_rows else b"\x00" * 8)
                    for r in range(64)
                )
            zeros_512 = b"\x00" * 512
            spawns = [_struct.pack("<fffBBxx", 0.0, 0.0, 1.0, 0, 0)]
            if caves_spawn != (0.0, 0.0, 1.0, 0):
                spawns.append(_struct.pack("<fffBBxx", caves_spawn[0], caves_spawn[1], caves_spawn[2], caves_spawn[3], 0))
            obstacles = []
            if caves_obstacle is not None:
                obstacles.append(_struct.pack("<fffBBxx", caves_obstacle[0], caves_obstacle[1], caves_obstacle[2], 0, 0))
            idx = 0
            for shard_code, archs in by_shard.items():
                is_caves = shard_code == 1
                sp_off = 1 if (is_caves and len(spawns) > 1) else 0
                ob_cnt = len(obstacles) if is_caves else 0
                pgrid = caves_passable if is_caves else passable_full
                for arch in archs:
                    rec_hdr = _struct.pack(
                        "<IBBBB5f9I",
                        idx, split, shard_code, 0, arch,
                        64.0, 1.0, -32.0, -32.0, 1.0,
                        1, 0, ob_cnt, 0, 0, 0, 0, sp_off, 1,
                    )
                    records.append(rec_hdr + pgrid + zeros_512 + zeros_512)
                    idx += 1
            header = (
                b"DSTCA001"
                + _struct.pack("<12I", 1, split, len(records), len(obstacles), 0, 0, len(spawns), 1600, 16, 16, 16, 16)
                + b"\x00" * 8
            )
            return header + b"".join(records) + b"".join(obstacles) + b"".join(spawns)

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # Synthetic structurally valid DSTCA001 banks: split=0 (train) vs split=2 (locked test)
            train_bin = td_path / "train.bin"
            train_bin.write_bytes(_make_dstca001(0))
            test_bin = td_path / "test.bin"
            test_bin.write_bytes(_make_dstca001(2))
            # Guardian banks: unsealed val vs sealed val
            unsealed_val = td_path / "val.json"
            unsealed_val.write_text(json.dumps({"schema": "dst_guardian_rooms_v2", "split": "val", "rooms": []}), encoding="utf-8")
            sealed_dir = td_path / "sealed"
            sealed_dir.mkdir()
            sealed_val = sealed_dir / "val.json"
            sealed_val.write_text(json.dumps({"schema": "dst_guardian_rooms_v2", "split": "val", "rooms": []}), encoding="utf-8")

            # Flag alone without a real locked bank (or with train.bin, val.bin symlinked as test.bin, sealed symlink to unsealed val.json, sealed train.json, unsealed val, or real_lua=False) MUST NOT be labeled locked_test!
            val_bin = td_path / "val.bin"
            val_bin.write_bytes(_make_dstca001(1))
            sealed_train_json = sealed_dir / "train.json"
            sealed_train_json.write_text(json.dumps({"schema": "dst_guardian_rooms_v2", "split": "train", "rooms": []}), encoding="utf-8")
            self.assertFalse(_is_verified_locked_test_bank({"allow_locked_test_eval": True}, True))
            self.assertFalse(_is_verified_locked_test_bank({"allow_locked_test_eval": True, "arena_bank_path": str(train_bin)}, True))
            self.assertFalse(_is_verified_locked_test_bank({"allow_locked_test_eval": True, "arena_bank_path": str(sealed_train_json)}, True))
            self.assertFalse(_is_verified_locked_test_bank({"allow_locked_test_eval": True, "arena_bank_path": str(unsealed_val)}, True))
            self.assertFalse(_is_verified_locked_test_bank({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}, False))
            self.assertFalse(_is_verified_locked_test_bank({"allow_locked_test_eval": False, "arena_bank_path": str(test_bin)}, True))
            # Verified split-2 DSTCA001, sealed split-1 DSTCA001 (case-insensitive SEALED alias),
            # and sealed Guardian bank MUST return True!
            sealed_val_bin = sealed_dir / "val.bin"
            sealed_val_bin.write_bytes(_make_dstca001(1))
            self.assertTrue(_is_verified_locked_test_bank({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}, True))
            self.assertTrue(_is_verified_locked_test_bank({"allow_locked_test_eval": True, "arena_bank_path": str(sealed_val_bin)}, True))
            self.assertTrue(_is_verified_locked_test_bank({"allow_locked_test_eval": True, "arena_bank_path": str(sealed_val)}, True))
            upper_sealed_alias = td_path / "SEALED" / "val.bin"
            if upper_sealed_alias.is_file():
                # Case-insensitive filesystem (macOS/Windows): caller-cased SEALED/val.bin MUST still
                # be classified as locked!
                self.assertTrue(_is_verified_locked_test_bank({"allow_locked_test_eval": True, "arena_bank_path": str(upper_sealed_alias)}, True))
            else:
                # Case-sensitive filesystem (Linux): explicit SEALED/ directory MUST also be classified locked!
                upper_sealed_alias.parent.mkdir(parents=True, exist_ok=True)
                upper_sealed_alias.write_bytes(sealed_val_bin.read_bytes())
                self.assertTrue(_is_verified_locked_test_bank({"allow_locked_test_eval": True, "arena_bank_path": str(upper_sealed_alias)}, True))
            from sim.native_train.env import is_locked_bank_path
            self.assertTrue(is_locked_bank_path(td_path / "TEST.bin"))
            self.assertTrue(is_locked_bank_path(td_path / "SEALED" / "val.bin"))

            def _try_symlink(link_path: Path, target_path: Path) -> Path | None:
                try:
                    link_path.parent.mkdir(parents=True, exist_ok=True)
                    link_path.symlink_to(target_path)
                    return link_path
                except OSError:
                    return None

            train_named_test = _try_symlink(td_path / "symlink_dir" / "test.bin", train_bin)
            val_as_test_link = _try_symlink(td_path / "symlink_val_dir" / "test.bin", val_bin)
            sealed_link_to_unsealed = _try_symlink(sealed_dir / "unsealed_alias.json", unsealed_val)
            sealed_symlink = _try_symlink(td_path / "guardian_locked_link", sealed_val)
            if train_named_test is not None:
                self.assertFalse(_is_verified_locked_test_bank({"allow_locked_test_eval": True, "arena_bank_path": str(train_named_test)}, True))
            if val_as_test_link is not None:
                self.assertFalse(_is_verified_locked_test_bank({"allow_locked_test_eval": True, "arena_bank_path": str(val_as_test_link)}, True))
            if sealed_link_to_unsealed is not None:
                self.assertFalse(_is_verified_locked_test_bank({"allow_locked_test_eval": True, "arena_bank_path": str(sealed_link_to_unsealed)}, True))
            if sealed_symlink is not None:
                self.assertTrue(_is_verified_locked_test_bank({"allow_locked_test_eval": True, "arena_bank_path": str(sealed_symlink)}, True))

            # eval.py:main atomically reserves per-checkpoint/bank locked paths keyed by resolved artifact
            # identity so symlinks/copies cannot bypass duplicate detection and distinct best.pt runs do not collide!
            from sim.native_train.eval import _default_eval_out_path
            run_a = td_path / "run_a"
            run_b = td_path / "run_b"
            run_a.mkdir()
            run_b.mkdir()
            ckpt_a = run_a / "best.pt"
            ckpt_b = run_b / "best.pt"
            ckpt_a.write_bytes(b"checkpoint-A-weights")
            ckpt_b.write_bytes(b"checkpoint-B-weights")

            # Locked eval reservation directory must be anchored to the repository root (absolute path),
            # independent of the process working directory.
            from sim.native_train import eval as eval_mod
            self.assertTrue(eval_mod._LOCKED_EVAL_DIR.is_absolute())
            test_locked_dir = (td_path / ".local" / "native_train" / "locked_test_evals").resolve()
            orig_cwd = os.getcwd()
            os.chdir(td_path)
            with patch.object(eval_mod, "_LOCKED_EVAL_DIR", test_locked_dir):
              try:
                # Symlinked bank alias resolves to the exact same locked reservation path as its target!
                if sealed_symlink is not None:
                    p_direct = _default_eval_out_path(
                        ckpt_a, "caves", {"allow_locked_test_eval": True, "arena_bank_path": str(sealed_val)}, True,
                    )
                    p_alias = _default_eval_out_path(
                        ckpt_a, "caves", {"allow_locked_test_eval": True, "arena_bank_path": str(sealed_symlink)}, True,
                    )
                    self.assertEqual(p_direct, p_alias, "symlink alias to sealed bank must resolve to identical reservation key")

                # Distinct training runs with identically named best.pt produce distinct reservation paths!
                ow_expected = _default_eval_out_path(
                    ckpt_a, "overworld", {"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}, True,
                )
                ow_run_b = _default_eval_out_path(
                    ckpt_b, "overworld", {"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}, True,
                )
                self.assertNotEqual(ow_expected, ow_run_b, "distinct best.pt checkpoints must not collide")

                cv_expected = _default_eval_out_path(
                    ckpt_b, "caves", {"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}, True,
                )

                # Mutating ckpt_a AND test_bin on disk right after reservation MUST NOT cause load_checkpoint
                # or evaluate_policy to read the new bytes: eval_main must pass the pinned BytesIO and pinned
                # snapshot bank path matching ow_expected!
                orig_test_bin_bytes = test_bin.read_bytes()
                seen_loaded_bytes = []
                seen_eval_bank_bytes = []
                seen_eval_bank_paths = []
                from sim.native_train import eval as eval_mod
                real_reserve = eval_mod._reserve_locked_report_paths

                def reserve_and_overwrite(path, eff_shard, ckpt_id, bank_id):
                    created = real_reserve(path, eff_shard, ckpt_id, bank_id)
                    ckpt_a.write_bytes(b"checkpoint-A-MUTATED-AFTER-RESERVE")
                    test_bin.write_bytes(orig_test_bin_bytes + b"MUTATED")
                    return created

                def check_pinned_load(src, _device):
                    self.assertTrue(hasattr(src, "read"), "locked eval must pass pinned BytesIO into load_checkpoint")
                    seen_loaded_bytes.append(src.read())
                    return (object(), {"steps": 1})

                def assert_reserved_and_pinned_bank(*_args, **kwargs):
                    self.assertTrue(ow_expected.exists(), "locked report path must be atomically reserved before evaluate_policy runs")
                    eval_bank = Path(kwargs["pool_options"]["arena_bank_path"])
                    seen_eval_bank_paths.append(eval_bank)
                    seen_eval_bank_bytes.append(eval_bank.read_bytes())
                    return locked_rep

                with patch("sim.native_train.eval._reserve_locked_report_paths", side_effect=reserve_and_overwrite), \
                     patch("sim.native_train.eval.load_checkpoint", side_effect=check_pinned_load), \
                     patch("sim.native_train.eval.evaluate_policy", side_effect=assert_reserved_and_pinned_bank), \
                     patch("builtins.print"):
                    eval_main([
                        "--checkpoint", str(ckpt_a), "--shard", "overworld", "--real-lua",
                        "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                    ])
                self.assertEqual(seen_loaded_bytes, [b"checkpoint-A-weights"], "load_checkpoint must receive the exact bytes hashed for reservation")
                self.assertEqual(seen_eval_bank_bytes, [orig_test_bin_bytes], "evaluate_policy must receive the exact pinned arena bank bytes hashed for reservation")
                self.assertEqual(seen_eval_bank_paths[0].name, test_bin.name)
                self.assertNotEqual(seen_eval_bank_paths[0].resolve(), test_bin.resolve())
                self.assertFalse(seen_eval_bank_paths[0].exists(), "pinned bank temp snapshot must be cleaned up after eval")
                ckpt_a.write_bytes(b"checkpoint-A-weights")
                test_bin.write_bytes(orig_test_bin_bytes)
                self.assertTrue(ow_expected.exists())

                # Overlapping shard scope (`--shard all` after `--shard overworld` for same ckpt_a + test_bin)
                # MUST be rejected BEFORE load_checkpoint/evaluate_policy!
                with patch("sim.native_train.eval.load_checkpoint") as mock_load_all, \
                     patch("sim.native_train.eval.evaluate_policy") as mock_eval_all:
                    with self.assertRaises(FileExistsError):
                        eval_main([
                            "--checkpoint", str(ckpt_a), "--shard", "all", "--stage", "full", "--real-lua",
                            "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                        ])
                    mock_load_all.assert_not_called()
                    mock_eval_all.assert_not_called()

                # Reverse overlapping shard scope: `--shard all` on ckpt_c followed by `--shard overworld` or `--shard caves`!
                ckpt_c = td_path / "ckpt_c.pt"
                ckpt_c.write_bytes(b"checkpoint-C-weights")
                with patch("sim.native_train.eval.load_checkpoint", return_value=(object(), {"steps": 1})), \
                     patch("sim.native_train.eval.evaluate_policy", return_value=locked_rep), \
                     patch("builtins.print"):
                    eval_main([
                        "--checkpoint", str(ckpt_c), "--shard", "all", "--stage", "full", "--real-lua",
                        "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                    ])
                for overlap_shard in ("overworld", "caves"):
                    with patch("sim.native_train.eval.load_checkpoint") as mock_load_ov, \
                         patch("sim.native_train.eval.evaluate_policy") as mock_eval_ov:
                        with self.assertRaises(FileExistsError):
                            eval_main([
                                "--checkpoint", str(ckpt_c), "--shard", overlap_shard, "--stage", "full", "--real-lua",
                                "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                            ])
                        mock_load_ov.assert_not_called()
                        mock_eval_ov.assert_not_called()

                # Non-locked bank symlink retargeted to test.bin AFTER initial pin MUST still evaluate the
                # pinned non-locked bytes (never silently running locked episodes into validation.json)!
                mutable_bank = td_path / "mutable_val.bin"
                mutable_bank.write_bytes(val_bin.read_bytes())
                seen_val_bytes = []

                def overwrite_then_load(_src, _device):
                    mutable_bank.write_bytes(orig_test_bin_bytes)
                    return (object(), {"steps": 1})

                def record_val_bank(*_args, **kwargs):
                    seen_val_bytes.append(Path(kwargs["pool_options"]["arena_bank_path"]).read_bytes())
                    return val_rep

                with patch("sim.native_train.eval.load_checkpoint", side_effect=overwrite_then_load), \
                     patch("sim.native_train.eval.evaluate_policy", side_effect=record_val_bank), \
                     patch("builtins.print"):
                    eval_main([
                        "--checkpoint", str(ckpt_a), "--shard", "overworld", "--real-lua",
                        "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(mutable_bank)}),
                    ])
                self.assertEqual(seen_val_bytes, [val_bin.read_bytes()], "non-locked bank with allow_locked_test_eval must still evaluate pinned snapshot")

                # Missing or dangling arena_bank_path with allow_locked_test_eval MUST fail closed before load_checkpoint!
                missing_bank = td_path / "does_not_exist_yet.bin"
                with patch("sim.native_train.eval.load_checkpoint") as mock_load_miss, \
                     patch("sim.native_train.eval.evaluate_policy") as mock_eval_miss:
                    with self.assertRaises(FileNotFoundError):
                        eval_main([
                            "--checkpoint", str(ckpt_a), "--shard", "overworld", "--real-lua",
                            "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(missing_bank)}),
                        ])
                    mock_load_miss.assert_not_called()
                    mock_eval_miss.assert_not_called()

                # Non-FileExistsError failure (e.g. OSError ENOSPC / KeyboardInterrupt) partway through
                # _reserve_locked_report_paths MUST roll back every file created during that reservation!
                partial_dir = td_path / "partial_res"
                partial_out = partial_dir / "all_deadbeef0000_cafebabe0000.json"
                real_open = Path.open
                open_calls = {"n": 0}

                def flaky_open(self_path, *args, **kwargs):
                    if args and args[0] == "x":
                        open_calls["n"] += 1
                        if open_calls["n"] == 2:
                            raise OSError("simulated ENOSPC on shard lock")
                    return real_open(self_path, *args, **kwargs)

                with patch.object(Path, "open", flaky_open):
                    with self.assertRaisesRegex(OSError, "simulated ENOSPC"):
                        eval_mod._reserve_locked_report_paths(partial_out, "all", "deadbeef0000", "cafebabe0000")
                leftover = [p.name for p in partial_dir.glob("*") if not p.name.startswith(".coord_")]
                self.assertEqual(leftover, [], "partial reservation failure must roll back all created marker/report files")

                # First locked evaluation using explicit --out MUST still record constituent shard lockfiles
                # so a subsequent default invocation without --out refuses to silently repeat held-out episodes!
                ckpt_d = td_path / "ckpt_d.pt"
                ckpt_d.write_bytes(b"checkpoint-D-weights")
                custom_out = td_path / "custom_locked_report.json"
                with patch("sim.native_train.eval.load_checkpoint", return_value=(object(), {"steps": 1})), \
                     patch("sim.native_train.eval.evaluate_policy", return_value=locked_rep), \
                     patch("builtins.print"):
                    eval_main([
                        "--checkpoint", str(ckpt_d), "--shard", "overworld", "--real-lua",
                        "--out", str(custom_out),
                        "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                    ])
                self.assertTrue(custom_out.exists())
                for repeat_shard in ("overworld", "all"):
                    with patch("sim.native_train.eval.load_checkpoint") as mock_load_rep, \
                         patch("sim.native_train.eval.evaluate_policy") as mock_eval_rep:
                        with self.assertRaises(FileExistsError):
                            eval_main([
                                "--checkpoint", str(ckpt_d), "--shard", repeat_shard, "--stage", "full", "--real-lua",
                                "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                            ])
                        mock_load_rep.assert_not_called()
                        mock_eval_rep.assert_not_called()

                # Second run for the same artifact content (even copied/renamed to overworld.pt + copied bank!)
                # must produce the EXACT same reservation path and raise FileExistsError BEFORE evaluate_policy runs!
                ckpt_a_alias = _try_symlink(td_path / "alias_best.pt", ckpt_a)
                ckpt_a_copy = td_path / "overworld.pt"
                ckpt_a_copy.write_bytes(ckpt_a.read_bytes())
                test_bin_copy = td_path / "renamed_locked_bank.bin"
                test_bin_copy.write_bytes(test_bin.read_bytes())
                self.assertEqual(
                    ow_expected,
                    _default_eval_out_path(
                        ckpt_a_copy, "overworld",
                        {"allow_locked_test_eval": True, "arena_bank_path": str(test_bin_copy)}, True,
                    ),
                    "copied/renamed checkpoint and locked bank with identical bytes must share the same reservation key",
                )
                dup_pairs = [(ckpt_a_copy, test_bin_copy)]
                if ckpt_a_alias is not None:
                    dup_pairs.append((ckpt_a_alias, test_bin))
                for dup_ckpt, dup_bank in dup_pairs:
                    with patch("sim.native_train.eval.load_checkpoint") as mock_load, \
                         patch("sim.native_train.eval.evaluate_policy") as mock_eval:
                        with self.assertRaises(FileExistsError):
                            eval_main([
                                "--checkpoint", str(dup_ckpt), "--shard", "overworld", "--real-lua",
                                "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(dup_bank)}),
                            ])
                        mock_load.assert_not_called()
                        mock_eval.assert_not_called()

                # Cross-directory launch invariance: running from a different working directory MUST
                # resolve to the exact same anchored `_LOCKED_EVAL_DIR` and reject duplicate default runs!
                other_cwd = td_path / "subdir_launch"
                other_cwd.mkdir()
                os.chdir(other_cwd)
                try:
                    self.assertEqual(
                        ow_expected,
                        _default_eval_out_path(
                            ckpt_a, "overworld",
                            {"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}, True,
                        ),
                    )
                    with patch("sim.native_train.eval.load_checkpoint") as mock_load_cwd, \
                         patch("sim.native_train.eval.evaluate_policy") as mock_eval_cwd:
                        with self.assertRaises(FileExistsError):
                            eval_main([
                                "--checkpoint", str(ckpt_a), "--shard", "overworld", "--stage", "full", "--real-lua",
                                "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                            ])
                        mock_load_cwd.assert_not_called()
                        mock_eval_cwd.assert_not_called()
                finally:
                    os.chdir(td_path)

                # Multi-batch packing preflight: `--shard all --stage full --episodes-per-scenario 4
                # --max-lanes 8` with `num_workers=1` fails on the mixed Overworld+Caves batch; preflight
                # MUST reject it BEFORE reserving or consuming any locked shard!
                ckpt_packfail = td_path / "ckpt_packfail.pt"
                ckpt_packfail.write_bytes(b"checkpoint-PACKFAIL-weights")
                with patch("sim.native_train.eval._reserve_locked_report_paths") as mock_res_pf, \
                     patch("sim.native_train.eval.load_checkpoint") as mock_load_pf, \
                     patch("sim.native_train.eval.evaluate_policy") as mock_eval_pf:
                    with self.assertRaisesRegex(ValueError, "num_workers=1.*2 required native pools"):
                        eval_main([
                            "--checkpoint", str(ckpt_packfail), "--shard", "all", "--stage", "full",
                            "--episodes-per-scenario", "4", "--max-lanes", "8", "--real-lua",
                            "--pool-options", json.dumps({
                                "allow_locked_test_eval": True,
                                "arena_bank_path": str(test_bin),
                                "num_workers": 1,
                            }),
                        ])
                    mock_res_pf.assert_not_called()
                    mock_load_pf.assert_not_called()
                    mock_eval_pf.assert_not_called()

                # Typo in explicit scenario_mix (e.g. `cv_typo` alongside valid Overworld scenario)
                # MUST fail fast in preflight BEFORE reserving or consuming any locked shard!
                with patch("sim.native_train.eval._reserve_locked_report_paths") as mock_res_typo, \
                     patch("sim.native_train.eval.load_checkpoint") as mock_load_typo, \
                     patch("sim.native_train.eval.evaluate_policy") as mock_eval_typo:
                    with self.assertRaisesRegex(ValueError, "unknown real_lua scenario 'cv_typo'"):
                        eval_main([
                            "--checkpoint", str(ckpt_packfail), "--shard", "all",
                            "--episodes-per-scenario", "1", "--max-lanes", "1", "--real-lua",
                            "--pool-options", json.dumps({
                                "allow_locked_test_eval": True,
                                "arena_bank_path": str(test_bin),
                                "scenario_mix": ["ow_s1_spider_zero_hit", "cv_typo"],
                            }),
                        ])
                    mock_res_typo.assert_not_called()
                    mock_load_typo.assert_not_called()
                    mock_eval_typo.assert_not_called()

                # Training mix collapse (size=1 < len(scenario_mix)) combining ancient_guardian with
                # a non-Guardian scenario and a binary bank MUST still reject directly in scenario_configs!
                with self.assertRaisesRegex(ValueError, "ancient_guardian.*separate worldgen arena pool"):
                    scenario_configs(
                        "caves", 1, 42, True,
                        {"scenario_mix": ["ancient_guardian", "cv_s1_bat_group"], "arena_bank_path": str(train_bin)},
                        training=True,
                    )

                # Concurrent explicit `--out` race: two threads racing on the exact same fresh
                # checkpoint/bank where the losing thread immediately publishes `.done` MUST assign
                # `locked_test_one_shot=True` to EXACTLY ONE caller and `locked_test_rerun=True` to
                # the other (never both reruns, never both one-shot)!
                import threading as _threading
                ckpt_thr = td_path / "ckpt_thr_race.pt"
                ckpt_thr.write_bytes(b"checkpoint-THR-RACE-weights")
                thr_outs = [td_path / "thr_race_a.json", td_path / "thr_race_b.json"]
                barrier = _threading.Barrier(2)
                thr_errors: list[BaseException] = []
                real_claim_exp = eval_mod._claim_explicit_locked_eval

                def synced_claim(*c_args, **c_kwargs):
                    barrier.wait(timeout=5.0)
                    return real_claim_exp(*c_args, **c_kwargs)

                def consume_immediately(*_args, **kwargs):
                    kwargs["on_consumed"](("overworld",))
                    return locked_rep

                def worker_thread(out_file: Path):
                    try:
                        eval_main([
                            "--checkpoint", str(ckpt_thr), "--shard", "overworld", "--stage", "full", "--real-lua",
                            "--out", str(out_file),
                            "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                        ])
                    except BaseException as exc:
                        thr_errors.append(exc)

                with patch("sim.native_train.eval._claim_explicit_locked_eval", side_effect=synced_claim), \
                     patch("sim.native_train.eval.load_checkpoint", return_value=(object(), {"steps": 1})), \
                     patch("sim.native_train.eval.evaluate_policy", side_effect=consume_immediately), \
                     patch("builtins.print"):
                    threads = [_threading.Thread(target=worker_thread, args=(p,)) for p in thr_outs]
                    for t in threads:
                        t.start()
                    for t in threads:
                        t.join(timeout=10.0)
                self.assertEqual(thr_errors, [], f"concurrent explicit eval raised unexpected errors: {thr_errors}")
                thr_reports = [json.loads(p.read_text(encoding="utf-8")) for p in thr_outs]
                one_shot_flags = sorted((r["locked_test_one_shot"], r["locked_test_rerun"]) for r in thr_reports)
                self.assertEqual(
                    one_shot_flags,
                    [(False, True), (True, False)],
                    "serialized claim must yield exactly one one-shot winner and one rerun even when loser publishes .done immediately",
                )

                # Cross-scope canonical report collision: explicit `--out` inside `_LOCKED_EVAL_DIR`
                # MUST be rejected with PermissionError regardless of whether a default run holds a lock!
                ckpt_xscope = td_path / "ckpt_xscope.pt"
                ckpt_xscope.write_bytes(b"checkpoint-XSCOPE-weights")
                all_xscope_expected = _default_eval_out_path(
                    ckpt_xscope, "all",
                    {"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}, True,
                )

                # Even BEFORE any default run starts (and even for a non-locked eval), explicit --out
                # inside `_LOCKED_EVAL_DIR` MUST be rejected — including case-insensitive filesystem
                # aliases like `.LOCAL/native_train/locked_test_evals/...` on macOS/Windows!
                alias_parent = td_path / ".LOCAL" / "native_train" / "locked_test_evals"
                with patch("sim.native_train.eval._try_claim_oneshot_markers") as mock_claim_pre, \
                     patch("sim.native_train.eval.load_checkpoint") as mock_load_pre, \
                     patch("sim.native_train.eval.evaluate_policy") as mock_eval_pre:
                    with self.assertRaisesRegex(PermissionError, "reserved locked-evaluation directory"):
                        eval_main([
                            "--checkpoint", str(ckpt_xscope), "--shard", "overworld", "--stage", "full", "--real-lua",
                            "--out", str(all_xscope_expected),
                            "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                        ])
                    with self.assertRaisesRegex(PermissionError, "reserved locked-evaluation directory"):
                        eval_main([
                            "--checkpoint", str(ckpt_xscope), "--shard", "overworld",
                            "--out", str(all_xscope_expected),
                        ])
                    # Verify filesystem-identity alias protection (case-insensitive macOS/Windows,
                    # plus explicit symlink alias on case-sensitive Linux) both before and after
                    # `_LOCKED_EVAL_DIR` exists!
                    if (td_path / ".LOCAL").exists():
                        with self.assertRaisesRegex(PermissionError, "reserved locked-evaluation directory"):
                            eval_main([
                                "--checkpoint", str(ckpt_xscope), "--shard", "overworld", "--stage", "full", "--real-lua",
                                "--out", str(alias_parent / all_xscope_expected.name),
                                "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                            ])
                    dir_symlink = _try_symlink(td_path / "locked_alias_link", test_locked_dir.parent)
                    if dir_symlink is not None:
                        with self.assertRaisesRegex(PermissionError, "reserved locked-evaluation directory"):
                            eval_main([
                                "--checkpoint", str(ckpt_xscope), "--shard", "overworld", "--stage", "full", "--real-lua",
                                "--out", str(dir_symlink / "LOCKED_TEST_EVALS" / all_xscope_expected.name),
                                "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                            ])
                    mock_claim_pre.assert_not_called()
                    mock_load_pre.assert_not_called()
                    mock_eval_pre.assert_not_called()

                def explicit_overworld_targeting_all_report(*_args, **_kwargs):
                    with patch("sim.native_train.eval.load_checkpoint") as mock_load_xs, \
                         patch("sim.native_train.eval.evaluate_policy") as mock_eval_xs:
                        with self.assertRaises(PermissionError):
                            eval_main([
                                "--checkpoint", str(ckpt_xscope), "--shard", "overworld", "--stage", "full", "--real-lua",
                                "--out", str(all_xscope_expected),
                                "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                            ])
                        mock_load_xs.assert_not_called()
                        mock_eval_xs.assert_not_called()
                    return locked_rep

                with patch("sim.native_train.eval.load_checkpoint", return_value=(object(), {"steps": 1})), \
                     patch("sim.native_train.eval.evaluate_policy", side_effect=explicit_overworld_targeting_all_report), \
                     patch("builtins.print"):
                    eval_main([
                        "--checkpoint", str(ckpt_xscope), "--shard", "all", "--stage", "full", "--real-lua",
                        "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                    ])
                self.assertTrue(all_xscope_expected.exists())

                # Failure during evaluation must clean up the reserved placeholder so a retry is not blocked!
                with patch("sim.native_train.eval.load_checkpoint", return_value=(object(), {"steps": 1})), \
                     patch("sim.native_train.eval.evaluate_policy", side_effect=RuntimeError("boom")):
                    with self.assertRaises(RuntimeError):
                        eval_main([
                            "--checkpoint", str(ckpt_b), "--shard", "caves", "--stage", "full", "--real-lua",
                            "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                        ])
                self.assertFalse(cv_expected.exists(), "failed locked eval must clean up reserved placeholder")

                # Failure during write_report AFTER evaluate_policy already succeeded MUST retain
                # durable `.done` markers (so held-out test set cannot be silently re-evaluated)
                # while removing any empty/partial reserved JSON placeholder on the default path!
                ckpt_e = td_path / "ckpt_e.pt"
                ckpt_e.write_bytes(b"checkpoint-E-weights")
                e_expected = _default_eval_out_path(
                    ckpt_e, "overworld",
                    {"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}, True,
                )
                with patch("sim.native_train.eval.load_checkpoint", return_value=(object(), {"steps": 1})), \
                     patch("sim.native_train.eval.evaluate_policy", return_value=locked_rep), \
                     patch("sim.native_train.eval.write_report", side_effect=OSError("simulated ENOSPC on write_report")):
                    with self.assertRaisesRegex(OSError, "simulated ENOSPC"):
                        eval_main([
                            "--checkpoint", str(ckpt_e), "--shard", "overworld", "--stage", "full", "--real-lua",
                            "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                        ])
                self.assertFalse(e_expected.exists(), "failed write_report must not leave an empty reserved JSON file")
                for repeat_shard in ("overworld", "all"):
                    with patch("sim.native_train.eval.load_checkpoint") as mock_load_wfail, \
                         patch("sim.native_train.eval.evaluate_policy") as mock_eval_wfail:
                        with self.assertRaises(FileExistsError):
                            eval_main([
                                "--checkpoint", str(ckpt_e), "--shard", repeat_shard, "--stage", "full", "--real-lua",
                                "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                            ])
                        mock_load_wfail.assert_not_called()
                        mock_eval_wfail.assert_not_called()

                # Same for explicit --out: when evaluate_policy succeeds and write_report fails
                # (e.g. unwritable path), durable `.done` markers must remain to block repeat runs!
                ckpt_f = td_path / "ckpt_f.pt"
                ckpt_f.write_bytes(b"checkpoint-F-weights")
                with patch("sim.native_train.eval.load_checkpoint", return_value=(object(), {"steps": 1})), \
                     patch("sim.native_train.eval.evaluate_policy", return_value=locked_rep), \
                     patch("sim.native_train.eval.write_report", side_effect=PermissionError("unwritable --out")):
                    with self.assertRaises(PermissionError):
                        eval_main([
                            "--checkpoint", str(ckpt_f), "--shard", "caves", "--stage", "full", "--real-lua",
                            "--out", str(td_path / "unwritable.json"),
                            "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                        ])
                for repeat_shard in ("caves", "all"):
                    with patch("sim.native_train.eval.load_checkpoint") as mock_load_ofail, \
                         patch("sim.native_train.eval.evaluate_policy") as mock_eval_ofail:
                        with self.assertRaises(FileExistsError):
                            eval_main([
                                "--checkpoint", str(ckpt_f), "--shard", repeat_shard, "--stage", "full", "--real-lua",
                                "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                            ])
                        mock_load_ofail.assert_not_called()
                        mock_eval_ofail.assert_not_called()

                # Invalid --worst-k 0 MUST fail fast before reserving or running any held-out episodes!
                ckpt_wk = td_path / "ckpt_wk.pt"
                ckpt_wk.write_bytes(b"checkpoint-WK-weights")
                with patch("sim.native_train.eval._reserve_locked_report_paths") as mock_res_wk, \
                     patch("sim.native_train.eval.load_checkpoint") as mock_load_wk, \
                     patch("sim.native_train.eval.evaluate_policy") as mock_eval_wk:
                    with self.assertRaisesRegex(ValueError, "worst_k"):
                        eval_main([
                            "--checkpoint", str(ckpt_wk), "--shard", "overworld", "--stage", "full", "--real-lua",
                            "--worst-k", "0",
                            "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                        ])
                    mock_res_wk.assert_not_called()
                    mock_load_wk.assert_not_called()
                    mock_eval_wk.assert_not_called()

                # Bank/scenario incompatibility (e.g. `--shard caves --max-lanes 4` with `test.bin` and no
                # `--stage`/`scenario_mix`, which would mix `caves_survival` with `ancient_guardian`) MUST
                # fail fast BEFORE reserving or consuming any shard!
                ckpt_badmix = td_path / "ckpt_badmix.pt"
                ckpt_badmix.write_bytes(b"checkpoint-BADMIX-weights")
                with patch("sim.native_train.eval._reserve_locked_report_paths") as mock_res_bm, \
                     patch("sim.native_train.eval.load_checkpoint") as mock_load_bm, \
                     patch("sim.native_train.eval.evaluate_policy") as mock_eval_bm:
                    with self.assertRaisesRegex(ValueError, "ancient_guardian.*separate worldgen arena pool"):
                        eval_main([
                            "--checkpoint", str(ckpt_badmix), "--shard", "caves", "--max-lanes", "4", "--real-lua",
                            "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                        ])
                    mock_res_bm.assert_not_called()
                    mock_load_bm.assert_not_called()
                    mock_eval_bm.assert_not_called()

                # Passing a Guardian JSON bank to general Overworld scenarios MUST also fail fast!
                with patch("sim.native_train.eval._reserve_locked_report_paths") as mock_res_json, \
                     patch("sim.native_train.eval.load_checkpoint") as mock_load_json:
                    with self.assertRaisesRegex(ValueError, "DSTCA001"):
                        eval_main([
                            "--checkpoint", str(ckpt_badmix), "--shard", "overworld", "--stage", "full", "--real-lua",
                            "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(sealed_val)}),
                        ])
                    mock_res_json.assert_not_called()
                    mock_load_json.assert_not_called()

                # Late failure inside evaluate_policy AFTER held-out episodes ran (e.g. telemetry
                # export or standoff probe failing after on_consumed fired) MUST retain durable
                # `.done` markers so a subsequent default invocation refuses to re-run!
                ckpt_late = td_path / "ckpt_late.pt"
                ckpt_late.write_bytes(b"checkpoint-LATE-weights")
                late_expected = _default_eval_out_path(
                    ckpt_late, "overworld",
                    {"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}, True,
                )

                def consume_then_fail(*_args, **kwargs):
                    kwargs["on_consumed"](("overworld",))
                    raise RuntimeError("standoff probe crashed after episodes")

                with patch("sim.native_train.eval.load_checkpoint", return_value=(object(), {"steps": 1})), \
                     patch("sim.native_train.eval.evaluate_policy", side_effect=consume_then_fail):
                    with self.assertRaisesRegex(RuntimeError, "standoff probe crashed"):
                        eval_main([
                            "--checkpoint", str(ckpt_late), "--shard", "overworld", "--stage", "full", "--real-lua",
                            "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                        ])
                self.assertFalse(late_expected.exists(), "late failure must not leave an empty reserved JSON placeholder")
                for repeat_shard in ("overworld", "all"):
                    with patch("sim.native_train.eval.load_checkpoint") as mock_load_late, \
                         patch("sim.native_train.eval.evaluate_policy") as mock_eval_late:
                        with self.assertRaises(FileExistsError):
                            eval_main([
                                "--checkpoint", str(ckpt_late), "--shard", repeat_shard, "--stage", "full", "--real-lua",
                                "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                            ])
                        mock_load_late.assert_not_called()
                        mock_eval_late.assert_not_called()

                # `_evaluate_batch` MUST invoke `on_consumed` immediately after ANY `pool.step` transition
                # (including nonterminal steps!) — BEFORE transition validation (`np.isfinite`) or `telemetry_step`!
                from sim.native_train.eval import _evaluate_batch
                for done_flag in (0, 1):
                    consumed_before_nan = []
                    tiny_model = DstNativeV1ActorCritic(SMALL)
                    with DstNativePool(num_envs=1) as real_shape_pool:
                        s_obs, s_ids, s_masks = real_shape_pool.reset()
                    nan_obs = s_obs.copy()
                    nan_obs[0, 0] = np.nan
                    fake_term_pool = Mock(
                        scenarios=[SCENARIOS[1]],
                        num_envs=1,
                        priv_obs=None,
                        outcomes=np.array([done_flag], np.uint8),
                        step_damage=np.zeros(1, np.float32),
                        step_charlie_hits=np.zeros(1, np.uint32),
                        supports_masked_step=False,
                    )
                    fake_term_pool.reset.return_value = (s_obs, s_ids, s_masks)
                    fake_term_pool.step.return_value = (
                        nan_obs, s_ids, s_masks, np.array([1.0], np.float32), np.array([done_flag], np.uint8),
                    )
                    with self.assertRaisesRegex(ValueError, "non-finite validation transition"):
                        _evaluate_batch(
                            tiny_model, fake_term_pool, np.array([1_000_000], dtype=np.uint64), 4,
                            None, 1, {"ticks_per_step": 2}, True,
                            on_consumed=lambda: consumed_before_nan.append(True),
                        )
                    self.assertEqual(
                        consumed_before_nan, [True],
                        f"on_consumed must fire immediately after pool.step (done={done_flag}) before validation/telemetry",
                    )

                # If `pool.step()` itself throws partway through (e.g. MultiScenarioPool advanced
                # component pool 0 then component pool 1 raised), `_evaluate_batch` MUST still fire
                # `on_consumed` before re-raising so cleanup cannot release the consumed shard!
                consumed_on_step_err = []
                tiny_err_model = DstNativeV1ActorCritic(SMALL)
                with DstNativePool(num_envs=1) as err_shape_pool:
                    e_obs, e_ids, e_masks = err_shape_pool.reset()
                err_step_pool = Mock(
                    scenarios=[SCENARIOS[1]],
                    num_envs=1,
                    priv_obs=None,
                    outcomes=np.array([0], np.uint8),
                    step_damage=np.zeros(1, np.float32),
                    step_charlie_hits=np.zeros(1, np.uint32),
                    supports_masked_step=False,
                )
                err_step_pool.reset.return_value = (e_obs, e_ids, e_masks)
                err_step_pool.step.side_effect = RuntimeError("component pool 1 crashed mid-step")
                with self.assertRaisesRegex(RuntimeError, "component pool 1 crashed"):
                    _evaluate_batch(
                        tiny_err_model, err_step_pool, np.array([1_000_000], dtype=np.uint64), 4,
                        None, 1, {"ticks_per_step": 2}, True,
                        on_consumed=lambda: consumed_on_step_err.append(True),
                    )
                self.assertEqual(
                    consumed_on_step_err, [True],
                    "on_consumed must fire even if pool.step raises partway through a multi-pool step",
                )

                # Two overlapping explicit `--out` runs for a fresh checkpoint/bank MUST atomically
                # assign `locked_test_one_shot=True` to ONLY the first claimer and `locked_test_rerun=True`
                # to the concurrent second run!
                ckpt_two_exp = td_path / "ckpt_two_exp.pt"
                ckpt_two_exp.write_bytes(b"checkpoint-TWO-EXP-weights")
                exp1_out = td_path / "exp_concurrent_1.json"
                exp2_out = td_path / "exp_concurrent_2.json"

                def run_second_explicit_inside_first(*_args, **_kwargs):
                    with patch("sim.native_train.eval.load_checkpoint", return_value=(object(), {"steps": 1})), \
                         patch("sim.native_train.eval.evaluate_policy", return_value=locked_rep), \
                         patch("builtins.print"):
                        eval_main([
                            "--checkpoint", str(ckpt_two_exp), "--shard", "overworld", "--stage", "full", "--real-lua",
                            "--out", str(exp2_out),
                            "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                        ])
                    return locked_rep

                with patch("sim.native_train.eval.load_checkpoint", return_value=(object(), {"steps": 1})), \
                     patch("sim.native_train.eval.evaluate_policy", side_effect=run_second_explicit_inside_first), \
                     patch("builtins.print"):
                    eval_main([
                        "--checkpoint", str(ckpt_two_exp), "--shard", "overworld", "--stage", "full", "--real-lua",
                        "--out", str(exp1_out),
                        "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                    ])
                exp1_json = json.loads(exp1_out.read_text(encoding="utf-8"))
                exp2_json = json.loads(exp2_out.read_text(encoding="utf-8"))
                self.assertIs(exp1_json["locked_test_one_shot"], True)
                self.assertIs(exp1_json["locked_test_rerun"], False)
                self.assertIs(exp2_json["locked_test_one_shot"], False)
                self.assertIs(exp2_json["locked_test_rerun"], True)

                # Explicit `--out` reruns on an already-consumed checkpoint/bank MUST set
                # locked_test_rerun=True, locked_test_one_shot=False, and NEVER format as ONE-SHOT LOCKED TEST!
                rerun_out = td_path / "authorized_rerun.json"
                with patch("sim.native_train.eval.load_checkpoint", return_value=(object(), {"steps": 1})), \
                     patch("sim.native_train.eval.evaluate_policy", return_value=locked_rep), \
                     patch("builtins.print") as mock_rerun_print:
                    eval_main([
                        "--checkpoint", str(ckpt_a), "--shard", "overworld", "--stage", "full", "--real-lua",
                        "--out", str(rerun_out),
                        "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                    ])
                rerun_json = json.loads(rerun_out.read_text(encoding="utf-8"))
                self.assertIs(rerun_json["locked_test"], True)
                self.assertIs(rerun_json["locked_test_rerun"], True)
                self.assertIs(rerun_json["locked_test_one_shot"], False)
                rerun_text = format_behavior_runner_report(rerun_json)
                self.assertIn("LOCKED TEST (AUTHORIZED RERUN)", rerun_text)
                self.assertNotIn("ONE-SHOT LOCKED TEST", rerun_text)
                # First-ever default locked evaluation report (`ow_expected`) must remain ONE-SHOT LOCKED TEST!
                first_json = json.loads(ow_expected.read_text(encoding="utf-8"))
                self.assertIs(first_json["locked_test_rerun"], False)
                self.assertIs(first_json["locked_test_one_shot"], True)
                self.assertIn("ONE-SHOT LOCKED TEST", format_behavior_runner_report(first_json))

                # If `_mark_locked_shards_consumed` fails (e.g. ENOSPC/inodes) AFTER episodes ran,
                # cleanup MUST retain this run's already-allocated `.lock` reservation so default
                # invocations remain blocked once storage recovers!
                ckpt_enospc = td_path / "ckpt_enospc.pt"
                ckpt_enospc.write_bytes(b"checkpoint-ENOSPC-weights")
                enospc_expected = _default_eval_out_path(
                    ckpt_enospc, "overworld",
                    {"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}, True,
                )

                def trigger_consumed_callback(*_args, **kwargs):
                    kwargs["on_consumed"](("overworld",))
                    return locked_rep

                with patch("sim.native_train.eval.load_checkpoint", return_value=(object(), {"steps": 1})), \
                     patch("sim.native_train.eval.evaluate_policy", side_effect=trigger_consumed_callback), \
                     patch("sim.native_train.eval._mark_locked_shards_consumed", side_effect=OSError("ENOSPC writing .done")):
                    with self.assertRaisesRegex(OSError, "ENOSPC writing .done"):
                        eval_main([
                            "--checkpoint", str(ckpt_enospc), "--shard", "overworld", "--stage", "full", "--real-lua",
                            "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                        ])
                self.assertFalse(enospc_expected.exists(), "unwritten reserved JSON must still be cleaned up")
                for repeat_shard in ("overworld", "all"):
                    with patch("sim.native_train.eval.load_checkpoint") as mock_load_en, \
                         patch("sim.native_train.eval.evaluate_policy") as mock_eval_en:
                        with self.assertRaises(FileExistsError):
                            eval_main([
                                "--checkpoint", str(ckpt_enospc), "--shard", repeat_shard, "--stage", "full", "--real-lua",
                                "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                            ])
                        mock_load_en.assert_not_called()
                        mock_eval_en.assert_not_called()

                # Explicit `--out` locked evaluation MUST advertise an in-progress reservation so a
                # concurrent default invocation started before episode completion fails with FileExistsError!
                ckpt_exp_conc = td_path / "ckpt_exp_conc.pt"
                ckpt_exp_conc.write_bytes(b"checkpoint-EXPCONC-weights")

                def assert_default_blocked_during_explicit(*_args, **_kwargs):
                    for conc_shard in ("overworld", "all"):
                        with patch("sim.native_train.eval.load_checkpoint") as mock_load_ec, \
                             patch("sim.native_train.eval.evaluate_policy") as mock_eval_ec:
                            with self.assertRaises(FileExistsError):
                                eval_main([
                                    "--checkpoint", str(ckpt_exp_conc), "--shard", conc_shard, "--stage", "full", "--real-lua",
                                    "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                                ])
                            mock_load_ec.assert_not_called()
                            mock_eval_ec.assert_not_called()
                    return locked_rep

                with patch("sim.native_train.eval.load_checkpoint", return_value=(object(), {"steps": 1})), \
                     patch("sim.native_train.eval.evaluate_policy", side_effect=assert_default_blocked_during_explicit), \
                     patch("builtins.print"):
                    eval_main([
                        "--checkpoint", str(ckpt_exp_conc), "--shard", "overworld", "--stage", "full", "--real-lua",
                        "--out", str(td_path / "explicit_concurrent.json"),
                        "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                    ])

                # Direct programmatic evaluate_policy() with allow_locked_test_eval=True MUST fail closed
                # without the one-shot reservation lifecycle from sim.native_train.eval.main!
                from sim.native_train.eval import evaluate_policy as real_evaluate_policy
                tiny_direct_model = DstNativeV1ActorCritic(SMALL)
                with self.assertRaisesRegex(PermissionError, "one-shot reservation lifecycle"):
                    real_evaluate_policy(
                        tiny_direct_model,
                        shard="overworld",
                        episodes_per_scenario=1,
                        real_lua=True,
                        pool_options={
                            "scenario_mix": ["ow_s1_spider_zero_hit"],
                            "allow_locked_test_eval": True,
                            "arena_bank_path": str(test_bin),
                        },
                    )

                # Explicit `--out` targeting the exact canonical default report path while a default run
                # holds its `.lock` MUST be rejected rather than colliding with or losing the report!
                ckpt_canon_race = td_path / "ckpt_canon_race.pt"
                ckpt_canon_race.write_bytes(b"checkpoint-CANON-RACE-weights")
                canon_race_expected = _default_eval_out_path(
                    ckpt_canon_race, "overworld",
                    {"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}, True,
                )

                def explicit_same_canonical_during_default(*_args, **_kwargs):
                    with patch("sim.native_train.eval.load_checkpoint") as mock_load_cr, \
                         patch("sim.native_train.eval.evaluate_policy") as mock_eval_cr:
                        with self.assertRaises(PermissionError):
                            eval_main([
                                "--checkpoint", str(ckpt_canon_race), "--shard", "overworld", "--stage", "full", "--real-lua",
                                "--out", str(canon_race_expected),
                                "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                            ])
                        mock_load_cr.assert_not_called()
                        mock_eval_cr.assert_not_called()
                    return locked_rep

                with patch("sim.native_train.eval.load_checkpoint", return_value=(object(), {"steps": 1})), \
                     patch("sim.native_train.eval.evaluate_policy", side_effect=explicit_same_canonical_during_default), \
                     patch("builtins.print"):
                    eval_main([
                        "--checkpoint", str(ckpt_canon_race), "--shard", "overworld", "--stage", "full", "--real-lua",
                        "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                    ])
                self.assertTrue(canon_race_expected.exists())

                # Reusing a `--telemetry-dir` that already contains a deterministic output file for any
                # scheduled scenario/seed MUST fail fast in preflight BEFORE reserving or consuming shards!
                from sim.native_train.replay_io import default_telemetry_suffix
                reused_tel = td_path / "reused_telemetry"
                reused_tel.mkdir()
                (reused_tel / f"ow_s1_spider_zero_hit-1000000{default_telemetry_suffix()}").write_text("existing\n", encoding="utf-8")
                ckpt_tel = td_path / "ckpt_tel.pt"
                ckpt_tel.write_bytes(b"checkpoint-TEL-weights")
                with patch("sim.native_train.eval._reserve_locked_report_paths") as mock_res_tel, \
                     patch("sim.native_train.eval.load_checkpoint") as mock_load_tel, \
                     patch("sim.native_train.eval.evaluate_policy") as mock_eval_tel:
                    with self.assertRaisesRegex(FileExistsError, "Telemetry destination.*already exists"):
                        eval_main([
                            "--checkpoint", str(ckpt_tel), "--shard", "overworld",
                            "--episodes-per-scenario", "1", "--telemetry-dir", str(reused_tel), "--real-lua",
                            "--pool-options", json.dumps({
                                "allow_locked_test_eval": True,
                                "arena_bank_path": str(test_bin),
                                "scenario_mix": ["ow_s1_spider_zero_hit"],
                            }),
                        ])
                    mock_res_tel.assert_not_called()
                    mock_load_tel.assert_not_called()
                    mock_eval_tel.assert_not_called()

                # If an external writer atomically replaces canonical_out_path while a default run
                # SUCCEEDS, default publication MUST fail rather than overwriting the replaced report,
                # AND another run with a DIFFERENT checkpoint passing `--out <locked_canonical_report>`
                # MUST be rejected while the lock is active!
                ckpt_pub_race = td_path / "ckpt_pub_race.pt"
                ckpt_pub_race.write_bytes(b"checkpoint-PUB-RACE-weights")
                ckpt_other = td_path / "ckpt_other.pt"
                ckpt_other.write_bytes(b"checkpoint-OTHER-weights")
                pub_race_expected = _default_eval_out_path(
                    ckpt_pub_race, "overworld",
                    {"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}, True,
                )

                def external_replace_and_other_ckpt_collide(*_args, **_kwargs):
                    # First prove another checkpoint targeting pub_race_expected via --out is rejected!
                    with patch("sim.native_train.eval.load_checkpoint") as mock_load_oc, \
                         patch("sim.native_train.eval.evaluate_policy") as mock_eval_oc:
                        with self.assertRaises(PermissionError):
                            eval_main([
                                "--checkpoint", str(ckpt_other), "--shard", "overworld", "--stage", "full", "--real-lua",
                                "--out", str(pub_race_expected),
                                "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                            ])
                        mock_load_oc.assert_not_called()
                        mock_eval_oc.assert_not_called()
                    # Then simulate an external writer atomically replacing pub_race_expected directly!
                    from sim.native_train.eval import write_report as real_write_report
                    real_write_report({"external_winner": True}, pub_race_expected, overwrite=True)
                    return locked_rep

                with patch("sim.native_train.eval.load_checkpoint", return_value=(object(), {"steps": 1})), \
                     patch("sim.native_train.eval.evaluate_policy", side_effect=external_replace_and_other_ckpt_collide):
                    with self.assertRaisesRegex(FileExistsError, "placeholder was replaced"):
                        eval_main([
                            "--checkpoint", str(ckpt_pub_race), "--shard", "overworld", "--stage", "full", "--real-lua",
                            "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                        ])
                self.assertEqual(
                    json.loads(pub_race_expected.read_text(encoding="utf-8")),
                    {"external_winner": True},
                    "default locked publication must never overwrite a placeholder replaced by another writer",
                )

                # If an external writer atomically replaces canonical_out_path while a default run fails,
                # the failing run's cleanup MUST NOT delete the replaced report (dev/inode check)!
                ckpt_ext_rep = td_path / "ckpt_ext_rep.pt"
                ckpt_ext_rep.write_bytes(b"checkpoint-EXT-REP-weights")
                ext_expected = _default_eval_out_path(
                    ckpt_ext_rep, "overworld",
                    {"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}, True,
                )

                def replace_then_crash(*_args, **_kwargs):
                    from sim.native_train.eval import write_report as real_write_report
                    real_write_report({"external": True}, ext_expected, overwrite=True)
                    raise RuntimeError("default run crashed after external atomic replace")

                with patch("sim.native_train.eval.load_checkpoint", return_value=(object(), {"steps": 1})), \
                     patch("sim.native_train.eval.evaluate_policy", side_effect=replace_then_crash):
                    with self.assertRaisesRegex(RuntimeError, "external atomic replace"):
                        eval_main([
                            "--checkpoint", str(ckpt_ext_rep), "--shard", "overworld", "--stage", "full", "--real-lua",
                            "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                        ])
                self.assertTrue(ext_expected.exists(), "failing default run must never unlink another writer's atomically replaced report")
                self.assertEqual(json.loads(ext_expected.read_text(encoding="utf-8")), {"external": True})

                # DSTCA001 shard/archetype coverage preflight: an archetype-0-only locked surface bank
                # with `scenario_mix=["ow_s1_spider_zero_hit", "ow_s1_beefalo"]` and `--max-lanes 1`,
                # or a surface-only bank with `--shard all --stage full`, MUST fail fast BEFORE
                # reserving or consuming any held-out shard!
                arch0_only_test = td_path / "arch0_only" / "test.bin"
                arch0_only_test.parent.mkdir()
                arch0_only_test.write_bytes(_make_dstca001(2, {0: [0]}))
                surface_only_test = td_path / "surface_only" / "test.bin"
                surface_only_test.parent.mkdir()
                surface_only_test.write_bytes(_make_dstca001(2, {0: list(range(0, 9))}))
                ckpt_cov = td_path / "ckpt_cov.pt"
                ckpt_cov.write_bytes(b"checkpoint-COV-weights")
                with patch("sim.native_train.eval._reserve_locked_report_paths") as mock_res_cov, \
                     patch("sim.native_train.eval.load_checkpoint") as mock_load_cov, \
                     patch("sim.native_train.eval.evaluate_policy") as mock_eval_cov:
                    with self.assertRaisesRegex(ValueError, "no matching overworld arenas for 'ow_s1_beefalo'"):
                        eval_main([
                            "--checkpoint", str(ckpt_cov), "--shard", "overworld",
                            "--episodes-per-scenario", "1", "--max-lanes", "1", "--real-lua",
                            "--pool-options", json.dumps({
                                "allow_locked_test_eval": True,
                                "arena_bank_path": str(arch0_only_test),
                                "scenario_mix": ["ow_s1_spider_zero_hit", "ow_s1_beefalo"],
                            }),
                        ])
                    with self.assertRaisesRegex(ValueError, "no matching caves arenas"):
                        eval_main([
                            "--checkpoint", str(ckpt_cov), "--shard", "all", "--stage", "full",
                            "--episodes-per-scenario", "1", "--max-lanes", "4", "--real-lua",
                            "--pool-options", json.dumps({
                                "allow_locked_test_eval": True,
                                "arena_bank_path": str(surface_only_test),
                            }),
                        ])
                    mock_res_cov.assert_not_called()
                    mock_load_cov.assert_not_called()
                    mock_eval_cov.assert_not_called()

                # Full DSTCA001 item geometry & player-anchor preflight across BOTH shards:
                # valid Overworld arenas paired with an invalid Caves spawn coordinate, mob-only
                # spawn (no clear player anchor), or obstacle overlapping the Caves player spawn
                # MUST fail fast BEFORE reserving or consuming Overworld!
                bad_caves_spawn_test = td_path / "bad_caves_spawn" / "test.bin"
                bad_caves_spawn_test.parent.mkdir()
                bad_caves_spawn_test.write_bytes(_make_dstca001(2, caves_spawn=(99.0, 0.0, 1.0, 0)))
                no_anchor_caves_test = td_path / "no_anchor_caves" / "test.bin"
                no_anchor_caves_test.parent.mkdir()
                no_anchor_caves_test.write_bytes(_make_dstca001(2, caves_spawn=(0.0, 0.0, 1.0, 1)))
                blocked_anchor_caves_test = td_path / "blocked_anchor_caves" / "test.bin"
                blocked_anchor_caves_test.parent.mkdir()
                blocked_anchor_caves_test.write_bytes(_make_dstca001(2, caves_obstacle=(0.0, 0.0, 1.0)))
                with patch("sim.native_train.eval._reserve_locked_report_paths") as mock_res_geom, \
                     patch("sim.native_train.eval.load_checkpoint") as mock_load_geom, \
                     patch("sim.native_train.eval.evaluate_policy") as mock_eval_geom:
                    with self.assertRaisesRegex(ValueError, "invalid DSTCA001 spawn geometry"):
                        eval_main([
                            "--checkpoint", str(ckpt_cov), "--shard", "all", "--stage", "full",
                            "--episodes-per-scenario", "1", "--max-lanes", "4", "--real-lua",
                            "--pool-options", json.dumps({
                                "allow_locked_test_eval": True,
                                "arena_bank_path": str(bad_caves_spawn_test),
                            }),
                        ])
                    with self.assertRaisesRegex(ValueError, "no clear player anchor"):
                        eval_main([
                            "--checkpoint", str(ckpt_cov), "--shard", "all", "--stage", "full",
                            "--episodes-per-scenario", "1", "--max-lanes", "4", "--real-lua",
                            "--pool-options", json.dumps({
                                "allow_locked_test_eval": True,
                                "arena_bank_path": str(no_anchor_caves_test),
                            }),
                        ])
                    with self.assertRaisesRegex(ValueError, "no clear player anchor"):
                        eval_main([
                            "--checkpoint", str(ckpt_cov), "--shard", "all", "--stage", "full",
                            "--episodes-per-scenario", "1", "--max-lanes", "4", "--real-lua",
                            "--pool-options", json.dumps({
                                "allow_locked_test_eval": True,
                                "arena_bank_path": str(blocked_anchor_caves_test),
                            }),
                        ])
                    mock_res_geom.assert_not_called()
                    mock_load_geom.assert_not_called()
                    mock_eval_geom.assert_not_called()

                # Narrow-corridor Caves bank preflight (native Rust `dst_validate_arena_bank`):
                # valid Overworld arenas paired with 5u-wide Caves corridors (where a 5u dropperweb
                # blocks every detour for `cv_s2_dropperweb_avoid`) MUST fail fast in preflight on
                # `--shard all --stage full --max-lanes 4` BEFORE reserving or consuming Overworld!
                narrow_caves_test = td_path / "narrow_caves" / "test.bin"
                narrow_caves_test.parent.mkdir()
                narrow_caves_test.write_bytes(_make_dstca001(2, caves_passable_rows=range(30, 35)))
                with patch("sim.native_train.eval._reserve_locked_report_paths") as mock_res_nar, \
                     patch("sim.native_train.eval.load_checkpoint") as mock_load_nar, \
                     patch("sim.native_train.eval.evaluate_policy") as mock_eval_nar:
                    with self.assertRaisesRegex(ValueError, "dropperweb avoidance constraints"):
                        eval_main([
                            "--checkpoint", str(ckpt_cov), "--shard", "all", "--stage", "full",
                            "--episodes-per-scenario", "1", "--max-lanes", "4", "--real-lua",
                            "--pool-options", json.dumps({
                                "allow_locked_test_eval": True,
                                "arena_bank_path": str(narrow_caves_test),
                            }),
                        ])
                    mock_res_nar.assert_not_called()
                    mock_load_nar.assert_not_called()
                    mock_eval_nar.assert_not_called()

                # Float32 parity for tangent obstacle clearance: sole anchor at (0.7, 0.0) beside
                # obstacle at (0.0, 0.0, radius=0.2) passes Rust f32 `(0.7f32)^2 >= (0.2f32 + 0.5f32)^2`
                # and MUST pass Python preflight (f64 would falsely reject it)!
                f32_tangent_test = td_path / "f32_tangent" / "test.bin"
                f32_tangent_test.parent.mkdir()
                f32_tangent_test.write_bytes(
                    _make_dstca001(2, caves_spawn=(0.7, 0.0, 1.0, 0), caves_obstacle=(0.0, 0.0, 0.2))
                )
                eval_mod._validate_dstca001_bank(
                    f32_tangent_test,
                    {"overworld": {"ow_s1_spider_zero_hit"}, "caves": {"cv_s1_bat_group"}},
                    allow_locked=True,
                )

                # MultiScenarioPool atomic locked-seed validation: with two component pools where
                # pool[1] has allow_locked_test_eval=True, invalid seeds [1_500_000, 42] MUST fail
                # BEFORE dispatching pool[0] for both reset() and step(next_seeds=...), while masking
                # off lane 1 on reset() MUST succeed!
                from sim.native_train.env import MultiScenarioPool
                with DstNativePool(num_envs=1) as _shape_p:
                    _sh_obs, _sh_ids, _sh_masks = _shape_p.reset()
                def _make_fake_comp_pool(locked: bool):
                    p = Mock()
                    p.num_envs = 1
                    p.scenarios = (SCENARIOS[1],)
                    p.priv_obs = None
                    p.outcomes = np.zeros(1, np.uint8)
                    p.step_damage = np.zeros(1, np.float32)
                    p.step_charlie_hits = np.zeros(1, np.uint32)
                    p.ticks_per_step = 2
                    p.supports_masked_step = True
                    p.supports_next_seeds = True
                    p.allow_locked_test_eval = locked
                    p.views = (_sh_obs.copy(), _sh_ids.copy(), _sh_masks.copy())
                    p._rewards = np.zeros(1, np.float32)
                    p._dones = np.zeros(1, np.uint8)
                    p.reset.return_value = p.views
                    p.step.return_value = (*p.views, p._rewards, p._dones)
                    return p
                mp_p0, mp_p1 = _make_fake_comp_pool(True), _make_fake_comp_pool(True)
                mp_locked = MultiScenarioPool([mp_p0, mp_p1])
                with self.assertRaisesRegex(ValueError, "held-out seeds >= 1_000_000"):
                    mp_locked.reset(seeds=np.array([1_500_000, 42], dtype=np.uint64))
                mp_p0.reset.assert_not_called()
                mp_p1.reset.assert_not_called()
                with self.assertRaisesRegex(ValueError, "held-out seeds >= 1_000_000"):
                    mp_locked.step(
                        np.zeros((2, 4), dtype=np.uint8),
                        next_seeds=np.array([1_500_000, 42], dtype=np.uint64),
                    )
                mp_p0.step.assert_not_called()
                mp_p1.step.assert_not_called()
                # Masking off lane 1 on reset() MUST allow lane 0 to reset cleanly!
                mp_locked.reset(
                    env_mask=np.array([1, 0], dtype=np.uint8),
                    seeds=np.array([1_500_000, 42], dtype=np.uint64),
                )
                mp_p0.reset.assert_called_once()
                mp_p1.reset.assert_called_once()

                # Telemetry directory writability & hard-link preflight: a telemetry path beneath a
                # regular file, inside `_LOCKED_EVAL_DIR`, inside a read-only directory, on a filesystem
                # lacking `os.link()` support, or containing a dangling symlink at the destination MUST
                # fail fast BEFORE reserving or consuming any locked shard!
                tel_blocker_file = td_path / "tel_blocker_file"
                tel_blocker_file.write_text("not a dir\n", encoding="utf-8")
                tel_nolink_dir = td_path / "tel_nolink_dir"
                tel_nolink_dir.mkdir()
                tel_dangling_dir = td_path / "tel_dangling_dir"
                tel_dangling_dir.mkdir()
                dangling_dest = tel_dangling_dir / f"ow_s1_spider_zero_hit-1000000{default_telemetry_suffix()}"
                dangling_ok = _try_symlink(dangling_dest, td_path / "nonexistent_dangling_target") is not None
                with patch("sim.native_train.eval._reserve_locked_report_paths") as mock_res_badtel, \
                     patch("sim.native_train.eval.load_checkpoint") as mock_load_badtel, \
                     patch("sim.native_train.eval.evaluate_policy") as mock_eval_badtel:
                    with self.assertRaises(OSError):
                        eval_main([
                            "--checkpoint", str(ckpt_cov), "--shard", "overworld", "--stage", "full",
                            "--episodes-per-scenario", "1", "--telemetry-dir", str(tel_blocker_file / "sub"), "--real-lua",
                            "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                        ])
                    with self.assertRaisesRegex(PermissionError, "reserved locked-evaluation directory"):
                        eval_main([
                            "--checkpoint", str(ckpt_cov), "--shard", "overworld", "--stage", "full",
                            "--episodes-per-scenario", "1", "--telemetry-dir", str(test_locked_dir / "tel"), "--real-lua",
                            "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                        ])
                    with patch("sim.native_train.eval.os.link", side_effect=OSError("hard links unsupported on exFAT")):
                        with self.assertRaisesRegex(OSError, "hard links unsupported"):
                            eval_main([
                                "--checkpoint", str(ckpt_cov), "--shard", "overworld", "--stage", "full",
                                "--episodes-per-scenario", "1", "--telemetry-dir", str(tel_nolink_dir), "--real-lua",
                                "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                            ])
                    if dangling_ok:
                        with self.assertRaisesRegex(FileExistsError, "Telemetry destination.*already exists"):
                            eval_main([
                                "--checkpoint", str(ckpt_cov), "--shard", "overworld",
                                "--episodes-per-scenario", "1", "--telemetry-dir", str(tel_dangling_dir), "--real-lua",
                                "--pool-options", json.dumps({
                                    "allow_locked_test_eval": True,
                                    "arena_bank_path": str(test_bin),
                                    "scenario_mix": ["ow_s1_spider_zero_hit"],
                                }),
                            ])
                    if hasattr(os, "geteuid") and os.geteuid() != 0:
                        ro_tel_dir = td_path / "readonly_tel_dir"
                        ro_tel_dir.mkdir()
                        ro_tel_dir.chmod(0o555)
                        try:
                            with self.assertRaises(PermissionError):
                                eval_main([
                                    "--checkpoint", str(ckpt_cov), "--shard", "overworld", "--stage", "full",
                                    "--episodes-per-scenario", "1", "--telemetry-dir", str(ro_tel_dir), "--real-lua",
                                    "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                                ])
                        finally:
                            ro_tel_dir.chmod(0o755)
                    mock_res_badtel.assert_not_called()
                    mock_load_badtel.assert_not_called()
                    mock_eval_badtel.assert_not_called()

                # Explicit `--out` destination preflight: an existing directory, a path under a
                # regular file, or an unwritable parent directory MUST fail fast BEFORE reserving
                # or consuming any locked shard!
                existing_out_dir = td_path / "existing_dir_as_out"
                existing_out_dir.mkdir()
                blocker_file = td_path / "not_a_dir_file"
                blocker_file.write_text("file\n", encoding="utf-8")
                with patch("sim.native_train.eval._try_claim_oneshot_markers") as mock_claim_badout, \
                     patch("sim.native_train.eval._reserve_explicit_inflight_paths") as mock_inf_badout, \
                     patch("sim.native_train.eval.load_checkpoint") as mock_load_badout, \
                     patch("sim.native_train.eval.evaluate_policy") as mock_eval_badout:
                    with self.assertRaises(IsADirectoryError):
                        eval_main([
                            "--checkpoint", str(ckpt_cov), "--shard", "overworld", "--stage", "full", "--real-lua",
                            "--out", str(existing_out_dir),
                            "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                        ])
                    with self.assertRaises(OSError):
                        eval_main([
                            "--checkpoint", str(ckpt_cov), "--shard", "overworld", "--stage", "full", "--real-lua",
                            "--out", str(blocker_file / "report.json"),
                            "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                        ])
                    if hasattr(os, "geteuid") and os.geteuid() != 0:
                        ro_dir = td_path / "readonly_out_dir"
                        ro_dir.mkdir()
                        ro_dir.chmod(0o555)
                        try:
                            with self.assertRaises(PermissionError):
                                eval_main([
                                    "--checkpoint", str(ckpt_cov), "--shard", "overworld", "--stage", "full", "--real-lua",
                                    "--out", str(ro_dir / "report.json"),
                                    "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                                ])
                        finally:
                            ro_dir.chmod(0o755)
                    mock_claim_badout.assert_not_called()
                    mock_inf_badout.assert_not_called()
                    mock_load_badout.assert_not_called()
                    mock_eval_badout.assert_not_called()

                # Fail closed when reserved placeholder ownership cannot be established: if the
                # placeholder disappears right after reservation (or a mock skips recording its fd id),
                # eval_main MUST roll back `.lock`/`.oneshot` reservations and fail before load_checkpoint!
                ckpt_noid = td_path / "ckpt_noid.pt"
                ckpt_noid.write_bytes(b"checkpoint-NOID-weights")
                noid_expected = _default_eval_out_path(
                    ckpt_noid, "overworld",
                    {"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}, True,
                )

                def reserve_then_vanish(path, eff_shard, ckpt_id, bank_id):
                    created = real_reserve(path, eff_shard, ckpt_id, bank_id)
                    eval_mod._RESERVED_PLACEHOLDER_IDS.pop(Path(path).resolve(), None)
                    Path(path).unlink(missing_ok=True)
                    return created

                with patch("sim.native_train.eval._reserve_locked_report_paths", side_effect=reserve_then_vanish), \
                     patch("sim.native_train.eval.load_checkpoint") as mock_load_noid, \
                     patch("sim.native_train.eval.evaluate_policy") as mock_eval_noid:
                    with self.assertRaises(FileNotFoundError):
                        eval_main([
                            "--checkpoint", str(ckpt_noid), "--shard", "overworld", "--stage", "full", "--real-lua",
                            "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                        ])
                    mock_load_noid.assert_not_called()
                    mock_eval_noid.assert_not_called()
                # Reservations rolled back cleanly so a real run for ckpt_noid is not wedged!
                self.assertFalse(noid_expected.exists())
                with patch("sim.native_train.eval.load_checkpoint", return_value=(object(), {"steps": 1})), \
                     patch("sim.native_train.eval.evaluate_policy", return_value=locked_rep), \
                     patch("builtins.print"):
                    eval_main([
                        "--checkpoint", str(ckpt_noid), "--shard", "overworld", "--stage", "full", "--real-lua",
                        "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                    ])
                self.assertTrue(noid_expected.exists())

                # Windows `_locked_eval_mutex` retry filter: transient lock contention (EDEADLK)
                # retries and succeeds, while permanent errors (EINVAL / lseek OSError) propagate
                # immediately without hanging!
                import errno as _errno
                from types import SimpleNamespace as _NS
                win_lock_dir = td_path / "win_lock_test"
                attempts_transient = {"n": 0}

                def _locking_transient(_fd, mode, _nbytes):
                    if mode == 1:
                        attempts_transient["n"] += 1
                        if attempts_transient["n"] == 1:
                            raise OSError(_errno.EDEADLK, "Resource deadlock avoided")

                fake_msvcrt_ok = _NS(LK_LOCK=1, LK_UNLCK=0, locking=_locking_transient)
                with patch.object(eval_mod, "fcntl", None), patch.object(eval_mod, "msvcrt", fake_msvcrt_ok):
                    with eval_mod._locked_eval_mutex(win_lock_dir, "win11111111", "bank11111111"):
                        pass
                self.assertEqual(attempts_transient["n"], 2, "transient Windows lock contention must retry once and succeed")

                attempts_perm = {"n": 0}

                def _locking_permanent(_fd, mode, _nbytes):
                    if mode == 1:
                        attempts_perm["n"] += 1
                        raise OSError(_errno.EINVAL, "byte-range locking unsupported")

                fake_msvcrt_bad = _NS(LK_LOCK=1, LK_UNLCK=0, locking=_locking_permanent)
                with patch.object(eval_mod, "fcntl", None), patch.object(eval_mod, "msvcrt", fake_msvcrt_bad):
                    with self.assertRaises(OSError):
                        with eval_mod._locked_eval_mutex(win_lock_dir, "win22222222", "bank22222222"):
                            pass
                self.assertEqual(attempts_perm["n"], 1, "permanent Windows locking error must fail immediately without retrying")

                # Tilde-prefixed `--telemetry-dir` and `--out` MUST expand once and pass the exact
                # expanded destinations to both preflight AND publication (never writing to literal `~/`).
                ckpt_tilde = td_path / "ckpt_tilde.pt"
                ckpt_tilde.write_bytes(b"checkpoint-TILDE-weights")
                seen_tel_dirs = []

                def _capture_tilde_eval(*_args, **kwargs):
                    seen_tel_dirs.append(kwargs.get("telemetry_dir"))
                    return locked_rep

                with patch.dict(os.environ, {"HOME": str(td_path)}), \
                     patch("sim.native_train.eval.load_checkpoint", return_value=(object(), {"steps": 1})), \
                     patch("sim.native_train.eval.evaluate_policy", side_effect=_capture_tilde_eval), \
                     patch("builtins.print"):
                    eval_main([
                        "--checkpoint", str(ckpt_tilde), "--shard", "overworld", "--stage", "full",
                        "--episodes-per-scenario", "1",
                        "--telemetry-dir", "~/tilde_tel_runs",
                        "--out", "~/tilde_report.json",
                        "--real-lua",
                        "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                    ])
                self.assertEqual(seen_tel_dirs, [td_path / "tilde_tel_runs"])
                self.assertTrue((td_path / "tilde_report.json").is_file())
                self.assertFalse((td_path / "~").exists(), "tilde destinations must never create a literal '~' directory")

                # Symlink inside `_LOCKED_EVAL_DIR` pointing outside MUST still be rejected with
                # PermissionError (since `write_report` calls `os.replace` on the symlink pathname inside
                # `_LOCKED_EVAL_DIR`!), and any final-component symlink for `--out` MUST be rejected
                # before reserving/consuming a locked shard!
                test_locked_dir.mkdir(parents=True, exist_ok=True)
                outside_target = td_path / "outside_symlink_target.json"
                locked_escape_link = _try_symlink(test_locked_dir / "escape_link.json", outside_target)
                outside_link = _try_symlink(td_path / "outside_report_link.json", outside_target)
                with patch("sim.native_train.eval._try_claim_oneshot_markers") as mock_claim_sym, \
                     patch("sim.native_train.eval.load_checkpoint") as mock_load_sym, \
                     patch("sim.native_train.eval.evaluate_policy") as mock_eval_sym:
                    if locked_escape_link is not None:
                        with self.assertRaisesRegex(PermissionError, "reserved locked-evaluation directory"):
                            eval_main([
                                "--checkpoint", str(ckpt_cov), "--shard", "overworld", "--stage", "full", "--real-lua",
                                "--out", str(locked_escape_link),
                                "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                            ])
                    if outside_link is not None:
                        with self.assertRaisesRegex(ValueError, "symlink"):
                            eval_main([
                                "--checkpoint", str(ckpt_cov), "--shard", "overworld", "--stage", "full", "--real-lua",
                                "--out", str(outside_link),
                                "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                            ])
                    mock_claim_sym.assert_not_called()
                    mock_load_sym.assert_not_called()
                    mock_eval_sym.assert_not_called()

                # Explicit `--out` colliding with any planned episode telemetry file MUST fail fast in
                # preflight BEFORE reserving or consuming any locked shard!
                collide_tel_dir = td_path / "collide_tel_runs"
                planned_tel_file = collide_tel_dir / f"ow_s1_spider_zero_hit-1000000{default_telemetry_suffix()}"
                with patch("sim.native_train.eval._try_claim_oneshot_markers") as mock_claim_col, \
                     patch("sim.native_train.eval.load_checkpoint") as mock_load_col, \
                     patch("sim.native_train.eval.evaluate_policy") as mock_eval_col:
                    with self.assertRaisesRegex(ValueError, "collides with planned episode telemetry"):
                        eval_main([
                            "--checkpoint", str(ckpt_cov), "--shard", "overworld",
                            "--episodes-per-scenario", "1",
                            "--telemetry-dir", str(collide_tel_dir),
                            "--out", str(planned_tel_file),
                            "--real-lua",
                            "--pool-options", json.dumps({
                                "allow_locked_test_eval": True,
                                "arena_bank_path": str(test_bin),
                                "scenario_mix": ["ow_s1_spider_zero_hit"],
                            }),
                        ])
                    mock_claim_col.assert_not_called()
                    mock_load_col.assert_not_called()
                    mock_eval_col.assert_not_called()

                # Post-write pathname identity verification: if another writer replaces the canonical
                # pathname AFTER `os.open` (during `os.write`), `write_report` MUST detect the inode
                # swap via `os.lstat` and raise FileExistsError instead of silently losing the report!
                from sim.native_train.eval import write_report as real_write_report
                midwrite_target = td_path / "midwrite_canonical.json"
                midwrite_target.write_text("", encoding="utf-8")
                mid_st = midwrite_target.stat()
                mid_id = (mid_st.st_dev, mid_st.st_ino)
                real_os_write = os.write
                swapped = {"done": False}

                def _swap_during_write(fd, data):
                    n = real_os_write(fd, data)
                    if not swapped["done"]:
                        swapped["done"] = True
                        real_write_report({"external_midwrite": True}, midwrite_target, overwrite=True)
                    return n

                with patch("sim.native_train.eval.os.write", side_effect=_swap_during_write):
                    with self.assertRaisesRegex(FileExistsError, "replaced by another writer during write"):
                        real_write_report(
                            {"ours": True},
                            midwrite_target,
                            overwrite=True,
                            expected_placeholder_id=mid_id,
                        )
                self.assertEqual(
                    json.loads(midwrite_target.read_text(encoding="utf-8")),
                    {"external_midwrite": True},
                )

                # Fail closed when `dst_validate_arena_bank` is missing from a stale `libdst_rl` binary!
                from sim.native_train import env as env_mod
                dummy_cfg = PoolConfig(1, SCENARIOS[1], 1_000_000, True, {"arena_bank_path": str(test_bin)})

                class _StaleLib:
                    pass

                with patch.object(env_mod.ct, "CDLL", return_value=_StaleLib()), \
                     patch.object(env_mod, "_bind"):
                    with self.assertRaisesRegex(RuntimeError, "requires dst_validate_arena_bank"):
                        env_mod.validate_arena_bank_native(dummy_cfg)

                # Concurrent default reservation + explicit `--out` completion + default failure/rollback
                # MUST preserve the explicit run's durable `.done` marker so a subsequent default run
                # still fails with FileExistsError!
                conc_dir = td_path / "conc_locks"
                conc_out = conc_dir / "overworld_conc11111111_bank22222222.json"
                default_res = eval_mod._reserve_locked_report_paths(conc_out, "overworld", "conc11111111", "bank22222222")
                eval_mod._record_locked_shard_locks(conc_out, "overworld", "conc11111111", "bank22222222")
                for path in reversed(default_res):
                    path.unlink(missing_ok=True)
                with self.assertRaises(FileExistsError):
                    eval_mod._reserve_locked_report_paths(conc_out, "overworld", "conc11111111", "bank22222222")
                with self.assertRaises(FileExistsError):
                    eval_mod._reserve_locked_report_paths(
                        conc_dir / "all_conc11111111_bank22222222.json", "all", "conc11111111", "bank22222222"
                    )

                with patch("sim.native_train.eval.load_checkpoint", return_value=(object(), {"steps": 1})), \
                     patch("sim.native_train.eval.evaluate_policy", return_value=locked_rep), \
                     patch("sim.native_train.eval.write_report") as mock_write, \
                     patch("builtins.print"):
                    eval_main([
                        "--checkpoint", str(ckpt_b), "--shard", "caves", "--stage", "full", "--real-lua",
                        "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(test_bin)}),
                    ])
                    self.assertEqual(mock_write.call_args.args[1], cv_expected)
                    self.assertNotEqual(ow_expected, cv_expected)

                    # With allow_locked_test_eval=True but train.bin (not a locked bank), default --out stays validation.json!
                    eval_main([
                        "--checkpoint", str(ckpt_a), "--stage", "full", "--real-lua",
                        "--pool-options", json.dumps({"allow_locked_test_eval": True, "arena_bank_path": str(train_bin)}),
                    ])
                    self.assertEqual(mock_write.call_args.args[1], Path(".local/native_train/validation.json"))

                    eval_main(["--checkpoint", str(ckpt_a)])
                    self.assertEqual(mock_write.call_args.args[1], Path(".local/native_train/validation.json"))
              finally:
                os.chdir(orig_cwd)

            # Direct write_report(overwrite=False) refuses to clobber existing locked test evidence!
            from sim.native_train.eval import write_report
            existing_locked = td_path / "existing_locked.json"
            write_report(locked_rep, existing_locked, overwrite=False)
            with self.assertRaises(FileExistsError):
                write_report(locked_rep, existing_locked, overwrite=False)


if __name__ == "__main__":
    unittest.main()
