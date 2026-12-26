"""Comprehensive test suite for `sim/combat_train/` (`combat_v1`).

Covers:
1. `CombatActorCritic` forward/backward, GRU reset equivalence, strict `-1e9` masking, checkpoints
2. Strict permutation equivariance of pointer `ATTACK(slot_k)` logits & invariance of ego heads
3. Real inference latency benchmarks (`< 2 ms` on RTX 3070 CUDA, `< 4 ms` on CPU)
4. `CombatFrameObsTracker` exact `combat_v1` (`OBS_DIM=840`) parity:
   - `frankenpig` Pan Flute immunity vs susceptible `werepig`/`bishop`/`monkey_nightmare`
   - `blue_cap_cooked` excluded from HP heals
   - Monotonic `UNIFIED_ANIM` timers (`atk2_pre->atk2_loop`, `stun_loop<->stun_hit`, `unhide`->`RECOVERY`)
   - `bishop_targeting_fx` / `bishop_charge2_fx`, client-derived `ROOK_CHARGE_LANE`, burning `slurtle`
   - `slurper` `DETACH_HEAD` + helmet block, `icehound` cold chill, `proj > 0` 16-ray clearance
   - `build_pre`/`build_loop` mid-craft busy masking, `EVADE_AND_ESCAPE` / `DEFEND_ONLY` masks, zero hidden state
5. `ppo.py` FastStack BF16/GPU-GAE/BPTT + CurriculumScheduler + anti-reward-hacking guards + `--resume`
6. `eval.py` & `behavior_runner.py` 4-Table rendering, buried/spammed verb alarms
7. `serve.py` loopback HTTP server (`GET /health`, `POST /reset`, `POST /act`, `403` Origin/Host security,
   pointer `target_id` resolution, out-of-order frame handling, encounter handoff hysteresis)
8. `env.py` SHA lock enforcement, `DSTCA001` arena bank SHA-256 verification, & optional DLL smoke test
"""

from __future__ import annotations

import http.client
import json
import math
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import torch

from sim.combat_train import (
    ANIM_ATTACK_ACTIVE,
    ANIM_BURROW_OR_TELEPORT,
    ANIM_HIT_FLINCH,
    ANIM_MOVE,
    ANIM_RECOVERY,
    ANIM_SHELL_HIDE,
    ANIM_WINDUP,
    ATTACK_SLOT_OFFSET,
    EXPECTED_ARENA_BANK_SHA256,
    EXPECTED_ENGINE_FINGERPRINT,
    EXPECTED_OBS_SCHEMA_HASH,
    GOAL_DEFEND_ONLY,
    GOAL_ENGAGE_TARGET,
    GOAL_EVADE_AND_ESCAPE,
    GOAL_OFFSET,
    HAZARD_FEAT_DIM,
    HAZARD_OFFSET,
    HAZ_BISHOP_BLAST_FX,
    HAZ_BISHOP_TARGET_FX,
    HAZ_DESTRUCTIBLE_OBSTACLE,
    HAZ_DROPPED_GEAR,
    HAZ_FALLING_DEBRIS,
    HAZ_HOUNDFIRE_OR_FIRE,
    HAZ_PERMANENT_BARRIER,
    HAZ_ROOK_CHARGE_LANE,
    HAZ_SPIDERWEB_ZONE,
    HAZ_WATER_OR_POND,
    MAX_HAZARDS,
    MAX_MOBS,
    MOB_FEAT_DIM,
    MOB_OFFSET,
    MOVE_ACTIONS,
    NUM_HAZARD_KINDS,
    NUM_SPECIES,
    NUM_UNIFIED_ANIMS,
    OBS_DIM,
    RAY_OFFSET,
    SELF_OFFSET,
    SPECIES_NAME_TO_ID,
    UTILITY_VERBS,
    V_CRAFT_TORCH,
    V_DETACH_HEAD,
    V_DROP_LANTERN,
    V_EAT_HEAL_MEAT,
    V_EAT_HEAL_QUICK,
    V_EQUIP_ARMORWOOD,
    V_EQUIP_FOOTBALLHAT,
    V_NONE,
    V_PICKUP_GROUND_GEAR,
    V_PICKUP_LANTERN,
    V_PLAY_PANFLUTE,
    V_TOSS_TORCH,
    VERB_ACTIONS,
    attack_slot_verb,
)
from sim.combat_train.behavior_runner import format_behavior_runner_report, run_behavior_runner
from sim.combat_train.dataset import (
    CombatFrameObsTracker,
    compute_rays_16,
    count_heal_items,
    detect_species_id,
    is_panflute_susceptible,
    map_unified_anim,
)
from sim.combat_train.env import (
    CAbiDims,
    CStepInfo,
    CombatSimConfig,
    CombatVecEnv,
    _validate_combat_lib,
    default_arena_bank_path,
    default_combat_lib_path,
    load_arena_bank_bytes,
)
from sim.combat_train.model import (
    CUDAGraphInferenceRunner,
    CUDAGraphRolloutRunner,
    CombatActorCritic,
    compute_move_causal_mask,
    configure_torch_fast,
    fast_masked_eval,
    fast_masked_sample,
    load_checkpoint,
    load_checkpoint_with_training_state,
    make_adam_fast,
    make_autocast,
    masked_logits,
    save_checkpoint,
)
from sim.combat_train.ppo import (
    CAVE_LIGHT_CYCLE_VERBS,
    STAGE2_UNBURY_VERBS,
    CombatRewardConfig,
    CurriculumScheduler,
    compute_combat_shaping,
    compute_gae_gpu,
    enforce_survival_verb_bias_floor,
    train_ppo,
    unbury_utility_verbs,
)
from sim.combat_train.serve import (
    CombatLivePolicyEngine,
    create_combat_http_server,
    move_dir_to_vec,
)


def _make_synthetic_obs(batch_size: int = 2, seed: int = 7) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    obs = np.zeros((batch_size, OBS_DIM), dtype=np.float32)
    # Self + goal
    obs[:, :72] = rng.uniform(-0.5, 0.5, size=(batch_size, 72)).astype(np.float32)
    obs[:, 0] = 0.95  # hp
    obs[:, 60] = 1.0  # ENGAGE_TARGET
    # Populate 6 valid mobs in slots 0..5
    for b in range(batch_size):
        for k in range(6):
            off = MOB_OFFSET + k * MOB_FEAT_DIM
            obs[b, off + 0] = 1.0
            obs[b, off + 1] = float(rng.integers(0, NUM_SPECIES))
            obs[b, off + 2 : off + 16] = rng.uniform(-0.8, 0.8, size=(14,)).astype(np.float32)
            anim_id = int(rng.integers(0, NUM_UNIFIED_ANIMS))
            obs[b, off + 16 + anim_id] = 1.0
            obs[b, off + 26 : off + 32] = rng.uniform(0.0, 1.0, size=(6,)).astype(np.float32)
        # Populate 4 valid hazards in slots 0..3
        for k in range(4):
            off = HAZARD_OFFSET + k * HAZARD_FEAT_DIM
            obs[b, off + 0] = 1.0
            obs[b, off + 1] = float(rng.integers(0, NUM_HAZARD_KINDS))
            obs[b, off + 2 : off + 15] = rng.uniform(-0.8, 0.8, size=(13,)).astype(np.float32)
    # Rays
    obs[:, RAY_OFFSET:] = rng.uniform(0.0, 1.0, size=(batch_size, 64)).astype(np.float32)
    return torch.from_numpy(obs)


class _MockCombatVecEnv:
    """Fast deterministic mock environment matching `CombatVecEnv` interface for PPO/eval tests."""

    def __init__(self, cfg: CombatSimConfig, num_envs: int, max_ep_steps: int = 20) -> None:
        self.config = cfg
        self.num_envs = num_envs
        self.max_ep_steps = max_ep_steps
        self._step_counts = np.zeros((num_envs,), dtype=np.int32)
        self._rng = np.random.default_rng(999)
        self._seeds = np.arange(num_envs, dtype=np.uint64)

    def __enter__(self) -> "_MockCombatVecEnv":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def set_config(self, cfg: CombatSimConfig) -> None:
        self.config = cfg

    def baseline_act(self) -> tuple[np.ndarray, np.ndarray]:
        moves = np.full((self.num_envs,), 3, dtype=np.uint8)
        verbs = np.where(self._step_counts % 2 == 0, ATTACK_SLOT_OFFSET, 0).astype(np.uint8)
        return moves, verbs

    def _make_state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        obs = _make_synthetic_obs(self.num_envs, seed=int(self._rng.integers(0, 10000))).numpy()
        mm = np.ones((self.num_envs, MOVE_ACTIONS), dtype=np.uint8)
        vm = np.zeros((self.num_envs, VERB_ACTIONS), dtype=np.uint8)
        vm[:, 0] = 1
        vm[:, 1] = 1
        vm[:, 6] = 1
        vm[:, ATTACK_SLOT_OFFSET : ATTACK_SLOT_OFFSET + 6] = 1
        return obs, mm, vm

    def reset(self, seeds) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self._seeds = np.asarray(seeds, dtype=np.uint64)
        self._step_counts.fill(0)
        self._rng = np.random.default_rng(int(self._seeds[0]) + 17)
        return self._make_state()

    def step(self, moves, verbs, collect_infos: bool = True):
        self._step_counts += 1
        rew = np.where(np.asarray(verbs) >= ATTACK_SLOT_OFFSET, 0.25, -0.01).astype(np.float32)
        dones = (self._step_counts >= self.max_ep_steps).astype(np.uint8)
        infos: list[dict[str, Any]] = []
        if collect_infos and np.any(dones):
            for i in np.nonzero(dones)[0]:
                idx = int(i)
                won = (int(self._seeds[idx]) + idx) % 5 != 0
                infos.append(
                    {
                        "env_idx": idx,
                        "won": bool(won),
                        "died": bool(not won),
                        "escaped": False,
                        "timed_out": False,
                        "hits_taken": 0 if won else 3,
                        "hits_landed": 8 if won else 2,
                        "kills": 1 if won else 0,
                        "mobs_remaining": 0 if won else 1,
                        "hp_end": 145.0 if won else 0.0,
                        "dmg_taken": 0.0 if won else 150.0,
                        "armor_lost": 12.0,
                        "steps": int(self._step_counts[idx]),
                        "scenario_id": idx % 4,
                        "species_id": idx % 6,
                        "arena_id": 100 + idx,
                        "illegal_action_attempts": 0,
                        "flags": 0,
                    }
                )
        if self.config.auto_reset:
            self._step_counts = np.where(dones != 0, 0, self._step_counts)
        obs, mm, vm = self._make_state()
        return obs, mm, vm, rew, dones, infos


class TestCombatModel(unittest.TestCase):
    def test_forward_backward_shapes_and_all_grads(self) -> None:
        torch.manual_seed(0)
        for hidden_dim in (256, 384):
            model = CombatActorCritic(hidden_dim=hidden_dim, use_gru=True)
            obs = _make_synthetic_obs(batch_size=4, seed=11)
            m_log, v_log, val, h1 = model.forward_step(obs)
            self.assertEqual(m_log.shape, (4, MOVE_ACTIONS))
            self.assertEqual(v_log.shape, (4, VERB_ACTIONS))
            self.assertEqual(val.shape, (4,))
            self.assertIsNotNone(h1)
            assert h1 is not None
            self.assertEqual(h1.shape, (1, 4, hidden_dim))

            loss = m_log.sum() + v_log.sum() + val.sum()
            loss.backward()
            for name, param in model.named_parameters():
                self.assertIsNotNone(param.grad, f"Missing gradient on {name}")
                self.assertTrue(torch.all(torch.isfinite(param.grad)), f"Non-finite grad on {name}")

    def test_gru_sequence_reset_equivalence(self) -> None:
        torch.manual_seed(1)
        model = CombatActorCritic(hidden_dim=256, use_gru=True).eval()
        T, B = 8, 3
        obs_seq = torch.stack([_make_synthetic_obs(B, seed=20 + t) for t in range(T)], dim=0)
        prev_dones = torch.zeros((T, B), dtype=torch.float32)
        prev_dones[3, 1] = 1.0
        prev_dones[6, 0] = 1.0
        prev_dones[6, 2] = 1.0

        with torch.no_grad():
            m_seq, v_seq, val_seq, h_seq = model.forward_sequence(obs_seq, prev_dones)
            h = model.init_hidden(B, obs_seq.device)
            assert h is not None
            m_steps, v_steps, val_steps = [], [], []
            for t in range(T):
                h = h * (1.0 - prev_dones[t]).view(1, B, 1)
                ms, vs, vals, h = model.forward_step(obs_seq[t], h)
                m_steps.append(ms)
                v_steps.append(vs)
                val_steps.append(vals)
            self.assertTrue(torch.allclose(m_seq, torch.stack(m_steps, dim=0), atol=1e-5))
            self.assertTrue(torch.allclose(v_seq, torch.stack(v_steps, dim=0), atol=1e-5))
            self.assertTrue(torch.allclose(val_seq, torch.stack(val_steps, dim=0), atol=1e-5))
            self.assertTrue(torch.allclose(h_seq, h, atol=1e-5))

    def test_pointer_permutation_equivariance_and_invariance(self) -> None:
        torch.manual_seed(42)
        model = CombatActorCritic(hidden_dim=256, use_gru=True).eval()
        obs = _make_synthetic_obs(batch_size=3, seed=77)

        # Permute all 16 mob slots AND all 12 hazard slots arbitrarily!
        mob_perm = [14, 2, 11, 0, 7, 4, 15, 1, 9, 3, 12, 5, 13, 6, 8, 10]
        haz_perm = [9, 0, 11, 3, 5, 1, 7, 2, 10, 4, 8, 6]

        obs_perm = obs.clone()
        mobs_orig = obs[:, MOB_OFFSET : MOB_OFFSET + MAX_MOBS * MOB_FEAT_DIM].view(3, MAX_MOBS, MOB_FEAT_DIM)
        mobs_shuffled = torch.zeros_like(mobs_orig)
        for old_k, new_k in enumerate(mob_perm):
            mobs_shuffled[:, new_k, :] = mobs_orig[:, old_k, :]
        obs_perm[:, MOB_OFFSET : MOB_OFFSET + MAX_MOBS * MOB_FEAT_DIM] = mobs_shuffled.reshape(3, -1)

        haz_orig = obs[:, HAZARD_OFFSET : HAZARD_OFFSET + MAX_HAZARDS * HAZARD_FEAT_DIM].view(
            3, MAX_HAZARDS, HAZARD_FEAT_DIM
        )
        haz_shuffled = torch.zeros_like(haz_orig)
        for old_k, new_k in enumerate(haz_perm):
            haz_shuffled[:, new_k, :] = haz_orig[:, old_k, :]
        obs_perm[:, HAZARD_OFFSET : HAZARD_OFFSET + MAX_HAZARDS * HAZARD_FEAT_DIM] = haz_shuffled.reshape(3, -1)

        with torch.no_grad():
            m1, v1, val1, _ = model.forward_step(obs)
            m2, v2, val2, _ = model.forward_step(obs_perm)

        # Move head, utility verbs [0..24], and value must be strictly permutation-invariant
        self.assertLess(float((m1 - m2).abs().max().item()), 1e-4)
        self.assertLess(float((v1[:, :UTILITY_VERBS] - v2[:, :UTILITY_VERBS]).abs().max().item()), 1e-4)
        self.assertLess(float((val1 - val2).abs().max().item()), 1e-4)

        # Pointer ATTACK(slot_k) logits [24..39] must be strictly permutation-equivariant for valid mobs
        ptr1 = v1[:, ATTACK_SLOT_OFFSET:]
        ptr2 = v2[:, ATTACK_SLOT_OFFSET:]
        for old_k in range(6):
            new_k = mob_perm[old_k]
            diff = float((ptr1[:, old_k] - ptr2[:, new_k]).abs().max().item())
            self.assertLess(
                diff,
                1e-4,
                f"Pointer equivariance violated for slot {old_k} -> {new_k}: max_diff={diff}",
            )

    def test_strict_masking_and_zero_nan_terminal(self) -> None:
        logits = torch.randn(16, VERB_ACTIONS)
        mask = torch.zeros(16, VERB_ACTIONS, dtype=torch.uint8)
        mask[:, 0] = 1
        mask[:, 24] = 1
        for _ in range(50):
            act, lp = fast_masked_sample(logits, mask, deterministic=False)
            self.assertTrue(torch.all((act == 0) | (act == 24)))
            self.assertTrue(torch.all(torch.isfinite(lp)))

        # All-zero dead terminal mask must never produce NaNs
        dead_mask = torch.zeros(4, VERB_ACTIONS, dtype=torch.uint8)
        act_d, lp_d = fast_masked_sample(logits[:4], dead_mask, deterministic=True)
        _, ent_d, _ = fast_masked_eval(logits[:4], act_d, dead_mask)
        self.assertTrue(torch.all(act_d == 0))
        self.assertTrue(torch.all(torch.isfinite(lp_d)))
        self.assertTrue(torch.all(torch.isfinite(ent_d)))
        # Strict -1e9 value on masked entries
        ml = masked_logits(logits[:2], mask[:2])
        self.assertEqual(float(ml[0, 5].item()), -1e9)

    def test_checkpoint_save_load_and_sha_lock(self) -> None:
        model = CombatActorCritic(hidden_dim=256, use_gru=True).eval()
        obs = _make_synthetic_obs(2, seed=5)
        with torch.no_grad():
            m0, v0, val0, _ = model.forward_step(obs)

        with tempfile.TemporaryDirectory() as td:
            ckpt_p = Path(td) / "test.pt"
            save_checkpoint(ckpt_p, model, metadata={"stage": 1}, training_state={"update": 3})
            loaded, meta, ts = load_checkpoint_with_training_state(ckpt_p, device="cpu", require_full=True)
            self.assertEqual(meta["stage"], 1)
            self.assertEqual(ts["update"], 3)
            with torch.no_grad():
                m1, v1, val1, _ = loaded.forward_step(obs)
            self.assertTrue(torch.allclose(m0, m1, atol=1e-6))
            self.assertTrue(torch.allclose(v0, v1, atol=1e-6))
            self.assertTrue(torch.allclose(val0, val1, atol=1e-6))

            # Mismatched schema hash or engine fingerprint MUST fail fast!
            with self.assertRaises(RuntimeError):
                load_checkpoint(ckpt_p, expected_obs_schema_hash=EXPECTED_OBS_SCHEMA_HASH ^ 1)
            with self.assertRaises(RuntimeError):
                load_checkpoint(ckpt_p, expected_engine_fingerprint=EXPECTED_ENGINE_FINGERPRINT ^ 1)

    def test_inference_latency_cpu_and_cuda(self) -> None:
        # CPU single-step latency (< 4.0 ms target; 1-thread avoids OpenMP barrier overhead on B=1)
        prev_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            model_cpu = CombatActorCritic(hidden_dim=256, use_gru=True).eval()
            obs_cpu = _make_synthetic_obs(1, seed=101)
            mm_cpu = torch.ones((1, MOVE_ACTIONS), dtype=torch.uint8)
            vm_cpu = torch.ones((1, VERB_ACTIONS), dtype=torch.uint8)
            h_cpu = model_cpu.init_hidden(1, torch.device("cpu"))
            for _ in range(15):
                _, _, h_cpu, _, _ = model_cpu.act_inference(obs_cpu, mm_cpu, vm_cpu, h_cpu)
            times_cpu = []
            for _ in range(60):
                t0 = time.perf_counter()
                _, _, h_cpu, _, _ = model_cpu.act_inference(obs_cpu, mm_cpu, vm_cpu, h_cpu)
                times_cpu.append((time.perf_counter() - t0) * 1000.0)
            cpu_med = float(np.median(times_cpu))
            self.assertLess(cpu_med, 4.0, f"CPU median inference latency {cpu_med:.3f} ms >= 4.0 ms")
        finally:
            torch.set_num_threads(prev_threads)

        # CUDA single-step latency on RTX 3070 (< 2.0 ms target via CUDAGraphInferenceRunner)
        if torch.cuda.is_available():
            dev = torch.device("cuda")
            configure_torch_fast(dev)
            model_gpu = CombatActorCritic(hidden_dim=256, use_gru=True).to(dev).eval()
            obs_gpu = obs_cpu.to(dev)
            mm_gpu = mm_cpu.to(dev)
            vm_gpu = vm_cpu.to(dev)
            h_gpu = model_gpu.init_hidden(1, dev)

            # Verify exact parity between CUDAGraphInferenceRunner and eager act_inference
            runner = CUDAGraphInferenceRunner(model_gpu, batch_size=1, deterministic=True)
            em, ev, eh, evl, eval_v = model_gpu.act_inference(obs_gpu, mm_gpu, vm_gpu, h_gpu, deterministic=True)
            gm, gv, gh, gvl, gval_v = runner.step(obs_gpu, mm_gpu, vm_gpu, h_gpu)
            self.assertEqual(int(em.item()), int(gm.item()))
            self.assertEqual(int(ev.item()), int(gv.item()))
            self.assertTrue(torch.allclose(evl, gvl, atol=1e-4))
            self.assertTrue(torch.allclose(eval_v, gval_v, atol=1e-4))
            assert eh is not None and gh is not None
            self.assertTrue(torch.allclose(eh, gh, atol=1e-4))

            for _ in range(30):
                _, _, h_gpu, _, _ = runner.step(obs_gpu, mm_gpu, vm_gpu, h_gpu)
            torch.cuda.synchronize()
            times_gpu = []
            for _ in range(200):
                t0 = time.perf_counter()
                _, _, h_gpu, _, _ = runner.step(obs_gpu, mm_gpu, vm_gpu, h_gpu)
                torch.cuda.synchronize()
                times_gpu.append((time.perf_counter() - t0) * 1000.0)
            gpu_med = float(np.median(times_gpu))
            self.assertLess(gpu_med, 2.0, f"CUDA median inference latency {gpu_med:.3f} ms >= 2.0 ms")

    def test_cudagraph_rollout_pointer_stability_across_eval_and_opt(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        dev = torch.device("cuda")
        use_bf16 = configure_torch_fast(dev)
        m = CombatActorCritic(hidden_dim=256, use_gru=True).to(dev)
        opt = make_adam_fast(m.parameters(), lr=1e-2, device=dev)
        rg = CUDAGraphRolloutRunner(m, num_envs=8, use_bf16=use_bf16)

        obs = _make_synthetic_obs(8, seed=13).to(dev)
        mm = torch.ones((8, MOVE_ACTIONS), dtype=torch.uint8, device=dev)
        vm = torch.ones((8, VERB_ACTIONS), dtype=torch.uint8, device=dev)
        h = m.init_hidden(8, dev)

        # Force GRU flat-weight pointer relocation via `.to(dev)` + optimizer step
        m.to(dev)
        self.assertTrue(rg.ensure_valid())
        m.train()
        with make_autocast(dev, use_bf16):
            nlp, _, _, nv, _, _ = m.evaluate_sequences(
                obs.unsqueeze(0),
                torch.zeros((1, 8), device=dev),
                mm.unsqueeze(0),
                vm.unsqueeze(0),
                torch.zeros((1, 8), dtype=torch.long, device=dev),
                torch.zeros((1, 8), dtype=torch.long, device=dev),
                h,
            )
            loss = -nlp.mean() + nv.pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        # Replaying rollout graph MUST match evaluate_sequences bit-for-bit after opt.step!
        m.eval()
        rg.ensure_valid()
        ma, va, lp_g, _, _ = rg.step(obs, mm, vm, h)
        with torch.no_grad(), make_autocast(dev, use_bf16):
            lp_e, _, _, _, _, _ = m.evaluate_sequences(
                obs.unsqueeze(0),
                torch.zeros((1, 8), device=dev),
                mm.unsqueeze(0),
                vm.unsqueeze(0),
                ma.unsqueeze(0),
                va.unsqueeze(0),
                h,
            )
        self.assertLess(float((lp_g - lp_e[0]).abs().max().item()), 1e-3)


class TestCombatFrameObsTracker(unittest.TestCase):
    def _base_frame(self, **overrides) -> dict[str, Any]:
        fr: dict[str, Any] = {
            "session": "sess-1",
            "sim_t": 10.0,
            "lc": "in_game",
            "world": {"shard": "surface", "phase": "day", "full_moon": False},
            "goal": {
                "mode": "engage_target",
                "target_ids": [],
                "heal_allowed": True,
                "allow_panflute": True,
                "allow_incombat_craft": True,
                "preserve_backpack": True,
            },
            "p": {
                "x": 0.0,
                "z": 0.0,
                "rot": 0.0,
                "hp": 100.0,
                "hun": 120.0,
                "san": 150.0,
                "mv": False,
                "busy": False,
                "atk": False,
                "lit": True,
                "lval": 1.0,
                "hands": "spear",
                "hands_pct": 0.9,
                "head": "footballhat",
                "head_pct": 0.8,
                "inv": {
                    "free_slots": 6,
                    "has_spear": True,
                    "has_axe": True,
                    "panflute_uses": 5,
                    "spare_hats": 1,
                },
            },
            "mobs": [],
            "hazards": [],
            "rpcs": [],
        }
        fr.update(overrides)
        return fr

    def test_frankenpig_panflute_immunity_and_susceptible_contrast(self) -> None:
        # Frankenpig (pigman + monster tag, even with sleeper=True!) MUST mask PLAY_PANFLUTE to 0!
        tracker = CombatFrameObsTracker()
        fr = self._base_frame(
            mobs=[
                {
                    "id": "1001",
                    "prefab": "pigman",
                    "monster": True,
                    "sleeper": True,
                    "x": 4.0,
                    "z": 0.0,
                    "hostile": True,
                    "targeting": True,
                    "can_see": True,
                }
            ]
        )
        res = tracker.extract_frame(fr)
        self.assertEqual(res.slot_species[0], SPECIES_NAME_TO_ID["frankenpig"])
        self.assertFalse(is_panflute_susceptible(SPECIES_NAME_TO_ID["frankenpig"]))
        self.assertEqual(int(res.verb_mask[V_PLAY_PANFLUTE]), 0)

        # Ordinary werepig (pigman + werepig tag) IS susceptible -> PLAY_PANFLUTE = 1
        fr_were = self._base_frame(
            sim_t=10.1,
            mobs=[
                {
                    "id": "1002",
                    "prefab": "pigman",
                    "werepig": True,
                    "x": 4.0,
                    "z": 0.0,
                    "hostile": True,
                    "can_see": True,
                }
            ],
        )
        res_were = tracker.extract_frame(fr_were)
        self.assertEqual(res_were.slot_species[0], SPECIES_NAME_TO_ID["werepig"])
        self.assertEqual(int(res_were.verb_mask[V_PLAY_PANFLUTE]), 1)

        # Shadow, worm, slurtle are all immune -> PLAY_PANFLUTE = 0
        for imm_pref in ("worm", "slurtle", "snurtle", "terrorbeak", "ruinsnightmare"):
            fr_imm = self._base_frame(
                sim_t=10.2,
                mobs=[{"id": "2001", "prefab": imm_pref, "x": 5.0, "z": 0.0, "hostile": True, "can_see": True}],
            )
            res_imm = tracker.extract_frame(fr_imm)
            self.assertEqual(int(res_imm.verb_mask[V_PLAY_PANFLUTE]), 0, f"{imm_pref} must be Pan Flute immune")

        # Nightmare monkey IS susceptible -> PLAY_PANFLUTE = 1
        fr_mk = self._base_frame(
            sim_t=10.3,
            mobs=[{"id": "2002", "prefab": "monkey", "nightmare": True, "x": 5.0, "z": 0.0, "hostile": True}],
        )
        res_mk = tracker.extract_frame(fr_mk)
        self.assertEqual(res_mk.slot_species[0], SPECIES_NAME_TO_ID["monkey_nightmare"])
        self.assertEqual(int(res_mk.verb_mask[V_PLAY_PANFLUTE]), 1)

    def test_blue_cap_cooked_strictly_excluded_from_heals(self) -> None:
        q, s = count_heal_items({"blue_cap_cooked": 10})
        self.assertEqual((q, s), (0, 0))
        q2, s2 = count_heal_items(
            [
                {"prefab": "blue_cap_cooked", "count": 5, "fresh": 0.9},
                {"prefab": "blue_cap", "count": 2, "fresh": 0.8},
                {"prefab": "trailmix", "count": 1, "fresh": 0.1},  # spoiled (< 0.2) excluded!
                {"prefab": "perogies", "count": 3, "fresh": 0.7},
            ]
        )
        self.assertEqual((q2, s2), (2, 3))

        tracker = CombatFrameObsTracker()
        fr = self._base_frame()
        fr["p"]["inv"]["items"] = [{"prefab": "blue_cap_cooked", "count": 8, "fresh": 1.0}]
        res = tracker.extract_frame(fr)
        self.assertEqual(float(res.obs[SELF_OFFSET + 45]), 0.0)
        self.assertEqual(int(res.verb_mask[V_EAT_HEAL_QUICK]), 0)
        self.assertEqual(int(res.verb_mask[V_EAT_HEAL_MEAT]), 0)

        fr["p"]["inv"]["items"].append({"prefab": "perogies", "count": 2, "fresh": 0.9})
        res2 = tracker.extract_frame(fr)
        self.assertEqual(int(res2.verb_mask[V_EAT_HEAL_MEAT]), 1)
        self.assertEqual(float(res2.obs[SELF_OFFSET + 58]), 1.0)  # carrying_meat = 1 for perogies!

    def test_monotonic_unified_anim_timers_and_tag_priority(self) -> None:
        # Tag priority: invisible worm walking underground -> BURROW_OR_TELEPORT (not MOVE!)
        self.assertEqual(
            map_unified_anim("walk_loop", SPECIES_NAME_TO_ID["worm"], {"invisible": True}),
            ANIM_BURROW_OR_TELEPORT,
        )
        # unhide / emerge -> RECOVERY (0% DR), NOT SHELL_HIDE!
        self.assertEqual(
            map_unified_anim("emerge", SPECIES_NAME_TO_ID["slurtle"], {"hiding": True}),
            ANIM_RECOVERY,
        )
        self.assertEqual(
            map_unified_anim("hide_loop", SPECIES_NAME_TO_ID["slurtle"], {"shell": True}),
            ANIM_SHELL_HIDE,
        )

        # Monotonic state_elapsed across atk2_pre -> atk2_loop, reset on atk2_pst (RECOVERY)
        tracker = CombatFrameObsTracker()
        m_base = {"id": "77", "prefab": "bishop_nightmare", "x": 6.0, "z": 0.0, "hostile": True, "can_see": True}
        r1 = tracker.extract_frame(self._base_frame(sim_t=1.0, mobs=[{**m_base, "anim": "atk2_pre"}]))
        r2 = tracker.extract_frame(self._base_frame(sim_t=1.3, mobs=[{**m_base, "anim": "atk2_loop"}]))
        r3 = tracker.extract_frame(self._base_frame(sim_t=1.8, mobs=[{**m_base, "anim": "atk2_loop"}]))
        r4 = tracker.extract_frame(self._base_frame(sim_t=2.0, mobs=[{**m_base, "anim": "atk2_pst"}]))

        self.assertEqual(float(r1.obs[MOB_OFFSET + 16 + ANIM_WINDUP]), 1.0)
        self.assertEqual(float(r2.obs[MOB_OFFSET + 16 + ANIM_WINDUP]), 1.0)
        self.assertAlmostEqual(float(r1.obs[MOB_OFFSET + 26]), 0.0, places=5)
        self.assertAlmostEqual(float(r2.obs[MOB_OFFSET + 26]), 0.3 / 4.0, places=5)
        self.assertAlmostEqual(float(r3.obs[MOB_OFFSET + 26]), 0.8 / 4.0, places=5)
        # Transitioning to RECOVERY resets timer to 0
        self.assertEqual(float(r4.obs[MOB_OFFSET + 16 + ANIM_RECOVERY]), 1.0)
        self.assertAlmostEqual(float(r4.obs[MOB_OFFSET + 26]), 0.0, places=5)

    def test_bishop_fx_rook_lane_burning_slurtle_and_slurper_detach(self) -> None:
        tracker = CombatFrameObsTracker()
        fr = self._base_frame(
            mobs=[
                {
                    "id": "r1",
                    "prefab": "rook_nightmare",
                    "x": 10.0,
                    "z": 0.0,
                    "rot": 180.0,
                    "anim": "paw_loop",
                    "hostile": True,
                },
                {
                    "id": "s1",
                    "prefab": "slurtle",
                    "x": -4.0,
                    "z": 0.0,
                    "burning": True,
                    "hostile": True,
                },
            ],
            hazards=[
                {"id": "fx1", "prefab": "bishop_targeting_fx", "x": 1.0, "z": 0.0, "r": 2.5},
                {"id": "fx2", "prefab": "bishop_charge2_fx", "x": 2.0, "z": 0.0, "r": 2.5},
            ],
        )
        fr["p"]["head_slurper"] = True
        fr["p"]["head"] = "slurper"
        fr["p"]["head_pct"] = 1.0  # stale/fallback non-armor percent must be defensively zeroed!
        fr["p"]["body"] = "backpack"
        fr["p"]["body_pct"] = 1.0  # backpack percent must be defensively zeroed!
        fr["p"]["inv"]["spare_armorwood"] = 1
        fr["hazards"].extend(
            [
                {"id": "stolen1", "prefab": "flint", "x": 1.0, "z": 1.0, "is_dropped_gear": True},
                {"id": "obs1", "prefab": "marsh_tree", "x": 4.0, "z": 2.0, "is_destructible": True},
                {"id": "bar1", "prefab": "sacred_chest", "x": 5.0, "z": 2.0},
                {"id": "wat1", "prefab": "custom_pool", "x": 6.0, "z": 2.0, "is_water": True},
            ]
        )
        res = tracker.extract_frame(fr)

        # Slurper on head zeros head_pct, enables DETACH_HEAD & EQUIP_ARMORWOOD (bare head emergency), masks EQUIP_FOOTBALLHAT
        self.assertEqual(float(res.obs[SELF_OFFSET + 30]), 0.0)
        self.assertEqual(float(res.obs[SELF_OFFSET + 31]), 0.0)
        self.assertEqual(float(res.obs[SELF_OFFSET + 32]), 1.0)
        self.assertEqual(float(res.obs[SELF_OFFSET + 33]), 1.0)
        self.assertEqual(int(res.verb_mask[V_DETACH_HEAD]), 1)
        self.assertEqual(int(res.verb_mask[V_EQUIP_FOOTBALLHAT]), 0)
        self.assertEqual(int(res.verb_mask[V_EQUIP_ARMORWOOD]), 1)
        self.assertEqual(int(res.verb_mask[V_PICKUP_GROUND_GEAR]), 1)

        # Check all expected hazards were captured into hazard_tokens & bishop_charge2_fx has is_light_source=1
        haz_kinds = {}
        for k in range(MAX_HAZARDS):
            off = HAZARD_OFFSET + k * HAZARD_FEAT_DIM
            if res.obs[off] > 0.5:
                haz_kinds[int(round(float(res.obs[off + 1])))] = float(res.obs[off + 9])
        self.assertIn(HAZ_BISHOP_TARGET_FX, haz_kinds)
        self.assertIn(HAZ_BISHOP_BLAST_FX, haz_kinds)
        self.assertEqual(haz_kinds[HAZ_BISHOP_BLAST_FX], 1.0)
        self.assertIn(HAZ_ROOK_CHARGE_LANE, haz_kinds)
        self.assertIn(HAZ_HOUNDFIRE_OR_FIRE, haz_kinds)
        self.assertIn(HAZ_DROPPED_GEAR, haz_kinds)
        self.assertIn(HAZ_DESTRUCTIBLE_OBSTACLE, haz_kinds)
        self.assertIn(HAZ_PERMANENT_BARRIER, haz_kinds)
        self.assertIn(HAZ_WATER_OR_POND, haz_kinds)

    def test_proj_gt_zero_16_ray_escape_hemisphere_and_goal_masks(self) -> None:
        # Solid obstacle radius 1.0 at (1.52, 0.0): eff_r = 1.5, Wilson at (0, 0) is brushing it on +X!
        rays = compute_rays_16(0.0, 0.0, solid_obstacles=[(1.52, 0.0, 1.0)])
        self.assertLess(float(rays[0, 0]), 0.05, "Forward +X ray into obstacle must be near 0")
        self.assertGreater(float(rays[8, 0]), 0.95, "Backward -X escape ray must stay 100% open (proj > 0)")

        # EVADE_AND_ESCAPE masks all pointer attacks; DEFEND_ONLY masks peaceful bystander
        tracker = CombatFrameObsTracker()
        mobs = [
            {"id": "hostile1", "prefab": "spider", "x": 3.0, "z": 0.0, "hostile": True, "targeting": True},
            {"id": "neutral1", "prefab": "beefalo", "x": -3.0, "z": 0.0, "hostile": False, "targeting": False},
        ]
        fr_evade = self._base_frame(mobs=mobs)
        fr_evade["goal"]["mode"] = "evade_and_escape"
        res_ev = tracker.extract_frame(fr_evade)
        self.assertEqual(int(res_ev.verb_mask[ATTACK_SLOT_OFFSET:].sum()), 0)

        fr_def = self._base_frame(sim_t=10.1, mobs=mobs)
        fr_def["goal"]["mode"] = "defend_only"
        res_def = tracker.extract_frame(fr_def)
        self.assertEqual(res_def.slot_guids[0], "hostile1")
        self.assertEqual(res_def.slot_guids[1], "neutral1")
        self.assertEqual(int(res_def.verb_mask[attack_slot_verb(0)]), 1)
        self.assertEqual(int(res_def.verb_mask[attack_slot_verb(1)]), 0)

        # Mid-craft build_loop masks verbs while keeping move_mask open
        fr_craft = self._base_frame(sim_t=10.2, mobs=mobs)
        fr_craft["p"]["busy"] = False
        fr_craft["p"]["anim"] = "build_loop"
        res_c = tracker.extract_frame(fr_craft)
        self.assertEqual(float(res_c.obs[SELF_OFFSET + 8]), 1.0)
        self.assertEqual(float(res_c.obs[SELF_OFFSET + 11]), 1.0)
        self.assertEqual(int(res_c.move_mask.sum()), MOVE_ACTIONS)
        self.assertEqual(int(res_c.verb_mask[1:].sum()), 0)

    def test_zero_hidden_state_invariance(self) -> None:
        t1, t2 = CombatFrameObsTracker(), CombatFrameObsTracker()
        fr1 = self._base_frame(
            mobs=[{"id": "m1", "prefab": "tallbird", "x": 5.0, "z": 1.0, "hostile": True, "anim": "idle"}]
        )
        fr2 = self._base_frame(
            mobs=[
                {
                    "id": "m1",
                    "prefab": "tallbird",
                    "x": 5.0,
                    "z": 1.0,
                    "hostile": True,
                    "anim": "idle",
                    "hp": 12.0,
                    "server_cooldown": 0.1,
                    "runcancels": 2,
                    "damagetaken": 149.0,
                }
            ]
        )
        r1 = t1.extract_frame(fr1)
        r2 = t2.extract_frame(fr2)
        self.assertTrue(np.array_equal(r1.obs, r2.obs))
        self.assertTrue(np.array_equal(r1.verb_mask, r2.verb_mask))

    def test_parity_audit_p0_p1_p2_fixes(self) -> None:
        # P0-1: Night/cave rays_16 light_cov == 1.0 when holding lit hand light, < 1.0 when relying on ground lantern
        tracker = CombatFrameObsTracker()
        fr_hand = self._base_frame(
            sim_t=1.0,
            world={"shard": "caves", "phase": "night", "full_moon": False},
        )
        fr_hand["p"]["hands"] = "lantern"
        fr_hand["p"]["hands_pct"] = 0.6
        fr_hand["p"]["inv"]["has_lantern"] = True
        fr_hand["p"]["inv"]["lantern_pct"] = 0.6
        res_hand = tracker.extract_frame(fr_hand)
        rays_hand = res_hand.obs[RAY_OFFSET:].reshape(16, 4)
        self.assertTrue(np.allclose(rays_hand[:, 2], 1.0), "Holding lit lantern must give light_cov=1.0 across 16 rays")

        fr_ground = self._base_frame(
            sim_t=1.1,
            world={"shard": "caves", "phase": "night", "full_moon": False},
            hazards=[{"id": "gl1", "prefab": "lantern", "x": 0.0, "z": 0.0, "r": 4.0, "lit": True}],
        )
        fr_ground["p"]["hands"] = "spear"
        res_ground = tracker.extract_frame(fr_ground)
        rays_ground = res_ground.obs[RAY_OFFSET:].reshape(16, 4)
        # 4.0u ground lantern centered at player lights 4/8 samples (`1u, 2u, 3u, 4u` <= 4.0u -> 0.5)
        self.assertTrue(np.allclose(rays_ground[:, 2], 0.5, atol=1e-5))

        # P0-2: PLAY_PANFLUTE allowed while p_attacking=True (swing cancel), blocked when p_busy=True
        fr_pf = self._base_frame(
            sim_t=1.2,
            mobs=[{"id": "w1", "prefab": "pigman", "werepig": True, "x": 4.0, "z": 0.0, "hostile": True}],
        )
        fr_pf["p"]["atk"] = True
        fr_pf["p"]["busy"] = False
        res_pf_atk = tracker.extract_frame(fr_pf)
        self.assertEqual(int(res_pf_atk.verb_mask[V_PLAY_PANFLUTE]), 1)
        fr_pf["p"]["busy"] = True
        res_pf_busy = tracker.extract_frame(fr_pf)
        self.assertEqual(int(res_pf_busy.verb_mask[V_PLAY_PANFLUTE]), 0)

        # P0-3: Telegraph hazards (bishop_targeting_fx, warningshadow) default is_active_or_landed=0.0; blast FX=1.0
        fr_haz = self._base_frame(
            sim_t=1.3,
            hazards=[
                {"id": "bt1", "prefab": "bishop_targeting_fx", "x": 2.0, "z": 0.0, "r": 2.5},
                {"id": "ws1", "prefab": "warningshadow", "x": 3.0, "z": 0.0, "r": 2.0},
                {"id": "bb1", "prefab": "bishop_charge2_fx", "x": 4.0, "z": 0.0, "r": 2.5},
            ],
        )
        res_haz = tracker.extract_frame(fr_haz)
        active_by_kind = {}
        for k in range(MAX_HAZARDS):
            off = HAZARD_OFFSET + k * HAZARD_FEAT_DIM
            if res_haz.obs[off] > 0.5:
                active_by_kind[int(round(float(res_haz.obs[off + 1])))] = float(res_haz.obs[off + 11])
        self.assertEqual(active_by_kind[HAZ_BISHOP_TARGET_FX], 0.0)
        self.assertEqual(active_by_kind[HAZ_FALLING_DEBRIS], 0.0)
        self.assertEqual(active_by_kind[HAZ_BISHOP_BLAST_FX], 1.0)

        # P1-15: scarytoprey does NOT flag spiders/werepigs; DOES flag spring bee & mating beefalo; hit_darkness & frozen_loop_pst
        fr_var = self._base_frame(
            sim_t=1.4,
            mobs=[
                {"id": "1", "prefab": "spider", "x": 2.0, "z": 0.0, "hostile": True, "tags": ["scarytoprey"]},
                {"id": "2", "prefab": "bee", "x": 3.0, "z": 0.0, "hostile": True, "tags": ["scarytoprey"]},
                {"id": "3", "prefab": "beefalo", "x": 4.0, "z": 0.0, "hostile": True, "tags": ["scarytoprey"]},
                {"id": "4", "prefab": "beefalo", "x": 5.0, "z": 0.0, "hostile": False},
            ],
        )
        fr_var["p"]["anim"] = "hit_darkness"
        fr_var["p"]["flinching"] = False
        res_var = tracker.extract_frame(fr_var)
        self.assertEqual(float(res_var.obs[SELF_OFFSET + 10]), 1.0, "hit_darkness must set flinching=1.0")
        var_by_guid = {}
        for k, g in enumerate(res_var.slot_guids):
            if g is not None:
                var_by_guid[g] = float(res_var.obs[MOB_OFFSET + k * MOB_FEAT_DIM + 30])
        self.assertEqual(var_by_guid["1"], 0.0, "Spider with scarytoprey tag must NOT set is_variant_special")
        self.assertEqual(var_by_guid["2"], 1.0, "Spring bee with scarytoprey must set is_variant_special=1.0")
        self.assertEqual(var_by_guid["3"], 1.0, "Mating/hostile beefalo must set is_variant_special=1.0")
        self.assertEqual(var_by_guid["4"], 0.0, "Calm beefalo must keep is_variant_special=0.0")

        fr_thaw = self._base_frame(sim_t=1.5)
        fr_thaw["p"]["anim"] = "frozen_loop_pst"
        fr_thaw["p"]["frozen"] = False
        res_thaw = tracker.extract_frame(fr_thaw)
        self.assertEqual(float(res_thaw.obs[SELF_OFFSET + 10]), 1.0, "frozen_loop_pst must set flinching=1.0")
        self.assertEqual(float(res_thaw.obs[SELF_OFFSET + 57]), 1.0, "frozen_loop_pst must set electrocuted_or_frozen=1.0")
        self.assertEqual(float(res_thaw.obs[SELF_OFFSET + 59]), 1.0, "frozen must set self[59]=1.0 matching obs.rs/modmain")

        # Operator #55: non-goal monkey_normal masked out of ATTACK_SLOT_k; explicit goal monkey_normal allowed
        fr_mk_byst = self._base_frame(
            sim_t=1.55,
            mobs=[{"id": "mk1", "prefab": "monkey", "x": 3.0, "z": 0.0, "hostile": False, "can_see": True}],
        )
        res_mk_byst = tracker.extract_frame(fr_mk_byst)
        self.assertEqual(res_mk_byst.slot_species[0], SPECIES_NAME_TO_ID["monkey_normal"])
        self.assertEqual(int(res_mk_byst.verb_mask[attack_slot_verb(0)]), 0)
        fr_mk_goal = self._base_frame(
            sim_t=1.56,
            mobs=[{"id": "mk1", "prefab": "monkey", "x": 3.0, "z": 0.0, "hostile": False, "can_see": True}],
        )
        fr_mk_goal["goal"]["target_ids"] = ["mk1"]
        res_mk_goal = tracker.extract_frame(fr_mk_goal)
        self.assertEqual(int(res_mk_goal.verb_mask[attack_slot_verb(0)]), 1)

        # P2-7: Inventory counts & hazard radius strictly clamped to [0, 2] / [0, 1] matching Rust obs.rs
        fr_big = self._base_frame(
            sim_t=1.6,
            hazards=[{"id": "big1", "prefab": "fire", "x": 3.0, "z": 0.0, "r": 35.0}],
        )
        fr_big["p"]["hp"] = 200.0
        fr_big["p"]["inv"].update(
            {
                "torch_cnt": 20,
                "spare_hats": 12,
                "spare_armorwood": 12,
                "panflute_uses": 25,
                "quick_heal_cnt": 40,
                "slow_heal_cnt": 40,
                "glow_cnt": 20,
                "bulb_cnt": 100,
            }
        )
        res_big = tracker.extract_frame(fr_big)
        self.assertEqual(float(res_big.obs[SELF_OFFSET + 0]), 1.0)
        for off in (41, 42, 43, 45, 46, 47, 48):
            self.assertEqual(float(res_big.obs[SELF_OFFSET + off]), 2.0, f"self[{off}] must clamp to 2.0")
        self.assertEqual(float(res_big.obs[SELF_OFFSET + 44]), 1.0, "panflute_uses/10 must clamp to 1.0")
        self.assertEqual(float(res_big.obs[HAZARD_OFFSET + 7]), 2.0, "haz_r/10 must clamp to 2.0")

        # CX-P3 & CX-M6a: 0.0 RPC coords, best_melee_dmg (hammer yes, torch no), perish_percent,
        # stunned mole vs burrowed mole, stun_pre, spiderden_2=9u, has_flee_bearing=False, is_damaging override, vampire_bunny
        t_cx = CombatFrameObsTracker()
        t_cx.observe_rpcs(
            [{"rpc": "RightClick", "action": "TOSS", "x": 0.0, "z": 0.0}],
            t=2.0,
            px=10.0,
            pz=-5.0,
            torch_skill=True,
        )
        self.assertIsNotNone(t_cx.pending_toss)
        assert t_cx.pending_toss is not None
        self.assertEqual((t_cx.pending_toss[0], t_cx.pending_toss[1]), (0.0, 0.0))

        q_p, s_p = count_heal_items(
            [
                {"prefab": "blue_cap", "count": 3, "perish_percent": 0.15},  # spoiled -> excluded!
                {"prefab": "perogies", "count": 2, "perish_percent": 0.80},
            ]
        )
        self.assertEqual((q_p, s_p), (0, 2))

        self.assertEqual(
            map_unified_anim("stun_loop", SPECIES_NAME_TO_ID["mole"], {"noattack": True}),
            ANIM_HIT_FLINCH,
        )
        self.assertEqual(
            map_unified_anim("stun_pre", SPECIES_NAME_TO_ID["rook"], {}),
            ANIM_HIT_FLINCH,
        )
        self.assertEqual(
            map_unified_anim("idle_under", SPECIES_NAME_TO_ID["mole"], {"noattack": True}),
            ANIM_BURROW_OR_TELEPORT,
        )

        fr_cx = self._base_frame(
            sim_t=2.1,
            mobs=[{"id": "vb1", "prefab": "bunnyman", "monster": True, "x": 4.0, "z": 0.0, "hostile": True}],
            hazards=[
                {"id": "sd2", "prefab": "spiderden_2", "x": 5.0, "z": 0.0},
                {"id": "hf0", "prefab": "houndfire", "x": 6.0, "z": 0.0, "is_damaging": False},
            ],
        )
        fr_cx["goal"]["flee_dx"] = 1.0
        fr_cx["goal"]["flee_dz"] = 0.0
        fr_cx["goal"]["has_flee_bearing"] = False
        fr_cx["p"]["hands"] = "torch"
        fr_cx["p"]["inv"] = {"has_spear": False, "has_axe": False, "torch_cnt": 1, "panflute_uses": 5}
        res_cx = t_cx.extract_frame(fr_cx)
        self.assertEqual(int(res_cx.verb_mask[V_PLAY_PANFLUTE]), 0, "vampire_bunny (bunnyman+monster) is Pan Flute immune")
        self.assertAlmostEqual(float(res_cx.obs[SELF_OFFSET + 34]), 10.0 / 60.0, places=5, msg="torch excluded from best_melee_dmg")
        self.assertEqual(float(res_cx.obs[GOAL_OFFSET + 6]), 0.0, "has_flee_bearing=False must zero flee flag")

        # Hammer contributes 17.0 to best_melee_dmg
        fr_cx["p"]["inv"]["has_hammer"] = True
        res_cx2 = t_cx.extract_frame(fr_cx)
        self.assertAlmostEqual(float(res_cx2.obs[SELF_OFFSET + 34]), 17.0 / 60.0, places=5)

        # spiderden_2 radius == 9.0u & houndfire per-record is_damaging=False respected
        haz_by_r_dmg = {}
        for k in range(MAX_HAZARDS):
            off = HAZARD_OFFSET + k * HAZARD_FEAT_DIM
            if res_cx.obs[off] > 0.5:
                haz_by_r_dmg[int(round(float(res_cx.obs[off + 1])))] = (
                    float(res_cx.obs[off + 7]),
                    float(res_cx.obs[off + 8]),
                )
        self.assertAlmostEqual(haz_by_r_dmg[HAZ_HOUNDFIRE_OR_FIRE][1], 0.0, places=5)
        self.assertAlmostEqual(haz_by_r_dmg[HAZ_SPIDERWEB_ZONE][0], 9.0 / 10.0, places=5)


class TestPPOEvalAndBehaviorRunner(unittest.TestCase):
    def test_anti_reward_hacking_validation_and_gpu_gae(self) -> None:
        bad = CombatRewardConfig(hp_loss_coef=0.02, hp_heal_coef=0.019)
        with self.assertRaises(ValueError):
            bad.validate()
        good = CombatRewardConfig(hp_loss_coef=0.02, hp_heal_coef=0.018)
        good.validate()

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        rew = torch.ones((16, 4), device=dev)
        dones = torch.zeros((16, 4), device=dev)
        dones[7, 2] = 1.0
        vals = torch.full((16, 4), 0.5, device=dev)
        nval = torch.full((4,), 0.5, device=dev)
        adv, ret = compute_gae_gpu(rew, dones, vals, nval, gamma=0.99, gae_lambda=0.95)
        self.assertEqual(adv.shape, (16, 4))
        self.assertTrue(torch.all(torch.isfinite(adv)))
        self.assertTrue(torch.allclose(ret, adv + vals))

    def test_causal_move_masking_and_low_hit_shaping(self) -> None:
        obs = torch.zeros((7, OBS_DIM), dtype=torch.float32)
        # 0: NONE + !busy -> causal (1)
        # 1: EQUIP_HAMBAT (1) + !busy -> causal (1)
        # 2: ATTACK_SLOT_0 (24) + !busy -> non-causal (0)
        # 3: DROP_LANTERN (12) + !busy -> non-causal (0)
        # 4: NONE + busy (non-craft) -> non-causal (0)
        # 5: NONE + busy + crafting (build_loop dodge abort) -> causal (1)
        # 6: V_TOSS_TORCH (14) + !busy -> causal (1, move aims toss direction! CX-P1)
        obs[4, SELF_OFFSET + 8] = 1.0
        obs[5, SELF_OFFSET + 8] = 1.0
        obs[5, SELF_OFFSET + 11] = 1.0
        verbs = torch.tensor([0, 1, 24, 12, 0, 0, V_TOSS_TORCH], dtype=torch.long)
        cm = compute_move_causal_mask(obs, verbs)
        self.assertEqual(cm.tolist(), [1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0])

        # Verify evaluate_sequences drops m_lp/ent_move on non-causal ATTACK steps
        model = CombatActorCritic(hidden_dim=256, d_model=64, num_attn_layers=1).eval()
        o_seq = obs.unsqueeze(0)
        pd_seq = torch.zeros((1, 7), dtype=torch.float32)
        mm_seq = torch.ones((1, 7, MOVE_ACTIONS), dtype=torch.uint8)
        vm_seq = torch.ones((1, 7, VERB_ACTIONS), dtype=torch.uint8)
        ma1 = torch.tensor([[1, 2, 3, 4, 5, 6, 7]], dtype=torch.long)
        ma2 = torch.tensor([[1, 2, 9, 10, 11, 6, 7]], dtype=torch.long)  # differs ONLY on non-causal indices 2,3,4
        va = verbs.unsqueeze(0)
        with torch.no_grad():
            lp1, em1, _, _, _, _ = model.evaluate_sequences(o_seq, pd_seq, mm_seq, vm_seq, ma1, va, None)
            lp2, em2, _, _, _, _ = model.evaluate_sequences(o_seq, pd_seq, mm_seq, vm_seq, ma2, va, None)
        self.assertTrue(torch.allclose(lp1, lp2, atol=1e-6))
        self.assertEqual(float(em1[0, 2].item()), 0.0)
        self.assertEqual(float(em1[0, 3].item()), 0.0)
        self.assertEqual(float(em1[0, 4].item()), 0.0)
        self.assertGreater(float(em1[0, 0].item()), 0.0)
        self.assertGreater(float(em1[0, 5].item()), 0.0)
        self.assertGreater(float(em1[0, 6].item()), 0.0)

        # Verify smooth exponential low-hit reward shaping: 18.0 * 0.55^hits (strictly decreasing 0h > 1h > 2h > 3h)
        rcfg = CombatRewardConfig()
        rcfg.validate()
        pre = np.zeros((5, OBS_DIM), dtype=np.float32)
        post = np.zeros((5, OBS_DIM), dtype=np.float32)
        pre[:, SELF_OFFSET + 0] = 1.0
        post[:, SELF_OFFSET + 0] = 1.0
        post[4, SELF_OFFSET + 0] = 140.0 / 150.0  # -10 HP hit
        pre[4, SELF_OFFSET + 30] = 1.0
        post[4, SELF_OFFSET + 30] = 275.0 / 315.0  # -40 armor dur
        r_out = compute_combat_shaping(
            pre,
            post,
            np.zeros(5, dtype=np.uint8),
            np.zeros(5, dtype=np.uint8),
            np.zeros(5, dtype=np.float32),
            np.array([1, 1, 1, 1, 0], dtype=np.uint8),
            [
                {"env_idx": 0, "won": True, "hits_taken": 0},
                {"env_idx": 1, "won": True, "hits_taken": 1},
                {"env_idx": 2, "won": True, "hits_taken": 2},
                {"env_idx": 3, "won": True, "hits_taken": 3},
            ],
            rcfg,
        )
        self.assertAlmostEqual(float(r_out[0] - r_out[3]), 18.0 * (1.0 - 0.55**3), places=4)
        self.assertAlmostEqual(float(r_out[1] - r_out[3]), 18.0 * (0.55 - 0.55**3), places=4)
        self.assertAlmostEqual(float(r_out[2] - r_out[3]), 18.0 * (0.55**2 - 0.55**3), places=4)
        self.assertAlmostEqual(
            float(r_out[4]),
            -(rcfg.step_penalty + 10.0 * rcfg.hp_loss_coef + 40.0 * rcfg.armor_loss_coef + rcfg.hit_taken_pen),
            places=3,
        )

    def test_stall_light_weapon_shaping_and_unbury_verbs(self) -> None:
        rcfg = CombatRewardConfig()
        rcfg.validate()
        pre = np.zeros((7, OBS_DIM), dtype=np.float32)
        post = np.zeros((7, OBS_DIM), dtype=np.float32)
        pre[:, SELF_OFFSET + 0] = 1.0
        post[:, SELF_OFFSET + 0] = 1.0

        # Env 0: stalled against pillar (visible hostile mob at 5.0u, speed=0.1 u/s, not busy/atk/flinch) -> -stall_pen
        pre[0, MOB_OFFSET + 0] = 1.0
        pre[0, MOB_OFFSET + 4] = 5.0 / 25.0
        pre[0, MOB_OFFSET + 13] = 1.0
        pre[0, MOB_OFFSET + 15] = 1.0
        post[0, SELF_OFFSET + 3] = 0.1 / 8.0

        # Env 1: same visible mob at 5.0u, moving freely at 4.0 u/s -> NO stall penalty
        pre[1] = pre[0]
        post[1, SELF_OFFSET + 3] = 4.0 / 8.0

        # Env 2: attacking with lantern while lit & holding hambat in inv -> -light_weapon_atk_pen
        pre[2, SELF_OFFSET + 14] = 1.0       # in_light
        pre[2, SELF_OFFSET + 20 + 5] = 1.0   # holding lantern
        pre[2, SELF_OFFSET + 35] = 0.8       # hambat in inv
        post[2, SELF_OFFSET + 3] = 4.0 / 8.0

        # Env 3: attacking with hambat while lit -> NO light-weapon penalty
        pre[3, SELF_OFFSET + 14] = 1.0
        pre[3, SELF_OFFSET + 20 + 1] = 1.0   # holding hambat
        pre[3, SELF_OFFSET + 35] = 0.8
        post[3, SELF_OFFSET + 3] = 4.0 / 8.0

        # Env 4: UNEQUIP_HANDS while holding axe & lit -> -unequip_melee_pen
        pre[4, SELF_OFFSET + 14] = 1.0
        pre[4, SELF_OFFSET + 20 + 3] = 1.0   # holding axe
        pre[4, SELF_OFFSET + 28] = 27.2 / 60.0
        post[4, SELF_OFFSET + 3] = 4.0 / 8.0

        # Env 5: redundant downgrade swap hambat -> axe -> -redundant_swap_pen
        pre[5, SELF_OFFSET + 14] = 1.0
        pre[5, SELF_OFFSET + 20 + 1] = 1.0   # holding hambat
        pre[5, SELF_OFFSET + 28] = 53.55 / 60.0
        pre[5, SELF_OFFSET + 35] = 0.8
        post[5, SELF_OFFSET + 3] = 4.0 / 8.0

        # Env 6: real upgrade swap axe -> hambat -> NO penalty
        pre[6, SELF_OFFSET + 14] = 1.0
        pre[6, SELF_OFFSET + 20 + 3] = 1.0   # holding axe
        pre[6, SELF_OFFSET + 28] = 27.2 / 60.0
        pre[6, SELF_OFFSET + 35] = 0.8
        post[6, SELF_OFFSET + 3] = 4.0 / 8.0

        verbs = np.array(
            [0, 0, ATTACK_SLOT_OFFSET, ATTACK_SLOT_OFFSET, 5, 3, 1],
            dtype=np.uint8,
        )
        rew = compute_combat_shaping(
            pre,
            post,
            np.zeros(7, dtype=np.uint8),
            verbs,
            np.zeros(7, dtype=np.float32),
            np.zeros(7, dtype=np.uint8),
            [],
            rcfg,
        )
        self.assertAlmostEqual(float(rew[0] - rew[1]), -rcfg.stall_pen, places=5)
        self.assertAlmostEqual(float(rew[2] - rew[3]), -rcfg.light_weapon_atk_pen, places=5)
        self.assertAlmostEqual(float(rew[4] - rew[3]), -rcfg.unequip_melee_pen, places=5)
        self.assertAlmostEqual(float(rew[5] - rew[6]), -rcfg.redundant_swap_pen, places=5)
        self.assertAlmostEqual(float(rew[6] - rew[3]), 0.0, places=5)

        # Stage 2 anti-exploit shaping guards (daylight torch spam, craft-cancel loop, lantern drop/pickup jitter)
        pre2 = np.zeros((7, OBS_DIM), dtype=np.float32)
        post2 = np.zeros((7, OBS_DIM), dtype=np.float32)
        pre2[:, SELF_OFFSET + 0] = 1.0
        post2[:, SELF_OFFSET + 0] = 1.0
        # 0: CRAFT_TORCH in daylight (needs_light=0, in_light=1, torch_cnt=0) -> -overcraft_pen
        pre2[0, SELF_OFFSET + 14] = 1.0
        # 1: CRAFT_TORCH in dark cave (needs_light=1, torch_cnt=0) -> NO penalty
        pre2[1, SELF_OFFSET + 17] = 1.0
        # 2: TOSS_TORCH in daylight -> -(overcraft_pen + 2*torch_toggle_pen)
        pre2[2, SELF_OFFSET + 14] = 1.0
        # 3: Voluntary craft cancel (pre_crafting=1 -> post_crafting=0, no item gain) -> -craft_cancel_pen
        pre2[3, SELF_OFFSET + 11] = 1.0
        # 4: Completed craft (pre_crafting=1 -> post_crafting=0, torch_cnt +1) -> NO penalty
        pre2[4, SELF_OFFSET + 11] = 1.0
        post2[4, SELF_OFFSET + 41] = 0.25
        # 5: DROP_LANTERN at night -> -lantern_toggle_pen
        pre2[5, SELF_OFFSET + 17] = 1.0
        # 6: DROP_LANTERN in daylight -> -2 * lantern_toggle_pen
        pre2[6, SELF_OFFSET + 14] = 1.0

        verbs2 = np.array(
            [V_CRAFT_TORCH, V_CRAFT_TORCH, V_TOSS_TORCH, V_NONE, V_NONE, V_DROP_LANTERN, V_DROP_LANTERN],
            dtype=np.uint8,
        )
        rew2 = compute_combat_shaping(
            pre2,
            post2,
            np.zeros(7, dtype=np.uint8),
            verbs2,
            np.zeros(7, dtype=np.float32),
            np.zeros(7, dtype=np.uint8),
            [],
            rcfg,
        )
        self.assertAlmostEqual(float(rew2[0] - rew2[1]), -rcfg.overcraft_pen, places=5)
        self.assertAlmostEqual(
            float(rew2[2] - rew2[1]), -(rcfg.overcraft_pen + 2.0 * rcfg.torch_toggle_pen), places=5
        )
        self.assertAlmostEqual(float(rew2[3] - rew2[4]), -rcfg.craft_cancel_pen, places=5)
        self.assertAlmostEqual(float(rew2[5] - rew2[1]), -rcfg.lantern_toggle_pen, places=5)
        self.assertAlmostEqual(float(rew2[6] - rew2[1]), -2.0 * rcfg.lantern_toggle_pen, places=5)

        # #107/#108/#116/#122 unengaged_stall_pen (far, close <=4u, offscreen >25u), wall_push_pen, close wall-pin, dark_step_pen
        pre3 = np.zeros((11, OBS_DIM), dtype=np.float32)
        post3 = np.zeros((11, OBS_DIM), dtype=np.float32)
        pre3[:, SELF_OFFSET + 0] = 1.0
        post3[:, SELF_OFFSET + 0] = 1.0
        pre3[:, SELF_OFFSET + 14] = 1.0  # in_light
        post3[:, SELF_OFFSET + 14] = 1.0
        pre3[:, GOAL_OFFSET + GOAL_ENGAGE_TARGET] = 1.0
        # Default clear rays (1.0) so wall_push_pen only fires on explicit blocked-ray envs
        for r in range(16):
            pre3[:, RAY_OFFSET + r * 4 + 0] = 1.0
        # Envs 0..6 have a visible goal mob at +8.0u on +X
        pre3[:7, MOB_OFFSET + 0] = 1.0
        pre3[:7, MOB_OFFSET + 2] = 8.0 / 25.0
        pre3[:7, MOB_OFFSET + 4] = 8.0 / 25.0
        pre3[:7, MOB_OFFSET + 11] = 1.0  # is_goal_target
        pre3[:7, MOB_OFFSET + 15] = 1.0  # can_see
        # 0: circling perpendicular (0, +4 u/s) with zero aggro -> -unengaged_stall_pen
        post3[0, SELF_OFFSET + 4] = 4.0 / 8.0
        # 1: closing directly (+4, 0 u/s) -> NO penalty
        post3[1, SELF_OFFSET + 3] = 4.0 / 8.0
        # 2: mob aggroed (targeting=1) & kiting away (-6, 0 u/s, 35u beefalo herd split!) -> NO penalty!
        pre3[2, MOB_OFFSET + 12] = 1.0
        post3[2, SELF_OFFSET + 3] = -6.0 / 8.0
        # 3: DEFEND_ONLY mode & not closing -> NO penalty!
        pre3[3, GOAL_OFFSET + GOAL_ENGAGE_TARGET] = 0.0
        pre3[3, GOAL_OFFSET + GOAL_DEFEND_ONLY] = 1.0
        post3[3, SELF_OFFSET + 4] = 4.0 / 8.0
        # 4: midpoint ATTACK_SLOT_1 ping-pong (not closing, zero aggro) -> -unengaged_stall_pen!
        pre3[4, SELF_OFFSET + 20 + 3] = 1.0  # holding axe (no light_weapon_atk_pen)
        post3[4, SELF_OFFSET + 4] = 4.0 / 8.0
        # 5: direct ATTACK_SLOT_0 approach (+5, 0 u/s) -> NO penalty!
        pre3[5, SELF_OFFSET + 20 + 3] = 1.0
        post3[5, SELF_OFFSET + 3] = 5.0 / 8.0
        # 6: standing in Charlie darkness while mob aggroed (needs_light=1, post in_light=0) -> -dark_step_pen ONLY!
        pre3[6, MOB_OFFSET + 12] = 1.0
        post3[6, SELF_OFFSET + 3] = 4.0 / 8.0
        post3[6, SELF_OFFSET + 17] = 1.0
        post3[6, SELF_OFFSET + 14] = 0.0
        # 7: close peaceful orbiting (<= 4.0u, zero aggro, verb=NONE) -> -unengaged_stall_pen (#122a)!
        pre3[7, MOB_OFFSET + 0] = 1.0
        pre3[7, MOB_OFFSET + 2] = 2.0 / 25.0
        pre3[7, MOB_OFFSET + 4] = 2.0 / 25.0
        pre3[7, MOB_OFFSET + 11] = 1.0
        pre3[7, MOB_OFFSET + 15] = 1.0
        post3[7, SELF_OFFSET + 4] = 4.0 / 8.0
        # 8: off-screen hiding (> 25u, zero visible targets, zero aggro, verb=NONE) -> -unengaged_stall_pen (#122b)!
        post3[8, SELF_OFFSET + 4] = 4.0 / 8.0
        # 9: wall-pushing into blocked ray clr=0.04 (move=4 -> ray_idx=3) while mob aggroed at 2.0u, speed=3.0 -> -wall_push_pen*(0.08/0.12)
        pre3[9, MOB_OFFSET + 0] = 1.0
        pre3[9, MOB_OFFSET + 2] = 2.0 / 25.0
        pre3[9, MOB_OFFSET + 4] = 2.0 / 25.0
        pre3[9, MOB_OFFSET + 12] = 1.0
        pre3[9, MOB_OFFSET + 15] = 1.0
        pre3[9, RAY_OFFSET + 3 * 4 + 0] = 0.04
        post3[9, SELF_OFFSET + 3] = 3.0 / 8.0
        # 10: pinned against wall next to mob (dist=2.0u <= 3.0u, move=4, verb=NONE, clr=0.0, post_speed=0.2 < 0.8) -> -(wall_push_pen + stall_pen)!
        pre3[10, MOB_OFFSET + 0] = 1.0
        pre3[10, MOB_OFFSET + 2] = 2.0 / 25.0
        pre3[10, MOB_OFFSET + 4] = 2.0 / 25.0
        pre3[10, MOB_OFFSET + 12] = 1.0
        pre3[10, MOB_OFFSET + 15] = 1.0
        pre3[10, RAY_OFFSET + 3 * 4 + 0] = 0.0
        post3[10, SELF_OFFSET + 3] = 0.2 / 8.0

        moves3 = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4], dtype=np.uint8)
        verbs3 = np.array(
            [0, 0, 0, 0, ATTACK_SLOT_OFFSET + 1, ATTACK_SLOT_OFFSET, 0, 0, 0, 0, 0],
            dtype=np.uint8,
        )
        rew3 = compute_combat_shaping(
            pre3,
            post3,
            moves3,
            verbs3,
            np.zeros(11, dtype=np.float32),
            np.zeros(11, dtype=np.uint8),
            [],
            rcfg,
        )
        self.assertAlmostEqual(float(rew3[0] - rew3[1]), -rcfg.unengaged_stall_pen, places=5)
        self.assertAlmostEqual(float(rew3[2] - rew3[1]), 0.0, places=5)
        self.assertAlmostEqual(float(rew3[3] - rew3[1]), 0.0, places=5)
        self.assertAlmostEqual(float(rew3[4] - rew3[5]), -rcfg.unengaged_stall_pen, places=5)
        self.assertAlmostEqual(float(rew3[5] - rew3[1]), 0.0, places=5)
        self.assertAlmostEqual(float(rew3[6] - rew3[1]), -rcfg.dark_step_pen, places=5)
        self.assertAlmostEqual(float(rew3[7] - rew3[1]), -rcfg.unengaged_stall_pen, places=5)
        self.assertAlmostEqual(float(rew3[8] - rew3[1]), -rcfg.unengaged_stall_pen, places=5)
        self.assertAlmostEqual(float(rew3[9] - rew3[1]), -rcfg.wall_push_pen * (0.08 / 0.12), places=5)
        self.assertAlmostEqual(float(rew3[10] - rew3[1]), -(rcfg.wall_push_pen + rcfg.stall_pen), places=5)

        # #147/#149 rev 6 shaping: bystander_attack_pen on ENGAGE_TARGET, Bishop FX & Rook lane hazard_stay_pen,
        # torch_toggle_pen at night, verb_bias_floor, and CombatSimConfig.max_steps default None (no 180s truncation!)
        cfg_def = CombatSimConfig()
        self.assertIsNone(cfg_def.max_steps)
        self.assertNotIn(b"max_steps", cfg_def.to_json_bytes())

        from sim.combat_train import (
            HAZ_BISHOP_TARGET_FX,
            HAZ_ROOK_CHARGE_LANE,
            V_PICKUP_TORCH,
        )
        pre4 = np.zeros((5, OBS_DIM), dtype=np.float32)
        post4 = np.zeros((5, OBS_DIM), dtype=np.float32)
        pre4[:, SELF_OFFSET + 0] = 1.0
        post4[:, SELF_OFFSET + 0] = 1.0
        pre4[:, SELF_OFFSET + 14] = 1.0
        post4[:, SELF_OFFSET + 14] = 1.0
        pre4[:, SELF_OFFSET + 20 + 3] = 1.0  # holding axe
        pre4[:, GOAL_OFFSET + GOAL_ENGAGE_TARGET] = 1.0
        pre4[:, MOB_OFFSET + 0] = 1.0
        pre4[:, MOB_OFFSET + 2] = 2.0 / 25.0
        pre4[:, MOB_OFFSET + 4] = 2.0 / 25.0
        pre4[:, MOB_OFFSET + 15] = 1.0
        # 0: baseline clean goal-target attack
        pre4[0, MOB_OFFSET + 11] = 1.0
        # 1: attacking neutral bystander in ENGAGE_TARGET -> -bystander_attack_pen
        # 2: standing inside Bishop reticle (dist=1.0 < r=3.0+0.5) -> -hazard_stay_pen
        pre4[2, MOB_OFFSET + 11] = 1.0
        post4[2, HAZARD_OFFSET + 0] = 1.0
        post4[2, HAZARD_OFFSET + 1] = float(HAZ_BISHOP_TARGET_FX)
        post4[2, HAZARD_OFFSET + 4] = 1.0 / 25.0
        post4[2, HAZARD_OFFSET + 7] = 3.0 / 10.0
        post4[2, HAZARD_OFFSET + 8] = 1.0
        # 3: standing inside Rook charge lane (dx=2, dz=1, vx=16, vz=0 -> along=-2 in [-6,8], perp=1 < 3.0) -> -hazard_stay_pen
        pre4[3, MOB_OFFSET + 11] = 1.0
        post4[3, HAZARD_OFFSET + 0] = 1.0
        post4[3, HAZARD_OFFSET + 1] = float(HAZ_ROOK_CHARGE_LANE)
        post4[3, HAZARD_OFFSET + 2] = 2.0 / 25.0
        post4[3, HAZARD_OFFSET + 3] = 1.0 / 25.0
        post4[3, HAZARD_OFFSET + 4] = (5.0 ** 0.5) / 25.0
        post4[3, HAZARD_OFFSET + 5] = 1.0  # vx=16 u/s along +X
        post4[3, HAZARD_OFFSET + 7] = 2.5 / 10.0
        post4[3, HAZARD_OFFSET + 8] = 1.0
        # 4: night PICKUP_TORCH toggle (aggroed mob so no unengaged_stall_pen) -> -torch_toggle_pen
        pre4[4, SELF_OFFSET + 17] = 1.0
        pre4[4, MOB_OFFSET + 12] = 1.0
        post4[4, SELF_OFFSET + 17] = 1.0
        verbs4 = np.array(
            [ATTACK_SLOT_OFFSET, ATTACK_SLOT_OFFSET, ATTACK_SLOT_OFFSET, ATTACK_SLOT_OFFSET, V_PICKUP_TORCH],
            dtype=np.uint8,
        )
        rew4 = compute_combat_shaping(
            pre4, post4, np.zeros(5, dtype=np.uint8), verbs4,
            np.zeros(5, dtype=np.float32), np.zeros(5, dtype=np.uint8), [], rcfg,
        )
        self.assertAlmostEqual(float(rew4[1] - rew4[0]), -rcfg.bystander_attack_pen, places=5)
        self.assertAlmostEqual(float(rew4[2] - rew4[0]), -rcfg.hazard_stay_pen, places=5)
        self.assertAlmostEqual(float(rew4[3] - rew4[0]), -rcfg.hazard_stay_pen, places=5)
        self.assertAlmostEqual(float(rew4[4] - rew4[0]), -rcfg.torch_toggle_pen, places=5)

        m_floor = CombatActorCritic(hidden_dim=256, d_model=64, num_attn_layers=1)
        with torch.no_grad():
            m_floor.utility_verb_head.bias[9] = -18.0  # PICKUP_GROUND_GEAR
            m_floor.utility_verb_head.bias[5] = -18.0  # UNEQUIP_HANDS (not in survival floor)
        cl = enforce_survival_verb_bias_floor(m_floor, floor=-6.0)
        self.assertIn("PICKUP_GROUND_GEAR", cl)
        self.assertAlmostEqual(float(m_floor.utility_verb_head.bias[9].item()), -6.0, places=5)
        self.assertAlmostEqual(float(m_floor.utility_verb_head.bias[5].item()), -18.0, places=5)

        # Verify #186 client-visible once-per-episode HWM milestones & 2-phase KL schedule
        from sim.combat_train.ppo import HwmMilestoneTracker, compute_scheduled_kl

        self.assertAlmostEqual(
            compute_scheduled_kl(0.0, kl_init_coef=0.04, kl_decay_frac=0.20, kl_floor_coef=0.005, kl_floor_end_frac=0.75, kl_zero_frac=0.80),
            0.04,
            places=6,
        )
        self.assertAlmostEqual(
            compute_scheduled_kl(0.50, kl_init_coef=0.04, kl_decay_frac=0.20, kl_floor_coef=0.005, kl_floor_end_frac=0.75, kl_zero_frac=0.80),
            0.005,
            places=6,
        )
        self.assertAlmostEqual(
            compute_scheduled_kl(0.85, kl_init_coef=0.04, kl_decay_frac=0.20, kl_floor_coef=0.005, kl_floor_end_frac=0.75, kl_zero_frac=0.80),
            0.0,
            places=6,
        )

        # Env 0: multi-beefalo split M1 -> M2 (partner dropped out of 32u obs) -> M3 (clean melee hit) -> no double-pay -> reset
        # Env 1: multi-mob clockwork trio clean first kill (<=2h) -> +5.0 once; walk-out without kill receipt pays 0
        # Env 2: multi-mob fight with 3 hits taken -> NO clean first kill bonus
        trk = HwmMilestoneTracker(3)
        o_pre = np.zeros((3, OBS_DIM), dtype=np.float32)
        o_post = np.zeros((3, OBS_DIM), dtype=np.float32)
        # Env 0: 2 beefalo (sp=6) initially both targeting Wilson
        for s_i in (0, 1):
            o_pre[0, MOB_OFFSET + s_i * MOB_FEAT_DIM + 0] = 1.0
            o_pre[0, MOB_OFFSET + s_i * MOB_FEAT_DIM + 1] = 6.0
            o_pre[0, MOB_OFFSET + s_i * MOB_FEAT_DIM + 12] = 1.0
        # Post step 1: slot 0 targeting at +3u, slot 1 dropped pursuit at +15u (<28u -> M1 ONLY, not M2!)
        o_post[0, MOB_OFFSET + 0] = 1.0
        o_post[0, MOB_OFFSET + 1] = 6.0
        o_post[0, MOB_OFFSET + 2] = 3.0 / 25.0
        o_post[0, MOB_OFFSET + 4] = 3.0 / 25.0
        o_post[0, MOB_OFFSET + 12] = 1.0
        o_post[0, MOB_OFFSET + MOB_FEAT_DIM + 0] = 1.0
        o_post[0, MOB_OFFSET + MOB_FEAT_DIM + 1] = 6.0
        o_post[0, MOB_OFFSET + MOB_FEAT_DIM + 2] = 15.0 / 25.0
        o_post[0, MOB_OFFSET + MOB_FEAT_DIM + 12] = 0.0
        # Env 1 & 2: 2 clockworks (bishop=28, knight=26) in pre_obs; Env 1 kills bishop (rust_rew=0.60), Env 2 takes 3 hits first
        for ei in (1, 2):
            o_pre[ei, MOB_OFFSET + 0] = 1.0
            o_pre[ei, MOB_OFFSET + 1] = 28.0
            o_pre[ei, MOB_OFFSET + MOB_FEAT_DIM + 0] = 1.0
            o_pre[ei, MOB_OFFSET + MOB_FEAT_DIM + 1] = 26.0
            o_post[ei, MOB_OFFSET + 0] = 1.0
            o_post[ei, MOB_OFFSET + 1] = 26.0
        trk.hits_taken_ep[2] = 3  # >2 hits taken already
        b1 = trk.step(
            o_pre,
            o_post,
            np.array([0.0, 0.60, 0.60], dtype=np.float32),
            np.zeros(3, dtype=np.uint8),
            np.zeros(3, dtype=bool),
            rcfg,
        )
        self.assertAlmostEqual(float(b1[0]), rcfg.beefalo_split_m1_bonus, places=5)
        self.assertAlmostEqual(float(b1[1]), rcfg.clean_first_kill_bonus, places=5)
        self.assertAlmostEqual(float(b1[2]), 0.0, places=5)

        # Step 2: Env 0 partner drops out of 32u obs -> M2 (+5.0) & clean melee hit -> M3 (+6.0); Env 1 second kill pays 0 (one-shot!)
        o_post2 = np.zeros((3, OBS_DIM), dtype=np.float32)
        o_post2[0, MOB_OFFSET + 0] = 1.0
        o_post2[0, MOB_OFFSET + 1] = 6.0
        o_post2[0, MOB_OFFSET + 4] = 2.5 / 25.0
        o_post2[0, MOB_OFFSET + 12] = 1.0
        o_post2[0, MOB_OFFSET + 31] = 1.0  # in_melee_range
        b2 = trk.step(
            o_post,
            o_post2,
            np.array([0.08, 0.60, 0.0], dtype=np.float32),
            np.zeros(3, dtype=np.uint8),
            np.zeros(3, dtype=bool),
            rcfg,
        )
        self.assertAlmostEqual(
            float(b2[0]), rcfg.beefalo_split_m2_bonus + rcfg.beefalo_split_m3_bonus, places=5
        )
        self.assertAlmostEqual(float(b2[1]), 0.0, places=5)

        # Step 3: Repeating exact same isolated-hit state pays 0.0 (anti-farming), and done=1 resets tracker cleanly
        b3 = trk.step(
            o_post2,
            o_post2,
            np.array([0.08, 0.0, 0.0], dtype=np.float32),
            np.array([1, 0, 0], dtype=np.uint8),
            np.zeros(3, dtype=bool),
            rcfg,
        )
        self.assertAlmostEqual(float(b3[0]), 0.0, places=5)
        self.assertFalse(bool(trk.paid_m1[0]))
        self.assertFalse(bool(trk.seen_multi_beefalo[0]))

        # Verify evaluate_six_tier_balanced always stamps non-null hex hashes & honors singles_repeats
        from sim.combat_train.eval import evaluate_six_tier_balanced

        rep6 = evaluate_six_tier_balanced(
            "mock6",
            agent_kind="random",
            split="val",
            singles_repeats=1,
            env_factory=lambda cfg, n: _MockCombatVecEnv(cfg, n, max_ep_steps=4),
        )
        self.assertEqual(rep6["obs_schema_hash"], f"0x{EXPECTED_OBS_SCHEMA_HASH:016x}")
        self.assertEqual(rep6["engine_fingerprint"], f"0x{EXPECTED_ENGINE_FINGERPRINT:016x}")
        self.assertEqual(rep6["tiers"]["singles"]["n"], 39)

        # Cross-engine warm-start allows engine_fingerprint mismatch ONLY when opt-in & obs_schema_hash matches
        with tempfile.TemporaryDirectory() as td:
            ck_old = Path(td) / "old_rev.pt"
            m_tmp = CombatActorCritic(hidden_dim=256, d_model=64, num_attn_layers=1)
            save_checkpoint(ck_old, m_tmp, engine_fingerprint=EXPECTED_ENGINE_FINGERPRINT ^ 0x1234)
            with self.assertRaises(RuntimeError):
                load_checkpoint(ck_old, device="cpu")
            m_loaded, meta_loaded = load_checkpoint(
                ck_old, device="cpu", allow_engine_fingerprint_mismatch=True
            )
            self.assertEqual(meta_loaded["loaded_engine_fingerprint"], EXPECTED_ENGINE_FINGERPRINT ^ 0x1234)
            self.assertEqual(m_loaded.hidden_dim, 256)
            # obs_schema_hash mismatch MUST STILL fail even with allow_engine_fingerprint_mismatch=True!
            ck_bad_obs = Path(td) / "bad_obs.pt"
            save_checkpoint(ck_bad_obs, m_tmp, obs_schema_hash=EXPECTED_OBS_SCHEMA_HASH ^ 0xFF)
            with self.assertRaises(RuntimeError):
                load_checkpoint(ck_bad_obs, device="cpu", allow_engine_fingerprint_mismatch=True)

        # Surgical logit unburying clamps bias < -4.0 up to -1.5 and unburies all Stage 2 utility verbs
        m = CombatActorCritic(hidden_dim=256, d_model=64, num_attn_layers=1)
        with torch.no_grad():
            m.utility_verb_head.bias[5] = -6.0
            m.utility_verb_head.weight[12].fill_(2.0)
            m.utility_verb_head.bias[12] = -0.2
            m.utility_verb_head.bias[20] = -5.5  # PLAY_PANFLUTE
            m.ptr_bias.fill_(-5.0)
        info = unbury_utility_verbs(m)
        self.assertIn("UNEQUIP_HANDS", info["clamped_biases"])
        self.assertIn("PLAY_PANFLUTE", info["clamped_biases"])
        self.assertTrue(info["ptr_bias_clamped"])
        self.assertAlmostEqual(float(m.utility_verb_head.bias[5].item()), -1.5, places=5)
        self.assertAlmostEqual(float(m.ptr_bias.item()), -1.5, places=5)
        for v in CAVE_LIGHT_CYCLE_VERBS:
            self.assertGreaterEqual(float(m.utility_verb_head.bias[v].item()), 0.5 - 1e-6)
        for v in STAGE2_UNBURY_VERBS:
            self.assertGreaterEqual(float(m.utility_verb_head.bias[v].item()), 0.0 - 1e-6)
        self.assertAlmostEqual(float(m.utility_verb_head.weight[12].mean().item()), 1.0, places=5)

        # Verify eval.py labels scenario_id == 39 as `s1_engage_target_bystanders` (not `unknown_other`)
        from sim.combat_train.eval import summarize_by_key

        by_sp = summarize_by_key(
            [
                {"scenario_id": 39, "species_id": 39, "won": True, "hits_taken": 1},
                {"scenario_id": 40, "won": True, "hits_taken": 2},
                {"scenario_id": 5, "species_id": 5, "won": True, "hits_taken": 0},
            ],
            "species_id",
        )
        self.assertIn("s1_engage_target_bystanders", by_sp)
        self.assertNotIn("unknown_other", by_sp)
        self.assertNotIn("unknown", by_sp)
        self.assertIn("tallbird", by_sp)

    def test_curriculum_scheduler_and_ppo_smoke(self) -> None:
        from sim.combat_train.eval import TIER_SCENARIO_IDS

        sched = CurriculumScheduler(mode="auto")
        self.assertEqual(sched.current_stage, 1)
        # All 39 active Stage 1 scenarios must remain present (`24 = s1_monkey_normal` excluded)
        self.assertEqual(len(sched.scenario_weights), 39)
        self.assertNotIn("24", sched.scenario_weights)
        self.assertNotIn(24, TIER_SCENARIO_IDS["singles"])
        for w in sched.scenario_weights.values():
            self.assertGreaterEqual(w, 0.5)
            self.assertLessEqual(w, 2.5)

        # Rolling training episodes smoothly boost hard scenarios without ever dropping unseen ones
        sched.observe_train_episodes(
            [{"scenario_id": 0, "won": True, "hits_taken": 0}] * 30
            + [{"scenario_id": 26, "won": False, "hits_taken": 10}] * 30
        )
        self.assertEqual(len(sched.scenario_weights), 39)
        self.assertGreater(sched.scenario_weights["26"], sched.scenario_weights["0"])
        self.assertGreaterEqual(min(sched.scenario_weights.values()), 0.5)
        self.assertLessEqual(max(sched.scenario_weights.values()), 2.5)

        changed, st = sched.update_from_val_report(
            {
                "tiers": {"singles": {"win_rate": 0.94, "avg_hits_taken": 0.8}},
                "buried_verbs": [],
            }
        )
        self.assertTrue(changed)
        self.assertEqual(st, 2)
        self.assertEqual(len(sched.scenario_weights), 59)
        self.assertNotIn("24", sched.scenario_weights)

        changed2, st2 = sched.update_from_val_report(
            {
                "tiers": {
                    "singles": {"win_rate": 0.96, "avg_hits_taken": 0.7},
                    "groups": {"win_rate": 0.90, "avg_hits_taken": 1.4},
                },
                "buried_verbs": [],
            }
        )
        self.assertTrue(changed2)
        self.assertEqual(st2, 3)
        self.assertEqual(len(sched.scenario_weights), 67)
        self.assertNotIn("24", sched.scenario_weights)

        # End-to-end PPO + eval + Behavior Runner + resume smoke on mock env
        with tempfile.TemporaryDirectory() as td:
            ckpt = train_ppo(
                "smoke_run",
                stage="auto",
                hidden_dim=256,
                d_model=64,
                num_attn_layers=1,
                total_steps=256,
                num_envs=8,
                rollout_len=16,
                bptt_len=8,
                ppo_epochs=2,
                num_minibatches=2,
                eval_every=1,
                eval_seeds_per_tier=4,
                out_dir=td,
                device_str="cuda" if torch.cuda.is_available() else "cpu",
                env_factory=lambda cfg, n: _MockCombatVecEnv(cfg, n, max_ep_steps=8),
                stop_after_update=2,
            )
            self.assertTrue(ckpt.is_file())
            latest = Path(td) / "smoke_run" / "latest.pt"
            self.assertTrue(latest.is_file())

            # Resume for 1 more update
            ckpt2 = train_ppo(
                "smoke_run",
                stage="auto",
                total_steps=512,
                num_envs=8,
                rollout_len=16,
                bptt_len=8,
                ppo_epochs=1,
                num_minibatches=2,
                eval_every=10,
                out_dir=td,
                resume_ckpt=latest,
                device_str="cpu",
                env_factory=lambda cfg, n: _MockCombatVecEnv(cfg, n, max_ep_steps=8),
                stop_after_update=3,
            )
            self.assertTrue(ckpt2.is_file())

            # 4-Table Behavior Runner formatting check
            model, _ = load_checkpoint(ckpt2, device="cpu")
            rep = run_behavior_runner(
                "smoke_eval",
                agent_kind="policy",
                model=model,
                device="cpu",
                split="val",
                tiers=("singles", "groups"),
                seeds_per_tier=4,
                print_tables=False,
                env_factory=lambda cfg, n: _MockCombatVecEnv(cfg, n, max_ep_steps=8),
            )
            txt = format_behavior_runner_report(rep)
            self.assertIn("[Table 1]", txt)
            self.assertIn("[Table 2]", txt)
            self.assertIn("[Table 3]", txt)
            self.assertIn("[Table 4]", txt)

    def test_kickstart_bc_train_only_collection_and_bptt_training(self) -> None:
        from sim.combat_train import TRAIN_SEED_MIN, VAL_SEED_MIN
        from sim.combat_train.bc import (
            _assert_train_seeds,
            collect_filtered_episodes,
            pack_episodes_to_streams,
            train_bc,
        )

        # Leak guard rejects Val/Test seeds
        _assert_train_seeds([TRAIN_SEED_MIN, VAL_SEED_MIN - 1])
        with self.assertRaises(ValueError):
            _assert_train_seeds([VAL_SEED_MIN])

        # Collect filtered baseline & teacher trajectories on mock env (`split="train"` strictly!)
        seen_splits: list[str] = []

        def _mock_factory(cfg: CombatSimConfig, n: int):
            seen_splits.append(cfg.split)
            return _MockCombatVecEnv(cfg, n, max_ep_steps=6)

        eps_b, st_b = collect_filtered_episodes(
            [0, 1, 24],  # 24 (`s1_monkey_normal`) must be silently excluded!
            source="baseline",
            target_per_scenario=2,
            max_attempts_per_scenario=8,
            num_envs=4,
            env_factory=_mock_factory,
        )
        self.assertTrue(all(sp == "train" for sp in seen_splits))
        self.assertNotIn("24", st_b["by_scenario"])
        self.assertGreaterEqual(len(eps_b), 2)

        model = CombatActorCritic(hidden_dim=256, d_model=64, num_attn_layers=1)
        eps_t, _ = collect_filtered_episodes(
            [0],
            source="teacher",
            target_per_scenario=2,
            max_attempts_per_scenario=8,
            num_envs=4,
            teacher_model=model,
            device=torch.device("cpu"),
            env_factory=_mock_factory,
        )
        all_eps = eps_b + eps_t
        packed = pack_episodes_to_streams(
            all_eps, num_streams=2, bptt_len=8, rng=np.random.default_rng(7)
        )
        self.assertEqual(packed["obs"].shape[0] % 8, 0)
        self.assertEqual(float(packed["prev_done"][0, 0]), 1.0)

        with tempfile.TemporaryDirectory() as td:
            out_ckpt = Path(td) / "bc_test.pt"
            trained, meta = train_bc(
                all_eps,
                init_ckpt=None,
                out_ckpt=out_ckpt,
                epochs=2,
                num_streams=2,
                bptt_len=8,
                lr=1e-3,
                device_str="cpu",
                model_override=model,
            )
            self.assertTrue(out_ckpt.is_file())
            self.assertEqual(meta["kind"], "bc_kickstart")
            loaded, lmeta = load_checkpoint(out_ckpt, device="cpu")
            self.assertEqual(lmeta["episodes"], len(all_eps))
            self.assertEqual(loaded.hidden_dim, trained.hidden_dim)


class TestServeHTTP(unittest.TestCase):
    def test_loopback_http_security_pointer_target_and_handoff(self) -> None:
        model = CombatActorCritic(hidden_dim=256, d_model=64, num_attn_layers=1).eval()
        # Bias pointer attacks strongly so deterministic policy selects ATTACK_SLOT_0 when legal
        with torch.no_grad():
            model.utility_verb_head.bias.fill_(-10.0)
            model.ptr_bias.fill_(10.0)
        engine = CombatLivePolicyEngine(model, device="cpu", deterministic=True, handoff_clear_frames=2)

        with self.assertRaises(ValueError):
            create_combat_http_server(engine, host="0.0.0.0", port=0)

        server = create_combat_http_server(engine, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            def _req(method: str, path: str, body=None, headers=None):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                hdrs = {"Host": f"127.0.0.1:{port}"}
                if headers:
                    hdrs.update(headers)
                payload = None
                if body is not None:
                    payload = json.dumps(body).encode("utf-8")
                    hdrs["Content-Type"] = "application/json"
                    hdrs["Content-Length"] = str(len(payload))
                conn.request(method, path, body=payload, headers=hdrs)
                resp = conn.getresponse()
                data = json.loads(resp.read().decode("utf-8"))
                status = resp.status
                conn.close()
                return status, data

            # 1. Security: reject Origin header & bad Host header
            st, _ = _req("GET", "/health", headers={"Origin": "http://evil.example"})
            self.assertEqual(st, 403)
            st, _ = _req("GET", "/health", headers={"Host": "evil.example:8769"})
            self.assertEqual(st, 403)

            # 2. Health check
            st, health = _req("GET", "/health")
            self.assertEqual(st, 200)
            self.assertTrue(health["ok"])
            self.assertEqual(health["obs_schema_version"], "combat_v1")
            self.assertEqual(health["obs_dim"], OBS_DIM)
            self.assertEqual(health["verb_actions"], VERB_ACTIONS)

            # 3. Act with active goal target -> resolves exact pointer target_id!
            frame = {
                "session": "live-1",
                "sim_t": 50.0,
                "lc": "in_game",
                "goal": {"mode": "engage_target", "target_ids": ["99942"]},
                "p": {"x": 0.0, "z": 0.0, "hp": 150.0, "hands": "spear"},
                "mobs": [
                    {
                        "id": "99942",
                        "prefab": "spider",
                        "x": 2.0,
                        "z": 0.0,
                        "hostile": True,
                        "targeting": True,
                        "can_see": True,
                    }
                ],
                "hazards": [],
            }
            st, act = _req("POST", "/act", body=frame)
            self.assertEqual(st, 200)
            self.assertTrue(act["ok"])
            self.assertTrue(act["active"])
            self.assertEqual(act["verb"], ATTACK_SLOT_OFFSET)
            self.assertEqual(act["verb_name"], "ATTACK_SLOT_0")
            self.assertEqual(act["target_id"], "99942")
            self.assertFalse(act["handoff_ready"])
            self.assertIsNone(act["handoff_reason"])
            self.assertLess(act["move_dx"] ** 2 + act["move_dz"] ** 2, 1.01)

            # 4. Out-of-order minor (<1s) stale frame returns stale without resetting episode
            st, stale = _req("POST", "/act", body={**frame, "sim_t": 49.8})
            self.assertEqual(st, 200)
            self.assertTrue(stale.get("stale"))
            self.assertEqual(stale["episode_id"], act["episode_id"])

            # 5. Clear targets for 2 frames -> handoff_ready + explicit handoff_outcome="cleared"
            clear_frame = {**frame, "sim_t": 50.1, "mobs": []}
            _, r_c1 = _req("POST", "/act", body=clear_frame)
            self.assertFalse(r_c1["handoff_ready"])
            self.assertIsNone(r_c1["handoff_outcome"])
            _, r_c2 = _req("POST", "/act", body={**clear_frame, "sim_t": 50.2})
            self.assertTrue(r_c2["handoff_ready"])
            self.assertEqual(r_c2["handoff_reason"], "targets_cleared")
            self.assertEqual(r_c2["handoff_outcome"], "cleared")

            # 5b. Fatal / timeout / ghost / escape explicit handoff_outcome mapping
            _, r_dead = _req("POST", "/act", body={**frame, "sim_t": 50.3, "p": {**frame["p"], "hp": 0.0}})
            self.assertTrue(r_dead["handoff_ready"])
            self.assertEqual(r_dead["handoff_reason"], "player_dead")
            self.assertEqual(r_dead["handoff_outcome"], "death")

            _, r_to = _req(
                "POST",
                "/act",
                body={**frame, "sim_t": 50.4, "goal": {**frame["goal"], "time_budget_rem": 0.0}},
            )
            self.assertTrue(r_to["handoff_ready"])
            self.assertEqual(r_to["handoff_reason"], "time_budget_expired")
            self.assertEqual(r_to["handoff_outcome"], "timeout")

            _, r_ghost = _req("POST", "/act", body={**frame, "sim_t": 50.5, "lc": "ghost"})
            self.assertTrue(r_ghost["handoff_ready"])
            self.assertEqual(r_ghost["handoff_outcome"], "death")

            # 6. Reset bumps episode_id
            st, rst = _req("POST", "/reset", body={})
            self.assertEqual(st, 200)
            self.assertGreater(rst["episode_id"], act["episode_id"])

            # 7. CX-P2 & CX-P3g: combat_gen reset, seq deduplication, strict schema_version, full-precision compass vec
            dx2, dz2 = move_dir_to_vec(2)
            self.assertLess(abs(dx2 * dx2 + dz2 * dz2 - 1.0), 1e-12)

            st, bad_sv = _req("POST", "/act", body={**frame, "schema_version": "combat_v0"})
            self.assertEqual(st, 400)
            self.assertIn("schema_version", bad_sv.get("error", ""))

            st, g1 = _req("POST", "/act", body={**frame, "schema_version": "combat_v1", "combat_gen": 1, "seq": 10, "sim_t": 60.0})
            self.assertEqual(st, 200)
            self.assertEqual(g1["step"], 1)
            # Duplicate seq=10 -> stale without advancing step!
            st, g1_dup = _req("POST", "/act", body={**frame, "combat_gen": 1, "seq": 10, "sim_t": 60.1})
            self.assertEqual(st, 200)
            self.assertTrue(g1_dup.get("stale"))
            self.assertEqual(g1_dup["episode_id"], g1["episode_id"])
            self.assertEqual(g1_dup["step"], 1)
            # Out-of-order seq=9 with RPC -> stale without advancing step OR mutating tracker!
            st, g1_old = _req(
                "POST",
                "/act",
                body={
                    **frame,
                    "combat_gen": 1,
                    "seq": 9,
                    "sim_t": 60.2,
                    "rpcs": [{"rpc": "RightClick", "action": "TOSS", "x": 1.0, "z": 2.0}],
                },
            )
            self.assertEqual(st, 200)
            self.assertTrue(g1_old.get("stale"))
            self.assertEqual(g1_old["step"], 1)
            self.assertIsNone(engine.tracker.pending_toss, "Stale seq frame must NOT mutate tracker RPC state")
            # New encounter combat_gen=2 in same session -> resets GRU/tracker & bumps episode_id!
            st, g2 = _req("POST", "/act", body={**frame, "combat_gen": 2, "seq": 1, "sim_t": 60.3})
            self.assertEqual(st, 200)
            self.assertFalse(g2.get("stale", False))
            self.assertGreater(g2["episode_id"], g1["episode_id"])
            self.assertEqual(g2["step"], 1)
            # Delayed lower generation combat_gen=1 after combat_gen=2 -> stale without resetting GRU!
            st, g_delayed = _req("POST", "/act", body={**frame, "combat_gen": 1, "seq": 20, "sim_t": 60.4})
            self.assertEqual(st, 200)
            self.assertTrue(g_delayed.get("stale"))
            self.assertEqual(g_delayed["episode_id"], g2["episode_id"])
            self.assertEqual(g_delayed["step"], 1)
        finally:
            server.shutdown()
            server.server_close()


class TestEnvAndArenaContract(unittest.TestCase):
    def test_abi_and_sha_lock_validation(self) -> None:
        class _FakeLib:
            def __init__(self, obs_h, eng_fp, obs_d=OBS_DIM):
                self._oh = obs_h
                self._fp = eng_fp
                self._od = obs_d

            def combat_schema_hash(self):
                return self._oh

            def combat_engine_fingerprint(self):
                return self._fp

            def combat_abi_dims(self, out_ptr):
                d = out_ptr._obj
                d.obs_dim = self._od
                d.move_actions = MOVE_ACTIONS
                d.verb_actions = VERB_ACTIONS
                d.num_species = NUM_SPECIES
                d.num_hazard_kinds = NUM_HAZARD_KINDS
                d.num_unified_anims = NUM_UNIFIED_ANIMS

        info = _validate_combat_lib(_FakeLib(EXPECTED_OBS_SCHEMA_HASH, EXPECTED_ENGINE_FINGERPRINT))
        self.assertEqual(info["obs_dim"], OBS_DIM)
        with self.assertRaises(RuntimeError):
            _validate_combat_lib(_FakeLib(EXPECTED_OBS_SCHEMA_HASH ^ 0xFF, EXPECTED_ENGINE_FINGERPRINT))
        with self.assertRaises(RuntimeError):
            _validate_combat_lib(_FakeLib(EXPECTED_OBS_SCHEMA_HASH, EXPECTED_ENGINE_FINGERPRINT, obs_d=836))

    def test_arena_bank_sha256_when_present(self) -> None:
        for split in ("train", "val", "test"):
            p = default_arena_bank_path(split)
            if p.is_file():
                data = load_arena_bank_bytes(split=split, verify_sha256=True)
                self.assertTrue(data.startswith(b"DSTCA001"))

    def test_live_dll_smoke_when_present(self) -> None:
        dll = default_combat_lib_path()
        if not dll.is_file():
            self.skipTest(f"Rust DLL not built yet at {dll}")
        with CombatVecEnv(
            num_envs=4,
            num_threads=2,
            config=CombatSimConfig(stage=1, split="val", auto_reset=False),
        ) as env:
            self.assertEqual(env.scenario_count(), 68)
            self.assertTrue(len(env.scenario_name(0)) > 0)
            obs, mm, vm = env.reset([1_000_000, 1_000_001, 1_000_002, 1_000_003])
            self.assertEqual(obs.shape, (4, OBS_DIM))
            self.assertEqual(mm.shape, (4, MOVE_ACTIONS))
            self.assertEqual(vm.shape, (4, VERB_ACTIONS))
            self.assertTrue(np.all(np.isfinite(obs)))
            for _ in range(10):
                bm, bv = env.baseline_act()
                obs2, mm2, vm2, rew, dones, _ = env.step(bm, bv)
                self.assertEqual(obs2.shape, (4, OBS_DIM))
                self.assertTrue(np.all(np.isfinite(obs2)))
                self.assertTrue(np.all(np.isfinite(rew)))

        # Verify single-env replay JSON export compatible with sim/combat_viewer/index.html
        with tempfile.TemporaryDirectory() as td:
            rep_path = Path(td) / "smoke_replay.json"
            with CombatVecEnv(
                num_envs=1,
                num_threads=1,
                config=CombatSimConfig(stage=1, split="val", auto_reset=False, record_replay=True),
            ) as env1:
                env1.reset([1_000_010])
                for _ in range(25):
                    bm, bv = env1.baseline_act()
                    _, _, _, _, dones, _ = env1.step(bm, bv)
                    if dones[0]:
                        break
                env1.export_replay_json(0, rep_path)
            self.assertTrue(rep_path.is_file())
            payload = json.loads(rep_path.read_text(encoding="utf-8"))
            self.assertEqual(payload.get("format"), "dst_combat_sim_replay")
            self.assertEqual(payload.get("schema_version"), "combat_v1")
            self.assertGreater(len(payload.get("frames") or []), 0)

        # Live DLL + RTX 3070 CUDA PPO + Behavior Runner integration smoke
        with tempfile.TemporaryDirectory() as td:
            ckpt = train_ppo(
                "dll_smoke",
                stage="1",
                hidden_dim=256,
                d_model=128,
                num_attn_layers=2,
                total_steps=512,
                num_envs=16,
                num_threads=4,
                rollout_len=16,
                bptt_len=8,
                ppo_epochs=2,
                num_minibatches=2,
                eval_every=2,
                eval_seeds_per_tier=4,
                out_dir=td,
                device_str="cuda" if torch.cuda.is_available() else "cpu",
                stop_after_update=2,
            )
            self.assertTrue(ckpt.is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
