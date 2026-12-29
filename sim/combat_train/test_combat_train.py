"""Comprehensive test suite for `sim/combat_train/` (`combat_v2`, `OBS_DIM=948`, `VERB=44`).

Covers:
1. `CombatActorCritic` forward/backward, GRU reset equivalence, strict `-1e9` masking, checkpoints
2. Strict dual-pointer permutation equivariance of `ATTACK_SLOT_0..15` AND `PICKUP_LOOT_0..7` & invariance of ego heads
3. Real inference latency benchmarks (`< 2 ms` on RTX 3070 CUDA, `< 4 ms` on CPU)
4. `CombatFrameObsTracker` exact `combat_v2` (`OBS_DIM=948`, `VERB=44`) parity:
   - Abstract weapon/armor/speed/craft attributes (`pickaxe`, `cane`, `nightsword`, `armormarble`, `ruins_bat`)
   - Dedicated `loot_tokens[8, 12]` (dropped gear, urgent `meat`/`pigskin`, mob contest `10u`/`30u`, fire danger, `animal`/`bird` exclusion)
   - `frankenpig` Pan Flute immunity vs susceptible `werepig`/`monkey_nightmare`
   - `blue_cap_cooked` excluded from HP heals
   - Monotonic `UNIFIED_ANIM` timers (`atk2_pre->atk2_loop`, `unhide`/`emerge`->`RECOVERY`)
   - `bishop_targeting_fx` / `bishop_charge2_fx`, client-derived `ROOK_CHARGE_LANE`, burning `slurtle`
   - `slurper` `DETACH_HEAD`, `icehound` cold chill, `proj > 0` 16-ray clearance, `build_loop` busy mask
5. `ppo.py` FastStack BF16/GPU-GAE/BPTT + CurriculumScheduler (`75` active scenarios) + HWM milestones +
   `#219` P1-3 `--resume` frozen KL ref restoration
6. `eval.py` & `behavior_runner.py` 4-Table rendering, gear/craft/loot census, & 32-case `run_standoff_probe`
7. `serve.py` loopback HTTP server (`GET /health`, `POST /reset`, `POST /act`, `403` security, pointer resolution)
8. `env.py` SHA lock enforcement, `DSTCA001` arena bank SHA-256 verification, & live `rev 8` DLL smoke test
"""

from __future__ import annotations

import http.client
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import torch

from sim.combat_train import (
    ANIM_BURROW_OR_TELEPORT,
    ANIM_HIT_FLINCH,
    ANIM_IDLE,
    ANIM_MOVE,
    ANIM_OTHER,
    ANIM_RECOVERY,
    ANIM_SHELL_HIDE,
    ANIM_WINDUP,
    ATTACK_SLOT_OFFSET,
    EXPECTED_ENGINE_FINGERPRINT,
    EXPECTED_OBS_SCHEMA_HASH,
    GOAL_DEFEND_ONLY,
    GOAL_ENGAGE_TARGET,
    GOAL_OFFSET,
    HANDS_ROLE_LIGHT,
    HANDS_ROLE_MELEE,
    HANDS_ROLE_SPEED_TOOL,
    HAZARD_FEAT_DIM,
    HAZARD_OFFSET,
    HAZ_BISHOP_BLAST_FX,
    HAZ_BISHOP_TARGET_FX,
    HAZ_DESTRUCTIBLE_OBSTACLE,
    HAZ_FALLING_DEBRIS,
    HAZ_HOUNDFIRE_OR_FIRE,
    HAZ_PERMANENT_BARRIER,
    HAZ_ROOK_CHARGE_LANE,
    HAZ_SPIDERWEB_ZONE,
    HAZ_WATER_OR_POND,
    LOOT_DROPPED_GEAR,
    LOOT_FEAT_DIM,
    LOOT_OFFSET,
    LOOT_SLOT_OFFSET,
    LOOT_URGENT_MEAT_PIGSKIN,
    MAX_HAZARDS,
    MAX_LOOT,
    MAX_MOBS,
    MOB_FEAT_DIM,
    MOB_OFFSET,
    MOVE_ACTIONS,
    NUM_HAZARD_KINDS,
    NUM_LOOT_KINDS,
    NUM_SPECIES,
    NUM_UNIFIED_ANIMS,
    OBS_DIM,
    OBS_SCHEMA_VERSION,
    RAY_OFFSET,
    SCENARIO_COUNT,
    SELF_OFFSET,
    SPECIES_NAME_TO_ID,
    UTILITY_VERBS,
    V_CRAFT_ARMOR,
    V_CRAFT_TORCH,
    V_CRAFT_WEAPON,
    V_DETACH_HEAD,
    V_DROP_LANTERN,
    V_EAT_HEAL_MEAT,
    V_EAT_HEAL_QUICK,
    V_EQUIP_BEST_BODY_ARMOR,
    V_EQUIP_BEST_HEAD_ARMOR,
    V_EQUIP_BEST_WEAPON,
    V_EQUIP_SPEED_ITEM,
    V_NONE,
    V_PICKUP_LANTERN,
    V_PICKUP_TORCH,
    V_PLAY_PANFLUTE,
    V_TOSS_TORCH,
    VERB_ACTIONS,
    attack_slot_verb,
    loot_slot_verb,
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
    CombatSimConfig,
    CombatVecEnv,
    _validate_combat_lib,
    default_arena_bank_path,
    default_combat_lib_path,
    load_arena_bank_bytes,
)
from sim.combat_train.eval import evaluate_six_tier_balanced, run_standoff_probe, summarize_by_key
from sim.combat_train.model import (
    CUDAGraphInferenceRunner,
    CUDAGraphRolloutRunner,
    CombatActorCritic,
    compute_move_causal_mask,
    configure_torch_fast,
    fast_masked_eval,
    fast_masked_sample,
    forward_kl_masked,
    load_checkpoint,
    load_checkpoint_with_training_state,
    make_adam_fast,
    make_autocast,
    masked_logits,
    resize_species_embedding_state_dict,
    save_checkpoint,
)
from sim.combat_train.ppo import (
    CAVE_LIGHT_CYCLE_VERBS,
    STAGE2_UNBURY_VERBS,
    CombatRewardConfig,
    CurriculumScheduler,
    HwmMilestoneTracker,
    compute_cached_ref_log_probs,
    compute_combat_shaping,
    compute_combat_shaping_batch,
    compute_gae_gpu,
    compute_scheduled_kl,
    enforce_survival_verb_bias_floor,
    enforce_survival_verb_bias_floor_fast,
    forward_kl_from_ref_logp,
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
    # Self[68] + Goal[16] = 84
    obs[:, :84] = rng.uniform(-0.5, 0.5, size=(batch_size, 84)).astype(np.float32)
    obs[:, SELF_OFFSET + 0] = 0.95
    obs[:, GOAL_OFFSET + GOAL_ENGAGE_TARGET] = 1.0
    for b in range(batch_size):
        # Populate 6 valid mobs in slots 0..5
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
        # Populate 4 valid loot tokens in slots 0..3
        for k in range(4):
            off = LOOT_OFFSET + k * LOOT_FEAT_DIM
            obs[b, off + 0] = 1.0
            obs[b, off + 1] = float(rng.integers(0, NUM_LOOT_KINDS))
            obs[b, off + 2 : off + LOOT_FEAT_DIM] = rng.uniform(0.0, 1.0, size=(LOOT_FEAT_DIM - 2,)).astype(np.float32)
    obs[:, RAY_OFFSET:] = rng.uniform(0.0, 1.0, size=(batch_size, 64)).astype(np.float32)
    return torch.from_numpy(obs)


class _MockCombatVecEnv:
    """Fast deterministic mock environment matching `CombatVecEnv` interface (`combat_v2`)."""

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
        verbs = np.where(
            self._step_counts % 3 == 0,
            ATTACK_SLOT_OFFSET,
            np.where(self._step_counts % 3 == 1, LOOT_SLOT_OFFSET, 0),
        ).astype(np.uint8)
        return moves, verbs

    def _make_state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        obs = _make_synthetic_obs(self.num_envs, seed=int(self._rng.integers(0, 10000))).numpy()
        mm = np.ones((self.num_envs, MOVE_ACTIONS), dtype=np.uint8)
        vm = np.zeros((self.num_envs, VERB_ACTIONS), dtype=np.uint8)
        vm[:, 0] = 1
        vm[:, V_EQUIP_BEST_WEAPON] = 1
        vm[:, V_CRAFT_ARMOR] = 1
        vm[:, ATTACK_SLOT_OFFSET : ATTACK_SLOT_OFFSET + 6] = 1
        vm[:, LOOT_SLOT_OFFSET : LOOT_SLOT_OFFSET + 4] = 1
        return obs, mm, vm

    def reset(self, seeds) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self._seeds = np.asarray(seeds, dtype=np.uint64)
        self._step_counts.fill(0)
        self._rng = np.random.default_rng(int(self._seeds[0]) + 17)
        return self._make_state()

    def step(self, moves, verbs, collect_infos: bool = True):
        self._step_counts += 1
        v_arr = np.asarray(verbs)
        rew = np.where(
            (v_arr >= ATTACK_SLOT_OFFSET) & (v_arr < LOOT_SLOT_OFFSET),
            0.25,
            np.where(v_arr >= LOOT_SLOT_OFFSET, 0.15, -0.01),
        ).astype(np.float32)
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

    def test_dual_pointer_permutation_equivariance_and_invariance(self) -> None:
        torch.manual_seed(42)
        model = CombatActorCritic(hidden_dim=256, use_gru=True).eval()
        obs = _make_synthetic_obs(batch_size=3, seed=77)

        # Permute all 16 mob slots, all 12 hazard slots, AND all 8 loot slots arbitrarily!
        mob_perm = [14, 2, 11, 0, 7, 4, 15, 1, 9, 3, 12, 5, 13, 6, 8, 10]
        haz_perm = [9, 0, 11, 3, 5, 1, 7, 2, 10, 4, 8, 6]
        loot_perm = [5, 0, 7, 2, 4, 1, 6, 3]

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

        loot_orig = obs[:, LOOT_OFFSET : LOOT_OFFSET + MAX_LOOT * LOOT_FEAT_DIM].view(
            3, MAX_LOOT, LOOT_FEAT_DIM
        )
        loot_shuffled = torch.zeros_like(loot_orig)
        for old_k, new_k in enumerate(loot_perm):
            loot_shuffled[:, new_k, :] = loot_orig[:, old_k, :]
        obs_perm[:, LOOT_OFFSET : LOOT_OFFSET + MAX_LOOT * LOOT_FEAT_DIM] = loot_shuffled.reshape(3, -1)

        with torch.no_grad():
            m1, v1, val1, _ = model.forward_step(obs)
            m2, v2, val2, _ = model.forward_step(obs_perm)

        # Move head, utility verbs [0..20], and value must be strictly permutation-invariant
        self.assertLess(float((m1 - m2).abs().max().item()), 1e-4)
        self.assertLess(float((v1[:, :UTILITY_VERBS] - v2[:, :UTILITY_VERBS]).abs().max().item()), 1e-4)
        self.assertLess(float((val1 - val2).abs().max().item()), 1e-4)

        # Attack pointer logits [20..35] must be strictly permutation-equivariant
        atk1 = v1[:, ATTACK_SLOT_OFFSET:LOOT_SLOT_OFFSET]
        atk2 = v2[:, ATTACK_SLOT_OFFSET:LOOT_SLOT_OFFSET]
        for old_k in range(6):
            new_k = mob_perm[old_k]
            diff = float((atk1[:, old_k] - atk2[:, new_k]).abs().max().item())
            self.assertLess(diff, 1e-4, f"Attack pointer equivariance violated {old_k}->{new_k}: {diff}")

        # Loot pointer logits [36..43] must be strictly permutation-equivariant
        lp1 = v1[:, LOOT_SLOT_OFFSET:]
        lp2 = v2[:, LOOT_SLOT_OFFSET:]
        for old_k in range(4):
            new_k = loot_perm[old_k]
            diff = float((lp1[:, old_k] - lp2[:, new_k]).abs().max().item())
            self.assertLess(diff, 1e-4, f"Loot pointer equivariance violated {old_k}->{new_k}: {diff}")

    def test_strict_masking_and_zero_nan_terminal(self) -> None:
        logits = torch.randn(16, VERB_ACTIONS)
        mask = torch.zeros(16, VERB_ACTIONS, dtype=torch.uint8)
        mask[:, 0] = 1
        mask[:, ATTACK_SLOT_OFFSET] = 1
        mask[:, LOOT_SLOT_OFFSET] = 1
        for _ in range(50):
            act, lp = fast_masked_sample(logits, mask, deterministic=False)
            self.assertTrue(torch.all((act == 0) | (act == ATTACK_SLOT_OFFSET) | (act == LOOT_SLOT_OFFSET)))
            self.assertTrue(torch.all(torch.isfinite(lp)))

        dead_mask = torch.zeros(4, VERB_ACTIONS, dtype=torch.uint8)
        act_d, lp_d = fast_masked_sample(logits[:4], dead_mask, deterministic=True)
        _, ent_d, _ = fast_masked_eval(logits[:4], act_d, dead_mask)
        self.assertTrue(torch.all(act_d == 0))
        self.assertTrue(torch.all(torch.isfinite(lp_d)))
        self.assertTrue(torch.all(torch.isfinite(ent_d)))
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

            with self.assertRaises(RuntimeError):
                load_checkpoint(ckpt_p, expected_obs_schema_hash=EXPECTED_OBS_SCHEMA_HASH ^ 1)
            with self.assertRaises(RuntimeError):
                load_checkpoint(ckpt_p, expected_engine_fingerprint=EXPECTED_ENGINE_FINGERPRINT ^ 1)

    def test_inference_latency_cpu_and_cuda(self) -> None:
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

        if torch.cuda.is_available():
            dev = torch.device("cuda")
            configure_torch_fast(dev)
            model_gpu = CombatActorCritic(hidden_dim=384, use_gru=True).to(dev).eval()
            obs_gpu = obs_cpu.to(dev)
            mm_gpu = mm_cpu.to(dev)
            vm_gpu = vm_cpu.to(dev)
            h_gpu = model_gpu.init_hidden(1, dev)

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

    def test_species_emb_warmstart_resize_40_to_42(self) -> None:
        torch.manual_seed(77)
        m40 = CombatActorCritic(d_model=64, hidden_dim=128, num_attn_layers=1, num_species=40).eval()
        obs39 = _make_synthetic_obs(batch_size=2, seed=41)
        # Keep mob species strictly in 0..39 for bit-exact preservation check
        for b in range(2):
            for k in range(6):
                off = MOB_OFFSET + k * MOB_FEAT_DIM
                obs39[b, off + 1] = float((k * 5 + b) % 40)
        with torch.no_grad():
            m_ref, v_ref, val_ref, h_ref = m40.forward_step(obs39)

        with tempfile.TemporaryDirectory() as td:
            ckpt40 = Path(td) / "actor_40sp.pt"
            save_checkpoint(
                ckpt40,
                m40,
                metadata={"rev": 11},
                obs_schema_hash=EXPECTED_OBS_SCHEMA_HASH ^ 0x1111,
                engine_fingerprint=EXPECTED_ENGINE_FINGERPRINT ^ 0x2222,
            )
            # Strict default load must reject schema/species mismatch
            with self.assertRaises(RuntimeError):
                load_checkpoint(ckpt40, target_num_species=42)
            with self.assertRaises(RuntimeError):
                load_checkpoint(
                    ckpt40,
                    allow_obs_schema_mismatch=True,
                    allow_engine_fingerprint_mismatch=True,
                    allow_species_resize=False,
                    target_num_species=42,
                )
            # Opt-in 40 -> 42 warm-start copies 0..39 verbatim and initializes 40..41 from mean(tallbird=5, beefalo=6)
            m42, meta = load_checkpoint(
                ckpt40,
                allow_obs_schema_mismatch=True,
                allow_engine_fingerprint_mismatch=True,
                allow_species_resize=True,
                target_num_species=42,
            )
            self.assertEqual(m42.num_species, 42)
            self.assertEqual(tuple(m42.species_emb.weight.shape), (42, m40.species_emb_dim))
            self.assertEqual(meta.get("resized_species_emb"), (40, 42))
            self.assertTrue(torch.equal(m42.species_emb.weight[:40], m40.species_emb.weight))
            expected_prior = 0.5 * (m40.species_emb.weight[5] + m40.species_emb.weight[6])
            self.assertTrue(torch.allclose(m42.species_emb.weight[40], expected_prior, atol=1e-6))
            self.assertTrue(torch.allclose(m42.species_emb.weight[41], expected_prior, atol=1e-6))

            # Bit-identical inference on all existing species 0..39
            m42.eval()
            with torch.no_grad():
                m_new, v_new, val_new, h_new = m42.forward_step(obs39)
            self.assertLess(float((m_ref - m_new).abs().max()), 1e-6)
            self.assertLess(float((v_ref - v_new).abs().max()), 1e-6)
            self.assertLess(float((val_ref - val_new).abs().max()), 1e-6)
            self.assertLess(float((h_ref - h_new).abs().max()), 1e-6)

            # Forward + backward work cleanly with species 40 & 41
            obs42 = obs39.clone()
            obs42[0, MOB_OFFSET + 1] = 40.0
            obs42[1, MOB_OFFSET + 1] = 41.0
            m42.train()
            ml, vl, v, _ = m42.forward_step(obs42)
            (ml.sum() + vl.sum() + v.sum()).backward()
            self.assertTrue(torch.isfinite(m42.species_emb.weight.grad).all())
            self.assertGreater(float(m42.species_emb.weight.grad[40].abs().sum()), 0.0)
            self.assertGreater(float(m42.species_emb.weight.grad[41].abs().sum()), 0.0)

            # Shrinking 42 -> 40 must always fail fast
            with self.assertRaises(ValueError):
                resize_species_embedding_state_dict(m42.state_dict(), 40)

    def test_mps_bf16_autocast_helpers(self) -> None:
        from contextlib import nullcontext
        from types import SimpleNamespace
        from unittest import mock

        self.addCleanup(torch.set_float32_matmul_precision, torch.get_float32_matmul_precision())

        mps_dev = torch.device("mps")
        cpu_dev = torch.device("cpu")

        self.assertFalse(configure_torch_fast(cpu_dev))
        self.assertIsInstance(make_autocast(cpu_dev, True), nullcontext)
        self.assertIsInstance(make_autocast(mps_dev, False), nullcontext)

        # Missing torch.backends.mps backend
        with mock.patch.object(torch.backends, "mps", None, create=True):
            self.assertFalse(configure_torch_fast(mps_dev))
            self.assertIsInstance(make_autocast(mps_dev, True), nullcontext)

        # Unavailable MPS hardware
        unavail_mps = SimpleNamespace(is_available=lambda: False, is_macos_or_newer=lambda *_: True)
        with mock.patch.object(torch.backends, "mps", unavail_mps, create=True):
            self.assertFalse(configure_torch_fast(mps_dev))
            self.assertIsInstance(make_autocast(mps_dev, True), nullcontext)

        # macOS < 14 (no Metal BF16)
        old_macos_mps = SimpleNamespace(is_available=lambda: True, is_macos_or_newer=lambda *_: False)
        with mock.patch.object(torch.backends, "mps", old_macos_mps, create=True):
            self.assertFalse(configure_torch_fast(mps_dev))
            self.assertIsInstance(make_autocast(mps_dev, True), nullcontext)

        ready_mps = SimpleNamespace(is_available=lambda: True, is_macos_or_newer=lambda maj, min_=0: (maj, min_) <= (14, 0))

        # PyTorch build missing torch.amp.is_autocast_available (e.g., PyTorch <= 2.3)
        missing_amp_probe = SimpleNamespace(autocast=mock.MagicMock())
        with (
            mock.patch.object(torch.backends, "mps", ready_mps, create=True),
            mock.patch.object(torch, "amp", missing_amp_probe, create=True),
        ):
            self.assertFalse(configure_torch_fast(mps_dev))
            self.assertIsInstance(make_autocast(mps_dev, True), nullcontext)
            missing_amp_probe.autocast.assert_not_called()

        # PyTorch without MPS AMP support
        no_mps_amp = SimpleNamespace(is_autocast_available=lambda _: False, autocast=mock.MagicMock())
        with (
            mock.patch.object(torch.backends, "mps", ready_mps, create=True),
            mock.patch.object(torch, "amp", no_mps_amp, create=True),
        ):
            self.assertFalse(configure_torch_fast(mps_dev))
            self.assertIsInstance(make_autocast(mps_dev, True), nullcontext)
            no_mps_amp.autocast.assert_not_called()

        # PyTorch build that disables BF16 MPS autocast (_enabled=False)
        disabled_ctx = SimpleNamespace(device="mps", fast_dtype=torch.bfloat16, _enabled=False)
        disabled_amp = SimpleNamespace(
            is_autocast_available=lambda dev: dev == "mps",
            autocast=mock.MagicMock(return_value=disabled_ctx),
        )
        with (
            mock.patch.object(torch.backends, "mps", ready_mps, create=True),
            mock.patch.object(torch, "amp", disabled_amp, create=True),
        ):
            self.assertFalse(configure_torch_fast(mps_dev))
            self.assertIsInstance(make_autocast(mps_dev, True), nullcontext)

        # PyTorch build that raises on MPS autocast construction
        raising_amp = SimpleNamespace(
            is_autocast_available=lambda dev: dev == "mps",
            autocast=mock.MagicMock(side_effect=RuntimeError("unsupported")),
        )
        with (
            mock.patch.object(torch.backends, "mps", ready_mps, create=True),
            mock.patch.object(torch, "amp", raising_amp, create=True),
        ):
            self.assertFalse(configure_torch_fast(mps_dev))
            self.assertIsInstance(make_autocast(mps_dev, True), nullcontext)

        # Full supported MPS BF16 path
        enabled_ctx = SimpleNamespace(device="mps", fast_dtype=torch.bfloat16, _enabled=True)
        mock_ac = mock.MagicMock(return_value=enabled_ctx)
        supported_amp = SimpleNamespace(
            is_autocast_available=lambda dev: dev == "mps",
            autocast=mock_ac,
        )
        with (
            mock.patch.object(torch.backends, "mps", ready_mps, create=True),
            mock.patch.object(torch, "amp", supported_amp, create=True),
        ):
            self.assertTrue(configure_torch_fast(mps_dev))
            self.assertIs(make_autocast(mps_dev, True), enabled_ctx)
            mock_ac.assert_called_with("mps", dtype=torch.bfloat16)

    def test_mps_bf16_autocast_live_matmul(self) -> None:
        self.addCleanup(torch.set_float32_matmul_precision, torch.get_float32_matmul_precision())
        mps_dev = torch.device("mps")
        if not configure_torch_fast(mps_dev):
            self.skipTest("MPS BF16 autocast not available")
        a = torch.randn((4, 4), device=mps_dev, dtype=torch.float32)
        b = torch.randn((4, 4), device=mps_dev, dtype=torch.float32)
        with make_autocast(mps_dev, True):
            self.assertTrue(torch.is_autocast_enabled("mps"))
            out = a @ b
        self.assertEqual(out.dtype, torch.bfloat16)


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
                "loot_mode": "urgent_only",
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
            "loot": [],
            "rpcs": [],
        }
        fr.update(overrides)
        return fr

    def test_abstract_weapons_armor_speed_craft_and_loot_tokens(self) -> None:
        tracker = CombatFrameObsTracker()
        # 3-use pickaxe in hands + nightsword + cane + armormarble in inv, plus contested meat & fire-endangered pigskin + live robin!
        fr = self._base_frame(
            mobs=[
                {"id": "wp1", "prefab": "pigman", "werepig": True, "x": 4.0, "z": 0.0, "hostile": True, "targeting": True},
            ],
            hazards=[
                {"id": "hf1", "prefab": "houndfire", "x": -3.0, "z": 0.0, "r": 3.0},
            ],
            loot=[
                {"id": "bird1", "prefab": "robin", "x": 1.0, "z": 0.0, "tags": ["bird", "animal"]},
                {"id": "gear1", "prefab": "footballhat", "x": 2.0, "z": 0.0, "dropped_gear": True},
                {"id": "m1", "prefab": "meat", "x": 3.0, "z": 0.0},
                {"id": "ps1", "prefab": "pigskin", "x": -2.5, "z": 0.0},
                {"id": "sk1", "prefab": "silk", "x": 4.0, "z": 1.0},
            ],
        )
        fr["goal"]["loot_mode"] = "wanted"
        fr["goal"]["want_loot_urgent"] = ["meat", "pigskin"]
        fr["goal"]["want_loot_optional"] = ["silk"]
        fr["p"]["hands"] = "pickaxe"
        fr["p"]["hands_pct"] = 3.0 / 33.0
        fr["p"]["body"] = "armormarble"
        fr["p"]["body_pct"] = 0.5
        fr["p"]["inv"]["items"] = [
            {"prefab": "nightsword", "pct": 1.0},
            {"prefab": "cane", "pct": 1.0},
            {"prefab": "ruinshat", "pct": 1.0},
        ]
        fr["p"]["inv"]["can_craft_weapon"] = True
        fr["p"]["inv"]["can_craft_spear"] = True
        fr["p"]["inv"]["can_craft_head_armor"] = True

        res = tracker.extract_frame(fr)
        # Equipped 3-use pickaxe + armormarble (0.70x speed, 0.95 absorb)
        self.assertAlmostEqual(float(res.obs[SELF_OFFSET + 7]), 0.70, places=4)
        self.assertEqual(float(res.obs[SELF_OFFSET + 26 + HANDS_ROLE_MELEE]), 1.0)
        self.assertAlmostEqual(float(res.obs[SELF_OFFSET + 30]), 27.2 / 60.0, places=4)
        self.assertAlmostEqual(float(res.obs[SELF_OFFSET + 32]), 3.0 / 50.0, places=4)
        self.assertAlmostEqual(float(res.obs[SELF_OFFSET + 36]), 68.0 / 60.0, places=4)  # best_inv=nightsword
        self.assertEqual(float(res.obs[SELF_OFFSET + 40]), 1.0)  # has_speed_item (cane)
        self.assertAlmostEqual(float(res.obs[SELF_OFFSET + 41]), 0.25, places=4)
        self.assertAlmostEqual(float(res.obs[SELF_OFFSET + 44]), 0.95, places=4)  # armormarble absorb
        self.assertAlmostEqual(float(res.obs[SELF_OFFSET + 48]), 0.90, places=4)  # spare ruinshat absorb
        self.assertAlmostEqual(float(res.obs[SELF_OFFSET + 67]), 34.0 / 60.0, places=4)  # craft spear

        # Abstract utility masks all legal
        self.assertEqual(int(res.verb_mask[V_EQUIP_BEST_WEAPON]), 1)
        self.assertEqual(int(res.verb_mask[V_EQUIP_SPEED_ITEM]), 1)
        self.assertEqual(int(res.verb_mask[V_EQUIP_BEST_HEAD_ARMOR]), 1)
        self.assertEqual(int(res.verb_mask[V_CRAFT_ARMOR]), 1)
        self.assertEqual(int(res.verb_mask[V_CRAFT_WEAPON]), 1)

        # Robin excluded! Slots sorted: gear1 (tier 0), ps1/m1 (tier 1), sk1 (tier 2)
        self.assertNotIn("bird1", res.loot_guids)
        self.assertEqual(res.loot_guids[0], "gear1")
        self.assertEqual(res.loot_kinds[0], LOOT_DROPPED_GEAR)
        self.assertEqual(int(res.verb_mask[loot_slot_verb(0)]), 1)
        self.assertIn("m1", res.loot_guids[:4])
        self.assertIn("ps1", res.loot_guids[:4])
        self.assertIn("sk1", res.loot_guids[:4])
        m1_idx = res.loot_guids.index("m1")
        ps1_idx = res.loot_guids.index("ps1")
        self.assertEqual(float(res.obs[LOOT_OFFSET + m1_idx * LOOT_FEAT_DIM + 8]), 1.0, "meat <=10u from werepig must be contested")
        self.assertEqual(float(res.obs[LOOT_OFFSET + m1_idx * LOOT_FEAT_DIM + 9]), 1.0, "meat must be edible_by_mobs")
        self.assertEqual(float(res.obs[LOOT_OFFSET + ps1_idx * LOOT_FEAT_DIM + 10]), 1.0, "pigskin <=3.5u from houndfire must set in_fire_danger")
        self.assertEqual(int(res.verb_mask[loot_slot_verb(m1_idx)]), 1)
        self.assertEqual(int(res.verb_mask[loot_slot_verb(res.loot_guids.index("sk1"))]), 1)

        # Equipped cane gives 1.25x speed & HANDS_ROLE_SPEED_TOOL; nightsword gives san_drain=20/60=0.3333/s
        fr2 = self._base_frame(sim_t=10.1)
        fr2["p"]["hands"] = "cane"
        res2 = tracker.extract_frame(fr2)
        self.assertAlmostEqual(float(res2.obs[SELF_OFFSET + 7]), 1.25, places=4)
        self.assertEqual(float(res2.obs[SELF_OFFSET + 26 + HANDS_ROLE_SPEED_TOOL]), 1.0)
        fr3 = self._base_frame(sim_t=10.2)
        fr3["p"]["hands"] = "nightsword"
        res3 = tracker.extract_frame(fr3)
        self.assertAlmostEqual(float(res3.obs[SELF_OFFSET + 35]), 20.0 / 60.0, places=4)

        # P0-3 / P1 parity regressions (#264):
        # 1) Lua `pct` key < 0.20 spoiled heals strictly excluded from verbs 14/15
        self.assertEqual(
            count_heal_items([{"prefab": "trailmix", "count": 2, "pct": 0.15}, {"prefab": "perogies", "count": 1, "pct": 0.19}]),
            (0, 0),
        )
        # 2) Road + Web: web overrides road (0.60, NOT 1.30 * 0.60 = 0.78)
        fr_rw = self._base_frame(sim_t=10.3)
        fr_rw["p"]["hands"] = "axe"
        fr_rw["p"]["body"] = "armorwood"
        fr_rw["p"]["on_road"] = True
        fr_rw["p"]["on_web"] = True
        res_rw = tracker.extract_frame(fr_rw)
        self.assertAlmostEqual(float(res_rw.obs[SELF_OFFSET + 7]), 0.60, places=4)
        # 3) Verb 2 (EQUIP_SPEED_ITEM): supports both `ruins_bat` (1.10x) & `cane` (1.25x) strictly > cur_speed + 0.01
        fr_spd = self._base_frame(sim_t=10.4)
        fr_spd["p"]["hands"] = "axe"
        fr_spd["p"]["inv"]["items"] = [{"prefab": "ruins_bat", "count": 1, "pct": 0.9}]
        self.assertEqual(int(tracker.extract_frame(fr_spd).verb_mask[V_EQUIP_SPEED_ITEM]), 1)
        fr_spd["p"]["hands"] = "ruins_bat"
        fr_spd["p"]["inv"]["items"] = []
        self.assertEqual(int(tracker.extract_frame(fr_spd).verb_mask[V_EQUIP_SPEED_ITEM]), 0)
        fr_spd["p"]["inv"]["items"] = [{"prefab": "cane", "count": 1, "pct": 1.0}]
        self.assertEqual(int(tracker.extract_frame(fr_spd).verb_mask[V_EQUIP_SPEED_ITEM]), 1)
        # 4) Verbs 3/4: require best_spare.pct > cur.pct + 0.15 when same absorb & cur.pct < 0.25
        fr_arm = self._base_frame(sim_t=10.5)
        fr_arm["p"]["head"] = "footballhat"
        fr_arm["p"]["head_pct"] = 0.20
        fr_arm["p"]["inv"]["items"] = [{"prefab": "footballhat", "count": 1, "pct": 0.30}]
        self.assertEqual(int(tracker.extract_frame(fr_arm).verb_mask[V_EQUIP_BEST_HEAD_ARMOR]), 0)
        fr_arm["p"]["inv"]["items"] = [{"prefab": "footballhat", "count": 1, "pct": 0.50}]
        self.assertEqual(int(tracker.extract_frame(fr_arm).verb_mask[V_EQUIP_BEST_HEAD_ARMOR]), 1)

    def test_lightninggoat_normal_and_charged_species_anims_and_panflute(self) -> None:
        self.assertEqual(NUM_SPECIES, 43)
        self.assertEqual(SPECIES_NAME_TO_ID["lightninggoat"], 40)
        self.assertEqual(SPECIES_NAME_TO_ID["lightninggoat_charged"], 41)
        self.assertEqual(detect_species_id("lightninggoat", {}), 40)
        self.assertEqual(detect_species_id("lightninggoat", {"tags": ["charged"]}), 41)
        self.assertEqual(detect_species_id("lightninggoat", {"build": "lightning_goat_shocked_build"}), 41)
        self.assertEqual(detect_species_id("lightninggoat", {"electricdamageimmune": True}), 41)
        self.assertEqual(detect_species_id("lightninggoat", {"variant": True}), 41)
        self.assertTrue(is_panflute_susceptible(40))
        self.assertTrue(is_panflute_susceptible(41))

        # Volt Goat Build 768999 anim mappings (#397)
        self.assertEqual(map_unified_anim("walk", 40), ANIM_MOVE)
        self.assertEqual(map_unified_anim("bleet", 40), ANIM_IDLE)
        self.assertEqual(map_unified_anim("taunt_pre", 41), ANIM_RECOVERY)
        self.assertEqual(map_unified_anim("taunt_pst", 41), ANIM_RECOVERY)
        self.assertEqual(map_unified_anim("trans", 41), ANIM_RECOVERY)
        self.assertEqual(map_unified_anim("shock", 41), ANIM_HIT_FLINCH)
        self.assertEqual(map_unified_anim("shock_pst", 41), ANIM_HIT_FLINCH)
        self.assertEqual(map_unified_anim("death_2", 40), ANIM_OTHER)

        tracker = CombatFrameObsTracker()
        fr = self._base_frame(sim_t=10.0)
        fr["mobs"] = [
            {
                "id": "g1",
                "prefab": "lightninggoat",
                "x": 5.0,
                "z": 0.0,
                "anim": "walk",
                "tags": ["charged"],
            },
            {
                "id": "g2",
                "prefab": "lightninggoat",
                "x": 8.0,
                "z": 0.0,
                "anim": "bleet",
            },
        ]
        res = tracker.extract_frame(fr)
        # Charged goat sorts before normal goat because hostile=True & variant=True
        self.assertEqual(res.slot_guids[0], "g1")
        self.assertEqual(res.slot_species[0], 41)
        self.assertEqual(float(res.obs[MOB_OFFSET + 13]), 1.0, "charged goat must set hostile=1")
        self.assertEqual(float(res.obs[MOB_OFFSET + 30]), 1.0, "charged goat must set is_variant_special=1")
        self.assertEqual(float(res.obs[MOB_OFFSET + 16 + ANIM_MOVE]), 1.0, "walk must map to ANIM_MOVE")
        self.assertEqual(res.slot_guids[1], "g2")
        self.assertEqual(res.slot_species[1], 40)
        self.assertEqual(float(res.obs[MOB_OFFSET + MOB_FEAT_DIM + 13]), 0.0, "normal goat hostile=0")
        self.assertEqual(float(res.obs[MOB_OFFSET + MOB_FEAT_DIM + 16 + ANIM_IDLE]), 1.0)
        # Pan Flute legal against goats (sleep_res = 4)
        self.assertEqual(int(res.verb_mask[V_PLAY_PANFLUTE]), 1)

        # #271 P1-5 & P1-6 regressions:
        # 5) Explicit `wanted=False` / `urgent=False` are authoritative (lightbulb/blue_cap never promoted!)
        fr_auth = self._base_frame(
            sim_t=10.6,
            mobs=[
                {"id": "h_agg", "prefab": "hound", "x": 15.0, "z": 0.0, "hostile": True, "targeting": True},
                {"id": "mk_idle", "prefab": "monkey", "x": 0.0, "z": 12.0, "hostile": False, "targeting": False},
            ],
            loot=[
                {"id": "lb1", "prefab": "lightbulb", "x": 2.0, "z": 0.0, "kind_id": 2, "wanted": False, "urgent": False},
                {"id": "ax1", "prefab": "axe", "x": 0.0, "z": 7.0, "dropped_gear": True, "urgent": False, "wanted": False},
                {"id": "mt_agg", "prefab": "meat", "x": 3.0, "z": 0.0, "urgent": True, "wanted": True},
            ],
        )
        fr_auth["goal"]["loot_mode"] = "wanted"
        res_auth = tracker.extract_frame(fr_auth)
        lb_i = res_auth.loot_guids.index("lb1")
        ax_i = res_auth.loot_guids.index("ax1")
        mt_i = res_auth.loot_guids.index("mt_agg")
        self.assertFalse(res_auth.loot_wanted[lb_i])
        self.assertEqual(int(res_auth.verb_mask[loot_slot_verb(lb_i)]), 0)
        # Non-edible dropped gear <=10u from unaggroed monkey_normal IS contested!
        self.assertEqual(float(res_auth.obs[LOOT_OFFSET + ax_i * LOOT_FEAT_DIM + 8]), 1.0)
        # Meat near targeting hound (not unaggroed!) is NOT contested by targeting hound!
        self.assertEqual(float(res_auth.obs[LOOT_OFFSET + mt_i * LOOT_FEAT_DIM + 8]), 0.0)
        # Unaggroed hound <=30u contests carnivore meat, NOT veggie carrot (#276 diet parity)!
        fr_auth2 = self._base_frame(
            sim_t=10.7,
            mobs=[{"id": "h_idle", "prefab": "hound", "x": 25.0, "z": 0.0, "hostile": True, "targeting": False}],
            loot=[
                {"id": "mt_idle", "prefab": "meat", "x": 3.0, "z": 0.0, "urgent": True, "wanted": True},
                {"id": "car1", "prefab": "carrot", "x": 4.0, "z": 0.0, "urgent": False, "wanted": True},
            ],
        )
        res_auth2 = tracker.extract_frame(fr_auth2)
        mt2_i = res_auth2.loot_guids.index("mt_idle")
        car_i = res_auth2.loot_guids.index("car1")
        self.assertEqual(float(res_auth2.obs[LOOT_OFFSET + mt2_i * LOOT_FEAT_DIM + 8]), 1.0)
        self.assertEqual(float(res_auth2.obs[LOOT_OFFSET + car_i * LOOT_FEAT_DIM + 8]), 0.0)
        # Unaggroed pigman <=10u DOES contest carrot (omnivore)!
        fr_auth3 = self._base_frame(
            sim_t=10.8,
            mobs=[{"id": "pig_idle", "prefab": "pigman", "x": 8.0, "z": 0.0, "hostile": False, "targeting": False}],
            loot=[{"id": "car2", "prefab": "carrot", "x": 4.0, "z": 0.0, "urgent": False, "wanted": True}],
        )
        res_auth3 = tracker.extract_frame(fr_auth3)
        self.assertEqual(float(res_auth3.obs[LOOT_OFFSET + res_auth3.loot_guids.index("car2") * LOOT_FEAT_DIM + 8]), 1.0)

    def test_pickup_lantern_requires_free_slot_rev15(self) -> None:
        """`rev 15` (`obs.rs:977`): `V_PICKUP_LANTERN` requires `inv_free_slots > 0`."""
        tracker = CombatFrameObsTracker()
        gl = {"id": "gl1", "kind": "ground_lantern", "prefab": "lantern", "x": 1.5, "z": 0.0, "lit": True, "fuel_pct": 0.8}
        fr_room = self._base_frame(sim_t=10.0, hazards=[gl])
        fr_room["p"]["inv"]["free_slots"] = 1
        res_room = tracker.extract_frame(fr_room)
        self.assertEqual(int(res_room.verb_mask[V_PICKUP_LANTERN]), 1)

        fr_full = self._base_frame(sim_t=10.1, hazards=[gl])
        fr_full["p"]["inv"]["free_slots"] = 0
        res_full = tracker.extract_frame(fr_full)
        self.assertEqual(int(res_full.verb_mask[V_PICKUP_LANTERN]), 0)

    def test_frankenpig_panflute_immunity_and_susceptible_contrast(self) -> None:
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

        fr_were = self._base_frame(
            sim_t=10.1,
            mobs=[{"id": "1002", "prefab": "pigman", "werepig": True, "x": 4.0, "z": 0.0, "hostile": True}],
        )
        res_were = tracker.extract_frame(fr_were)
        self.assertEqual(res_were.slot_species[0], SPECIES_NAME_TO_ID["werepig"])
        self.assertEqual(int(res_were.verb_mask[V_PLAY_PANFLUTE]), 1)

        for imm_pref in ("worm", "slurtle", "snurtle", "terrorbeak", "ruinsnightmare"):
            fr_imm = self._base_frame(
                sim_t=10.2,
                mobs=[{"id": "2001", "prefab": imm_pref, "x": 5.0, "z": 0.0, "hostile": True}],
            )
            res_imm = tracker.extract_frame(fr_imm)
            self.assertEqual(int(res_imm.verb_mask[V_PLAY_PANFLUTE]), 0)

        fr_mk = self._base_frame(
            sim_t=10.3,
            mobs=[{"id": "2002", "prefab": "monkey", "nightmare": True, "x": 5.0, "z": 0.0, "hostile": True}],
        )
        res_mk = tracker.extract_frame(fr_mk)
        self.assertEqual(res_mk.slot_species[0], SPECIES_NAME_TO_ID["monkey_nightmare"])
        self.assertEqual(int(res_mk.verb_mask[V_PLAY_PANFLUTE]), 1)

    def test_blue_cap_cooked_strictly_excluded_from_heals(self) -> None:
        self.assertEqual(count_heal_items({"blue_cap_cooked": 10}), (0, 0))
        q2, s2 = count_heal_items(
            [
                {"prefab": "blue_cap_cooked", "count": 5, "fresh": 0.9},
                {"prefab": "blue_cap", "count": 2, "fresh": 0.8},
                {"prefab": "trailmix", "count": 1, "fresh": 0.1},
                {"prefab": "perogies", "count": 3, "fresh": 0.7},
            ]
        )
        self.assertEqual((q2, s2), (2, 3))

        tracker = CombatFrameObsTracker()
        fr = self._base_frame()
        fr["p"]["inv"]["items"] = [{"prefab": "blue_cap_cooked", "count": 8, "fresh": 1.0}]
        res = tracker.extract_frame(fr)
        self.assertEqual(float(res.obs[SELF_OFFSET + 58]), 0.0)
        self.assertEqual(int(res.verb_mask[V_EAT_HEAL_QUICK]), 0)
        self.assertEqual(int(res.verb_mask[V_EAT_HEAL_MEAT]), 0)

        fr["p"]["inv"]["items"].append({"prefab": "perogies", "count": 2, "fresh": 0.9})
        res2 = tracker.extract_frame(fr)
        self.assertEqual(int(res2.verb_mask[V_EAT_HEAL_MEAT]), 1)
        self.assertEqual(float(res2.obs[SELF_OFFSET + 24]), 1.0)  # carrying_meat = 1

    def test_monotonic_unified_anim_timers_and_tag_priority(self) -> None:
        self.assertEqual(
            map_unified_anim("walk_loop", SPECIES_NAME_TO_ID["worm"], {"invisible": True}),
            ANIM_BURROW_OR_TELEPORT,
        )
        self.assertEqual(
            map_unified_anim("emerge", SPECIES_NAME_TO_ID["slurtle"], {"hiding": True}),
            ANIM_RECOVERY,
        )
        self.assertEqual(
            map_unified_anim("hide_loop", SPECIES_NAME_TO_ID["slurtle"], {"shell": True}),
            ANIM_SHELL_HIDE,
        )
        # #334 P2: SGtallbird idle_blink / hungry map to ANIM_IDLE (0), not ANIM_OTHER (9).
        self.assertEqual(map_unified_anim("idle_blink", SPECIES_NAME_TO_ID["tallbird"], {}), 0)
        self.assertEqual(map_unified_anim("hungry", SPECIES_NAME_TO_ID["tallbird"], {}), 0)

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
        self.assertEqual(float(r4.obs[MOB_OFFSET + 16 + ANIM_RECOVERY]), 1.0)
        self.assertAlmostEqual(float(r4.obs[MOB_OFFSET + 26]), 0.0, places=5)

    def test_bishop_fx_rook_lane_burning_slurtle_and_slurper_detach(self) -> None:
        tracker = CombatFrameObsTracker()
        fr = self._base_frame(
            mobs=[
                {"id": "r1", "prefab": "rook_nightmare", "x": 10.0, "z": 0.0, "rot": 180.0, "anim": "paw_loop", "hostile": True},
                {"id": "s1", "prefab": "slurtle", "x": -4.0, "z": 0.0, "burning": True, "hostile": True},
            ],
            hazards=[
                {"id": "fx1", "prefab": "bishop_targeting_fx", "x": 1.0, "z": 0.0, "r": 2.5},
                {"id": "fx2", "prefab": "bishop_charge2_fx", "x": 2.0, "z": 0.0, "r": 2.5},
                {"id": "stolen1", "prefab": "flint", "x": 1.0, "z": 1.0, "is_dropped_gear": True},
                {"id": "obs1", "prefab": "marsh_tree", "x": 4.0, "z": 2.0, "is_destructible": True},
                {"id": "bar1", "prefab": "sacred_chest", "x": 5.0, "z": 2.0},
                {"id": "wat1", "prefab": "custom_pool", "x": 6.0, "z": 2.0, "is_water": True},
            ],
        )
        fr["p"]["head_slurper"] = True
        fr["p"]["head"] = "slurper"
        fr["p"]["head_pct"] = 1.0
        fr["p"]["body"] = "backpack"
        fr["p"]["body_pct"] = 1.0
        fr["p"]["inv"]["spare_armorwood"] = 1
        res = tracker.extract_frame(fr)

        # Slurper zeros head_dur_pct (43), sets slurper_on_head (51), backpack zeros body_dur (45) & sets wearing_backpack (52)
        self.assertEqual(float(res.obs[SELF_OFFSET + 43]), 0.0)
        self.assertEqual(float(res.obs[SELF_OFFSET + 45]), 0.0)
        self.assertEqual(float(res.obs[SELF_OFFSET + 51]), 1.0)
        self.assertEqual(float(res.obs[SELF_OFFSET + 52]), 1.0)
        self.assertEqual(int(res.verb_mask[V_DETACH_HEAD]), 1)
        self.assertEqual(int(res.verb_mask[V_EQUIP_BEST_HEAD_ARMOR]), 0)
        self.assertEqual(int(res.verb_mask[V_EQUIP_BEST_BODY_ARMOR]), 1)
        # Dropped gear routed cleanly into loot_tokens[0] -> PICKUP_LOOT_0 legal!
        self.assertEqual(res.loot_guids[0], "stolen1")
        self.assertEqual(int(res.verb_mask[loot_slot_verb(0)]), 1)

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
        self.assertIn(HAZ_DESTRUCTIBLE_OBSTACLE, haz_kinds)
        self.assertIn(HAZ_PERMANENT_BARRIER, haz_kinds)
        self.assertIn(HAZ_WATER_OR_POND, haz_kinds)

    def test_proj_gt_zero_16_ray_escape_hemisphere_and_goal_masks(self) -> None:
        rays = compute_rays_16(0.0, 0.0, solid_obstacles=[(1.52, 0.0, 1.0)])
        self.assertLess(float(rays[0, 0]), 0.05)
        self.assertGreater(float(rays[8, 0]), 0.95)

        tracker = CombatFrameObsTracker()
        mobs = [
            {"id": "hostile1", "prefab": "spider", "x": 3.0, "z": 0.0, "hostile": True, "targeting": True},
            {"id": "neutral1", "prefab": "beefalo", "x": -3.0, "z": 0.0, "hostile": False, "targeting": False},
        ]
        fr_evade = self._base_frame(mobs=mobs)
        fr_evade["goal"]["mode"] = "evade_and_escape"
        res_ev = tracker.extract_frame(fr_evade)
        self.assertEqual(int(res_ev.verb_mask[ATTACK_SLOT_OFFSET:LOOT_SLOT_OFFSET].sum()), 0)

        fr_def = self._base_frame(sim_t=10.1, mobs=mobs)
        fr_def["goal"]["mode"] = "defend_only"
        res_def = tracker.extract_frame(fr_def)
        self.assertEqual(res_def.slot_guids[0], "hostile1")
        self.assertEqual(res_def.slot_guids[1], "neutral1")
        self.assertEqual(int(res_def.verb_mask[attack_slot_verb(0)]), 1)
        self.assertEqual(int(res_def.verb_mask[attack_slot_verb(1)]), 0)

        # Mid-craft build_loop masks verbs while keeping move_mask open (`self[9]=busy, self[13]=crafting`)
        fr_craft = self._base_frame(sim_t=10.2, mobs=mobs)
        fr_craft["p"]["busy"] = False
        fr_craft["p"]["anim"] = "build_loop"
        res_c = tracker.extract_frame(fr_craft)
        self.assertEqual(float(res_c.obs[SELF_OFFSET + 9]), 1.0)
        self.assertEqual(float(res_c.obs[SELF_OFFSET + 13]), 1.0)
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
        tracker = CombatFrameObsTracker()
        fr_hand = self._base_frame(sim_t=1.0, world={"shard": "caves", "phase": "night", "full_moon": False})
        fr_hand["p"]["hands"] = "lantern"
        fr_hand["p"]["hands_pct"] = 0.6
        fr_hand["p"]["inv"]["has_lantern"] = True
        fr_hand["p"]["inv"]["lantern_pct"] = 0.6
        res_hand = tracker.extract_frame(fr_hand)
        self.assertTrue(np.allclose(res_hand.obs[RAY_OFFSET:].reshape(16, 4)[:, 2], 1.0))

        fr_ground = self._base_frame(
            sim_t=1.1,
            world={"shard": "caves", "phase": "night", "full_moon": False},
            hazards=[{"id": "gl1", "prefab": "lantern", "x": 0.0, "z": 0.0, "r": 4.0, "lit": True}],
        )
        fr_ground["p"]["hands"] = "spear"
        res_ground = tracker.extract_frame(fr_ground)
        self.assertTrue(np.allclose(res_ground.obs[RAY_OFFSET:].reshape(16, 4)[:, 2], 0.5, atol=1e-5))

        fr_pf = self._base_frame(
            sim_t=1.2,
            mobs=[{"id": "w1", "prefab": "pigman", "werepig": True, "x": 4.0, "z": 0.0, "hostile": True}],
        )
        fr_pf["p"]["atk"] = True
        fr_pf["p"]["busy"] = False
        self.assertEqual(int(tracker.extract_frame(fr_pf).verb_mask[V_PLAY_PANFLUTE]), 1)
        fr_pf["p"]["busy"] = True
        self.assertEqual(int(tracker.extract_frame(fr_pf).verb_mask[V_PLAY_PANFLUTE]), 0)

        fr_thaw = self._base_frame(sim_t=1.5)
        fr_thaw["p"]["anim"] = "frozen_loop_pst"
        fr_thaw["p"]["frozen"] = False
        res_thaw = tracker.extract_frame(fr_thaw)
        self.assertEqual(float(res_thaw.obs[SELF_OFFSET + 12]), 1.0)
        self.assertEqual(float(res_thaw.obs[SELF_OFFSET + 23]), 1.0)
        self.assertEqual(float(res_thaw.obs[SELF_OFFSET + 25]), 1.0)

        # Ordinary monkey_normal masked out unless explicit goal target
        fr_mk_byst = self._base_frame(
            sim_t=1.55,
            mobs=[{"id": "mk1", "prefab": "monkey", "x": 3.0, "z": 0.0, "hostile": False, "can_see": True}],
        )
        res_mk_byst = tracker.extract_frame(fr_mk_byst)
        self.assertEqual(res_mk_byst.slot_species[0], SPECIES_NAME_TO_ID["monkey_normal"])
        self.assertEqual(int(res_mk_byst.verb_mask[attack_slot_verb(0)]), 0)
        fr_mk_byst["goal"]["target_ids"] = ["mk1"]
        self.assertEqual(int(tracker.extract_frame(fr_mk_byst).verb_mask[attack_slot_verb(0)]), 1)

        # Telegraph hazards & clamping
        fr_haz = self._base_frame(
            sim_t=1.6,
            hazards=[
                {"id": "bt1", "prefab": "bishop_targeting_fx", "x": 2.0, "z": 0.0, "r": 2.5},
                {"id": "ws1", "prefab": "warningshadow", "x": 3.0, "z": 0.0, "r": 2.0},
                {"id": "bb1", "prefab": "bishop_charge2_fx", "x": 4.0, "z": 0.0, "r": 2.5},
                {"id": "sd2", "prefab": "spiderden_2", "x": 5.0, "z": 0.0},
            ],
        )
        res_haz = tracker.extract_frame(fr_haz)
        active_by_kind = {}
        r_by_kind = {}
        for k in range(MAX_HAZARDS):
            off = HAZARD_OFFSET + k * HAZARD_FEAT_DIM
            if res_haz.obs[off] > 0.5:
                kid = int(round(float(res_haz.obs[off + 1])))
                active_by_kind[kid] = float(res_haz.obs[off + 11])
                r_by_kind[kid] = float(res_haz.obs[off + 7])
        self.assertEqual(active_by_kind[HAZ_BISHOP_TARGET_FX], 0.0)
        self.assertEqual(active_by_kind[HAZ_FALLING_DEBRIS], 0.0)
        self.assertEqual(active_by_kind[HAZ_BISHOP_BLAST_FX], 1.0)
        self.assertAlmostEqual(r_by_kind[HAZ_SPIDERWEB_ZONE], 9.0 / 10.0, places=5)

        self.assertEqual(map_unified_anim("stun_loop", SPECIES_NAME_TO_ID["mole"], {"noattack": True}), ANIM_HIT_FLINCH)
        self.assertEqual(map_unified_anim("idle_under", SPECIES_NAME_TO_ID["mole"], {"noattack": True}), ANIM_BURROW_OR_TELEPORT)

        # #295 P2 encoder edge fixes (100% parity with combat_lua_runtime.lua):
        # 1. Ground trailmix is edible_by_mobs=1 and contested_by_mob=1 near unaggroed pigman
        # 2. Hazard with kind_id=13 (HAZ_DROPPED_GEAR) strips hazard kind_id -> LOOT_DROPPED_GEAR (0)
        # 3. Invisible mob excluded from Pan Flute susceptibility & V_PLAY_PANFLUTE mask
        fr_p2 = self._base_frame(
            sim_t=2.0,
            mobs=[{"id": "p_pig", "prefab": "pigman", "x": 5.0, "z": 0.0, "hostile": False, "targeting": False}],
            hazards=[{"id": "hz_gear", "prefab": "footballhat", "kind_id": 13, "x": 2.0, "z": 0.0}],
            loot=[{"id": "tm_1", "prefab": "trailmix", "x": 3.5, "z": 0.0}],
        )
        fr_p2["goal"]["loot_mode"] = "wanted"
        res_p2 = tracker.extract_frame(fr_p2)
        loot_by_id = {}
        for k in range(MAX_LOOT):
            b = LOOT_OFFSET + k * LOOT_FEAT_DIM
            if res_p2.obs[b] > 0.5 and res_p2.loot_guids[k] is not None:
                loot_by_id[res_p2.loot_guids[k]] = res_p2.obs[b : b + LOOT_FEAT_DIM]
        self.assertIn("hz_gear", loot_by_id)
        self.assertEqual(int(round(float(loot_by_id["hz_gear"][1]))), LOOT_DROPPED_GEAR)
        self.assertIn("tm_1", loot_by_id)
        self.assertEqual(float(loot_by_id["tm_1"][9]), 1.0)   # edible_by_mobs
        self.assertEqual(float(loot_by_id["tm_1"][8]), 1.0)   # contested_by_mob

        self.assertFalse(is_panflute_susceptible(SPECIES_NAME_TO_ID["spider"], {"invisible": True}))
        self.assertFalse(is_panflute_susceptible(SPECIES_NAME_TO_ID["spider"], {"tags": ["invisible"]}))
        fr_inv_pf = self._base_frame(
            sim_t=2.2,
            mobs=[{"id": "inv_sp", "prefab": "spider", "x": 4.0, "z": 0.0, "hostile": True, "invisible": True}],
        )
        fr_inv_pf["goal"]["allow_panflute"] = True
        fr_inv_pf["p"]["inv"]["panflute_uses"] = 3
        self.assertEqual(int(tracker.extract_frame(fr_inv_pf).verb_mask[V_PLAY_PANFLUTE]), 0)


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
        obs = torch.zeros((8, OBS_DIM), dtype=torch.float32)
        # 0: NONE + !busy -> causal (1)
        # 1: EQUIP_BEST_WEAPON (1) + !busy -> causal (1)
        # 2: ATTACK_SLOT_0 (20) + !busy -> non-causal (0)
        # 3: DROP_LANTERN (8) + !busy -> non-causal (0)
        # 4: NONE + busy (P0-2: remains causal under ~200ms RTT!) -> causal (1)
        # 5: NONE + flinching (P0-2: remains causal under ~200ms RTT!) -> causal (1)
        # 6: V_TOSS_TORCH (10) + !busy -> causal (1)
        # 7: PICKUP_LOOT_0 (36) + !busy -> non-causal (0)
        obs[4, SELF_OFFSET + 9] = 1.0
        obs[5, SELF_OFFSET + 12] = 1.0
        verbs = torch.tensor(
            [0, V_EQUIP_BEST_WEAPON, ATTACK_SLOT_OFFSET, V_DROP_LANTERN, 0, 0, V_TOSS_TORCH, LOOT_SLOT_OFFSET],
            dtype=torch.long,
        )
        cm = compute_move_causal_mask(obs, verbs)
        self.assertEqual(cm.tolist(), [1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0])

        model = CombatActorCritic(hidden_dim=256, d_model=64, num_attn_layers=1).eval()
        o_seq = obs.unsqueeze(0)
        pd_seq = torch.zeros((1, 8), dtype=torch.float32)
        mm_seq = torch.ones((1, 8, MOVE_ACTIONS), dtype=torch.uint8)
        vm_seq = torch.ones((1, 8, VERB_ACTIONS), dtype=torch.uint8)
        ma1 = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long)
        ma2 = torch.tensor([[1, 2, 9, 10, 5, 6, 7, 12]], dtype=torch.long)
        va = verbs.unsqueeze(0)
        with torch.no_grad():
            lp1, em1, _, _, _, _ = model.evaluate_sequences(o_seq, pd_seq, mm_seq, vm_seq, ma1, va, None)
            lp2, em2, _, _, _, _ = model.evaluate_sequences(o_seq, pd_seq, mm_seq, vm_seq, ma2, va, None)
        self.assertTrue(torch.allclose(lp1, lp2, atol=1e-6))
        for idx_nc in (2, 3, 7):
            self.assertEqual(float(em1[0, idx_nc].item()), 0.0)
        for idx_c in (0, 1, 4, 5, 6):
            self.assertGreater(float(em1[0, idx_c].item()), 0.0)

        rcfg = CombatRewardConfig()
        rcfg.validate()
        pre = np.zeros((5, OBS_DIM), dtype=np.float32)
        post = np.zeros((5, OBS_DIM), dtype=np.float32)
        pre[:, SELF_OFFSET + 0] = 1.0
        post[:, SELF_OFFSET + 0] = 1.0
        post[4, SELF_OFFSET + 0] = 140.0 / 150.0
        pre[4, SELF_OFFSET + 43] = 1.0
        post[4, SELF_OFFSET + 43] = 275.0 / 315.0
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
        self.assertAlmostEqual(
            float(r_out[4]),
            -(rcfg.step_penalty + 10.0 * rcfg.hp_loss_coef + 40.0 * rcfg.armor_loss_coef + rcfg.hit_taken_pen),
            places=3,
        )

    def test_r5_v3_anti_thrash_focus_fire_and_weight_mults(self) -> None:
        from sim.combat_train import (
            V_EQUIP_BEST_WEAPON,
            V_EQUIP_TORCH,
            V_NONE,
            V_PICKUP_TORCH,
            V_TOSS_TORCH,
        )
        from sim.combat_train.ppo import compute_combat_shaping_batch

        rcfg = CombatRewardConfig(
            weapon_torch_toggle_pen=0.15,
            torch_toggle_pen=0.12,
            multi_mob_kill_bonus=3.5,
            clean_first_kill_bonus=5.0,
            rust_reward_weight=0.0,
            step_penalty=0.0,
            stall_pen=0.0,
            unengaged_stall_pen=0.0,
            overcraft_pen=0.0,
            dark_unequip_pen=0.0,
            dark_step_pen=0.0,
            redundant_swap_pen=0.0,
        )
        rcfg.validate()
        with self.assertRaises(ValueError):
            CombatRewardConfig(weapon_torch_toggle_pen=-0.1).validate()
        with self.assertRaises(ValueError):
            CombatRewardConfig(multi_mob_kill_bonus=-1.0).validate()

        # 4 envs, T=6 steps:
        # env 0: daylight EQUIP_TORCH -> penalized (-0.15) + rapid EQUIP_BEST_WEAPON -> penalized (-0.15)
        # env 1: legitimate night EQUIP_TORCH -> TOSS_TORCH -> EQUIP_BEST_WEAPON -> NO weapon_torch_toggle_pen!
        # env 2: night thrash TOSS_TORCH -> PICKUP_TORCH -> TOSS_TORCH within 38 steps -> penalized both reversals!
        # env 3: multi-mob (2 mobs) 7 kills -> pays multi_mob_kill_bonus capped at 6 kills + clean_first_kill once!
        T, N = 6, 4
        obs_seq = np.zeros((T + 1, N, OBS_DIM), dtype=np.float32)
        obs_seq[:, :, SELF_OFFSET + 0] = 1.0
        obs_seq[:, :, SELF_OFFSET + 16] = 1.0  # lit
        # env 0: daylight (needs_light=0); envs 1 & 2: night (needs_light=1)
        obs_seq[:, 1, SELF_OFFSET + 19] = 1.0
        obs_seq[:, 2, SELF_OFFSET + 19] = 1.0
        # env 3: 2 initial mobs
        obs_seq[:, 3, MOB_OFFSET + 0] = 1.0
        obs_seq[:, 3, MOB_OFFSET + 1] = 23.0
        obs_seq[:, 3, MOB_OFFSET + MOB_FEAT_DIM + 0] = 1.0
        obs_seq[:, 3, MOB_OFFSET + MOB_FEAT_DIM + 1] = 23.0

        moves = np.zeros((T, N), dtype=np.uint8)
        verbs = np.full((T, N), V_NONE, dtype=np.uint8)
        verbs[0, 0] = V_EQUIP_TORCH        # daylight EQUIP_TORCH (-0.15)
        verbs[1, 0] = V_EQUIP_BEST_WEAPON  # rapid EQUIP_TORCH -> EQUIP_BEST_WEAPON (-0.15)
        verbs[0, 1] = V_EQUIP_TORCH        # night draw torch (0.0)
        verbs[1, 1] = V_TOSS_TORCH         # night toss torch (-0.12 torch_toggle only)
        verbs[2, 1] = V_EQUIP_BEST_WEAPON  # legitimate TOSS -> EQUIP_BEST_WEAPON (0.0!)
        verbs[0, 2] = V_TOSS_TORCH         # (-0.12)
        verbs[1, 2] = V_PICKUP_TORCH       # (-0.12 - 0.15 rapid toss->pickup!)
        verbs[2, 2] = V_TOSS_TORCH         # (-0.12 - 0.15 rapid pickup->toss!)

        kills_d = np.zeros((T, N), dtype=np.int32)
        kills_d[0, 3] = 2  # +5.0 clean_first_kill + 2*3.5 = +12.0
        kills_d[1, 3] = 5  # capped at 4 remaining kills (total 6): +4*3.5 = +14.0
        kills_d[2, 3] = 1  # already hit cap 6 -> +0.0!

        rust_r = np.zeros((T, N), dtype=np.float32)
        dones = np.zeros((T, N), dtype=np.uint8)
        empty_infos: list[list[dict[str, Any]]] = [[] for _ in range(T)]

        # Step-by-step vs batch MUST be bit-identical!
        hwm_s = HwmMilestoneTracker(N)
        step_out = np.zeros((T, N), dtype=np.float32)
        for t in range(T):
            step_out[t] = compute_combat_shaping(
                obs_seq[t],
                obs_seq[t + 1],
                moves[t],
                verbs[t],
                rust_r[t],
                dones[t],
                [],
                rcfg,
                hwm_tracker=hwm_s,
                step_kills_delta=kills_d[t],
            )
        hwm_b = HwmMilestoneTracker(N)
        batch_out = compute_combat_shaping_batch(
            obs_seq, moves, verbs, rust_r, dones, empty_infos, rcfg, hwm_tracker=hwm_b, step_kills_delta=kills_d
        )
        self.assertTrue(np.allclose(step_out, batch_out, atol=1e-6))

        self.assertAlmostEqual(float(batch_out[0, 0]), -0.15, places=5)
        self.assertAlmostEqual(float(batch_out[1, 0]), -0.15, places=5)
        self.assertAlmostEqual(float(batch_out[0, 1]), 0.0, places=5)
        self.assertAlmostEqual(float(batch_out[1, 1]), -0.12, places=5)
        self.assertAlmostEqual(float(batch_out[2, 1]), 0.0, places=5)
        self.assertAlmostEqual(float(batch_out[1, 2]), -0.27, places=5)
        self.assertAlmostEqual(float(batch_out[2, 2]), -0.27, places=5)
        self.assertAlmostEqual(float(batch_out[0, 3]), 12.0, places=5)
        self.assertAlmostEqual(float(batch_out[1, 3]), 14.0, places=5)
        self.assertAlmostEqual(float(batch_out[2, 3]), 0.0, places=5)

        # Verify CurriculumScheduler scenario_weight_mults boosts 9 targets & suppresses 77/78/79
        sched = CurriculumScheduler(
            mode="3",
            max_weight=2.0,
            scenario_weight_mults={7: 6.0, 43: 6.0, 75: 6.0, 77: 0.15, 78: 0.15, 79: 0.15},
        )
        w = sched.scenario_weights
        self.assertGreater(w["7"], 5.0 * w["6"])
        self.assertGreater(w["43"], 5.0 * w["42"])
        self.assertGreater(w["75"], 5.0 * w["60"])
        self.assertLess(w["77"], 0.20 * w["6"])
        self.assertLess(w["79"], 0.20 * w["42"])

    def test_stall_light_weapon_shaping_hwm_and_unbury_verbs(self) -> None:
        rcfg = CombatRewardConfig()
        rcfg.validate()
        pre = np.zeros((6, OBS_DIM), dtype=np.float32)
        post = np.zeros((6, OBS_DIM), dtype=np.float32)
        pre[:, SELF_OFFSET + 0] = 1.0
        post[:, SELF_OFFSET + 0] = 1.0

        # 0: stalled vs 1: moving
        pre[0, MOB_OFFSET + 0] = 1.0
        pre[0, MOB_OFFSET + 4] = 5.0 / 25.0
        pre[0, MOB_OFFSET + 13] = 1.0
        pre[0, MOB_OFFSET + 15] = 1.0
        post[0, SELF_OFFSET + 3] = 0.1 / 8.0
        pre[1] = pre[0]
        post[1, SELF_OFFSET + 3] = 4.0 / 8.0

        # 2: attacking with lantern while better melee in inv & lit -> -light_weapon_atk_pen
        pre[2, SELF_OFFSET + 16] = 1.0
        pre[2, SELF_OFFSET + 26 + HANDS_ROLE_LIGHT] = 1.0
        pre[2, SELF_OFFSET + 30] = 10.0 / 60.0
        pre[2, SELF_OFFSET + 36] = 59.5 / 60.0
        post[2, SELF_OFFSET + 3] = 4.0 / 8.0

        # 3: attacking with melee -> NO penalty
        pre[3, SELF_OFFSET + 16] = 1.0
        pre[3, SELF_OFFSET + 26 + HANDS_ROLE_MELEE] = 1.0
        pre[3, SELF_OFFSET + 30] = 59.5 / 60.0
        post[3, SELF_OFFSET + 3] = 4.0 / 8.0

        # 4: redundant EQUIP_BEST_WEAPON when eq_dmg >= best_inv_dmg & hits_rem > 5 -> -redundant_swap_pen
        pre[4, SELF_OFFSET + 16] = 1.0
        pre[4, SELF_OFFSET + 26 + HANDS_ROLE_MELEE] = 1.0
        pre[4, SELF_OFFSET + 30] = 59.5 / 60.0
        pre[4, SELF_OFFSET + 32] = 20.0 / 50.0
        pre[4, SELF_OFFSET + 36] = 34.0 / 60.0
        post[4, SELF_OFFSET + 3] = 4.0 / 8.0

        # 5: real upgrade swap EQUIP_BEST_WEAPON -> NO penalty
        pre[5, SELF_OFFSET + 16] = 1.0
        pre[5, SELF_OFFSET + 26 + HANDS_ROLE_MELEE] = 1.0
        pre[5, SELF_OFFSET + 30] = 27.2 / 60.0
        pre[5, SELF_OFFSET + 32] = 20.0 / 50.0
        pre[5, SELF_OFFSET + 36] = 59.5 / 60.0
        post[5, SELF_OFFSET + 3] = 4.0 / 8.0

        verbs = np.array(
            [0, 0, ATTACK_SLOT_OFFSET, ATTACK_SLOT_OFFSET, V_EQUIP_BEST_WEAPON, V_EQUIP_BEST_WEAPON],
            dtype=np.uint8,
        )
        rew = compute_combat_shaping(
            pre, post, np.zeros(6, dtype=np.uint8), verbs,
            np.zeros(6, dtype=np.float32), np.zeros(6, dtype=np.uint8), [], rcfg,
        )
        self.assertAlmostEqual(float(rew[0] - rew[1]), -rcfg.stall_pen, places=5)
        self.assertAlmostEqual(float(rew[2] - rew[3]), -rcfg.light_weapon_atk_pen, places=5)
        self.assertAlmostEqual(float(rew[4] - rew[5]), -rcfg.redundant_swap_pen, places=5)
        self.assertAlmostEqual(float(rew[5] - rew[3]), 0.0, places=5)

        # Client-visible HAZ_HOUNDFIRE_OR_FIRE (kind == 6, dist < haz_r + 1.5) hazard_stay_pen
        hf_pre = np.zeros((3, OBS_DIM), dtype=np.float32)
        hf_post = np.zeros((3, OBS_DIM), dtype=np.float32)
        hf_pre[:, SELF_OFFSET + 0] = 1.0
        hf_post[:, SELF_OFFSET + 0] = 1.0
        # 0: inside houndfire (r=1.0, dist=2.0 < 2.5) -> penalized; 1: safe (dist=3.0 >= 2.5) -> 0; 2: done -> 0
        for ei, dist_u in ((0, 2.0), (1, 3.0), (2, 1.0)):
            hf_post[ei, HAZARD_OFFSET + 0] = 1.0
            hf_post[ei, HAZARD_OFFSET + 1] = float(HAZ_HOUNDFIRE_OR_FIRE)
            hf_post[ei, HAZARD_OFFSET + 4] = dist_u / 25.0
            hf_post[ei, HAZARD_OFFSET + 7] = 1.0 / 10.0
        hf_rew = compute_combat_shaping(
            hf_pre, hf_post, np.zeros(3, dtype=np.uint8), np.zeros(3, dtype=np.uint8),
            np.zeros(3, dtype=np.float32), np.array([0, 0, 1], dtype=np.uint8), [], rcfg,
        )
        self.assertAlmostEqual(float(hf_rew[0] - hf_rew[1]), -rcfg.hazard_stay_pen, places=5)
        self.assertAlmostEqual(float(hf_rew[2] - hf_rew[1]), 0.0, places=5)

        # HWM milestones (with swing-gated M3!) + 2-phase KL
        self.assertAlmostEqual(
            compute_scheduled_kl(0.0, kl_init_coef=0.04, kl_decay_frac=0.20, kl_floor_coef=0.005, kl_floor_end_frac=0.75, kl_zero_frac=0.80),
            0.04, places=6,
        )
        self.assertAlmostEqual(
            compute_scheduled_kl(0.85, kl_init_coef=0.04, kl_decay_frac=0.20, kl_floor_coef=0.005, kl_floor_end_frac=0.75, kl_zero_frac=0.80),
            0.0, places=6,
        )

        trk = HwmMilestoneTracker(2)
        o_pre = np.zeros((2, OBS_DIM), dtype=np.float32)
        o_post = np.zeros((2, OBS_DIM), dtype=np.float32)
        for s_i in (0, 1):
            o_pre[0, MOB_OFFSET + s_i * MOB_FEAT_DIM + 0] = 1.0
            o_pre[0, MOB_OFFSET + s_i * MOB_FEAT_DIM + 1] = 6.0
            o_pre[0, MOB_OFFSET + s_i * MOB_FEAT_DIM + 12] = 1.0
        o_post[0, MOB_OFFSET + 0] = 1.0
        o_post[0, MOB_OFFSET + 1] = 6.0
        o_post[0, MOB_OFFSET + 2] = 3.0 / 25.0
        o_post[0, MOB_OFFSET + 4] = 3.0 / 25.0
        o_post[0, MOB_OFFSET + 12] = 1.0
        o_post[0, MOB_OFFSET + MOB_FEAT_DIM + 0] = 1.0
        o_post[0, MOB_OFFSET + MOB_FEAT_DIM + 1] = 6.0
        o_post[0, MOB_OFFSET + MOB_FEAT_DIM + 2] = 15.0 / 25.0

        o_pre[1, MOB_OFFSET + 0] = 1.0
        o_pre[1, MOB_OFFSET + 1] = 28.0
        o_pre[1, MOB_OFFSET + MOB_FEAT_DIM + 0] = 1.0
        o_pre[1, MOB_OFFSET + MOB_FEAT_DIM + 1] = 26.0
        o_post[1, MOB_OFFSET + 0] = 1.0
        o_post[1, MOB_OFFSET + 1] = 26.0
        b1 = trk.step(
            o_pre, o_post, np.array([0.0, 0.60], dtype=np.float32),
            np.zeros(2, dtype=np.uint8), np.zeros(2, dtype=bool), rcfg,
        )
        self.assertAlmostEqual(float(b1[0]), rcfg.beefalo_split_m1_bonus, places=5)
        self.assertAlmostEqual(float(b1[1]), rcfg.clean_first_kill_bonus, places=5)

        # #264 P1 regressions:
        # (a) exact `step_kills_delta=0` prevents false-fire on loot pickup (+3.0) + mob exiting 32u!
        trk2 = HwmMilestoneTracker(1)
        b_no_kill = trk2.step(
            o_pre[1:2],
            o_post[1:2],
            np.array([3.0], dtype=np.float32),
            np.zeros(1, dtype=np.uint8),
            np.zeros(1, dtype=bool),
            rcfg,
            step_kills_delta=np.array([0], dtype=np.int32),
        )
        self.assertEqual(float(b_no_kill[0]), 0.0)
        # (b) 20-dmg marble hit (1.0 HP loss) detected + marble 735 max dur used (not 315)
        pre_m = np.zeros((3, OBS_DIM), dtype=np.float32)
        post_m = np.zeros((3, OBS_DIM), dtype=np.float32)
        pre_m[:, SELF_OFFSET + 0] = 1.0
        post_m[:, SELF_OFFSET + 0] = 1.0
        post_m[0, SELF_OFFSET + 0] = 149.0 / 150.0  # 1.0 HP loss under 95% marble armor!
        pre_m[0, SELF_OFFSET + 44] = 0.95
        post_m[0, SELF_OFFSET + 44] = 0.95
        pre_m[0, SELF_OFFSET + 45] = 1.0
        post_m[0, SELF_OFFSET + 45] = (735.0 - 19.0) / 735.0
        # (c) completed intermediate rope craft (craft_steps_pre=10) exempt from craft_cancel_pen,
        # while early abort (craft_steps_pre=3) AND late walk-cancel (craft_steps_pre=9 + walking!) ARE penalized!
        pre_m[1, SELF_OFFSET + 13] = 1.0
        pre_m[2, SELF_OFFSET + 13] = 1.0
        post_m[2, SELF_OFFSET + 3] = 6.0 / 8.0
        # (d) overcraft_pen fires on `|` (3 spare hats, 0 spare bodies)
        pre_m[1, SELF_OFFSET + 47] = 3.0 / 4.0
        rm = compute_combat_shaping(
            pre_m,
            post_m,
            np.zeros(3, dtype=np.uint8),
            np.array([0, V_CRAFT_ARMOR, 0], dtype=np.uint8),
            np.zeros(3, dtype=np.float32),
            np.zeros(3, dtype=np.uint8),
            [],
            rcfg,
            craft_steps_pre=np.array([0, 10, 9], dtype=np.int32),
        )
        self.assertAlmostEqual(
            float(rm[0]),
            -(rcfg.step_penalty + 1.0 * rcfg.hp_loss_coef + 19.0 * rcfg.armor_loss_coef + rcfg.hit_taken_pen),
            places=3,
        )
        self.assertAlmostEqual(float(rm[1]), -(rcfg.step_penalty + rcfg.overcraft_pen), places=4)
        self.assertAlmostEqual(float(rm[2]), -(rcfg.step_penalty + rcfg.craft_cancel_pen), places=4)

        # (e) eval.py default RTT config includes 200±40ms jitter ([160, 240]) + ticks_per_step=2 (15 Hz) wiring
        from sim.combat_train.eval import _tier_sim_config, summarize_tier_episodes
        ecfg = _tier_sim_config("singles", "val", 200.0)
        self.assertEqual((ecfg.rtt_mean_ms, ecfg.rtt_jitter_ms, ecfg.rtt_min_ms, ecfg.rtt_max_ms, ecfg.ticks_per_step), (200.0, 40.0, 160.0, 240.0, 3))
        ecfg15 = _tier_sim_config("singles", "val", 50.0, rtt_jitter_ms=20.0, ticks_per_step=2)
        self.assertEqual(json.loads(ecfg15.to_json_bytes().decode("utf-8"))["ticks_per_step"], 2)
        with self.assertRaises(ValueError):
            CombatSimConfig(ticks_per_step=0).to_json_bytes()
        with self.assertRaises(ValueError):
            CombatSimConfig(ticks_per_step=7).to_json_bytes()
        # Craft cancel threshold scales with ticks_per_step (10 @ 10Hz vs 15 @ 15Hz)
        pre_15 = np.zeros((2, OBS_DIM), dtype=np.float32)
        post_15 = np.zeros((2, OBS_DIM), dtype=np.float32)
        pre_15[:, SELF_OFFSET + 0] = 1.0
        post_15[:, SELF_OFFSET + 0] = 1.0
        pre_15[:, SELF_OFFSET + 13] = 1.0
        r15 = compute_combat_shaping(
            pre_15, post_15, np.zeros(2, dtype=np.uint8), np.zeros(2, dtype=np.uint8),
            np.zeros(2, dtype=np.float32), np.zeros(2, dtype=np.uint8), [], rcfg,
            craft_steps_pre=np.array([10, 15], dtype=np.int32), ticks_per_step=2,
        )
        self.assertAlmostEqual(float(r15[0]), -(rcfg.step_penalty + rcfg.craft_cancel_pen), places=4)
        self.assertAlmostEqual(float(r15[1]), -rcfg.step_penalty, places=4)
        s15 = summarize_tier_episodes("singles", [{"won": True, "steps": 150, "hits_taken": 0}], ticks_per_step=2)
        self.assertAlmostEqual(float(s15["avg_sim_secs"]), 10.0, places=5)

        # M3 requires active swing/attack verb!
        o_post2 = np.zeros((2, OBS_DIM), dtype=np.float32)
        o_post2[0, MOB_OFFSET + 0] = 1.0
        o_post2[0, MOB_OFFSET + 1] = 6.0
        o_post2[0, MOB_OFFSET + 4] = 2.5 / 25.0
        o_post2[0, MOB_OFFSET + 12] = 1.0
        o_post2[0, MOB_OFFSET + 31] = 1.0
        b2_noswing = trk.step(
            o_post, o_post2, np.array([0.08, 0.0], dtype=np.float32),
            np.zeros(2, dtype=np.uint8), np.zeros(2, dtype=bool), rcfg,
            verbs=np.array([V_NONE, V_NONE], dtype=np.uint8),
        )
        self.assertAlmostEqual(float(b2_noswing[0]), rcfg.beefalo_split_m2_bonus, places=5)
        b2_swing = trk.step(
            o_post2, o_post2, np.array([0.08, 0.0], dtype=np.float32),
            np.zeros(2, dtype=np.uint8), np.zeros(2, dtype=bool), rcfg,
            verbs=np.array([ATTACK_SLOT_OFFSET, V_NONE], dtype=np.uint8),
        )
        self.assertAlmostEqual(float(b2_swing[0]), rcfg.beefalo_split_m3_bonus, places=5)

        # Floor clamping includes loot_ptr_bias and unbury_utility_verbs clamps all 19 survival verbs + dual ptr biases
        m = CombatActorCritic(hidden_dim=256, d_model=64, num_attn_layers=1)
        with torch.no_grad():
            m.utility_verb_head.bias[V_CRAFT_WEAPON] = -18.0
            m.loot_ptr_bias.fill_(-18.0)
        cl = enforce_survival_verb_bias_floor(m, floor=-6.0)
        self.assertIn("CRAFT_WEAPON", cl)
        self.assertIn("PICKUP_LOOT_BIAS", cl)
        self.assertAlmostEqual(float(m.loot_ptr_bias.item()), -6.0, places=5)

        with torch.no_grad():
            m.utility_verb_head.bias[V_PLAY_PANFLUTE] = -5.5
            m.ptr_bias.fill_(-5.0)
            m.loot_ptr_bias.fill_(-5.0)
        info = unbury_utility_verbs(m)
        self.assertTrue(info["ptr_bias_clamped"])
        self.assertTrue(info["loot_ptr_bias_clamped"])
        for v in CAVE_LIGHT_CYCLE_VERBS:
            self.assertGreaterEqual(float(m.utility_verb_head.bias[v].item()), 0.5 - 1e-6)
        for v in STAGE2_UNBURY_VERBS:
            self.assertGreaterEqual(float(m.utility_verb_head.bias[v].item()), 0.0 - 1e-6)

        by_sp = summarize_by_key(
            [
                {"scenario_id": 39, "species_id": 39, "won": True, "hits_taken": 1},
                {"scenario_id": 5, "species_id": 5, "won": True, "hits_taken": 0},
            ],
            "species_id",
        )
        self.assertIn("s1_engage_target_bystanders", by_sp)
        self.assertIn("tallbird", by_sp)

    def test_standoff_probe_32_cases(self) -> None:
        # 1. Strongly biased ATTACK_SLOT_0 -> passes all 32/32 cases!
        m_pass = CombatActorCritic(hidden_dim=256, d_model=64, num_attn_layers=1).eval()
        with torch.no_grad():
            m_pass.utility_verb_head.bias.fill_(-10.0)
            m_pass.ptr_bias.fill_(10.0)
            m_pass.loot_ptr_bias.fill_(-10.0)
        sp_pass = run_standoff_probe(m_pass, device="cpu", steps=5)
        self.assertEqual(sp_pass["core_pass"], 8)
        self.assertEqual(sp_pass["eng_pass"], 4)
        self.assertEqual(sp_pass["dir4_pass"], 32)
        self.assertTrue(sp_pass["all_dir4_pass"])

        # 2. Frozen (move=0, verb=NONE) -> fails all 32/32 cases!
        m_freeze = CombatActorCritic(hidden_dim=256, d_model=64, num_attn_layers=1).eval()
        with torch.no_grad():
            m_freeze.move_head.bias.fill_(-10.0)
            m_freeze.move_head.bias[0] = 10.0
            m_freeze.utility_verb_head.bias.fill_(-10.0)
            m_freeze.utility_verb_head.bias[0] = 10.0
            m_freeze.ptr_bias.fill_(-10.0)
            m_freeze.loot_ptr_bias.fill_(-10.0)
        sp_fail = run_standoff_probe(m_freeze, device="cpu", steps=5)
        self.assertEqual(sp_fail["core_pass"], 0)
        self.assertEqual(sp_fail["dir4_pass"], 0)
        self.assertFalse(sp_fail["all_core_pass"])

    def test_curriculum_scheduler_ppo_and_resume_kl_ref_restoration(self) -> None:
        from sim.combat_train.eval import TIER_SCENARIO_IDS

        sched = CurriculumScheduler(mode="auto")
        self.assertEqual(sched.current_stage, 1)
        self.assertEqual(len(sched.scenario_weights), 42)  # 0..39 excl 24 + 76, 77, 84
        self.assertNotIn("24", sched.scenario_weights)
        self.assertNotIn(24, TIER_SCENARIO_IDS["singles"])
        self.assertIn(76, TIER_SCENARIO_IDS["singles"])
        self.assertIn(77, TIER_SCENARIO_IDS["singles"])
        self.assertIn(84, TIER_SCENARIO_IDS["singles"])

        changed, st = sched.update_from_val_report(
            {"tiers": {"singles": {"win_rate": 0.94, "avg_hits_taken": 0.8}}, "buried_verbs": []}
        )
        self.assertTrue(changed)
        self.assertEqual(st, 2)
        self.assertEqual(len(sched.scenario_weights), 77)  # 0..59 + 68..74 + 76..86 excl 24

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
        self.assertEqual(len(sched.scenario_weights), SCENARIO_COUNT - 1)  # 81 active scenarios

        # Verify #219 P1-3: --resume preserves exact frozen KL ref_state_dict across restarts!
        with tempfile.TemporaryDirectory() as td:
            init_p = Path(td) / "init.pt"
            m_init = CombatActorCritic(hidden_dim=256, d_model=64, num_attn_layers=1)
            save_checkpoint(init_p, m_init, metadata={"kind": "init"})
            init_move_b = m_init.move_head.bias.detach().clone()

            ckpt1 = train_ppo(
                "smoke_kl_resume",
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
                kl_init_coef=0.05,
                eval_every=2,
                eval_seeds_per_tier=4,
                out_dir=td,
                init_ckpt=init_p,
                device_str="cpu",
                env_factory=lambda cfg, n: _MockCombatVecEnv(cfg, n, max_ep_steps=8),
                stop_after_update=2,
            )
            self.assertTrue(ckpt1.is_file())
            latest = Path(td) / "smoke_kl_resume" / "latest.pt"
            _, _, ts1 = load_checkpoint_with_training_state(latest, device="cpu", require_full=True)
            assert ts1 is not None
            self.assertIn("ref_state_dict", ts1)
            self.assertTrue(torch.allclose(ts1["ref_state_dict"]["move_head.bias"], init_move_b))

            # Resume for 1 more update: ref_state_dict MUST still equal original frozen init weights!
            ckpt2 = train_ppo(
                "smoke_kl_resume",
                stage="auto",
                total_steps=512,
                num_envs=8,
                rollout_len=16,
                bptt_len=8,
                ppo_epochs=1,
                num_minibatches=2,
                kl_init_coef=0.05,
                eval_every=10,
                out_dir=td,
                resume_ckpt=latest,
                device_str="cpu",
                env_factory=lambda cfg, n: _MockCombatVecEnv(cfg, n, max_ep_steps=8),
                stop_after_update=3,
            )
            self.assertTrue(ckpt2.is_file())
            _, _, ts2 = load_checkpoint_with_training_state(latest, device="cpu", require_full=True)
            assert ts2 is not None
            self.assertIn("ref_state_dict", ts2)
            self.assertTrue(torch.allclose(ts2["ref_state_dict"]["move_head.bias"], init_move_b))
            self.assertIn("best_stage", ts2)
            self.assertIn("best_score_by_stage", ts2)

            # #264 P1: Stage-1 100% eval stamps stage=1 BEFORE advancing to Stage-2, and
            # Stage-2 80% eval STILL updates best.pt (Stage-1 100% never blocks Stage-2)!
            from unittest.mock import patch

            fake_reports = [
                {
                    "overall": {"win_rate": 1.0, "avg_hits_taken": 0.2},
                    "tiers": {"singles": {"win_rate": 1.0, "avg_hits_taken": 0.2}},
                    "buried_verbs": [],
                },
                {
                    "overall": {"win_rate": 0.80, "avg_hits_taken": 1.0},
                    "tiers": {
                        "singles": {"win_rate": 0.90, "avg_hits_taken": 0.5},
                        "groups": {"win_rate": 0.80, "avg_hits_taken": 1.0},
                        "herds": {"win_rate": 0.80, "avg_hits_taken": 1.0},
                        "escape": {"win_rate": 0.80, "avg_hits_taken": 1.0},
                    },
                    "buried_verbs": [],
                },
            ]
            rep_iter = iter(fake_reports)
            with patch("sim.combat_train.ppo.run_behavior_runner", side_effect=lambda *a, **kw: next(rep_iter)):
                b_stage1 = train_ppo(
                    "smoke_stage_best",
                    stage="auto",
                    hidden_dim=256,
                    d_model=64,
                    num_attn_layers=1,
                    total_steps=256,
                    num_envs=8,
                    rollout_len=16,
                    bptt_len=8,
                    ppo_epochs=1,
                    num_minibatches=2,
                    eval_every=1,
                    eval_seeds_per_tier=4,
                    out_dir=td,
                    device_str="cpu",
                    env_factory=lambda cfg, n: _MockCombatVecEnv(cfg, n, max_ep_steps=8),
                    stop_after_update=1,
                )
                _, meta_s1 = load_checkpoint(b_stage1, device="cpu")
                self.assertEqual(meta_s1["stage"], 1)
                self.assertEqual(meta_s1["eval_stage"], 1)
                _, _, ts_s1 = load_checkpoint_with_training_state(Path(td) / "smoke_stage_best" / "latest.pt", device="cpu", require_full=True)
                assert ts_s1 is not None
                self.assertEqual(ts_s1["stage"], 2)  # advanced AFTER stamping eval_stage=1!

                b_stage2 = train_ppo(
                    "smoke_stage_best",
                    stage="auto",
                    hidden_dim=256,
                    d_model=64,
                    num_attn_layers=1,
                    total_steps=256,
                    num_envs=8,
                    rollout_len=16,
                    bptt_len=8,
                    ppo_epochs=1,
                    num_minibatches=2,
                    eval_every=1,
                    eval_seeds_per_tier=4,
                    out_dir=td,
                    resume_ckpt=Path(td) / "smoke_stage_best" / "latest.pt",
                    device_str="cpu",
                    env_factory=lambda cfg, n: _MockCombatVecEnv(cfg, n, max_ep_steps=8),
                    stop_after_update=2,
                )
                _, meta_s2 = load_checkpoint(b_stage2, device="cpu")
                self.assertEqual(meta_s2["stage"], 2)
                self.assertAlmostEqual(meta_s2["val_overall"]["win_rate"], 0.80, places=4)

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
            self.assertIn("gear_craft_loot_census", rep)
            txt = format_behavior_runner_report(rep)
            self.assertIn("combat_v2", txt)
            self.assertIn("pointer_loot_pickups:", txt)
            self.assertIn("[Table 4]", txt)

        rep6 = evaluate_six_tier_balanced(
            "mock6",
            agent_kind="random",
            split="val",
            singles_repeats=1,
            env_factory=lambda cfg, n: _MockCombatVecEnv(cfg, n, max_ep_steps=4),
        )
        self.assertEqual(rep6["obs_schema_hash"], f"0x{EXPECTED_OBS_SCHEMA_HASH:016x}")
        self.assertEqual(rep6["engine_fingerprint"], f"0x{EXPECTED_ENGINE_FINGERPRINT:016x}")
        self.assertEqual(rep6["tiers"]["singles"]["n"], len(TIER_SCENARIO_IDS["singles"]))

    def test_kickstart_bc_train_only_collection_and_bptt_training(self) -> None:
        from sim.combat_train import TRAIN_SEED_MIN, VAL_SEED_MIN
        from sim.combat_train.bc import (
            _assert_train_seeds,
            collect_filtered_episodes,
            pack_episodes_to_streams,
            train_bc,
        )

        _assert_train_seeds([TRAIN_SEED_MIN, VAL_SEED_MIN - 1])
        with self.assertRaises(ValueError):
            _assert_train_seeds([VAL_SEED_MIN])

        seen_splits: list[str] = []

        def _mock_factory(cfg: CombatSimConfig, n: int):
            seen_splits.append(cfg.split)
            return _MockCombatVecEnv(cfg, n, max_ep_steps=6)

        eps_b, st_b = collect_filtered_episodes(
            [0, 1, 24, 68],
            source="baseline",
            target_per_scenario=2,
            max_attempts_per_scenario=8,
            num_envs=4,
            env_factory=_mock_factory,
        )
        self.assertTrue(all(sp == "train" for sp in seen_splits))
        self.assertNotIn("24", st_b["by_scenario"])
        self.assertIn("68", st_b["by_scenario"])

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
        packed = pack_episodes_to_streams(all_eps, num_streams=2, bptt_len=8, rng=np.random.default_rng(7))
        self.assertEqual(packed["obs"].shape[0] % 8, 0)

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
            self.assertIn("PICKUP_LOOT_TOTAL", meta["rare_survival_verb_steps"])
            loaded, lmeta = load_checkpoint(out_ckpt, device="cpu")
            self.assertEqual(lmeta["episodes"], len(all_eps))
            self.assertEqual(loaded.hidden_dim, trained.hidden_dim)

    def test_faststack_bias_floor_bit_identical(self) -> None:
        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))
        for dev in devices:
            m_ref = CombatActorCritic(hidden_dim=256, d_model=64, num_attn_layers=1).to(dev)
            m_fast = CombatActorCritic(hidden_dim=256, d_model=64, num_attn_layers=1).to(dev)
            with torch.no_grad():
                vals = torch.linspace(-12.0, 2.0, UTILITY_VERBS, device=dev)
                vals[0] = -15.0  # V_NONE must NOT be clamped!
                m_ref.utility_verb_head.bias.copy_(vals)
                m_ref.loot_ptr_bias.fill_(-11.25)
                m_fast.load_state_dict(m_ref.state_dict())

            enforce_survival_verb_bias_floor(m_ref, floor=-6.0)
            enforce_survival_verb_bias_floor_fast(m_fast, floor=-6.0)
            self.assertTrue(torch.equal(m_ref.utility_verb_head.bias, m_fast.utility_verb_head.bias))
            self.assertTrue(torch.equal(m_ref.loot_ptr_bias, m_fast.loot_ptr_bias))
            self.assertEqual(float(m_fast.utility_verb_head.bias[0].item()), -15.0)

            # Also verify explicit index tensor path
            m_fast2 = CombatActorCritic(hidden_dim=256, d_model=64, num_attn_layers=1).to(dev)
            with torch.no_grad():
                m_fast2.utility_verb_head.bias.copy_(vals)
                m_fast2.loot_ptr_bias.fill_(-11.25)
            idx_t = torch.tensor(STAGE2_UNBURY_VERBS, dtype=torch.long, device=dev)
            enforce_survival_verb_bias_floor_fast(m_fast2, floor=-6.0, idx_tensor=idx_t)
            self.assertTrue(torch.equal(m_ref.utility_verb_head.bias, m_fast2.utility_verb_head.bias))
            self.assertTrue(torch.equal(m_ref.loot_ptr_bias, m_fast2.loot_ptr_bias))

    def test_faststack_cached_ref_kl_and_hidden_equivalence(self) -> None:
        import torch.nn.functional as F

        torch.manual_seed(123)
        rng = np.random.default_rng(123)
        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))

        T, N = 12, 6
        prev_mm_tf32 = torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else False
        prev_cd_tf32 = torch.backends.cudnn.allow_tf32 if torch.cuda.is_available() else False
        try:
            for dev in devices:
                if dev.type == "cuda":
                    # Disable TF32 (10-bit mantissa) for strict <1e-5 FP32 math-equivalence verification
                    torch.backends.cuda.matmul.allow_tf32 = False
                    torch.backends.cudnn.allow_tf32 = False
                ref_m = CombatActorCritic(hidden_dim=256, d_model=64, num_attn_layers=1).to(dev).eval()
                cur_m = CombatActorCritic(hidden_dim=256, d_model=64, num_attn_layers=1).to(dev).eval()
                with torch.no_grad():
                    for p in cur_m.parameters():
                        p.add_(0.05 * torch.randn_like(p))

                h_step = ref_m.init_hidden(N, dev)
                h_fast = h_step.clone()
                h_cur = cur_m.init_hidden(N, dev)

                # Run 2 consecutive rollouts with BOTH mid-rollout AND t=0 boundary episode resets!
                for r_idx in range(2):
                    obs_seq = torch.stack([_make_synthetic_obs(N, seed=100 * r_idx + t) for t in range(T)], dim=0).to(dev)
                    pd_np = np.zeros((T, N), dtype=np.float32)
                    if r_idx == 0:
                        pd_np[3, 1] = 1.0
                        pd_np[7, 4] = 1.0
                        pd_np[11, 2] = 1.0
                    else:
                        # Boundary reset at t=0 for env 0 & env 5 + mid-sequence resets!
                        pd_np[0, 0] = 1.0
                        pd_np[0, 5] = 1.0
                        pd_np[5, 3] = 1.0
                    b_pd = torch.from_numpy(pd_np).to(dev)

                    mm_np = rng.integers(0, 2, size=(T, N, MOVE_ACTIONS), dtype=np.uint8)
                    mm_np[:, :, 0] = 1
                    vm_np = rng.integers(0, 2, size=(T, N, VERB_ACTIONS), dtype=np.uint8)
                    vm_np[:, :, 0] = 1
                    b_mm = torch.from_numpy(mm_np).to(dev)
                    b_vm = torch.from_numpy(vm_np).to(dev)

                    with torch.no_grad():
                        cur_m_log, cur_v_log, _, h_cur = cur_m.forward_sequence(obs_seq, b_pd, h_cur)

                        # Reference path: step-by-step `ref_model.forward_step()` + `forward_kl_masked()`
                        ref_m_lp_steps = []
                        ref_v_lp_steps = []
                        kl_m_ref_steps = []
                        kl_v_ref_steps = []
                        for t in range(T):
                            h_step = h_step * (1.0 - b_pd[t]).view(1, N, 1)
                            rm_t, rv_t, _, h_step = ref_m.forward_step(obs_seq[t], h_step)
                            ref_m_lp_steps.append(F.log_softmax(masked_logits(rm_t, b_mm[t]), dim=-1))
                            ref_v_lp_steps.append(F.log_softmax(masked_logits(rv_t, b_vm[t]), dim=-1))
                            kl_m_ref_steps.append(forward_kl_masked(rm_t, cur_m_log[t], b_mm[t]))
                            kl_v_ref_steps.append(forward_kl_masked(rv_t, cur_v_log[t], b_vm[t]))
                        ref_m_lp_gt = torch.stack(ref_m_lp_steps, dim=0)
                        ref_v_lp_gt = torch.stack(ref_v_lp_steps, dim=0)
                        kl_m_gt = torch.stack(kl_m_ref_steps, dim=0)
                        kl_v_gt = torch.stack(kl_v_ref_steps, dim=0)

                        # FastStack path: single-pass sliced `compute_cached_ref_log_probs()` + `forward_kl_from_ref_logp()`
                        cached_m_lp, cached_v_lp, h_fast = compute_cached_ref_log_probs(
                            ref_m,
                            obs_seq,
                            b_pd,
                            b_mm,
                            b_vm,
                            h_fast,
                            use_bf16=False,
                            max_tokens_per_slice=24,  # forces multiple env slices!
                        )
                        kl_m_fast = forward_kl_from_ref_logp(cached_m_lp, cur_m_log, b_mm)
                        kl_v_fast = forward_kl_from_ref_logp(cached_v_lp, cur_v_log, b_vm)

                    self.assertLess(float((cached_m_lp - ref_m_lp_gt).abs().max().item()), 1e-5)
                    self.assertLess(float((cached_v_lp - ref_v_lp_gt).abs().max().item()), 1e-5)
                    self.assertLess(float((kl_m_fast - kl_m_gt).abs().max().item()), 1e-5)
                    self.assertLess(float((kl_v_fast - kl_v_gt).abs().max().item()), 1e-5)
                    self.assertLess(float((h_fast - h_step).abs().max().item()), 1e-5)

                if dev.type == "cuda":
                    # Also verify BF16 sliced cache matches un-sliced BF16 forward_sequence + forward_kl_masked
                    with torch.no_grad():
                        h0_bf = ref_m.init_hidden(N, dev)
                        with make_autocast(dev, True):
                            rm_bf, rv_bf, _, hn_bf = ref_m.forward_sequence(obs_seq, b_pd, h0_bf)
                        kl_m_bf_gt = forward_kl_masked(rm_bf, cur_m_log, b_mm)
                        kl_v_bf_gt = forward_kl_masked(rv_bf, cur_v_log, b_vm)
                        cm_bf, cv_bf, hn_fast_bf = compute_cached_ref_log_probs(
                            ref_m, obs_seq, b_pd, b_mm, b_vm, h0_bf, use_bf16=True, max_tokens_per_slice=24
                        )
                        self.assertLess(float((forward_kl_from_ref_logp(cm_bf, cur_m_log, b_mm) - kl_m_bf_gt).abs().max().item()), 1e-4)
                        self.assertLess(float((forward_kl_from_ref_logp(cv_bf, cur_v_log, b_vm) - kl_v_bf_gt).abs().max().item()), 1e-4)
                        self.assertLess(float((hn_fast_bf - hn_bf).abs().max().item()), 1e-3)
        finally:
            if torch.cuda.is_available():
                torch.backends.cuda.matmul.allow_tf32 = prev_mm_tf32
                torch.backends.cudnn.allow_tf32 = prev_cd_tf32

    def test_faststack_vectorized_shaping_matches_step_by_step(self) -> None:
        rcfg = CombatRewardConfig()
        rcfg.validate()

        # 1. Synthetic multi-branch edge-case sequence (beefalo M1->M2->M3, first kill, craft cancel, armor break, resets)
        T_syn, N_syn = 10, 4
        rng = np.random.default_rng(77)
        obs_syn = np.zeros((T_syn + 1, N_syn, OBS_DIM), dtype=np.float32)
        obs_syn[:, :, SELF_OFFSET + 0] = 1.0
        obs_syn[:, :, SELF_OFFSET + 16] = 1.0  # lit
        obs_syn[:, :, GOAL_OFFSET + GOAL_ENGAGE_TARGET] = 1.0
        # Env 0: 2 beefalo -> M1 at t=1 -> M2 at t=2 -> M3 swing at t=3 -> done won at t=4
        for t in range(T_syn + 1):
            obs_syn[t, 0, MOB_OFFSET + 0] = 1.0
            obs_syn[t, 0, MOB_OFFSET + 1] = 6.0
            obs_syn[t, 0, MOB_OFFSET + 12] = 1.0
            obs_syn[t, 0, MOB_OFFSET + 4] = 3.0 / 25.0
            obs_syn[t, 0, MOB_OFFSET + 2] = 3.0 / 25.0
            obs_syn[t, 0, MOB_OFFSET + 31] = 1.0
            if t <= 2:
                obs_syn[t, 0, MOB_OFFSET + MOB_FEAT_DIM + 0] = 1.0
                obs_syn[t, 0, MOB_OFFSET + MOB_FEAT_DIM + 1] = 6.0
                obs_syn[t, 0, MOB_OFFSET + MOB_FEAT_DIM + 12] = 1.0 if t == 0 else 0.0
                obs_syn[t, 0, MOB_OFFSET + MOB_FEAT_DIM + 2] = (5.0 if t <= 1 else 34.0) / 25.0
        # Env 1: 2 mobs -> clean first kill at t=2 -> done died at t=5
        for t in range(T_syn + 1):
            obs_syn[t, 1, MOB_OFFSET + 0] = 1.0
            obs_syn[t, 1, MOB_OFFSET + 1] = 28.0
            if t <= 2:
                obs_syn[t, 1, MOB_OFFSET + MOB_FEAT_DIM + 0] = 1.0
                obs_syn[t, 1, MOB_OFFSET + MOB_FEAT_DIM + 1] = 26.0
        # Env 2: crafting aborted early at t=3
        obs_syn[1:4, 2, SELF_OFFSET + 13] = 1.0
        obs_syn[4, 2, SELF_OFFSET + 3] = 5.0 / 8.0
        # Env 3: hit & armor loss at t=2
        obs_syn[3:, 3, SELF_OFFSET + 0] = 135.0 / 150.0

        moves_syn = rng.integers(0, MOVE_ACTIONS, size=(T_syn, N_syn), dtype=np.uint8)
        verbs_syn = np.zeros((T_syn, N_syn), dtype=np.uint8)
        verbs_syn[3, 0] = ATTACK_SLOT_OFFSET
        verbs_syn[1, 2] = V_CRAFT_ARMOR
        rust_rew_syn = np.zeros((T_syn, N_syn), dtype=np.float32)
        rust_rew_syn[3, 0] = 0.08
        rust_rew_syn[2, 1] = 0.60
        dones_syn = np.zeros((T_syn, N_syn), dtype=np.uint8)
        dones_syn[4, 0] = 1
        dones_syn[5, 1] = 1
        done_infos_syn: list[list[dict[str, Any]]] = [[] for _ in range(T_syn)]
        done_infos_syn[4] = [{"env_idx": 0, "won": True, "hits_taken": 0}]
        done_infos_syn[5] = [{"env_idx": 1, "died": True, "hits_taken": 4}]
        hits_d_syn = np.zeros((T_syn, N_syn), dtype=np.int32)
        hits_d_syn[2, 3] = 1
        kills_d_syn = np.zeros((T_syn, N_syn), dtype=np.int32)
        kills_d_syn[2, 1] = 1
        armor_l_syn = np.zeros((T_syn, N_syn), dtype=np.float32)
        armor_l_syn[2, 3] = 40.0
        craft_s_syn = np.zeros((T_syn, N_syn), dtype=np.int32)
        craft_s_syn[1:4, 2] = [1, 2, 3]

        hwm_ref = HwmMilestoneTracker(N_syn)
        hwm_batch = HwmMilestoneTracker(N_syn)
        rew_step = np.empty((T_syn, N_syn), dtype=np.float32)
        for t in range(T_syn):
            rew_step[t] = compute_combat_shaping(
                obs_syn[t], obs_syn[t + 1], moves_syn[t], verbs_syn[t], rust_rew_syn[t],
                dones_syn[t], done_infos_syn[t], rcfg, hwm_tracker=hwm_ref,
                step_hits_delta=hits_d_syn[t], step_kills_delta=kills_d_syn[t],
                step_armor_loss=armor_l_syn[t], craft_steps_pre=craft_s_syn[t],
            )
        rew_batch = compute_combat_shaping_batch(
            obs_syn, moves_syn, verbs_syn, rust_rew_syn, dones_syn, done_infos_syn,
            rcfg, hwm_tracker=hwm_batch, step_hits_delta=hits_d_syn,
            step_kills_delta=kills_d_syn, step_armor_loss=armor_l_syn, craft_steps_pre=craft_s_syn,
        )
        self.assertLess(float(np.max(np.abs(rew_step - rew_batch))), 1e-5)
        for attr in ("step_in_ep", "init_mob_cnt", "hits_taken_ep", "seen_multi_beefalo", "paid_m1", "paid_m2", "paid_m3", "paid_first_kill"):
            self.assertTrue(np.array_equal(getattr(hwm_ref, attr), getattr(hwm_batch, attr)), f"mismatch on {attr}")

        # 2. Real multi-step CombatVecEnv rollout (`rev 11` DLL when built!) across Stage 3 scenarios
        dll = default_combat_lib_path()
        if dll.is_file():
            N_dll, T_dll = 16, 64
            with CombatVecEnv(
                num_envs=N_dll,
                num_threads=4,
                config=CombatSimConfig(stage=3, split="train", auto_reset=True, randomize=True),
            ) as env:
                obs_np, _, _ = env.reset(np.arange(10_000, 10_000 + N_dll, dtype=np.uint64))
                obs_seq = np.empty((T_dll + 1, N_dll, OBS_DIM), dtype=np.float32)
                m_buf = np.empty((T_dll, N_dll), dtype=np.uint8)
                v_buf = np.empty((T_dll, N_dll), dtype=np.uint8)
                rr_buf = np.empty((T_dll, N_dll), dtype=np.float32)
                d_buf = np.empty((T_dll, N_dll), dtype=np.uint8)
                hd_buf = np.empty((T_dll, N_dll), dtype=np.int32)
                kd_buf = np.empty((T_dll, N_dll), dtype=np.int32)
                al_buf = np.empty((T_dll, N_dll), dtype=np.float32)
                cs_buf = np.empty((T_dll, N_dll), dtype=np.int32)
                infos_all: list[list[dict[str, Any]]] = []

                prev_h = np.zeros((N_dll,), dtype=np.int32)
                prev_k = np.zeros((N_dll,), dtype=np.int32)
                prev_a = np.zeros((N_dll,), dtype=np.float32)
                c_ep = np.zeros((N_dll,), dtype=np.int32)

                hwm_r2 = HwmMilestoneTracker(N_dll)
                hwm_b2 = HwmMilestoneTracker(N_dll)
                rew_s2 = np.empty((T_dll, N_dll), dtype=np.float32)

                for t in range(T_dll):
                    np.copyto(obs_seq[t], obs_np)
                    c_ep = np.where(obs_np[:, SELF_OFFSET + 13] > 0.5, c_ep + 1, 0)
                    np.copyto(cs_buf[t], c_ep)
                    bm, bv = env.baseline_act()
                    np.copyto(m_buf[t], bm)
                    np.copyto(v_buf[t], bv)
                    pre_copy = obs_np.copy()
                    obs_np, _, _, rr_np, dn_np, dinfos = env.step(bm, bv, collect_infos=True)
                    np.copyto(rr_buf[t], rr_np)
                    np.copyto(d_buf[t], dn_np)
                    infos_all.append(dinfos)

                    ch, ck, ca = env.step_info_arrays()
                    hd_buf[t] = np.maximum(0, ch - prev_h)
                    kd_buf[t] = np.maximum(0, ck - prev_k)
                    al_buf[t] = np.maximum(0.0, ca - prev_a)
                    dm = dn_np != 0
                    prev_h = np.where(dm, 0, ch)
                    prev_k = np.where(dm, 0, ck)
                    prev_a = np.where(dm, 0.0, ca)

                    rew_s2[t] = compute_combat_shaping(
                        pre_copy, obs_np, bm, bv, rr_np, dn_np, dinfos, rcfg,
                        hwm_tracker=hwm_r2, step_hits_delta=hd_buf[t],
                        step_kills_delta=kd_buf[t], step_armor_loss=al_buf[t],
                        craft_steps_pre=cs_buf[t],
                    )
                    if np.any(dm):
                        c_ep = np.where(dm, 0, c_ep)

                np.copyto(obs_seq[T_dll], obs_np)
                rew_b2 = compute_combat_shaping_batch(
                    obs_seq, m_buf, v_buf, rr_buf, d_buf, infos_all, rcfg,
                    hwm_tracker=hwm_b2, step_hits_delta=hd_buf,
                    step_kills_delta=kd_buf, step_armor_loss=al_buf, craft_steps_pre=cs_buf,
                )
                self.assertLess(float(np.max(np.abs(rew_s2 - rew_b2))), 1e-5)
                for attr in ("step_in_ep", "init_mob_cnt", "hits_taken_ep", "seen_multi_beefalo", "paid_m1", "paid_m2", "paid_m3", "paid_first_kill"):
                    self.assertTrue(np.array_equal(getattr(hwm_r2, attr), getattr(hwm_b2, attr)), f"DLL mismatch on {attr}")

    def test_lantern_loop_pen_and_focus_fire_bonus_shaping(self) -> None:
        # 0. Defaults strictly 0.0 (zero change to existing configs) and negative values fail fast
        rcfg_def = CombatRewardConfig()
        self.assertEqual(rcfg_def.lantern_loop_pen, 0.0)
        self.assertEqual(rcfg_def.focus_fire_bonus, 0.0)
        with self.assertRaises(ValueError):
            CombatRewardConfig(lantern_loop_pen=-0.1).validate()
        with self.assertRaises(ValueError):
            CombatRewardConfig(focus_fire_bonus=-0.1).validate()

        # 1. Lantern-loop shaping (`ticks_per_step=2` -> 15 Hz -> 2.0s window = 30 steps)
        rcfg_l = CombatRewardConfig(
            step_penalty=0.0, stall_pen=0.0, unengaged_stall_pen=0.0,
            lantern_toggle_pen=0.0, lantern_loop_pen=0.5,
        )
        rcfg_l.validate()
        T_l, N_l = 40, 3
        obs_l = np.zeros((T_l + 1, N_l, OBS_DIM), dtype=np.float32)
        obs_l[:, :, SELF_OFFSET + 0] = 1.0
        obs_l[:, :, SELF_OFFSET + 16] = 1.0
        obs_l[:, :, GOAL_OFFSET + GOAL_ENGAGE_TARGET] = 1.0
        # Env 0: visible hostile mob -> drop at t=2 (free), rapid pickup at t=10 (dt=8 <= 30 -> PENALIZED),
        #        rapid re-drop at t=15 (dt=5 <= 30 -> PENALIZED), slow pickup at t=39 (dt=24 <= 30 -> PENALIZED)
        # Env 1: visible hostile mob -> drop at t=2 (free), patient pickup at t=35 (dt=33 > 30 -> FREE!)
        # Env 2: 0 visible hostile mobs (burrowed/absent) -> drop at t=2 (PENALIZED!), post-fight pickup at t=35 (FREE!)
        for e in (0, 1):
            obs_l[:, e, MOB_OFFSET + 0] = 1.0
            obs_l[:, e, MOB_OFFSET + 1] = 23.0  # worm
            obs_l[:, e, MOB_OFFSET + 12] = 1.0  # targeting
            obs_l[:, e, MOB_OFFSET + 15] = 1.0  # visible
        # Env 2 has an INVISIBLE/burrowed worm (vis=0) -> still counts as 0 visible hostiles
        obs_l[:, 2, MOB_OFFSET + 0] = 1.0
        obs_l[:, 2, MOB_OFFSET + 1] = 23.0
        obs_l[:, 2, MOB_OFFSET + 12] = 1.0
        obs_l[:, 2, MOB_OFFSET + 15] = 0.0

        moves_l = np.zeros((T_l, N_l), dtype=np.uint8)
        verbs_l = np.zeros((T_l, N_l), dtype=np.uint8)
        verbs_l[2, 0] = V_DROP_LANTERN
        verbs_l[10, 0] = V_PICKUP_LANTERN
        verbs_l[15, 0] = V_DROP_LANTERN
        verbs_l[2, 1] = V_DROP_LANTERN
        verbs_l[35, 1] = V_PICKUP_LANTERN
        verbs_l[2, 2] = V_DROP_LANTERN
        verbs_l[35, 2] = V_PICKUP_LANTERN
        rr_l = np.zeros((T_l, N_l), dtype=np.float32)
        dn_l = np.zeros((T_l, N_l), dtype=np.uint8)
        infos_l: list[list[dict[str, Any]]] = [[] for _ in range(T_l)]

        trk_l_step = HwmMilestoneTracker(N_l)
        trk_l_batch = HwmMilestoneTracker(N_l)
        rew_ls = np.empty((T_l, N_l), dtype=np.float32)
        for t in range(T_l):
            rew_ls[t] = compute_combat_shaping(
                obs_l[t], obs_l[t + 1], moves_l[t], verbs_l[t], rr_l[t], dn_l[t], infos_l[t],
                rcfg_l, hwm_tracker=trk_l_step, ticks_per_step=2,
            )
        rew_lb = compute_combat_shaping_batch(
            obs_l, moves_l, verbs_l, rr_l, dn_l, infos_l, rcfg_l, hwm_tracker=trk_l_batch, ticks_per_step=2,
        )
        self.assertLess(float(np.max(np.abs(rew_ls - rew_lb))), 1e-6)
        self.assertAlmostEqual(float(rew_lb[2, 0]), 0.0, places=5)     # Legitimate drop with visible hostile
        self.assertAlmostEqual(float(rew_lb[10, 0]), -0.5, places=5)   # Rapid pickup within 2.0s
        self.assertAlmostEqual(float(rew_lb[15, 0]), -0.5, places=5)   # Rapid re-drop within 2.0s
        self.assertAlmostEqual(float(rew_lb[2, 1]), 0.0, places=5)     # Legitimate drop
        self.assertAlmostEqual(float(rew_lb[35, 1]), 0.0, places=5)    # Patient pickup > 2.0s -> free
        self.assertAlmostEqual(float(rew_lb[2, 2]), -0.5, places=5)    # Zero visible hostiles drop -> penalized
        self.assertAlmostEqual(float(rew_lb[35, 2]), 0.0, places=5)    # Post-fight pickup with 0 mobs -> free

        # 2. Multi-mob focus-fire shaping (`ticks_per_step=2` -> min_dt=5, max_dt=120)
        rcfg_f = CombatRewardConfig(
            step_penalty=0.0, stall_pen=0.0, unengaged_stall_pen=0.0,
            rust_reward_weight=0.0, clean_first_kill_bonus=0.0, focus_fire_bonus=0.25,
        )
        rcfg_f.validate()
        T_f, N_f = 28, 3
        obs_f = np.zeros((T_f + 1, N_f, OBS_DIM), dtype=np.float32)
        obs_f[:, :, SELF_OFFSET + 0] = 1.0
        obs_f[:, :, SELF_OFFSET + 16] = 1.0
        obs_f[:, :, GOAL_OFFSET + GOAL_ENGAGE_TARGET] = 1.0
        # Env 0 & Env 1: 2 alive visible hostile worms (slot 0 at +2u, slot 1 at -2u)
        for e in (0, 1):
            for slot_i, x_u in ((0, 2.0), (1, -2.0)):
                b = MOB_OFFSET + slot_i * MOB_FEAT_DIM
                obs_f[:, e, b + 0] = 1.0
                obs_f[:, e, b + 1] = 23.0
                obs_f[:, e, b + 2] = x_u / 25.0
                obs_f[:, e, b + 4] = abs(x_u) / 25.0
                obs_f[:, e, b + 12] = 1.0
                obs_f[:, e, b + 15] = 1.0
                obs_f[:, e, b + 31] = 1.0
        # Env 2: ONLY 1 alive hostile worm -> focus_fire_bonus must NEVER fire
        obs_f[:, 2, MOB_OFFSET + 0] = 1.0
        obs_f[:, 2, MOB_OFFSET + 1] = 23.0
        obs_f[:, 2, MOB_OFFSET + 2] = 2.0 / 25.0
        obs_f[:, 2, MOB_OFFSET + 4] = 2.0 / 25.0
        obs_f[:, 2, MOB_OFFSET + 12] = 1.0
        obs_f[:, 2, MOB_OFFSET + 15] = 1.0
        obs_f[:, 2, MOB_OFFSET + 31] = 1.0

        moves_f = np.zeros((T_f, N_f), dtype=np.uint8)
        verbs_f = np.zeros((T_f, N_f), dtype=np.uint8)
        rr_f = np.zeros((T_f, N_f), dtype=np.float32)
        dn_f = np.zeros((T_f, N_f), dtype=np.uint8)
        kd_f = np.zeros((T_f, N_f), dtype=np.int32)
        infos_f: list[list[dict[str, Any]]] = [[] for _ in range(T_f)]

        # Env 0: engages slot 0 at t=1 (0 bonus), spams no-damage attack at t=7 (0 bonus),
        #        lands follow-up hit on slot 0 at t=10 (+0.25!), rapid duplicate at t=11 (0 bonus, <min_dt),
        #        finishing kill hit on slot 0 at t=16 (+0.25! & resets lock), new hit on slot 1 at t=22 (0 bonus)
        for t in (1, 7, 10, 11, 16):
            verbs_f[t, 0] = attack_slot_verb(0)
        for t in (1, 10, 11, 16):
            rr_f[t, 0] = 0.06  # real damage receipt
        kd_f[16, 0] = 1        # slot 0 killed on t=16
        verbs_f[22, 0] = attack_slot_verb(1)
        rr_f[22, 0] = 0.06

        # Env 1: spreads hits slot 0 (t=1) -> slot 1 (t=8) -> slot 0 (t=15) -> 0 focus bonus!
        verbs_f[1, 1] = attack_slot_verb(0); rr_f[1, 1] = 0.06
        verbs_f[8, 1] = attack_slot_verb(1); rr_f[8, 1] = 0.06
        verbs_f[15, 1] = attack_slot_verb(0); rr_f[15, 1] = 0.06

        # Env 2: 1 mob only -> repeated hits on slot 0 at t=1, 8, 15 -> 0 focus bonus!
        for t in (1, 8, 15):
            verbs_f[t, 2] = attack_slot_verb(0)
            rr_f[t, 2] = 0.06

        trk_f_step = HwmMilestoneTracker(N_f)
        trk_f_batch = HwmMilestoneTracker(N_f)
        rew_fs = np.empty((T_f, N_f), dtype=np.float32)
        for t in range(T_f):
            rew_fs[t] = compute_combat_shaping(
                obs_f[t], obs_f[t + 1], moves_f[t], verbs_f[t], rr_f[t], dn_f[t], infos_f[t],
                rcfg_f, hwm_tracker=trk_f_step, step_kills_delta=kd_f[t], ticks_per_step=2,
            )
        rew_fb = compute_combat_shaping_batch(
            obs_f, moves_f, verbs_f, rr_f, dn_f, infos_f, rcfg_f,
            hwm_tracker=trk_f_batch, step_kills_delta=kd_f, ticks_per_step=2,
        )
        self.assertLess(float(np.max(np.abs(rew_fs - rew_fb))), 1e-6)
        self.assertAlmostEqual(float(rew_fb[1, 0]), 0.0, places=5)     # Initial engage
        self.assertAlmostEqual(float(rew_fb[7, 0]), 0.0, places=5)     # No damage/flinch -> anti-farm 0
        self.assertAlmostEqual(float(rew_fb[10, 0]), 0.25, places=5)   # Focused follow-up hit!
        self.assertAlmostEqual(float(rew_fb[11, 0]), 0.0, places=5)    # Within 0.35s swing cooldown -> 0
        self.assertAlmostEqual(float(rew_fb[16, 0]), 0.25, places=5)   # Finishing blow on focused mob!
        self.assertAlmostEqual(float(rew_fb[22, 0]), 0.0, places=5)    # Fresh target after kill reset
        self.assertAlmostEqual(float(rew_fb[:, 1].sum()), 0.0, places=5)  # Target-spreading gets 0
        self.assertAlmostEqual(float(rew_fb[:, 2].sum()), 0.0, places=5)  # Single mob gets 0


class TestServeHTTP(unittest.TestCase):
    def test_loopback_http_security_pointer_target_and_handoff(self) -> None:
        model = CombatActorCritic(hidden_dim=256, d_model=64, num_attn_layers=1).eval()
        with torch.no_grad():
            model.utility_verb_head.bias.fill_(-10.0)
            model.ptr_bias.fill_(10.0)
            model.loot_ptr_bias.fill_(-10.0)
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

            st, _ = _req("GET", "/health", headers={"Origin": "http://evil.example"})
            self.assertEqual(st, 403)
            st, _ = _req("GET", "/health", headers={"Host": "evil.example:8769"})
            self.assertEqual(st, 403)

            st, health = _req("GET", "/health")
            self.assertEqual(st, 200)
            self.assertTrue(health["ok"])
            self.assertEqual(health["obs_schema_version"], OBS_SCHEMA_VERSION)
            self.assertEqual(health["obs_dim"], OBS_DIM)
            self.assertEqual(health["verb_actions"], VERB_ACTIONS)

            frame = {
                "session": "live-1",
                "sim_t": 50.0,
                "lc": "in_game",
                "goal": {"mode": "engage_target", "target_ids": ["99942"], "loot_mode": "none"},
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
                "loot": [],
            }
            st, act = _req("POST", "/act", body=frame)
            self.assertEqual(st, 200)
            self.assertTrue(act["ok"])
            self.assertTrue(act["active"])
            self.assertEqual(act["verb"], ATTACK_SLOT_OFFSET)
            self.assertEqual(act["verb_name"], "ATTACK_SLOT_0")
            self.assertEqual(act["target_id"], "99942")
            self.assertFalse(act["handoff_ready"])

            st, stale = _req("POST", "/act", body={**frame, "sim_t": 49.8})
            self.assertEqual(st, 200)
            self.assertTrue(stale.get("stale"))

            st, rst = _req("POST", "/reset", body={})
            self.assertEqual(st, 200)
            self.assertGreater(rst["episode_id"], act["episode_id"])

            dx2, dz2 = move_dir_to_vec(2)
            self.assertLess(abs(dx2 * dx2 + dz2 * dz2 - 1.0), 1e-12)

            st, bad_sv = _req("POST", "/act", body={**frame, "schema_version": "combat_v0"})
            self.assertEqual(st, 400)
            self.assertIn("schema_version", bad_sv.get("error", ""))

            st, g1 = _req("POST", "/act", body={**frame, "schema_version": OBS_SCHEMA_VERSION, "combat_gen": 1, "seq": 10, "sim_t": 60.0})
            self.assertEqual(st, 200)
            self.assertEqual(g1["step"], 1)
            st, g2 = _req("POST", "/act", body={**frame, "combat_gen": 2, "seq": 1, "sim_t": 60.3})
            self.assertEqual(st, 200)
            self.assertGreater(g2["episode_id"], g1["episode_id"])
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
        self.assertEqual(info["verb_actions"], VERB_ACTIONS)
        with self.assertRaises(RuntimeError):
            _validate_combat_lib(_FakeLib(EXPECTED_OBS_SCHEMA_HASH ^ 0xFF, EXPECTED_ENGINE_FINGERPRINT))
        with self.assertRaises(RuntimeError):
            _validate_combat_lib(_FakeLib(EXPECTED_OBS_SCHEMA_HASH, EXPECTED_ENGINE_FINGERPRINT, obs_d=840))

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
        from sim.combat_train import SCHEMA_HASH_SYNCED_WITH_RUST
        self.assertTrue(SCHEMA_HASH_SYNCED_WITH_RUST)
        with CombatVecEnv(
            num_envs=4,
            num_threads=2,
            config=CombatSimConfig(stage=1, split="val", auto_reset=False),
        ) as env:
            self.assertEqual(env.scenario_count(), SCENARIO_COUNT)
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
            self.assertEqual(payload.get("schema_version"), OBS_SCHEMA_VERSION)
            self.assertGreater(len(payload.get("frames") or []), 0)

            # Live 15 Hz (`ticks_per_step=2`, 50±20ms RTT) FFI + replay parity smoke
            rep15_path = Path(td) / "smoke_replay_15hz.json"
            with CombatVecEnv(
                num_envs=1,
                num_threads=1,
                config=CombatSimConfig(
                    stage=1,
                    split="val",
                    auto_reset=False,
                    ticks_per_step=2,
                    rtt_mean_ms=50.0,
                    rtt_jitter_ms=20.0,
                    rtt_min_ms=30.0,
                    rtt_max_ms=70.0,
                    record_replay=True,
                ),
            ) as env15:
                obs15, mm15, vm15 = env15.reset([1_000_011])
                self.assertEqual(obs15.shape, (1, OBS_DIM))
                self.assertTrue(np.all(np.isfinite(obs15)))
                for _ in range(30):
                    bm15, bv15 = env15.baseline_act()
                    obs15, _, _, rew15, dn15, _ = env15.step(bm15, bv15)
                    self.assertTrue(np.all(np.isfinite(obs15)))
                    self.assertTrue(np.all(np.isfinite(rew15)))
                    if dn15[0]:
                        break
                env15.export_replay_json(0, rep15_path)
            payload15 = json.loads(rep15_path.read_text(encoding="utf-8"))
            self.assertEqual(payload15.get("ticks_per_step"), 2)
            self.assertGreater(len(payload15.get("frames") or []), 0)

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

    def test_rev13_insulation_attack_timer_yellowamulet_and_orangestaff(self) -> None:
        from sim.combat_train import (
            V_CRAFT_ARMOR,
            V_EQUIP_BEST_BODY_ARMOR,
            V_EQUIP_BEST_HEAD_ARMOR,
            V_EQUIP_SPEED_ITEM,
        )

        # 1. `self_state[68] = is_insulated` + `eyebrellahat` head-armor protection while body armor intact
        tr = CombatFrameObsTracker()
        base_f = {
            "sim_t": 1.0,
            "world": {"phase": "night", "shard": "surface"},
            "goal": {"mode": "clear_hostiles", "allow_incombat_craft": True},
            "p": {
                "x": 0.0,
                "z": 0.0,
                "hp": 150.0,
                "hun": 150.0,
                "san": 200.0,
                "hands": "hambat",
                "head": "eyebrellahat",
                "head_pct": 1.0,
                "body": "armorwood",
                "body_pct": 1.0,
                "inv": {
                    "spare_head_cnt": 1,
                    "best_spare_head_abs": 0.8,
                    "best_spare_head_pct": 1.0,
                    "has_orangestaff": True,
                },
            },
            "mobs": [
                {
                    "id": "m1",
                    "prefab": "tallbird",
                    "x": 4.0,
                    "z": 0.0,
                    "anim": "idle",
                    "atk": False,
                    "hostile": True,
                    "targeting_player": True,
                }
            ],
        }
        r0 = tr.extract_frame(base_f)
        self.assertEqual(float(r0.obs[SELF_OFFSET + 68]), 1.0)
        self.assertEqual(float(r0.obs[SELF_OFFSET + 42]), 0.0)  # eyebrellahat has 0 head absorb
        self.assertEqual(float(r0.obs[SELF_OFFSET + 43]), 0.0)  # eyebrellahat has 0 head armor pct
        self.assertEqual(int(r0.verb_mask[V_EQUIP_BEST_HEAD_ARMOR]), 0)  # protected while body armor > 0!
        self.assertEqual(int(r0.verb_mask[V_EQUIP_SPEED_ITEM]), 1)  # orangestaff recognized as speed item!
        # Mob unseen attacking -> secs_since_last_attack initialized to 12.0 => 2.0
        self.assertAlmostEqual(float(r0.obs[MOB_OFFSET + 32]), 2.0, places=5)

        # 2. Rising edge of attack resets `secs_since_last_attack` -> 0.0; contiguous WINDUP->ATK->RECOVERY(atk_tag) does NOT double-reset!
        f1 = json.loads(json.dumps(base_f))
        f1["sim_t"] = 1.1
        f1["mobs"][0]["anim"] = "atk_pre"
        f1["mobs"][0]["atk"] = True
        r1 = tr.extract_frame(f1)
        self.assertAlmostEqual(float(r1.obs[MOB_OFFSET + 32]), 0.0, places=5)

        f2 = json.loads(json.dumps(f1))
        f2["sim_t"] = 1.4
        f2["mobs"][0]["anim"] = "atk"
        f2["mobs"][0]["atk"] = True
        r2 = tr.extract_frame(f2)
        self.assertAlmostEqual(float(r2.obs[MOB_OFFSET + 32]), 0.3 / 6.0, places=4)

        f3 = json.loads(json.dumps(f2))
        f3["sim_t"] = 1.7
        f3["mobs"][0]["anim"] = "were_atk_pst"
        f3["mobs"][0]["atk"] = True
        r3 = tr.extract_frame(f3)
        self.assertAlmostEqual(float(r3.obs[MOB_OFFSET + 32]), 0.6 / 6.0, places=4)

        f4 = json.loads(json.dumps(f3))
        f4["sim_t"] = 2.0
        f4["mobs"][0]["anim"] = "walk_loop"
        f4["mobs"][0]["atk"] = False
        r4 = tr.extract_frame(f4)
        self.assertAlmostEqual(float(r4.obs[MOB_OFFSET + 32]), 0.9 / 6.0, places=4)

        # Next rising edge resets cleanly back to 0.0!
        f5 = json.loads(json.dumps(f4))
        f5["sim_t"] = 2.2
        f5["mobs"][0]["anim"] = "atk_pre"
        f5["mobs"][0]["atk"] = True
        r5 = tr.extract_frame(f5)
        self.assertAlmostEqual(float(r5.obs[MOB_OFFSET + 32]), 0.0, places=5)

        # 3. YellowAmulet (1.20x body speed * 1.25x orangestaff = 1.50x) + body-armor equip/craft protection while head armor > 0
        tr2 = CombatFrameObsTracker()
        f_ya = {
            "sim_t": 0.0,
            "world": {"phase": "night", "shard": "caves"},
            "goal": {"mode": "clear_hostiles", "allow_incombat_craft": True},
            "p": {
                "x": 0.0,
                "z": 0.0,
                "hp": 150.0,
                "hands": "orangestaff",
                "head": "ruinshat",
                "head_pct": 0.9,
                "body": "yellowamulet",
                "body_pct": 0.8,
                "inv": {
                    "spare_body_cnt": 1,
                    "best_spare_body_abs": 0.9,
                    "best_spare_body_pct": 1.0,
                    "can_craft_body_armor": True,
                    "can_craft_head_armor": False,
                },
            },
            "mobs": [],
        }
        r_ya = tr2.extract_frame(f_ya)
        self.assertEqual(float(r_ya.obs[SELF_OFFSET + 68]), 0.0)  # yellowamulet is NOT insulated
        self.assertAlmostEqual(float(r_ya.obs[SELF_OFFSET + 7]), 1.50, places=4)  # 1.25 * 1.20!
        self.assertEqual(int(r_ya.verb_mask[V_EQUIP_BEST_BODY_ARMOR]), 0)
        self.assertEqual(int(r_ya.verb_mask[V_CRAFT_ARMOR]), 0)

    def test_rev12_to_rev13_zero_column_warmstart_exact_identity(self) -> None:
        torch.manual_seed(2026)
        m_ref = CombatActorCritic(d_model=64, hidden_dim=64, num_heads=4, num_attn_layers=1).eval()

        # Construct an exact rev 12 (948) checkpoint by stripping col 68 of ego_encoder.0 and col 30 of mob_encoder.0
        sd13 = {k: v.detach().clone() for k, v in m_ref.state_dict().items()}
        with torch.no_grad():
            m_ref.ego_encoder[0].weight[:, 68].zero_()
            m_ref.mob_encoder[0].weight[:, 30].zero_()
        sd12 = {k: v.detach().clone() for k, v in m_ref.state_dict().items()}
        sd12["ego_encoder.0.weight"] = torch.cat(
            [sd12["ego_encoder.0.weight"][:, :68], sd12["ego_encoder.0.weight"][:, 69:]], dim=1
        )
        sd12["mob_encoder.0.weight"] = torch.cat(
            [sd12["mob_encoder.0.weight"][:, :30], sd12["mob_encoder.0.weight"][:, 31:]], dim=1
        )
        # Also simulate rev 12 `num_species = 42` -> rev 14 `num_species = 43` (Marotter) expansion!
        sd12["species_emb.weight"] = sd12["species_emb.weight"][:42].clone()

        with tempfile.TemporaryDirectory() as td:
            ckpt12 = Path(td) / "rev12.pt"
            cfg12 = m_ref.config_dict()
            cfg12["obs_dim"] = 948
            torch.save(
                {
                    "obs_schema_version": OBS_SCHEMA_VERSION,
                    "obs_schema_hash": 0x7630CE8F70C097CA,
                    "engine_fingerprint": 0x6763D811E259BBFE,
                    "obs_dim": 948,
                    "move_actions": MOVE_ACTIONS,
                    "verb_actions": VERB_ACTIONS,
                    "num_species": 42,
                    "model_config": cfg12,
                    "state_dict": sd12,
                    "metadata": {"source": "rev12"},
                },
                ckpt12,
            )

            # Without allow_obs_expand=True, must fail fast!
            with self.assertRaises(RuntimeError):
                load_checkpoint(ckpt12)

            m_exp, meta = load_checkpoint(ckpt12, allow_obs_expand=True)
            m_exp.eval()
            self.assertEqual(meta["expanded_obs_dim"], (948, 965))
            self.assertEqual(meta["resized_species_emb"], (42, 43))

            obs = torch.randn(4, OBS_DIM)
            obs[:, SELF_OFFSET + 68] = 1.0  # non-zero new feature
            for k in range(4):
                b = MOB_OFFSET + k * MOB_FEAT_DIM
                obs[:, b] = 1.0
                obs[:, b + 1] = float(k + 5)
                obs[:, b + 32] = 1.75  # non-zero new feature
            with torch.no_grad():
                ml_ref, vl_ref, val_ref, _ = m_ref.forward_step(obs)
                ml_exp, vl_exp, val_exp, _ = m_exp.forward_step(obs)
            self.assertLess(float((ml_ref - ml_exp).abs().max().item()), 1e-6)
            self.assertLess(float((vl_ref - vl_exp).abs().max().item()), 1e-6)
            self.assertLess(float((val_ref - val_exp).abs().max().item()), 1e-6)

    def test_rev13_scenarios_82_83_and_glass_cannon_human_bc_dll_smoke(self) -> None:
        dll = default_combat_lib_path()
        if not dll.is_file():
            self.skipTest(f"Rust DLL not built yet at {dll}")

        # 1. Verify scenario 82 (insulated) and 83 (uninsulated evade) directly in Rust DLL!
        with CombatVecEnv(
            num_envs=1,
            num_threads=1,
            config=CombatSimConfig(stage=2, split="val", auto_reset=False, scenario_id=82, ticks_per_step=2),
        ) as env82:
            self.assertIn("insulated", env82.scenario_name(82))
            o82, _, _ = env82.reset([1_000_082])
            self.assertEqual(float(o82[0, SELF_OFFSET + 68]), 1.0)

        with CombatVecEnv(
            num_envs=1,
            num_threads=1,
            config=CombatSimConfig(stage=2, split="val", auto_reset=False, scenario_id=83, ticks_per_step=2),
        ) as env83:
            self.assertIn("evade", env83.scenario_name(83))
            o83, _, _ = env83.reset([1_000_083])
            self.assertEqual(float(o83[0, SELF_OFFSET + 68]), 0.0)

        # 2. Verify glass_cannon + swap_thrash + craft_waste shaping pass-through + empty human-demos graceful skip
        with tempfile.TemporaryDirectory() as td:
            empty_demos = Path(td) / "no_demos"
            empty_demos.mkdir()
            ckpt = train_ppo(
                "rev13_gc_smoke",
                stage="2",
                hidden_dim=256,
                d_model=64,
                num_attn_layers=1,
                total_steps=128,
                num_envs=8,
                num_threads=2,
                rollout_len=16,
                bptt_len=8,
                ppo_epochs=1,
                num_minibatches=2,
                eval_every=0,
                ticks_per_step=2,
                glass_cannon_mode=True,
                swap_thrash_penalty=0.25,
                craft_waste_penalty=0.5,
                human_demos_dir=empty_demos,
                human_bc_coef=0.15,
                out_dir=td,
                device_str="cpu",
                stop_after_update=1,
            )
            self.assertTrue(ckpt.is_file())

    def test_rev14_marotter_anims_shard_abi_and_scenarios(self) -> None:
        from sim.combat_train import (
            ANIM_ATTACK_ACTIVE,
            ANIM_MOVE,
            ANIM_OTHER,
            ANIM_RECOVERY,
            SHARD_CAVES_SCENARIO_IDS,
            SHARD_SURFACE_SCENARIO_IDS,
        )
        from sim.combat_train.dataset import detect_species_id, is_panflute_susceptible, map_unified_anim
        from sim.combat_train.env import get_shard_scenario_ids
        from sim.combat_train.eval import get_tier_scenario_ids

        # 1. Marotter (`otter`, id=42) species, Pan Flute susceptibility, and anims
        self.assertEqual(detect_species_id("otter"), 42)
        self.assertTrue(is_panflute_susceptible(42))
        self.assertEqual(map_unified_anim("bite", 42), ANIM_ATTACK_ACTIVE)
        self.assertEqual(map_unified_anim("attack", 42), ANIM_ATTACK_ACTIVE)
        self.assertEqual(map_unified_anim("jump_loop", 42), ANIM_MOVE)
        self.assertEqual(map_unified_anim("eat_pre", 42), ANIM_RECOVERY)
        self.assertEqual(map_unified_anim("eat_pst", 42), ANIM_RECOVERY)
        self.assertEqual(map_unified_anim("pickup", 42), ANIM_OTHER)
        self.assertEqual(map_unified_anim("drop", 42), ANIM_OTHER)

        # 2. C-ABI shard list parity + CurriculumScheduler / eval shard slicing
        surf = get_shard_scenario_ids("surface")
        caves = get_shard_scenario_ids("caves")
        self.assertEqual(surf, SHARD_SURFACE_SCENARIO_IDS)
        self.assertEqual(caves, SHARD_CAVES_SCENARIO_IDS)
        self.assertEqual(len(surf), 56)
        self.assertEqual(len(caves), 43)
        self.assertEqual(set(surf) | set(caves), set(range(SCENARIO_COUNT)))

        sc_surf = CurriculumScheduler(mode="3", shard="surface")
        sc_cave = CurriculumScheduler(mode="3", shard="caves")
        self.assertEqual(len(sc_surf.scenario_weights), 56)
        self.assertEqual(len(sc_cave.scenario_weights), 42)  # 43 excl sid=24
        self.assertIn(84, get_tier_scenario_ids("singles", shard="surface"))
        self.assertNotIn(84, get_tier_scenario_ids("singles", shard="caves"))
        self.assertIn(85, get_tier_scenario_ids("groups", shard="surface"))
        self.assertIn(86, get_tier_scenario_ids("groups", shard="surface"))

        # 3. Live DLL check on scenarios 84, 85, 86
        dll = default_combat_lib_path()
        if dll.is_file():
            for sid, kw in ((84, "marotter"), (85, "marotter"), (86, "killerbee")):
                with CombatVecEnv(
                    num_envs=1,
                    num_threads=1,
                    config=CombatSimConfig(stage=3, split="val", auto_reset=False, scenario_id=sid, ticks_per_step=2),
                ) as env:
                    self.assertIn(kw, env.scenario_name(sid))
                    obs, _, _ = env.reset([1_000_000 + sid])
                    self.assertEqual(obs.shape, (1, OBS_DIM))
                    bm, bv = env.baseline_act()
                    obs2, _, _, rew, _, _ = env.step(bm, bv)
                    self.assertTrue(np.all(np.isfinite(obs2)))
                    self.assertTrue(np.all(np.isfinite(rew)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
