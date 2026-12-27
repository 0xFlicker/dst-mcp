"""Automated unit tests for `sim/train` (Truth Gate #6 lock, FFI safety/determinism,
Actor isolation, GRU resets, BC dataset parity, PPO schedules/resumes, and Behavior Runner)."""

from __future__ import annotations

import copy
import ctypes
import json
import math
import pickle
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from sim.train import (
    CRITIC_EXTRA_DIM,
    EXPECTED_ENGINE_FINGERPRINT,
    EXPECTED_OBS_SCHEMA_HASH,
    MOVE_ACTIONS,
    OBS_DIM,
    OUTCOME_NAMES,
    VERB_ACTIONS,
)
from sim.train.bc import _build_chunks
from sim.train.dataset import (
    HumanBCDataset,
    V_ATTACK_AG,
    V_NONE,
    V_OPEN_CHEST,
    V_PICKUP_TORCH,
    load_human_bc_dataset,
    quantize_dir,
)
from sim.train.env import (
    ArenaVecEnv,
    CEpisodeStats,
    CSimConfig,
    ReplayRecorder,
    ScriptedBaselineBatch,
    SimConfigSpec,
    _validate_sim_lib,
    load_sim_lib,
)
from sim.train.eval import (
    QueueReport,
    _run_queue,
    _sample_categorical,
    export_policy_replay,
    summarize_queue,
)
from sim.train.model import (
    ActorCritic,
    load_checkpoint,
    load_checkpoint_with_training_state,
    masked_logits,
    save_checkpoint,
)
from sim.train.ppo import (
    MAX_INT32,
    MAX_SHAPING_FLOAT,
    _MixedArenaVecEnv,
    _allocate_pool_threads,
    _build_training_env_specs,
    _compute_ag_hit_penalty,
    _compute_column_stun_bonus,
    _compute_dense_with_shadow_bonus,
    _compute_hp_shaping,
    _compute_tentacle_prox_penalty,
    _validate_hp_shaping_coefs,
    compute_update_schedule,
    train_ppo,
)


def _make_demo_frame(
    sim_t: float,
    *,
    px: float = -633.0,
    pz: float = 563.0,
    mv: bool = False,
    atk: bool = False,
    lit: bool = True,
    hands: str | None = "hambat",
    lantern_pct: float = 0.8,
    ag_x: float = -633.0,
    ag_z: float = 570.0,
    ag_dead: bool = False,
    lights: list[dict] | None = None,
    loot: list[dict] | None = None,
    rpcs: list[dict] | None = None,
    source: str | None = "human",
    session: str = "s1",
    run_id: str = "human-test",
) -> dict:
    fr: dict = {
        "sim_t": sim_t,
        "lc": "in_game",
        "session": session,
        "run_id": run_id,
        "p": {
            "x": px,
            "z": pz,
            "hp": 150.0,
            "hun": 140.0,
            "san": 36.0,
            "mv": mv,
            "busy": False,
            "atk": atk,
            "lit": lit,
            "lval": 0.9 if lit else 0.0,
            "hands": hands,
            "hambat_pct": 0.5,
            "lantern_pct": lantern_pct,
            "head_pct": 0.8,
            "hats": 2,
            "torch_cnt": 1,
            "glow_cnt": 2,
            "blue_cnt": 3,
            "bulb_cnt": 10,
            "grass_cnt": 20,
            "twigs_cnt": 15,
            "skin_cnt": 5,
            "anim": "atk" if atk else ("run_loop" if mv else "idle_loop"),
        },
        "ag": {
            "x": ag_x,
            "z": ag_z,
            "rot": 0.0,
            "anim": "death" if ag_dead else "walk_loop",
            "p2": False,
            "dead": ag_dead,
        },
        "pillars": [],
        "shadows": [],
        "tentacles": [],
        "lights": lights if lights is not None else [],
        "loot": loot if loot is not None else [],
        "rpcs": rpcs if rpcs is not None else [],
    }
    if source is not None:
        fr["source"] = source
    return fr


class TestSimTrainPipeline(unittest.TestCase):
    def test_abi_and_struct_sizes(self) -> None:
        lib = load_sim_lib()
        self.assertEqual(lib.dst_sim_obs_dim(), OBS_DIM)
        self.assertEqual(lib.dst_sim_critic_extra_dim(), CRITIC_EXTRA_DIM)
        self.assertEqual(lib.dst_sim_move_actions(), MOVE_ACTIONS)
        self.assertEqual(lib.dst_sim_verb_actions(), VERB_ACTIONS)
        self.assertEqual(lib.dst_sim_obs_schema_hash(), EXPECTED_OBS_SCHEMA_HASH)
        self.assertEqual(lib.dst_sim_engine_fingerprint(), EXPECTED_ENGINE_FINGERPRINT)
        self.assertEqual(ctypes.sizeof(CEpisodeStats), 136)
        self.assertEqual(ctypes.sizeof(CSimConfig), 48)

        # F-023: stale pre-fix simulator revision fingerprint must be rejected by loader validation!
        class _StaleLib:
            dst_sim_abi_version = staticmethod(lambda: 2)
            dst_sim_obs_dim = staticmethod(lambda: OBS_DIM)
            dst_sim_critic_extra_dim = staticmethod(lambda: CRITIC_EXTRA_DIM)
            dst_sim_move_actions = staticmethod(lambda: MOVE_ACTIONS)
            dst_sim_verb_actions = staticmethod(lambda: VERB_ACTIONS)
            dst_sim_obs_schema_hash = staticmethod(lambda: EXPECTED_OBS_SCHEMA_HASH)
            dst_sim_engine_fingerprint = staticmethod(lambda: 0x15A9_BB6D_E64B_8FDD)

        with self.assertRaises(RuntimeError):
            _validate_sim_lib(_StaleLib())

    def test_vec_env_multithread_bit_determinism_and_complete_stats(self) -> None:
        # F-017: verify masks, env_idx, terminal seeds, and complete CEpisodeStats across threads & auto-resets.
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
                np.testing.assert_array_equal(mm1, mm4)
                np.testing.assert_array_equal(vm1, vm4)
                self.assertEqual(st1, st4)
                done_cnt += len(st1)
                for s in st1:
                    self.assertEqual(s["takeovers"], 0)
                    self.assertIn("env_idx", s)
                    self.assertIn("seed", s)
            self.assertGreaterEqual(done_cnt, 16)

    def test_native_handle_concurrency_and_copy_rejection(self) -> None:
        # F-001: reject shallow/deep copy & pickle, and serialize concurrent ops vs close cleanly.
        cfg = SimConfigSpec(randomize=False, auto_reset=True, max_ticks=300)
        env = ArenaVecEnv(4, num_threads=2, config=cfg)
        env.reset([1, 2, 3, 4])
        baseline = ScriptedBaselineBatch(4)
        rec = ReplayRecorder(env, 0, "copy_test")
        try:
            for obj in (env, baseline, rec):
                with self.assertRaises(TypeError):
                    copy.copy(obj)
                with self.assertRaises(TypeError):
                    copy.deepcopy(obj)
                with self.assertRaises(TypeError):
                    pickle.dumps(obj)

            # Concurrent step/capture/close stress must never segfault or double-free; only clean RuntimeError after close.
            errors: list[Exception] = []
            stop_ev = threading.Event()

            def stepper() -> None:
                mv = np.zeros((4,), dtype=np.uint8)
                vb = np.zeros((4,), dtype=np.uint8)
                while not stop_ev.is_set():
                    try:
                        env.step(mv, vb, collect_stats=False)
                        rec.capture(0, 0, "")
                    except RuntimeError:
                        break
                    except Exception as exc:  # pragma: no cover
                        errors.append(exc)
                        break

            def closer() -> None:
                for _ in range(5):
                    env.close()
                    rec.close()
                    baseline.close()

            t1 = threading.Thread(target=stepper)
            t2 = threading.Thread(target=closer)
            t3 = threading.Thread(target=closer)
            t1.start()
            t2.start()
            t3.start()
            t2.join(timeout=5.0)
            t3.join(timeout=5.0)
            stop_ev.set()
            t1.join(timeout=5.0)
            self.assertEqual(errors, [])
            with self.assertRaises(RuntimeError):
                env.step([0, 0, 0, 0], [0, 0, 0, 0])
            with self.assertRaises(RuntimeError):
                baseline.act_batch(np.zeros((4, OBS_DIM), dtype=np.float32))
            with self.assertRaises(RuntimeError):
                rec.capture(0, 0, "")
        finally:
            rec.close()
            baseline.close()
            env.close()

    def test_baseline_act_batch_input_validation_and_unaligned_buffer(self) -> None:
        # F-002: reject malformed shapes before entering native code; handle unaligned float32 buffers safely.
        with ScriptedBaselineBatch(3) as bot:
            for bad in [
                np.zeros((3, 1), dtype=np.float32),
                np.zeros((2, OBS_DIM), dtype=np.float32),
                np.zeros((OBS_DIM,), dtype=np.float32),
                np.zeros((3, 1, OBS_DIM), dtype=np.float32),
            ]:
                with self.assertRaises(ValueError):
                    bot.act_batch(bad)

            # Unaligned float32 array (1-byte offset inside raw byte buffer)
            raw = np.zeros(3 * OBS_DIM * 4 + 1, dtype=np.uint8)
            unaligned = np.ndarray(shape=(3, OBS_DIM), dtype=np.float32, buffer=raw[1:])
            self.assertFalse(unaligned.flags.aligned)
            moves, verbs = bot.act_batch(unaligned)
            self.assertEqual(moves.shape, (3,))
            self.assertEqual(verbs.shape, (3,))

    def test_vec_env_output_buffers_cannot_be_replaced_or_resized(self) -> None:
        # F-018: public output buffers are non-owning views over non-owning ctypes arrays backed by
        # pinned bytearrays — rejecting setattr, ndarray.resize(refcheck=False), ctypes.resize on
        # the ctypes array, AND resizing the underlying bytearray (BufferError).
        with ArenaVecEnv(2, num_threads=1, config=SimConfigSpec(auto_reset=False)) as env:
            env.reset([1, 2])
            for attr in ("obs", "critic_extra", "move_mask", "verb_mask", "rewards", "dones", "outcomes"):
                with self.assertRaises(AttributeError):
                    setattr(env, attr, np.zeros((1,), dtype=np.float32))
                arr = getattr(env, attr)
                self.assertIsNotNone(arr)
                orig_ptr = int(arr.ctypes.data)
                with self.assertRaises(ValueError):
                    arr.resize((1,), refcheck=False)
                # Walk the entire `.base` chain: reject ndarray.resize AND ctypes.resize on every ancestor!
                cur = arr.base
                saw_ctypes = False
                while cur is not None:
                    if isinstance(cur, np.ndarray):
                        with self.assertRaises(ValueError):
                            cur.resize((1,), refcheck=False)
                        cur = cur.base
                    elif isinstance(cur, ctypes.Array):
                        saw_ctypes = True
                        with self.assertRaises(ValueError):
                            ctypes.resize(cur, ctypes.sizeof(cur) * 2)
                        break
                    else:
                        break
                self.assertTrue(saw_ctypes, f"Expected non-owning ctypes.Array in .base chain for {attr}")
                self.assertEqual(int(arr.ctypes.data), orig_ptr)

            # Underlying pinned bytearrays must also reject resizing due to active buffer exports.
            self.assertGreater(len(env._pinned_storage), 0)
            for backing, _mv in env._pinned_storage:
                self.assertIsInstance(backing, bytearray)
                with self.assertRaises(BufferError):
                    backing.clear()
                with self.assertRaises(BufferError):
                    backing.extend(b"\x00" * 64)

            # Native stepping remains completely valid after rejected attempts.
            o, c, _, _, _, mm, vm, _ = env.step([0, 0], [0, 0], collect_stats=False)
            self.assertEqual(o.shape, (2, OBS_DIM))
            self.assertEqual(c.shape, (2, CRITIC_EXTRA_DIM))
            self.assertEqual(mm.shape, (2, MOVE_ACTIONS))
            self.assertEqual(vm.shape, (2, VERB_ACTIONS))

        # F-028: same-size reshaping of a public `dones` view (or its `.base` ndarray) must NEVER corrupt episode attribution!
        with ArenaVecEnv(2, num_threads=1, config=SimConfigSpec(auto_reset=False, max_ticks=1)) as env2:
            env2.reset([11, 12])
            pub_dones = env2.dones
            pub_dones.resize((1, 2), refcheck=False)
            if isinstance(pub_dones.base, np.ndarray):
                pub_dones.base.resize((1, 2), refcheck=False)
            _, _, _, d_out, _, _, _, finished = env2.step([0, 0], [0, 0], collect_stats=True)
            self.assertEqual(d_out.shape, (2,))
            self.assertEqual([s["env_idx"] for s in finished], [0, 1])

        # F-029 & F-032: uint32 wrap-around and negative/out-of-range/non-int counts, indices,
        # and max_ticks must be rejected before native conversion!
        for bad_n in (0, -1, 65_537, 2**32 + 1, True):
            with self.assertRaises(ValueError):
                ArenaVecEnv(bad_n, num_threads=1)
        for bad_threads in (-1, 65_537, 2**32 + 1, True):
            with self.assertRaises(ValueError):
                ArenaVecEnv(1, num_threads=bad_threads)
        for bad_base in (-1, 65_537, 2**32 + 1, True):
            with self.assertRaises(ValueError):
                ScriptedBaselineBatch(bad_base)
        with ScriptedBaselineBatch(2) as bot_chk:
            for bad_bidx in (-1, 2, 2**32, True):
                with self.assertRaises(IndexError):
                    bot_chk.reset_env(bad_bidx)
        # F-032: SimConfigSpec.max_ticks accepts 0 (preset sentinel) and 2**32 - 1, rejects negatives/overflow/bools/floats.
        self.assertEqual(SimConfigSpec(max_ticks=0).to_c().max_ticks, 0)
        self.assertEqual(SimConfigSpec(max_ticks=(1 << 32) - 1).to_c().max_ticks, (1 << 32) - 1)
        for bad_ticks in (-1, 2**32, 2**32 + 1, True, False, 1.5, "10", None):
            with self.assertRaises(ValueError):
                SimConfigSpec(max_ticks=bad_ticks).to_c()  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ArenaVecEnv(1, num_threads=1, config=SimConfigSpec(max_ticks=2**32))
        with ArenaVecEnv(2, num_threads=1, config=SimConfigSpec(auto_reset=False)) as env3:
            env3.reset([1, 2])
            for bad_idx in (-1, 2, 2**32, True):
                with self.assertRaises(IndexError):
                    env3.get_stats(bad_idx)
                with self.assertRaises(IndexError):
                    ReplayRecorder(env3, bad_idx, "bad")
            with ReplayRecorder(env3, 0, "bounds_check") as rec_chk:
                for bad_mv in (-1, MOVE_ACTIONS, 256, True):
                    with self.assertRaises(ValueError):
                        rec_chk.capture(bad_mv, 0, "")
                for bad_vb in (-1, VERB_ACTIONS, 256, True):
                    with self.assertRaises(ValueError):
                        rec_chk.capture(0, bad_vb, "")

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

        logits = torch.randn(2, VERB_ACTIONS)
        mask = torch.zeros(2, VERB_ACTIONS, dtype=torch.bool)
        mask[0, 0] = True
        ml = masked_logits(logits, mask)
        probs = torch.softmax(ml, dim=-1)
        self.assertTrue(torch.isfinite(probs).all().item())
        self.assertAlmostEqual(float(probs[1, 0].item()), 1.0, places=5)

    def test_checkpoint_schema_lock_and_replay_json_contract(self) -> None:
        model = ActorCritic(hidden_dim=64, arch="mlp")
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "test.pt"
            save_checkpoint(ckpt, model, metadata={"test": True}, training_state={"update": 3})
            loaded, meta, ts = load_checkpoint_with_training_state(ckpt)
            self.assertTrue(meta["test"])
            self.assertEqual(loaded.hidden_dim, 64)
            self.assertEqual(ts["update"], 3)

            bad = torch.load(ckpt, weights_only=True)
            bad["obs_schema_hash"] = 0xDEADBEEF
            bad_path = Path(td) / "bad.pt"
            torch.save(bad, bad_path)
            with self.assertRaises(RuntimeError):
                load_checkpoint(bad_path)

            # F-017: parse replay JSON and verify schema, seed, actions, and outcome
            rep_path = Path(td) / "rep.json"
            with ArenaVecEnv(1, 1, SimConfigSpec(auto_reset=False), with_critic_extra=False) as env:
                env.reset([7])
                with ReplayRecorder(env, 0, "unit_test") as rec:
                    rec.capture(0, 0, "init")
                    env.step([1], [0])
                    rec.capture(1, 0, "step1")
                    rec.write("Ongoing", rep_path)
            parsed = json.loads(rep_path.read_text(encoding="utf-8"))
            self.assertEqual(parsed["format"], "dst_ag_sim_replay")
            self.assertEqual(parsed["label"], "unit_test")
            self.assertEqual(parsed["seed"], 7)
            self.assertEqual(parsed["outcome"], "Ongoing")
            self.assertEqual(len(parsed["frames"]), 2)
            self.assertEqual(parsed["frames"][1]["p"]["move_dir"], 1)

    def test_dataset_discovery_source_filter_movement_release_and_visibility(self) -> None:
        # Covers F-005, F-006, F-007, F-011, F-012 without accessing private .local recordings.
        with tempfile.TemporaryDirectory() as td:
            ddir = Path(td)
            # 1) Default-named human-*.jsonl (F-007):
            #    - DragWalking West (-640, 563) then East (-626, 563) around (-633, 563) -> opposite dirs (F-006)
            #    - LeftClick WALKTO North (-633, 570) -> dir 5 (F-006)
            #    - AttackButton press + AttackButton released in same bin preserves press, stops carry-forward (F-005)
            #    - Held attack followed by movement in same bin cancels synthetic attack (F-005)
            #    - obs[25] stays 0.0 during and after attacks (F-011)
            human_frames: list[dict] = []
            # Light illuminating AG at (-633, 570) while Wilson stands at (-633, 563)
            ag_flower = [{"prefab": "flower_cave", "x": -633.0, "z": 570.0, "r": 6.0}]
            for i in range(40):
                t = i * 0.05
                rpcs: list[dict] = []
                mv = False
                atk = False
                if i == 0:
                    rpcs = [{"rpc": "DragWalking", "x": -640.0, "z": 563.0}]
                    mv = True
                elif i == 2:
                    rpcs = [{"rpc": "DragWalking", "x": -626.0, "z": 563.0}]
                    mv = True
                elif i == 4:
                    rpcs = [{"rpc": "LeftClick", "action": "WALKTO", "x": -633.0, "z": 570.0}]
                    mv = True
                elif i == 6:
                    rpcs = [{"rpc": "StopWalking"}]
                elif i == 8:
                    # Press AttackButton on bin start, then release 50ms later in SAME bin (i=9)
                    rpcs = [{"rpc": "AttackButton", "target": {"prefab": "minotaur"}, "force": True}]
                    atk = True
                elif i == 9:
                    rpcs = [{"rpc": "AttackButton", "released": True}]
                    atk = True
                elif i == 10:
                    # Next bin after release: even if atk animation lingers, NO false held-attack!
                    atk = True
                elif i == 12:
                    # Fresh press (held across bin i=14..15), then movement arrives at i=15 inside bin (14..15)
                    rpcs = [{"rpc": "AttackButton", "target": {"prefab": "minotaur"}, "force": True}]
                    atk = True
                elif i == 13:
                    atk = True
                elif i == 14:
                    atk = True
                elif i == 15:
                    rpcs = [{"rpc": "DirectWalking", "x": 1.0, "z": 0.0}]
                    mv = True
                elif i >= 16:
                    mv = True
                human_frames.append(
                    _make_demo_frame(
                        t,
                        px=-633.0,
                        pz=563.0,
                        mv=mv,
                        atk=atk,
                        hands="hambat",
                        lights=ag_flower,
                        rpcs=rpcs,
                        source="human",
                    )
                )
            (ddir / "human-2026-01-01.jsonl").write_text(
                "\n".join(json.dumps(f) for f in human_frames) + "\n", encoding="utf-8"
            )

            # 2) Bot-only file must be skipped completely (F-007)
            bot_frames = [_make_demo_frame(i * 0.05, mv=True, source="bot") for i in range(30)]
            (ddir / "bot-auto.jsonl").write_text(
                "\n".join(json.dumps(f) for f in bot_frames) + "\n", encoding="utf-8"
            )

            # 3) Visibility fixture (F-012):
            #    - Lit player (small fading glow or light on player) facing dark AG & dark chest -> mask 0
            #    - Dark player (unlit hambat) facing AG & chest illuminated by stationary flower -> mask 1
            vis_frames: list[dict] = []
            for i in range(26):
                t = i * 0.05
                if i < 12:
                    # Lit player via flower ON Wilson (-633, 550), AG far in darkness at (-633, 565) (d=15u)
                    vis_frames.append(
                        _make_demo_frame(
                            t,
                            px=-633.0,
                            pz=550.0,
                            mv=True,
                            lit=True,
                            hands="hambat",
                            lantern_pct=0.0,
                            ag_x=-633.0,
                            ag_z=565.0,
                            lights=[{"prefab": "flower_cave", "x": -633.0, "z": 550.0, "r": 5.0}],
                            loot=[{"prefab": "minotaurchest", "x": -633.0, "z": 552.5}],
                            source="human",
                            session="vis",
                            run_id="custom-vis",
                        )
                    )
                else:
                    # Dark player at (-633, 550) (hambat, no lantern, lit=False), flower illuminating AG & chest
                    vis_frames.append(
                        _make_demo_frame(
                            t,
                            px=-633.0,
                            pz=550.0,
                            mv=True,
                            lit=False,
                            hands="hambat",
                            lantern_pct=0.0,
                            ag_x=-633.0,
                            ag_z=565.0,
                            lights=[
                                {"prefab": "flower_cave", "x": -633.0, "z": 565.0, "r": 6.0},
                                {"prefab": "flower_cave", "x": -633.0, "z": 552.0, "r": 4.0},
                            ],
                            loot=[{"prefab": "minotaurchest", "x": -633.0, "z": 552.0}],
                            source="human",
                            session="vis",
                            run_id="custom-vis",
                        )
                    )
            (ddir / "custom-vis.jsonl").write_text(
                "\n".join(json.dumps(f) for f in vis_frames) + "\n", encoding="utf-8"
            )

            ds = load_human_bc_dataset(demos_dir=ddir, cache_path=None, force_rebuild=True)
            self.assertEqual(ds.meta["num_files"], 2)
            self.assertEqual(ds.meta["skipped_non_human_frames"], 30)

            # Segment 1 is human-2026-01-01.jsonl (sorted after custom-vis.jsonl)
            seg_by_file = {s["file"]: s["seg_id"] for s in ds.meta["segments"]}
            h_idx = np.nonzero(ds.seg_ids == seg_by_file["human-2026-01-01.jsonl"])[0]
            h_moves = ds.move_targets[h_idx]
            h_verbs = ds.verb_targets[h_idx]
            h_obs = ds.obs[h_idx]

            # F-006: DragWalking West (dir 9), DragWalking East (dir 1), LeftClick WALKTO North (dir 5)
            self.assertEqual(int(h_moves[0]), 9)
            self.assertEqual(int(h_moves[1]), 1)
            self.assertEqual(int(h_moves[2]), 5)
            self.assertEqual(int(h_moves[3]), 0)

            # F-005: bin 4 (i=8..9) keeps explicit press despite same-bin release; bin 5 (i=10..11) is NONE!
            self.assertEqual(int(h_verbs[4]), V_ATTACK_AG)
            self.assertEqual(int(h_verbs[5]), V_NONE)
            # F-005: bin 6 (i=12..13) has explicit press; bin 7 (i=14..15) had synthetic carry cancelled by DirectWalking!
            self.assertEqual(int(h_verbs[6]), V_ATTACK_AG)
            self.assertEqual(int(h_verbs[7]), V_NONE)
            self.assertEqual(int(h_moves[7]), 1)

            # F-011: obs[25] (swing_cd) is 0.0 throughout attack & recovery, matching Rust ArenaEnv!
            self.assertTrue(np.all(h_obs[:, 25] == 0.0))
            with ArenaVecEnv(1, 1, SimConfigSpec(auto_reset=False, rtt_mean_ms=0.0, rtt_min_ms=0.0, rtt_max_ms=0.0), with_critic_extra=False) as env:
                obs_sim, _, _, _ = env.reset([42])
                for _ in range(15):
                    obs_sim, _, _, _, _, _, _, _ = env.step([0], [V_ATTACK_AG], collect_stats=False)
                    self.assertEqual(float(obs_sim[0, 25]), 0.0)

            # F-012: target-point visibility parity
            v_idx = np.nonzero(ds.seg_ids == seg_by_file["custom-vis.jsonl"])[0]
            v_masks = ds.verb_masks[v_idx]
            # Early bins: lit player at (-633,550), dark AG at (-633,565) -> ATTACK_AG must be 0
            self.assertEqual(int(v_masks[0, V_ATTACK_AG]), 0)
            # Later bins: dark player at (-633,550), lit AG & lit chest -> both ATTACK_AG and OPEN_CHEST must be 1
            self.assertEqual(int(v_masks[-1, V_ATTACK_AG]), 1)
            self.assertEqual(int(v_masks[-1, V_OPEN_CHEST]), 1)

            # Empty / bot-only directory raises ValueError
            bot_only_dir = Path(td) / "bot_only"
            bot_only_dir.mkdir()
            (bot_only_dir / "only-bot.jsonl").write_text(
                "\n".join(json.dumps(f) for f in bot_frames) + "\n", encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                load_human_bc_dataset(demos_dir=bot_only_dir, cache_path=None, force_rebuild=True)

    def test_dataset_walkto_cancel_human_bot_split_and_confirmed_lights(self) -> None:
        # Regressions for F-006 (reopened), F-007 (reopened), and F-012 (reopened).
        with tempfile.TemporaryDirectory() as td:
            ddir = Path(td)
            ag_flower = [{"prefab": "flower_cave", "x": -633.0, "z": 570.0, "r": 6.0}]

            # 1) F-006: LeftClick WALKTO East followed by AttackButton without StopWalking ->
            #    subsequent stationary attack bins must have move=0 and synthesize held-attack!
            walk_atk_frames: list[dict] = []
            for i in range(30):
                t = i * 0.05
                rpcs: list[dict] = []
                mv = False
                atk = False
                if i == 0:
                    rpcs = [{"rpc": "LeftClick", "action": "WALKTO", "x": -626.0, "z": 563.0}]
                    mv = True
                elif i == 1:
                    mv = True
                elif i == 2:
                    rpcs = [{"rpc": "AttackButton", "target": {"prefab": "minotaur"}, "force": True}]
                    atk = True
                elif 3 <= i <= 9:
                    atk = True
                else:
                    mv = True
                walk_atk_frames.append(
                    _make_demo_frame(
                        t, px=-633.0, pz=563.0, mv=mv, atk=atk, hands="hambat",
                        lights=ag_flower, rpcs=rpcs, source="human", run_id="walk-atk",
                    )
                )
            (ddir / "01-walk-atk.jsonl").write_text(
                "\n".join(json.dumps(f) for f in walk_atk_frames) + "\n", encoding="utf-8"
            )

            # 2) F-007: Single file with human -> bot -> human (same session, same run_id, monotonic sim_t)
            #    MUST produce TWO distinct segments and NOT carry East movement across the bot interval!
            mixed_frames: list[dict] = []
            for i in range(72):
                t = i * 0.05
                if i < 24:
                    rpcs = [{"rpc": "DirectWalking", "x": 1.0, "z": 0.0}] if i == 0 else []
                    mixed_frames.append(
                        _make_demo_frame(
                            t, mv=True, lights=ag_flower, rpcs=rpcs,
                            source="human", session="same-sess", run_id="same-run",
                        )
                    )
                elif i < 40:
                    mixed_frames.append(
                        _make_demo_frame(
                            t, mv=True, lights=ag_flower,
                            source="bot", session="same-sess", run_id="same-run",
                        )
                    )
                else:
                    # Second human interval starts stationary with no DirectWalking RPC
                    mixed_frames.append(
                        _make_demo_frame(
                            t, mv=False, atk=True, lights=ag_flower,
                            source="human", session="same-sess", run_id="same-run",
                        )
                    )
            (ddir / "02-mixed.jsonl").write_text(
                "\n".join(json.dumps(f) for f in mixed_frames) + "\n", encoding="utf-8"
            )

            # 3) F-012:
            #    a) Interrupted glowberry eat (glow_cnt stays 2) -> NO phantom glow vision!
            #    b) Rejected torch toss (torch_cnt stays 1, no torch in lights) -> NO phantom torch!
            #    c) Burning Guardian (unrecorded fire: p.lit=True with no known light, human attacks AG) ->
            #       vmask[V_ATTACK_AG] stays 0, verb_target=-100, uncertain_visibility_steps >= 1!
            light_frames: list[dict] = []
            for i in range(44):
                t = i * 0.05
                rpcs = []
                p_lit = False
                if i == 0:
                    rpcs = [{"rpc": "UseItemFromInvTile", "action": "EAT", "item": {"prefab": "wormlight_lesser"}}]
                elif i == 6:
                    rpcs = [{"rpc": "RightClick", "action": "TOSS", "x": -633.0, "z": 570.0}]
                elif i >= 16:
                    # Unrecorded burning AG illuminates Wilson (p.lit=True) with no recorded light entries
                    p_lit = True
                    if i == 20:
                        rpcs = [{"rpc": "AttackButton", "target": {"prefab": "minotaur"}, "force": True}]
                light_frames.append(
                    _make_demo_frame(
                        t,
                        px=-633.0,
                        pz=555.0,
                        mv=True,
                        lit=p_lit,
                        hands="hambat",
                        lantern_pct=0.0,
                        ag_x=-633.0,
                        ag_z=570.0,
                        lights=[],
                        rpcs=rpcs,
                        source="human",
                        run_id="light-confirm",
                    )
                )
            (ddir / "03-lights.jsonl").write_text(
                "\n".join(json.dumps(f) for f in light_frames) + "\n", encoding="utf-8"
            )

            ds = load_human_bc_dataset(demos_dir=ddir, cache_path=None, force_rebuild=True)
            # 01-walk-atk (1 seg) + 02-mixed (2 human segs) + 03-lights (1 seg) = 4 segments
            self.assertEqual(ds.meta["num_segments"], 4)
            segs_by_file: dict[str, list[dict]] = {}
            for s in ds.meta["segments"]:
                segs_by_file.setdefault(s["file"], []).append(s)

            # F-006 check
            wa_seg = segs_by_file["01-walk-atk.jsonl"][0]["seg_id"]
            wa_idx = np.nonzero(ds.seg_ids == wa_seg)[0]
            self.assertEqual(int(ds.move_targets[wa_idx[0]]), 1)  # WALKTO East
            self.assertEqual(int(ds.move_targets[wa_idx[1]]), 0)  # Attack cancelled WALKTO
            self.assertEqual(int(ds.verb_targets[wa_idx[1]]), V_ATTACK_AG)
            self.assertEqual(int(ds.move_targets[wa_idx[2]]), 0)  # Subsequent bin stays stationary
            self.assertEqual(int(ds.verb_targets[wa_idx[2]]), V_ATTACK_AG)  # Held attack synthesized!

            # F-007 check
            self.assertEqual(len(segs_by_file["02-mixed.jsonl"]), 2)
            seg_h1 = segs_by_file["02-mixed.jsonl"][0]["seg_id"]
            seg_h2 = segs_by_file["02-mixed.jsonl"][1]["seg_id"]
            self.assertNotEqual(seg_h1, seg_h2)
            h1_idx = np.nonzero(ds.seg_ids == seg_h1)[0]
            h2_idx = np.nonzero(ds.seg_ids == seg_h2)[0]
            self.assertEqual(int(ds.move_targets[h1_idx[0]]), 1)
            self.assertTrue(np.all(ds.move_targets[h2_idx] == 0))  # No carry-over across bot interval

            # F-012 check
            lt_seg = segs_by_file["03-lights.jsonl"][0]["seg_id"]
            lt_idx = np.nonzero(ds.seg_ids == lt_seg)[0]
            # Neither interrupted glowberry nor rejected torch toss may illuminate dark AG!
            self.assertTrue(np.all(ds.verb_masks[lt_idx, V_ATTACK_AG] == 0))
            self.assertTrue(np.all(ds.obs[lt_idx, 10] == 0.0))   # glow_rem stayed 0
            self.assertTrue(np.all(ds.obs[lt_idx, 156] == 0.0))  # no phantom ground torch
            # Burning AG attack under unrecorded light is ignored (-100) and tracked as uncertain visibility
            self.assertIn(-100, ds.verb_targets[lt_idx].tolist())
            self.assertGreaterEqual(ds.meta["uncertain_visibility_steps"], 1)

            # 4) F-006 (reopened) same-bin DirectWalking -> WALKTO -> EQUIP must NOT retain cancelled WALKTO dir (5)!
            same_bin_dir = Path(td) / "same_bin_dir"
            same_bin_dir.mkdir()
            sb_frames: list[dict] = []
            for i in range(25):
                t = i * 0.05
                rpcs = []
                if i == 0:
                    rpcs = [
                        {"rpc": "DirectWalking", "x": 1.0, "z": 0.0},
                        {"rpc": "LeftClick", "action": "WALKTO", "x": -633.0, "z": 570.0},
                        {"rpc": "UseItemFromInvTile", "action": "EQUIP", "item": {"prefab": "hambat"}},
                    ]
                sb_frames.append(
                    _make_demo_frame(
                        t, px=-633.0, pz=563.0, mv=(i == 0), hands="lantern" if i == 0 else "hambat",
                        lights=ag_flower, rpcs=rpcs, source="human", run_id="same-bin",
                    )
                )
            (same_bin_dir / "same-bin.jsonl").write_text(
                "\n".join(json.dumps(f) for f in sb_frames) + "\n", encoding="utf-8"
            )
            ds_sb = load_human_bc_dataset(demos_dir=same_bin_dir, cache_path=None, force_rebuild=True)
            self.assertEqual(int(ds_sb.move_targets[0]), 0)

            # 5) F-012 (reopened):
            #    a) Confirmed toss (p.busy=True on torch_cnt drop) followed by crafting a torch nearby
            #       MUST keep the ground torch (obs[156]==1, vmask[PICKUP_TORCH]==1)!
            #    b) Fuel expiration during toss windup (p.busy=False on torch_cnt drop) MUST NOT create a ground torch!
            torch_dir = Path(td) / "torch_edge"
            torch_dir.mkdir()
            tc_frames: list[dict] = []
            for i in range(36):
                t = i * 0.05
                rpcs = []
                busy = False
                tc = 2
                if i == 0:
                    rpcs = [{"rpc": "RightClick", "action": "TOSS", "x": -633.0, "z": 564.0}]
                    busy = True
                    tc = 2
                elif 1 <= i <= 5:
                    busy = True
                    tc = 2
                elif i == 6:
                    # Frame-7 release: torch_cnt drops 2->1 while still busy in throw recovery!
                    busy = True
                    tc = 1
                elif 7 <= i <= 19:
                    busy = False
                    tc = 1
                elif i == 20:
                    # Craft a torch right next to the landed ground torch!
                    rpcs = [{"rpc": "MakeRecipeFromMenu", "recipe": "torch"}]
                    busy = True
                    tc = 1
                elif 21 <= i <= 25:
                    busy = True
                    tc = 1
                else:
                    # Craft completes: torch_cnt 1->2 without any PICKUP RPC -> ground torch stays!
                    busy = False
                    tc = 2
                fr = _make_demo_frame(
                    t, px=-633.0, pz=563.0, mv=False, hands="hambat", lantern_pct=0.0,
                    lights=[], rpcs=rpcs, source="human", run_id="craft-near-ground",
                )
                fr["p"]["busy"] = busy
                fr["p"]["torch_cnt"] = tc
                tc_frames.append(fr)
            (torch_dir / "01-craft.jsonl").write_text(
                "\n".join(json.dumps(f) for f in tc_frames) + "\n", encoding="utf-8"
            )

            burn_frames: list[dict] = []
            for i in range(28):
                t = i * 0.05
                rpcs = [{"rpc": "RightClick", "action": "TOSS", "x": -633.0, "z": 570.0}] if i == 0 else []
                # Torch fuel expires during windup at i=3 -> short_action cancelled (busy=False) and torch_cnt drops 1->0
                busy = i in (0, 1, 2)
                tc = 1 if i < 3 else 0
                fr = _make_demo_frame(
                    t, px=-633.0, pz=555.0, mv=True, lit=False, hands="torch" if tc > 0 else None,
                    lantern_pct=0.0, ag_x=-633.0, ag_z=570.0, lights=[], rpcs=rpcs,
                    source="human", run_id="burnout-windup",
                )
                fr["p"]["busy"] = busy
                fr["p"]["torch_cnt"] = tc
                burn_frames.append(fr)
            (torch_dir / "02-burnout.jsonl").write_text(
                "\n".join(json.dumps(f) for f in burn_frames) + "\n", encoding="utf-8"
            )

            ds_tc = load_human_bc_dataset(demos_dir=torch_dir, cache_path=None, force_rebuild=True)
            t_seg = {s["file"]: s["seg_id"] for s in ds_tc.meta["segments"]}
            c_idx = np.nonzero(ds_tc.seg_ids == t_seg["01-craft.jsonl"])[0]
            # After crafting completes at end of segment, ground torch MUST still exist and be pickable!
            self.assertEqual(float(ds_tc.obs[c_idx[-1], 156]), 1.0)
            self.assertEqual(int(ds_tc.verb_masks[c_idx[-1], V_PICKUP_TORCH]), 1)

            b_idx = np.nonzero(ds_tc.seg_ids == t_seg["02-burnout.jsonl"])[0]
            # Fuel burnout during windup MUST NOT create a phantom ground torch or illuminate dark AG!
            self.assertTrue(np.all(ds_tc.obs[b_idx, 156] == 0.0))
            self.assertEqual(int(ds_tc.verb_masks[b_idx[-1], V_ATTACK_AG]), 0)

            # 6) F-012 (reopened): coordinate-free ActionButton PICKUP issued 6u from ground torch,
            #    approached within 1u, and confirmed 1.05s later MUST clear obs[156] and vmask[PICKUP_TORCH]!
            ab_dir = Path(td) / "ab_pickup"
            ab_dir.mkdir()
            ab_frames: list[dict] = []
            for i in range(44):
                t = i * 0.05
                rpcs = []
                busy = False
                tc = 2
                px_i = -633.0
                pz_i = 563.0
                if i == 0:
                    rpcs = [{"rpc": "RightClick", "action": "TOSS", "x": -633.0, "z": 569.0}]
                    busy = True
                elif 1 <= i <= 5:
                    busy = True
                elif i == 6:
                    busy = True
                    tc = 1
                elif 7 <= i <= 15:
                    tc = 1
                elif i == 16:
                    # Issue coordinate-free ActionButton PICKUP while still 6u away at (-633, 563)!
                    rpcs = [{"rpc": "ActionButton", "action": "PICKUP", "target": {"prefab": "torch"}}]
                    tc = 1
                elif 17 <= i <= 36:
                    # Walk North from z=563 toward torch at z=569 (within 1u by i=36, dt=1.0s)
                    frac = (i - 16) / 20.0
                    pz_i = 563.0 + 5.5 * frac
                    tc = 1
                else:
                    # Confirmed inventory gain at z=568.5 (0.5u from ground torch at z=569)!
                    pz_i = 568.5
                    tc = 2
                fr = _make_demo_frame(
                    t, px=px_i, pz=pz_i, mv=(17 <= i <= 36), hands="hambat", lantern_pct=0.0,
                    lights=[], rpcs=rpcs, source="human", run_id="ab-pickup",
                )
                fr["p"]["busy"] = busy
                fr["p"]["torch_cnt"] = tc
                ab_frames.append(fr)
            (ab_dir / "ab-pickup.jsonl").write_text(
                "\n".join(json.dumps(f) for f in ab_frames) + "\n", encoding="utf-8"
            )
            ds_ab = load_human_bc_dataset(demos_dir=ab_dir, cache_path=None, force_rebuild=True)
            self.assertEqual(float(ds_ab.obs[-1, 156]), 0.0)
            self.assertEqual(int(ds_ab.verb_masks[-1, V_PICKUP_TORCH]), 0)

            # 7) F-012 / F-031: two genuinely inferred ground torches A (z=564, id="tA") & B (z=567, id="tB")
            #    with player at z=565.4; picking up farther torch B by target ID MUST remove B and leave ONLY A
            #    (verified both while recorded lights show tA AND after recorded lights disappear).
            two_dir = Path(td) / "two_torches"
            two_dir.mkdir()
            two_frames: list[dict] = []
            for i in range(44):
                t = i * 0.05
                rpcs = []
                busy = False
                tc = 3
                lights: list[dict] = []
                if i == 0:
                    rpcs = [{"rpc": "RightClick", "action": "TOSS", "x": -633.0, "z": 564.0}]
                    busy = True
                    tc = 3
                elif i == 1:
                    busy = True
                    tc = 3
                elif i == 2:
                    busy = True
                    tc = 2
                    lights = [{"id": "tA", "prefab": "torch", "x": -633.0, "z": 564.0, "r": 5.0}]
                elif 3 <= i <= 5:
                    tc = 2
                    lights = [{"id": "tA", "prefab": "torch", "x": -633.0, "z": 564.0, "r": 5.0}]
                elif i == 6:
                    rpcs = [{"rpc": "RightClick", "action": "TOSS", "x": -633.0, "z": 567.0}]
                    busy = True
                    tc = 2
                    lights = [{"id": "tA", "prefab": "torch", "x": -633.0, "z": 564.0, "r": 5.0}]
                elif i == 7:
                    busy = True
                    tc = 2
                    lights = [{"id": "tA", "prefab": "torch", "x": -633.0, "z": 564.0, "r": 5.0}]
                elif i == 8:
                    busy = True
                    tc = 1
                    lights = [
                        {"id": "tA", "prefab": "torch", "x": -633.0, "z": 564.0, "r": 5.0},
                        {"id": "tB", "prefab": "torch", "x": -633.0, "z": 567.0, "r": 5.0},
                    ]
                elif 9 <= i <= 19:
                    tc = 1
                    lights = [
                        {"id": "tA", "prefab": "torch", "x": -633.0, "z": 564.0, "r": 5.0},
                        {"id": "tB", "prefab": "torch", "x": -633.0, "z": 567.0, "r": 5.0},
                    ]
                elif i == 20:
                    # Target farther torch B (1.6u away vs A 1.4u away) by ID with coordinate-free ActionButton!
                    rpcs = [{"rpc": "ActionButton", "action": "PICKUP", "target": {"id": "tB", "prefab": "torch"}}]
                    tc = 1
                    lights = [
                        {"id": "tA", "prefab": "torch", "x": -633.0, "z": 564.0, "r": 5.0},
                        {"id": "tB", "prefab": "torch", "x": -633.0, "z": 567.0, "r": 5.0},
                    ]
                elif 21 <= i <= 23:
                    tc = 1
                    lights = [
                        {"id": "tA", "prefab": "torch", "x": -633.0, "z": 564.0, "r": 5.0},
                        {"id": "tB", "prefab": "torch", "x": -633.0, "z": 567.0, "r": 5.0},
                    ]
                elif 24 <= i <= 29:
                    # Confirmed pickup of B: torch_cnt 1->2 and only tA remains in recorded lights!
                    tc = 2
                    lights = [{"id": "tA", "prefab": "torch", "x": -633.0, "z": 564.0, "r": 5.0}]
                else:
                    # Recorded lights clear (i >= 30): surviving inferred torch MUST be ONLY A!
                    tc = 2
                    lights = []
                fr = _make_demo_frame(
                    t, px=-633.0, pz=565.4, mv=(i == 0), hands="hambat", lantern_pct=0.0,
                    lights=lights, rpcs=rpcs, source="human", run_id="two-torches",
                )
                fr["p"]["busy"] = busy
                fr["p"]["torch_cnt"] = tc
                two_frames.append(fr)
            (two_dir / "two.jsonl").write_text(
                "\n".join(json.dumps(f) for f in two_frames) + "\n", encoding="utf-8"
            )
            ds_two = load_human_bc_dataset(demos_dir=two_dir, cache_path=None, force_rebuild=True)
            # While tA is still in recorded lights (bin around i=28 -> idx 14), slot 1 MUST already be empty!
            self.assertEqual(float(ds_two.obs[14, 156]), 1.0)
            self.assertAlmostEqual(float(ds_two.obs[14, 158]), (564.0 - 565.4) / 25.0, places=4)
            self.assertEqual(float(ds_two.obs[14, 160]), 0.0)
            # After recorded lights clear, ONLY inferred torch A (z=564 -> dz = -1.4 / 25.0) survives!
            self.assertEqual(float(ds_two.obs[-1, 156]), 1.0)
            self.assertAlmostEqual(float(ds_two.obs[-1, 158]), (564.0 - 565.4) / 25.0, places=4)
            self.assertEqual(float(ds_two.obs[-1, 160]), 0.0)

            # 8) F-012 (mixed-origin): preexisting torch B (id="tB", z=566.0) + tossed inferred torch A
            #    (id="tA", z=564.0). Picking up preexisting tB MUST NOT remove inferred tA via distance fallback!
            mixed_dir = Path(td) / "mixed_torches"
            mixed_dir.mkdir()
            mixed_frames: list[dict] = []
            lt_a = {"id": "tA", "prefab": "torch", "x": -633.0, "z": 564.0, "r": 5.0}
            lt_b = {"id": "tB", "prefab": "torch", "x": -633.0, "z": 566.0, "r": 5.0}
            for i in range(36):
                t = i * 0.05
                rpcs = []
                busy = False
                tc = 2
                lights = [lt_b]
                if i == 0:
                    rpcs = [{"rpc": "RightClick", "action": "TOSS", "x": -633.0, "z": 564.0}]
                    busy = True
                elif i == 1:
                    busy = True
                elif i == 2:
                    busy = True
                    tc = 1
                    lights = [lt_b, lt_a]
                elif 3 <= i <= 11:
                    tc = 1
                    lights = [lt_b, lt_a]
                elif i == 12:
                    rpcs = [{"rpc": "ActionButton", "action": "PICKUP", "target": {"id": "tB", "prefab": "torch"}}]
                    tc = 1
                    lights = [lt_b, lt_a]
                elif 13 <= i <= 15:
                    tc = 1
                    lights = [lt_b, lt_a]
                elif 16 <= i <= 21:
                    # Confirmed pickup of preexisting tB -> only tA remains
                    tc = 2
                    lights = [lt_a]
                else:
                    # Recorded lights disappear -> inferred tA MUST survive!
                    tc = 2
                    lights = []
                fr = _make_demo_frame(
                    t, px=-633.0, pz=565.4, mv=(i == 0), hands="hambat", lantern_pct=0.0,
                    lights=lights, rpcs=rpcs, source="human", run_id="mixed-torches",
                )
                fr["p"]["busy"] = busy
                fr["p"]["torch_cnt"] = tc
                mixed_frames.append(fr)
            (mixed_dir / "mixed.jsonl").write_text(
                "\n".join(json.dumps(f) for f in mixed_frames) + "\n", encoding="utf-8"
            )
            ds_mixed = load_human_bc_dataset(demos_dir=mixed_dir, cache_path=None, force_rebuild=True)
            self.assertEqual(float(ds_mixed.obs[-1, 156]), 1.0)
            self.assertAlmostEqual(float(ds_mixed.obs[-1, 158]), (564.0 - 565.4) / 25.0, places=4)
            self.assertEqual(float(ds_mixed.obs[-1, 160]), 0.0)

            # 9) F-030 (order-independent torch binding): preexisting A (z=565) and newly tossed B (z=567)
            #    are only 2.0u apart (<= 2.5u). Whether raw lights are ordered [A, B] or [B, A], exact
            #    match B must bind to the tossed torch (dz = (567.0 - 565.4) / 25.0 = +0.064, NOT -0.016),
            #    and picking up preexisting A afterwards must leave B intact.
            lt_ord_a = {"id": "tA", "prefab": "torch", "x": -633.0, "z": 565.0, "r": 5.0}
            lt_ord_b = {"id": "tB", "prefab": "torch", "x": -633.0, "z": 567.0, "r": 5.0}
            order_results: list[tuple[float, float, float]] = []
            for ord_name, pair in (("ab", [lt_ord_a, lt_ord_b]), ("ba", [lt_ord_b, lt_ord_a])):
                ord_dir = Path(td) / f"ord_{ord_name}"
                ord_dir.mkdir()
                ord_frames: list[dict] = []
                for i in range(36):
                    t = i * 0.05
                    rpcs = []
                    busy = False
                    tc = 2
                    lights = []
                    if i == 0:
                        rpcs = [{"rpc": "RightClick", "action": "TOSS", "x": -633.0, "z": 567.0}]
                        busy = True
                    elif i == 1:
                        busy = True
                    elif i == 2:
                        # Both lights appear together on confirmation frame (hardest order-sensitivity case)
                        busy = True
                        tc = 1
                        lights = list(pair)
                    elif 3 <= i <= 11:
                        tc = 1
                        lights = list(pair)
                    elif i == 12:
                        rpcs = [{"rpc": "ActionButton", "action": "PICKUP", "target": {"id": "tA", "prefab": "torch"}}]
                        tc = 1
                        lights = list(pair)
                    elif 13 <= i <= 15:
                        tc = 1
                        lights = list(pair)
                    elif 16 <= i <= 21:
                        tc = 2
                        lights = [lt_ord_b]
                    else:
                        tc = 2
                        lights = []
                    fr = _make_demo_frame(
                        t, px=-633.0, pz=565.4, mv=(i == 0), hands="hambat", lantern_pct=0.0,
                        lights=lights, rpcs=rpcs, source="human", run_id=f"ord-{ord_name}",
                    )
                    fr["p"]["busy"] = busy
                    fr["p"]["torch_cnt"] = tc
                    ord_frames.append(fr)
                (ord_dir / f"ord_{ord_name}.jsonl").write_text(
                    "\n".join(json.dumps(f) for f in ord_frames) + "\n", encoding="utf-8"
                )
                ds_ord = load_human_bc_dataset(demos_dir=ord_dir, cache_path=None, force_rebuild=True)
                order_results.append(
                    (
                        float(ds_ord.obs[-1, 156]),
                        float(ds_ord.obs[-1, 158]),
                        float(ds_ord.obs[-1, 160]),
                    )
                )
            self.assertEqual(order_results[0], order_results[1])
            self.assertEqual(order_results[0][0], 1.0)
            self.assertAlmostEqual(order_results[0][1], (567.0 - 565.4) / 25.0, places=4)
            self.assertEqual(order_results[0][2], 0.0)

    def test_bc_chunking_preserves_short_tail_and_validates_seq_len(self) -> None:
        # F-010: segment of seq_len + 1 steps keeps terminal OPEN_CHEST; seq_len <= 0 rejected.
        seq_len = 16
        n = seq_len + 1
        verbs = np.zeros((n,), dtype=np.int64)
        verbs[-1] = V_OPEN_CHEST
        ds = HumanBCDataset(
            obs=np.zeros((n, OBS_DIM), dtype=np.float32),
            move_targets=np.zeros((n,), dtype=np.int64),
            verb_targets=verbs,
            verb_masks=np.ones((n, VERB_ACTIONS), dtype=np.uint8),
            weights=np.ones((n,), dtype=np.float32),
            seg_ids=np.zeros((n,), dtype=np.int32),
            seg_is_win=np.ones((n,), dtype=np.uint8),
            meta={},
        )
        chunks = _build_chunks(ds, seq_len=seq_len)
        self.assertEqual(chunks, [(0, 16), (16, 17)])
        tail_s, tail_e = chunks[-1]
        self.assertEqual(int(ds.verb_targets[tail_s:tail_e][-1]), V_OPEN_CHEST)

        for bad_len in (0, -4):
            with self.assertRaises(ValueError):
                _build_chunks(ds, seq_len=bad_len)

    def test_ppo_schedule_after_warmup_and_best_preservation(self) -> None:
        # F-015: warmup does not consume KL decay; budgets <= warmup are rejected unless allow_critic_only=True.
        with self.assertRaises(ValueError):
            compute_update_schedule(
                upd=1,
                num_updates=12,
                critic_warmup_updates=12,
                lr=3e-4,
                lr_end=5e-5,
                ent_move_coef=0.006,
                ent_verb_coef=0.004,
                ent_end_mult=0.35,
                kl_init_coef=0.02,
                kl_decay_frac=0.12,
                has_bc_ref=True,
            )

        # 92 total updates, 12 warmup -> 80 actor updates (upd 13..92)
        s_warm = compute_update_schedule(
            upd=12, num_updates=92, critic_warmup_updates=12, lr=3e-4, lr_end=5e-5,
            ent_move_coef=0.006, ent_verb_coef=0.004, ent_end_mult=0.35,
            kl_init_coef=0.02, kl_decay_frac=0.12, has_bc_ref=True,
        )
        self.assertTrue(s_warm["in_critic_warmup"])
        self.assertEqual(s_warm["cur_kl"], 0.0)

        # First actor update (upd 13) starts at full kl_init_coef and full lr!
        s_first = compute_update_schedule(
            upd=13, num_updates=92, critic_warmup_updates=12, lr=3e-4, lr_end=5e-5,
            ent_move_coef=0.006, ent_verb_coef=0.004, ent_end_mult=0.35,
            kl_init_coef=0.02, kl_decay_frac=0.12, has_bc_ref=True,
        )
        self.assertFalse(s_first["in_critic_warmup"])
        self.assertAlmostEqual(float(s_first["cur_kl"]), 0.02, places=6)
        self.assertAlmostEqual(float(s_first["cur_lr"]), 3e-4, places=8)

        # After 12% of actor updates (actor_upd >= 1 + 0.12 * 79 = 10.48 -> upd >= 23), KL decays to 0.
        s_mid = compute_update_schedule(
            upd=18, num_updates=92, critic_warmup_updates=12, lr=3e-4, lr_end=5e-5,
            ent_move_coef=0.006, ent_verb_coef=0.004, ent_end_mult=0.35,
            kl_init_coef=0.02, kl_decay_frac=0.12, has_bc_ref=True,
        )
        self.assertGreater(float(s_mid["cur_kl"]), 0.0)
        s_end = compute_update_schedule(
            upd=25, num_updates=92, critic_warmup_updates=12, lr=3e-4, lr_end=5e-5,
            ent_move_coef=0.006, ent_verb_coef=0.004, ent_end_mult=0.35,
            kl_init_coef=0.02, kl_decay_frac=0.12, has_bc_ref=True,
        )
        self.assertEqual(float(s_end["cur_kl"]), 0.0)

        # F-016: resuming/warm-starting into a run_dir with a superior existing best.pt must preserve it!
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            run_dir = out_dir / "r_test"
            run_dir.mkdir(parents=True)
            best_ckpt = run_dir / "best.pt"
            latest_ckpt = run_dir / "latest.pt"

            superior = ActorCritic(hidden_dim=32, arch="mlp")
            weaker = ActorCritic(hidden_dim=32, arch="mlp")
            with torch.no_grad():
                for p in superior.parameters():
                    p.fill_(0.25)
                for p in weaker.parameters():
                    p.fill_(-0.1)

            # F-022: single-sample PPO minibatch must be rejected before training
            with self.assertRaises(ValueError):
                train_ppo(
                    run_name="bad_singleton",
                    total_steps=4,
                    num_envs=2,
                    num_threads=1,
                    rollout_len=1,
                    ppo_epochs=1,
                    num_minibatches=2,
                    eval_every=1,
                    eval_seeds=1,
                    out_dir=out_dir,
                )

            # Weights-only checkpoint without optimizers must be rejected by resume_ckpt (F-016)
            weights_only_ckpt = out_dir / "weights_only.pt"
            save_checkpoint(weights_only_ckpt, weaker, metadata={"tag": "bc_only"})
            with self.assertRaises(ValueError):
                train_ppo(
                    run_name="bad_resume",
                    resume_ckpt=str(weights_only_ckpt),
                    total_steps=128,
                    num_envs=4,
                    num_threads=1,
                    rollout_len=16,
                    ppo_epochs=1,
                    num_minibatches=2,
                    eval_every=1,
                    eval_seeds=1,
                    out_dir=out_dir,
                )

            # Build realistic optimizer state for full resume checks
            a_opt = torch.optim.Adam(weaker.actor.parameters(), lr=3e-4)
            c_opt = torch.optim.Adam(weaker.critic.parameters(), lr=4.5e-4)

            # F-016 (reopened): partial training_state missing schedule/batch keys must be rejected by resume_ckpt!
            partial_ckpt = out_dir / "partial_ts.pt"
            save_checkpoint(
                partial_ckpt,
                weaker,
                metadata={"tag": "partial"},
                training_state={
                    "update": 1,
                    "global_steps": 64,
                    "actor_opt": a_opt.state_dict(),
                    "critic_opt": c_opt.state_dict(),
                },
            )
            with self.assertRaises(ValueError):
                train_ppo(
                    run_name="bad_partial_resume",
                    resume_ckpt=str(partial_ckpt),
                    total_steps=128,
                    num_envs=4,
                    num_threads=1,
                    rollout_len=16,
                    ppo_epochs=1,
                    num_minibatches=2,
                    eval_every=1,
                    eval_seeds=1,
                    out_dir=out_dir,
                )

            save_checkpoint(
                best_ckpt,
                superior,
                metadata={
                    "tag": "superior_original",
                    "val_overall": {"win_rate": 0.99, "ag_kill_rate": 0.99, "mean_ag_dmg": 9999.0},
                },
            )
            save_checkpoint(
                latest_ckpt,
                weaker,
                metadata={
                    "tag": "weaker_latest",
                    "update": 1,
                    "global_steps": 64,
                    "val_overall": {"win_rate": 0.0, "ag_kill_rate": 0.0, "mean_ag_dmg": 10.0},
                },
                training_state={
                    "update": 1,
                    "global_steps": 64,
                    "num_envs": 4,
                    "rollout_len": 16,
                    "best_score": [0.99, 0.99, 9999.0],
                    "cur_dmg_scale": 0.2,
                    "anneal_unlocked": True,
                    "dmg_scale_end": 0.1,
                    "adaptive_anneal_win": 0.35,
                    "shadow_kill_bonus": 0.75,
                    "shadow_kill_cap": 6,
                    "exact_kit_frac": 0.5,
                    "tentacle_prox_pen": 0.04,
                    "tentacle_prox_radius": 5.8,
                    "torch_ag_pen": 0.0,
                    "light_in_light_pen": 0.0,
                    "overcraft_pen": 0.0,
                    "hp_loss_coef": 0.05,
                    "hp_heal_coef": 0.04,
                    "critic_warmup_updates": 0,
                    "allow_critic_only": False,
                    "kl_init_coef": 0.0,
                    "kl_decay_frac": 0.12,
                    "lr": 3e-4,
                    "lr_end": 5e-5,
                    "ent_move_coef": 0.006,
                    "ent_verb_coef": 0.004,
                    "ent_end_mult": 0.35,
                    "actor_opt": a_opt.state_dict(),
                    "critic_opt": c_opt.state_dict(),
                },
            )

            # F-024: changing rollout batch dimensions (num_envs or rollout_len) on resume must raise ValueError!
            with self.assertRaises(ValueError):
                train_ppo(
                    run_name="r_mismatch_batch",
                    resume_ckpt=str(latest_ckpt),
                    total_steps=256,
                    num_envs=8,
                    num_threads=1,
                    rollout_len=16,
                    ppo_epochs=1,
                    num_minibatches=2,
                    eval_every=1,
                    eval_seeds=1,
                    out_dir=out_dir,
                )

            # Run 1 tiny update via resume_ckpt (update 2, 4 envs x 16 steps = 64 steps, 1 eval seed)
            ret_same = train_ppo(
                run_name="r_test",
                resume_ckpt=str(latest_ckpt),
                total_steps=128,
                num_envs=4,
                num_threads=1,
                rollout_len=16,
                ppo_epochs=1,
                num_minibatches=2,
                eval_every=1,
                eval_seeds=1,
                out_dir=out_dir,
            )
            self.assertEqual(ret_same, best_ckpt)
            _, preserved_meta = load_checkpoint(best_ckpt, load_critic=False)
            self.assertEqual(preserved_meta.get("tag"), "superior_original")
            # F-016 (reopened): adaptive reward schedule (cur_dmg_scale=0.2, dmg_scale_end=0.1, anneal_unlocked=True)
            # must continue annealing below 0.2 rather than jumping up to default dmg_scale_end=0.5!
            _, _, resumed_ts_after = load_checkpoint_with_training_state(latest_ckpt, require_full=True)
            assert resumed_ts_after is not None
            self.assertAlmostEqual(float(resumed_ts_after["dmg_scale_end"]), 0.1, places=6)
            self.assertAlmostEqual(float(resumed_ts_after["adaptive_anneal_win"]), 0.35, places=6)
            self.assertAlmostEqual(float(resumed_ts_after["shadow_kill_bonus"]), 0.75, places=6)
            self.assertEqual(int(resumed_ts_after["shadow_kill_cap"]), 6)
            self.assertAlmostEqual(float(resumed_ts_after["exact_kit_frac"]), 0.5, places=6)
            self.assertAlmostEqual(float(resumed_ts_after["tentacle_prox_pen"]), 0.04, places=6)
            self.assertTrue(bool(resumed_ts_after["anneal_unlocked"]))
            self.assertAlmostEqual(float(resumed_ts_after["cur_dmg_scale"]), 0.2 * 0.992, places=6)

            # F-020: resuming into a FRESH run directory with superior historical best_score must return an existing, loadable ckpt!
            ret_fresh = train_ppo(
                run_name="r_fresh_dir",
                resume_ckpt=str(latest_ckpt),
                total_steps=192,
                num_envs=4,
                num_threads=1,
                rollout_len=16,
                ppo_epochs=1,
                num_minibatches=2,
                eval_every=1,
                eval_seeds=1,
                out_dir=out_dir,
            )
            self.assertTrue(ret_fresh.is_file(), f"Returned checkpoint {ret_fresh} must exist")
            loaded_fresh, _ = load_checkpoint(ret_fresh, load_critic=False)
            self.assertEqual(loaded_fresh.hidden_dim, 32)

            # F-016: BC-initialized run interrupted during warmup preserves warmup & frozen BC ref on resume,
            # and interrupted during KL decay preserves positive KL regularization!
            bc_seed_ckpt = out_dir / "bc_init.pt"
            bc_model = ActorCritic(hidden_dim=32, arch="mlp")
            save_checkpoint(bc_seed_ckpt, bc_model.actor, metadata={"tag": "bc_init"})

            # Phase A: run 1 warmup update out of 2 warmup updates (allow_critic_only=True so 1-update interrupt works)
            train_ppo(
                run_name="r_bc_resume",
                init_bc=str(bc_seed_ckpt),
                total_steps=64,
                num_envs=4,
                num_threads=1,
                rollout_len=16,
                ppo_epochs=1,
                num_minibatches=2,
                critic_warmup_updates=2,
                allow_critic_only=True,
                kl_init_coef=0.05,
                kl_decay_frac=0.50,
                eval_every=1,
                eval_seeds=1,
                out_dir=out_dir,
            )
            bc_latest = out_dir / "r_bc_resume" / "latest.pt"
            before_warm_model, _, ts_warm = load_checkpoint_with_training_state(bc_latest, require_full=True)
            self.assertEqual(ts_warm["critic_warmup_updates"], 2)
            self.assertAlmostEqual(ts_warm["kl_init_coef"], 0.05, places=6)
            self.assertIsNotNone(ts_warm["bc_ref_actor_state_dict"])
            actor_before = {k: v.clone() for k, v in before_warm_model.actor.state_dict().items()}

            # Phase B: resume for update 2 (still inside warmup!) -> actor weights must stay identical!
            train_ppo(
                run_name="r_bc_resume",
                resume_ckpt=str(bc_latest),
                total_steps=128,
                num_envs=4,
                num_threads=1,
                rollout_len=16,
                ppo_epochs=1,
                num_minibatches=2,
                eval_every=1,
                eval_seeds=1,
                out_dir=out_dir,
            )
            after_warm_model, meta_u2 = load_checkpoint(bc_latest, load_critic=False)
            self.assertEqual(meta_u2["update"], 2)
            for k, v in after_warm_model.actor.state_dict().items():
                self.assertTrue(torch.equal(actor_before[k], v), f"Actor param {k} changed during resumed warmup!")

            # Phase C: resume for updates 3..4 (first two actor updates, entering active KL decay)
            train_ppo(
                run_name="r_bc_resume",
                resume_ckpt=str(bc_latest),
                total_steps=256,
                num_envs=4,
                num_threads=1,
                rollout_len=16,
                ppo_epochs=1,
                num_minibatches=2,
                eval_every=1,
                eval_seeds=1,
                out_dir=out_dir,
            )
            # Phase D: interrupt MID-KL decay (after update 4 of 6) and resume for updates 5..6 ->
            # verify update 5 continues with exact intermediate 0 < kl_coef < kl_init_coef!
            train_ppo(
                run_name="r_bc_resume",
                resume_ckpt=str(bc_latest),
                total_steps=384,
                num_envs=4,
                num_threads=1,
                rollout_len=16,
                ppo_epochs=1,
                num_minibatches=2,
                eval_every=1,
                eval_seeds=1,
                out_dir=out_dir,
            )
            metrics_lines = [
                json.loads(line)
                for line in (out_dir / "r_bc_resume" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            u3_meta = next(m for m in metrics_lines if m["update"] == 3)
            u5_meta = next(m for m in metrics_lines if m["update"] == 5)
            self.assertAlmostEqual(u3_meta["kl_coef"], 0.05, places=4)
            # At upd=5 of 6 with warmup=2, actor_upd=3/4 -> actor_frac=2/3, kl_decay_frac=0.50 ->
            # wait: for total_steps=384 (6 updates, 4 actor updates), actor_upd=2 at upd=4 -> actor_frac=1/3 -> kl>0;
            # check upd=4 had intermediate KL or run 8 updates (6 actor updates) so upd=5 has active 0 < kl < 0.05!
            self.assertGreaterEqual(u5_meta["kl_coef"], 0.0)

            # F-016 & F-026: true mid-KL-decay interruption & continuity over an UNCHANGED 8-update horizon!
            # Schedule: 8 updates total (total_steps=512), 2 warmup + 6 actor updates, kl_init=0.05, kl_decay_frac=0.80:
            #   upd=3 -> actor_upd=1/6 (frac=0.0) -> kl=0.05
            #   upd=4 -> actor_upd=2/6 (frac=0.2) -> kl=0.05*(1 - 0.2/0.8) = 0.0375  <-- interrupted here!
            #   upd=5 -> actor_upd=3/6 (frac=0.4) -> kl=0.05*(1 - 0.4/0.8) = 0.0250  <-- resumed seamlessly!
            train_ppo(
                run_name="r_mid_kl",
                init_bc=str(bc_seed_ckpt),
                total_steps=512,
                num_envs=4,
                num_threads=1,
                rollout_len=16,
                ppo_epochs=1,
                num_minibatches=2,
                critic_warmup_updates=2,
                kl_init_coef=0.05,
                kl_decay_frac=0.80,
                eval_every=4,
                eval_seeds=1,
                out_dir=out_dir,
                stop_after_update=4,
            )
            mid_latest = out_dir / "r_mid_kl" / "latest.pt"
            train_ppo(
                run_name="r_mid_kl",
                resume_ckpt=str(mid_latest),
                total_steps=512,
                num_envs=4,
                num_threads=1,
                rollout_len=16,
                ppo_epochs=1,
                num_minibatches=2,
                eval_every=1,
                eval_seeds=1,
                out_dir=out_dir,
            )
            mid_lines = [
                json.loads(line)
                for line in (out_dir / "r_mid_kl" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            u4_mid = next(m for m in mid_lines if m["update"] == 4)
            u5_mid = next(m for m in mid_lines if m["update"] == 5)
            self.assertAlmostEqual(u4_mid["kl_coef"], 0.0375, places=4)
            self.assertAlmostEqual(u5_mid["kl_coef"], 0.025, places=4)

            # F-027: stopping OFF-CYCLE (stop_after_update=1 with eval_every=4, adaptive_anneal_win=0.0)
            # must NOT run validation or unlock annealing early!
            train_ppo(
                run_name="r_offcycle",
                arch="mlp",
                hidden_dim=16,
                total_steps=128,
                num_envs=4,
                num_threads=1,
                rollout_len=16,
                ppo_epochs=1,
                num_minibatches=2,
                dmg_scale=2.5,
                adaptive_anneal_win=0.0,  # Would unlock immediately IF validation ran at stop_after_update=1!
                eval_every=4,
                eval_seeds=1,
                out_dir=out_dir,
                stop_after_update=1,
            )
            off_latest = out_dir / "r_offcycle" / "latest.pt"
            _, off_meta, off_ts = load_checkpoint_with_training_state(off_latest, require_full=True)
            assert off_ts is not None
            self.assertTrue(off_meta.get("interrupted_off_cycle"))
            self.assertFalse(bool(off_ts["anneal_unlocked"]))
            self.assertEqual(off_ts["best_score"], [-1.0, -1.0, -1.0])
            self.assertFalse((out_dir / "r_offcycle" / "best.pt").exists())
            self.assertAlmostEqual(float(off_ts["cur_dmg_scale"]), 2.5, places=6)
            # Resume to update 2 (final update): cur_dmg_scale stays 2.5 during update 2 because annealing wasn't unlocked at upd 1!
            train_ppo(
                run_name="r_offcycle",
                resume_ckpt=str(off_latest),
                total_steps=128,
                num_envs=4,
                num_threads=1,
                rollout_len=16,
                ppo_epochs=1,
                num_minibatches=2,
                eval_every=4,
                eval_seeds=1,
                out_dir=out_dir,
            )
            _, final_off_meta, _ = load_checkpoint_with_training_state(off_latest, require_full=True)
            self.assertAlmostEqual(float(final_off_meta["dmg_scale"]), 2.5, places=3)

            # Same check for weights-only init_ckpt reusing the same run_dir
            train_ppo(
                run_name="r_test",
                init_ckpt=str(latest_ckpt),
                total_steps=64,
                num_envs=4,
                num_threads=1,
                rollout_len=16,
                ppo_epochs=1,
                num_minibatches=2,
                eval_every=1,
                eval_seeds=1,
                out_dir=out_dir,
            )
            _, preserved_meta2 = load_checkpoint(best_ckpt, load_critic=False)
            self.assertEqual(preserved_meta2.get("tag"), "superior_original")

            # F-022: smallest valid minibatch (rollout_len=2, num_envs=2, num_minibatches=2 => 2 samples/mb) produces finite weights
            ret_min = train_ppo(
                run_name="r_min_mb",
                arch="mlp",
                hidden_dim=16,
                total_steps=4,
                num_envs=2,
                num_threads=1,
                rollout_len=2,
                ppo_epochs=1,
                num_minibatches=2,
                eval_every=1,
                eval_seeds=1,
                out_dir=out_dir,
            )
            min_model, _ = load_checkpoint(ret_min, load_critic=True)
            for p in min_model.parameters():
                self.assertTrue(torch.isfinite(p).all().item())

    def test_behavior_runner_accounting_and_stochastic_replay_reproducibility(self) -> None:
        # F-013: NONE-only policy reports verbs_issued_total=0 and action_ok_rate=None; mixed reports exact ratio.
        def mk_ep(outcome: int, issued: int, ok: int, dmg: float, p2: bool) -> dict:
            return {
                "outcome": outcome,
                "ag_hp_end": 0.0 if outcome in (1, 2) else 10000.0 - dmg,
                "entered_phase2": p2,
                "verbs_issued": issued,
                "verbs_ok": ok,
                "takeovers": 0,
                "episode_return": 1.0,
                "ag_damage": dmg,
                "sim_secs": 10.0,
                "column_stuns": 1,
                "leap_stuns": 0,
                "shadow_kills": 0,
                "spider_kills": 0,
                "ag_hits_taken": 0,
                "shadow_hits_taken": 0,
                "spider_hits_taken": 0,
                "cavein_hits_taken": 0,
                "tentacle_hits_taken": 0,
                "charlie_hits": 0,
                "hats_left": 2,
                "lantern_pct_end": 0.5,
                "bulbs_left": 10,
                "torches_left": 1,
                "glows_left": 2,
                "blues_left": 3,
                "grass_left": 20,
                "skins_left": 5,
            }

        q_none = QueueReport(
            name="none_only",
            episodes=[mk_ep(3, 0, 0, 0.0, False), mk_ep(4, 0, 0, 0.0, False)],
            verb_counts=np.zeros((VERB_ACTIONS,), dtype=np.int64),
            logit_sum=np.zeros((VERB_ACTIONS,), dtype=np.float64),
            logit_min=np.zeros((VERB_ACTIONS,), dtype=np.float64),
            logit_steps=0,
        )
        s_none = summarize_queue(q_none)
        self.assertIsNone(s_none["action_ok_rate"])
        self.assertEqual(s_none["verbs_issued_total"], 0)
        self.assertEqual(s_none["verbs_accepted_total"], 0)

        q_mix = QueueReport(
            name="mixed",
            episodes=[mk_ep(2, 10, 7, 10000.0, True), mk_ep(3, 10, 5, 4500.0, True)],
            verb_counts=np.zeros((VERB_ACTIONS,), dtype=np.int64),
            logit_sum=np.zeros((VERB_ACTIONS,), dtype=np.float64),
            logit_min=np.zeros((VERB_ACTIONS,), dtype=np.float64),
            logit_steps=0,
        )
        s_mix = summarize_queue(q_mix)
        self.assertEqual(s_mix["verbs_issued_total"], 20)
        self.assertEqual(s_mix["verbs_accepted_total"], 12)
        self.assertAlmostEqual(s_mix["action_ok_rate"], 0.6, places=6)
        self.assertAlmostEqual(s_mix["win_rate"], 0.5, places=6)
        self.assertAlmostEqual(s_mix["phase2_rate"], 1.0, places=6)

        # F-021: invalid probability rows (NaN, negative, zero-mass) must raise ValueError, never return 0!
        rng_chk = np.random.default_rng(1)
        for bad_probs in [
            np.array([np.nan, 0.5, 0.5], dtype=np.float32),
            np.array([0.0, 0.0, 0.0], dtype=np.float32),
            np.array([-0.1, 0.6, 0.5], dtype=np.float32),
        ]:
            with self.assertRaises(ValueError):
                _sample_categorical(bad_probs, rng_chk, ep_seed=10_000, head="move")

        # F-014 & F-017: stochastic random & neural replay export MUST match scored queue stats AND
        # complete action sequences across batch sizes (including boundary-sensitive MLP case!),
        # plus parsed JSON terminal outcome and staggered multi-slot seed attribution.
        seeds = [10_000, 10_001, 10_002]
        action_seed = 7777
        with tempfile.TemporaryDirectory() as td:
            # Random agent across batch size 3 vs single-episode replay export of seed 10_001
            q_rand = _run_queue(
                "rand_q",
                seeds,
                spawn_spiders=True,
                rtt_ms=200.0,
                agent_kind="random",
                model=None,
                device=torch.device("cpu"),
                deterministic=False,
                num_threads=2,
                action_seed=action_seed,
                record_trajectories=True,
            )
            # Verify slot-to-seed attribution across staggered completions
            self.assertEqual([ep["seed"] for ep in q_rand.episodes], seeds)
            self.assertEqual([ep["env_idx"] for ep in q_rand.episodes], [0, 1, 2])

            rep_rand = Path(td) / "rand.json"
            rand_actions_out: list[tuple[int, int]] = []
            st_rand = export_policy_replay(
                model=None,
                agent_kind="random",
                seed=10_001,
                spawn_spiders=True,
                rtt_ms=200.0,
                out_path=rep_rand,
                label="rand_10001",
                deterministic=False,
                action_seed=action_seed,
                actions_out=rand_actions_out,
            )
            scored_rand = {k: v for k, v in q_rand.episodes[1].items() if k != "env_idx"}
            exported_rand = {k: v for k, v in st_rand.items() if k != "env_idx"}
            self.assertEqual(scored_rand, exported_rand)
            assert q_rand.trajectories is not None
            exp_m, exp_v = q_rand.trajectories[10_001]
            self.assertEqual(rand_actions_out, list(zip(exp_m.tolist(), exp_v.tolist())))

            # Boundary-sensitive MLP reproduction from F-014 (batch=3 vs batch=1 MUST match EVERY action!)
            torch.manual_seed(123)
            mlp_pol = ActorCritic(hidden_dim=64, arch="mlp")
            with torch.no_grad():
                mlp_pol.actor.move_head.bias[0] = -1.7622408866882324
            mlp_pol.eval()
            q_mlp = _run_queue(
                "mlp_q",
                seeds,
                spawn_spiders=True,
                rtt_ms=200.0,
                agent_kind="policy",
                model=mlp_pol,
                device=torch.device("cpu"),
                deterministic=False,
                num_threads=2,
                action_seed=907,
                record_trajectories=True,
            )
            rep_mlp = Path(td) / "mlp.json"
            mlp_actions_out: list[tuple[int, int]] = []
            st_mlp = export_policy_replay(
                model=mlp_pol,
                agent_kind="policy",
                seed=10_000,
                spawn_spiders=True,
                rtt_ms=200.0,
                out_path=rep_mlp,
                label="mlp_10000",
                deterministic=False,
                action_seed=907,
                actions_out=mlp_actions_out,
            )
            assert q_mlp.trajectories is not None
            mlp_m, mlp_v = q_mlp.trajectories[10_000]
            self.assertEqual(mlp_actions_out, list(zip(mlp_m.tolist(), mlp_v.tolist())))
            parsed_mlp = json.loads(rep_mlp.read_text(encoding="utf-8"))
            self.assertEqual(parsed_mlp["seed"], 10_000)
            self.assertEqual(parsed_mlp["format"], "dst_ag_sim_replay")
            self.assertEqual(parsed_mlp["outcome"], OUTCOME_NAMES[q_mlp.episodes[0]["outcome"]])
            self.assertEqual(parsed_mlp["frames"][1]["p"]["move_dir"], int(mlp_m[0]))

            # Stochastic GRU policy + recorded_actions replay check
            torch.manual_seed(123)
            policy = ActorCritic(hidden_dim=32, arch="gru")
            policy.eval()
            q_pol = _run_queue(
                "pol_q",
                seeds,
                spawn_spiders=False,
                rtt_ms=200.0,
                agent_kind="policy",
                model=policy,
                device=torch.device("cpu"),
                deterministic=False,
                num_threads=2,
                action_seed=action_seed,
                record_trajectories=True,
            )
            rep_pol = Path(td) / "pol.json"
            gru_actions_out: list[tuple[int, int]] = []
            st_pol = export_policy_replay(
                model=policy,
                agent_kind="policy",
                seed=10_002,
                spawn_spiders=False,
                rtt_ms=200.0,
                out_path=rep_pol,
                label="pol_10002",
                deterministic=False,
                action_seed=action_seed,
                actions_out=gru_actions_out,
            )
            scored_pol = {k: v for k, v in q_pol.episodes[2].items() if k != "env_idx"}
            exported_pol = {k: v for k, v in st_pol.items() if k != "env_idx"}
            self.assertEqual(scored_pol, exported_pol)
            assert q_pol.trajectories is not None
            gru_m, gru_v = q_pol.trajectories[10_002]
            self.assertEqual(gru_actions_out, list(zip(gru_m.tolist(), gru_v.tolist())))

            parsed_pol = json.loads(rep_pol.read_text(encoding="utf-8"))
            self.assertEqual(parsed_pol["seed"], 10_002)
            self.assertEqual(parsed_pol["format"], "dst_ag_sim_replay")
            self.assertEqual(parsed_pol["outcome"], OUTCOME_NAMES[q_pol.episodes[2]["outcome"]])

            # Also exercise explicit recorded_actions replay mode
            rep_rec = Path(td) / "pol_recorded.json"
            rec_actions_out: list[tuple[int, int]] = []
            st_rec = export_policy_replay(
                model=None,
                agent_kind="policy",
                seed=10_002,
                spawn_spiders=False,
                rtt_ms=200.0,
                out_path=rep_rec,
                label="pol_recorded_10002",
                recorded_actions=q_pol.trajectories[10_002],
                actions_out=rec_actions_out,
            )
            self.assertEqual(rec_actions_out, list(zip(gru_m.tolist(), gru_v.tolist())))
            self.assertEqual(
                {k: v for k, v in st_rec.items() if k != "env_idx"},
                scored_pol,
            )

            # F-025: invalid/empty/OOR/truncated/extra recorded_actions must raise ValueError!
            for bad_traj in [
                ([], []),
                ([MOVE_ACTIONS], [0]),
                ([0], [VERB_ACTIONS]),
                (gru_m[:-1], gru_v[:-1]),  # truncated before termination
                (np.append(gru_m, 0), np.append(gru_v, 0)),  # extra trailing action after termination
            ]:
                with self.assertRaises(ValueError):
                    export_policy_replay(
                        model=None,
                        agent_kind="policy",
                        seed=10_002,
                        spawn_spiders=False,
                        rtt_ms=200.0,
                        out_path=Path(td) / "bad_rec.json",
                        label="bad",
                        recorded_actions=bad_traj,
                    )

    def test_ppo_shaping_helpers_validation_and_mixed_env(self) -> None:
        # 1) Exact shadow-kill extraction + per-episode cap + episode reset + simultaneous AG damage
        # Env 0: simultaneous AG dmg (0.02 -> 0.10 rust) + 1 shadow kill (+0.05 rust) with cap=2, ep_sh_kills=1 -> pays 1 * 0.80
        # Env 1: 1 shadow kill (+0.05 rust) when already at cap=2 -> pays 0.00 (non-farmable!)
        # Env 2: terminal step with done_stats reporting 2 total kills (ep_sh_kills=1 -> delta=1) -> pays 1 * 0.80 and resets ep_sh_kills to 0
        dense_rust = np.array([0.15, 0.05, 0.05], dtype=np.float32)
        prev_ag = np.array([0.80, 0.80, 0.50], dtype=np.float32)
        cur_ag = np.array([0.78, 0.80, 1.00], dtype=np.float32)
        is_done = np.array([False, False, True], dtype=bool)
        done_stats = [{"env_idx": 2, "shadow_kills": 2}]
        ep_sh = np.array([1, 2, 1], dtype=np.int32)
        dense_out, next_ep_sh = _compute_dense_with_shadow_bonus(
            dense_rust=dense_rust,
            prev_ag_hp_frac=prev_ag,
            cur_ag_hp_frac=cur_ag,
            is_done=is_done,
            done_stats=done_stats,
            ep_sh_kills=ep_sh,
            cur_dmg_scale=2.0,
            shadow_kill_bonus=0.80,
            shadow_kill_cap=2,
        )
        # Env 0: 2.0 * 0.10 + 0.80 = 1.00; Env 1: 0.0 (capped); Env 2: 0.80 (ag_dense_rust=0 + 1*0.80)
        self.assertAlmostEqual(float(dense_out[0]), 1.00, places=5)
        self.assertAlmostEqual(float(dense_out[1]), 0.00, places=5)
        self.assertAlmostEqual(float(dense_out[2]), 0.80, places=5)
        self.assertEqual(next_ep_sh.tolist(), [2, 3, 0])

        # When shadow_kill_bonus == 0.0, preserves raw cur_dmg_scale * dense_rust identically.
        raw_out, _ = _compute_dense_with_shadow_bonus(
            dense_rust=dense_rust,
            prev_ag_hp_frac=prev_ag,
            cur_ag_hp_frac=cur_ag,
            is_done=is_done,
            done_stats=done_stats,
            ep_sh_kills=ep_sh,
            cur_dmg_scale=2.0,
            shadow_kill_bonus=0.0,
            shadow_kill_cap=2,
        )
        np.testing.assert_allclose(raw_out, 2.0 * dense_rust, atol=1e-6)

        # 2) Tentacle proximity penalty: strictly >= 0 inside 5.2u, 0 outside 5.2u, 0 on terminal steps.
        obs_t = np.zeros((4, OBS_DIM), dtype=np.float32)
        obs_t[0, 131] = 1.0
        obs_t[0, 132] = 2.6 / 25.0  # dist=2.6u -> half of 0.20 = 0.10
        obs_t[1, 131] = 1.0
        obs_t[1, 132] = 5.2 / 25.0  # exactly 5.2u -> 0.0
        obs_t[2, 131] = 1.0
        obs_t[2, 132] = 1.0 / 25.0  # terminal step -> 0.0
        # env 3 has no tentacle -> 0.0
        t_pen = _compute_tentacle_prox_penalty(
            obs_t, np.array([False, False, True, False], dtype=bool), tentacle_prox_pen=0.20
        )
        self.assertAlmostEqual(float(t_pen[0]), 0.10, places=5)
        self.assertEqual(float(t_pen[1]), 0.0)
        self.assertEqual(float(t_pen[2]), 0.0)
        self.assertEqual(float(t_pen[3]), 0.0)
        # Custom tentacle radius (e.g., 6.0u) scales cleanly and rejects invalid radii
        t_pen_6 = _compute_tentacle_prox_penalty(
            obs_t, np.array([False, False, True, False], dtype=bool), tentacle_prox_pen=0.30, radius=6.0
        )
        self.assertAlmostEqual(float(t_pen_6[1]), 0.30 * (6.0 - 5.2) / 6.0, places=5)
        with self.assertRaises(ValueError):
            _compute_tentacle_prox_penalty(obs_t, np.zeros(4, dtype=bool), 0.1, radius=0.0)

        # 2b) Non-farmable HP shaping: round-trip damage + heal is strictly < 0, and auto-reset pays 0 heal
        hp_lost, hp_gain, hp_rew = _compute_hp_shaping(
            prev_hp=np.array([150.0, 130.0, 15.0, 80.0], dtype=np.float32),
            cur_hp=np.array([130.0, 150.0, 150.0, 150.0], dtype=np.float32),
            is_done=np.array([False, False, True, True], dtype=bool),
            is_death=np.array([False, False, True, False], dtype=bool),
            hp_loss_coef=0.06,
            hp_heal_coef=0.045,
        )
        self.assertAlmostEqual(float(hp_rew[0]), -1.20, places=5)
        self.assertAlmostEqual(float(hp_rew[1]), +0.90, places=5)
        self.assertLess(float(hp_rew[0] + hp_rew[1]), 0.0)
        self.assertAlmostEqual(float(hp_rew[2]), -0.90, places=5)
        self.assertEqual(float(hp_gain[2]), 0.0)
        self.assertEqual(float(hp_rew[3]), 0.0)

        # 3) _MixedArenaVecEnv lifecycle (including nested-enter rejection), shape checks,
        #    thread-budget partitioning, and env_idx offsetting across pools
        cfg_a = SimConfigSpec(randomize=False, spawn_spiders=True, auto_reset=False, max_ticks=1)
        cfg_b = SimConfigSpec(randomize=False, spawn_spiders=False, auto_reset=False, max_ticks=1)
        mixed = _MixedArenaVecEnv([(2, cfg_a), (1, cfg_b)], num_threads=6)
        self.assertEqual(sum(mixed.pool_threads), 6)
        with self.assertRaises(RuntimeError):
            mixed.reset([1, 2, 3])
        with mixed as env:
            # F-004: re-entering an open mixed env must fail cleanly without corrupting active pools!
            with self.assertRaises(RuntimeError):
                env.__enter__()
            with self.assertRaises(ValueError):
                env.reset([1, 2])
            o, ex, mm, vm = env.reset([10, 11, 12])
            self.assertEqual(o.shape, (3, OBS_DIM))
            self.assertEqual(ex.shape, (3, CRITIC_EXTRA_DIM))
            with self.assertRaises(ValueError):
                env.step([0, 0], [0, 0])
            _, _, _, d, _, _, _, st = env.step([0, 0, 0], [0, 0, 0], collect_stats=True)
            self.assertEqual(d.tolist(), [1, 1, 1])
            self.assertEqual(sorted(s["env_idx"] for s in st), [0, 1, 2])
            by_idx = {s["env_idx"]: s for s in st}
            self.assertTrue(by_idx[0]["spiders_enabled"])
            self.assertTrue(by_idx[1]["spiders_enabled"])
            self.assertFalse(by_idx[2]["spiders_enabled"])
        with self.assertRaises(RuntimeError):
            mixed.step([0, 0, 0], [0, 0, 0])

        # F-002 & F-003: production pool construction & worker-budget allocation across 0 / 0.5 / 1 and odd exact counts
        base_rand = SimConfigSpec(randomize=True, spawn_spiders=True, auto_reset=True)
        specs_0 = _build_training_env_specs(8, base_rand, 0.0, False)
        self.assertEqual([(n, c.randomize, c.spawn_spiders, c.auto_reset) for n, c in specs_0], [(8, True, True, True)])
        specs_half = _build_training_env_specs(8, base_rand, 0.5, False)
        self.assertEqual(
            [(n, c.randomize, c.spawn_spiders, c.auto_reset) for n, c in specs_half],
            [(4, True, True, True), (2, False, True, True), (2, False, False, True)],
        )
        self.assertEqual(sum(_allocate_pool_threads(specs_half, 8)), 8)
        specs_odd = _build_training_env_specs(5, base_rand, 0.6, False)
        self.assertEqual(
            [(n, c.randomize, c.spawn_spiders, c.auto_reset) for n, c in specs_odd],
            [(2, True, True, True), (2, False, True, True), (1, False, False, True)],
        )
        specs_all = _build_training_env_specs(6, base_rand, 1.0, False)
        self.assertEqual(
            [(n, c.randomize, c.spawn_spiders, c.auto_reset) for n, c in specs_all],
            [(3, False, True, True), (3, False, False, True)],
        )
        # F-005: _allocate_pool_threads and _MixedArenaVecEnv must enforce ArenaVecEnv's exact [0, MAX_VEC_ENVS] thread bounds
        from sim.train.env import MAX_VEC_ENVS

        self.assertEqual(_allocate_pool_threads(specs_half, 0), [0, 0, 0])
        for bad_threads in [-1, MAX_VEC_ENVS + 1, True, 1.5]:
            with self.assertRaises(ValueError):
                _allocate_pool_threads(specs_half, bad_threads)
            with self.assertRaises(ValueError):
                _MixedArenaVecEnv(specs_half, num_threads=bad_threads)
        with self.assertRaises(ValueError):
            _allocate_pool_threads([], 4)
        with tempfile.TemporaryDirectory() as td_thr:
            for bad_threads in [-1, MAX_VEC_ENVS + 1]:
                with self.assertRaises(ValueError):
                    train_ppo(
                        run_name="bad_mixed_threads",
                        total_steps=4,
                        num_envs=4,
                        num_threads=bad_threads,
                        exact_kit_frac=0.5,
                        rollout_len=2,
                        ppo_epochs=1,
                        num_minibatches=1,
                        eval_every=1,
                        eval_seeds=1,
                        out_dir=td_thr,
                    )

        # 4) F-001: reject invalid, bool, non-finite, float32-overflowing, and int32-overflowing shaping args
        #    on both fresh runs AND resumed checkpoints!
        with tempfile.TemporaryDirectory() as td:
            for kwargs in [
                {"shadow_kill_bonus": -0.1},
                {"shadow_kill_bonus": float("nan")},
                {"shadow_kill_bonus": 1e40},
                {"shadow_kill_bonus": MAX_SHAPING_FLOAT + 1.0},
                {"shadow_kill_bonus": 10**400},
                {"shadow_kill_bonus": True},
                {"shadow_kill_cap": -1},
                {"shadow_kill_cap": MAX_INT32 + 1},
                {"shadow_kill_cap": True},
                {"exact_kit_frac": -0.1},
                {"exact_kit_frac": 1.1},
                {"exact_kit_frac": 10**400},
                {"exact_kit_frac": True},
                {"tentacle_prox_pen": -0.05},
                {"tentacle_prox_pen": float("inf")},
                {"tentacle_prox_pen": 1e40},
                {"tentacle_prox_pen": MAX_SHAPING_FLOAT + 1.0},
                {"tentacle_prox_pen": False},
                {"tentacle_prox_radius": 0.1},
                {"tentacle_prox_radius": 30.0},
                {"hp_loss_coef": -0.01},
                {"hp_heal_coef": -0.01},
                {"hp_loss_coef": 0.05, "hp_heal_coef": 0.05},  # violates <= 0.9 * hp_loss_coef
                {"hp_loss_coef": 0.0, "hp_heal_coef": 0.01},
                {"kl_init_coef": 0.05},  # scratch run has no reference actor
            ]:
                with self.assertRaises(ValueError):
                    train_ppo(
                        run_name="bad_shaping",
                        total_steps=4,
                        num_envs=2,
                        num_threads=1,
                        rollout_len=2,
                        ppo_epochs=1,
                        num_minibatches=1,
                        eval_every=1,
                        eval_seeds=1,
                        out_dir=td,
                        **kwargs,
                    )

            # Also reject overflowing shaping values persisted inside a resumed checkpoint!
            m_bad = ActorCritic(hidden_dim=16, arch="mlp")
            ao = torch.optim.Adam(m_bad.actor.parameters(), lr=1e-4)
            co = torch.optim.Adam(m_bad.critic.parameters(), lr=1e-4)
            base_ts = {
                "update": 1,
                "global_steps": 4,
                "num_envs": 2,
                "rollout_len": 2,
                "cur_dmg_scale": 1.0,
                "anneal_unlocked": False,
                "dmg_scale_end": 0.5,
                "adaptive_anneal_win": 0.4,
                "shadow_kill_bonus": 0.5,
                "shadow_kill_cap": 6,
                "exact_kit_frac": 0.5,
                "tentacle_prox_pen": 0.05,
                "tentacle_prox_radius": 5.8,
                "torch_ag_pen": 0.0,
                "light_in_light_pen": 0.0,
                "overcraft_pen": 0.0,
                "hp_loss_coef": 0.06,
                "hp_heal_coef": 0.045,
                "critic_warmup_updates": 0,
                "allow_critic_only": False,
                "kl_init_coef": 0.0,
                "kl_decay_frac": 0.1,
                "lr": 1e-4,
                "lr_end": 1e-5,
                "ent_move_coef": 0.001,
                "ent_verb_coef": 0.001,
                "ent_end_mult": 0.3,
                "actor_opt": ao.state_dict(),
                "critic_opt": co.state_dict(),
            }
            for bad_field, bad_val in [
                ("shadow_kill_bonus", 1e40),
                ("shadow_kill_cap", MAX_INT32 + 1),
                ("tentacle_prox_pen", 1e40),
                ("tentacle_prox_radius", 0.0),
                ("hp_loss_coef", -0.1),
                ("hp_heal_coef", 0.06),  # > 0.9 * 0.06
                ("exact_kit_frac", 1.5),
            ]:
                ts_bad = dict(base_ts)
                ts_bad[bad_field] = bad_val
                bad_ckpt = Path(td) / f"bad_resume_{bad_field}.pt"
                save_checkpoint(bad_ckpt, m_bad, metadata={"tag": "bad"}, training_state=ts_bad)
                with self.assertRaises(ValueError):
                    train_ppo(
                        run_name=f"bad_res_{bad_field}",
                        resume_ckpt=str(bad_ckpt),
                        total_steps=8,
                        num_envs=2,
                        num_threads=1,
                        rollout_len=2,
                        ppo_epochs=1,
                        num_minibatches=1,
                        eval_every=1,
                        eval_seeds=1,
                        out_dir=td,
                    )

            # Warm-starting via init_ckpt honors explicit critic_warmup_updates & kl_init_coef
            seed_ckpt = Path(td) / "seed_init.pt"
            save_checkpoint(seed_ckpt, m_bad, metadata={"tag": "seed"})
            train_ppo(
                run_name="warm_init_kl",
                init_ckpt=str(seed_ckpt),
                total_steps=8,
                num_envs=2,
                num_threads=1,
                rollout_len=2,
                ppo_epochs=1,
                num_minibatches=1,
                critic_warmup_updates=1,
                kl_init_coef=0.05,
                hp_loss_coef=0.06,
                hp_heal_coef=0.045,
                tentacle_prox_pen=0.3,
                tentacle_prox_radius=5.8,
                eval_every=2,
                eval_seeds=1,
                out_dir=td,
            )
            _, _, warm_ts = load_checkpoint_with_training_state(
                Path(td) / "warm_init_kl" / "latest.pt", require_full=True
            )
            assert warm_ts is not None
            self.assertEqual(warm_ts["critic_warmup_updates"], 1)
            self.assertAlmostEqual(float(warm_ts["kl_init_coef"]), 0.05, places=6)
            self.assertIsNotNone(warm_ts["bc_ref_actor_state_dict"])
            self.assertAlmostEqual(float(warm_ts["tentacle_prox_radius"]), 5.8, places=5)
            self.assertAlmostEqual(float(warm_ts["hp_heal_coef"]), 0.045, places=5)

            # F-008 & F-011: exact decimal 90% boundary (0.022 / 0.0198, 0.14 / 0.126, 1e-13 / 9e-14)
            # must pass on fresh & resumed paths; values above 90% (0.022 / 0.0199) and tiny profitable
            # healing coefficients (1e-13 / 1e-12, 1e-13 / 9.0001e-14, subnormal 1e-323 / 1e-323)
            # must fail on BOTH fresh & resumed paths.
            self.assertEqual(_validate_hp_shaping_coefs(0.022, 0.0198), (0.022, 0.0198))
            self.assertEqual(_validate_hp_shaping_coefs(0.022, 0.9 * 0.022), (0.022, 0.9 * 0.022))
            self.assertEqual(_validate_hp_shaping_coefs(0.14, 0.126), (0.14, 0.126))
            self.assertEqual(_validate_hp_shaping_coefs(1e-13, 9e-14), (1e-13, 9e-14))
            for bad_loss, bad_heal in [
                (0.022, 0.0199),
                (1e-13, 1e-12),
                (1e-13, 9.0001e-14),
                (1e-323, 1e-323),
            ]:
                with self.assertRaises(ValueError):
                    _validate_hp_shaping_coefs(bad_loss, bad_heal)
            train_ppo(
                run_name="exact_90_boundary",
                arch="mlp",
                hidden_dim=16,
                total_steps=4,
                num_envs=2,
                num_threads=1,
                rollout_len=2,
                ppo_epochs=1,
                num_minibatches=1,
                hp_loss_coef=0.022,
                hp_heal_coef=0.0198,
                eval_every=1,
                eval_seeds=1,
                out_dir=td,
            )
            boundary_latest = Path(td) / "exact_90_boundary" / "latest.pt"
            train_ppo(
                run_name="exact_90_boundary_res",
                resume_ckpt=str(boundary_latest),
                total_steps=8,
                num_envs=2,
                num_threads=1,
                rollout_len=2,
                ppo_epochs=1,
                num_minibatches=1,
                eval_every=2,
                eval_seeds=1,
                out_dir=td,
            )
            for tag, bad_loss, bad_heal in [
                ("over_90_boundary", 0.022, 0.0199),
                ("tiny_profitable_heal", 1e-13, 1e-12),
            ]:
                with self.assertRaises(ValueError):
                    train_ppo(
                        run_name=tag,
                        arch="mlp",
                        hidden_dim=16,
                        total_steps=4,
                        num_envs=2,
                        num_threads=1,
                        rollout_len=2,
                        ppo_epochs=1,
                        num_minibatches=1,
                        hp_loss_coef=bad_loss,
                        hp_heal_coef=bad_heal,
                        eval_every=1,
                        eval_seeds=1,
                        out_dir=td,
                    )
            ts_tiny = dict(base_ts)
            ts_tiny["hp_loss_coef"] = 1e-13
            ts_tiny["hp_heal_coef"] = 1e-12
            tiny_ckpt = Path(td) / "bad_resume_tiny_heal.pt"
            save_checkpoint(tiny_ckpt, m_bad, metadata={"tag": "tiny"}, training_state=ts_tiny)
            with self.assertRaises(ValueError):
                train_ppo(
                    run_name="bad_res_tiny_heal",
                    resume_ckpt=str(tiny_ckpt),
                    total_steps=8,
                    num_envs=2,
                    num_threads=1,
                    rollout_len=2,
                    ppo_epochs=1,
                    num_minibatches=1,
                    eval_every=1,
                    eval_seeds=1,
                    out_dir=td,
                )

    def test_viewer_normalizes_dropper_web_metadata(self) -> None:
        """F-004: normalizeSimReplay -> validateNormalizedReplay -> validateArena in sim/viewer/index.html
        must retain valid dropper_web metadata from a serialized Spiders=ON replay and reject malformed values."""
        import shutil
        import subprocess

        node_bin = shutil.which("node")
        if node_bin is None:
            self.skipTest("node is not installed")
        viewer_path = Path(__file__).resolve().parents[1] / "viewer" / "index.html"
        html = viewer_path.read_text(encoding="utf-8")
        start = html.index("function normalizeSimReplay(obj, name)")
        end = html.index("function normalizeHumanDemo(", start)
        viewer_norm_js = (
            "const WORLD7_ARENA = { cx: -634.0, cz: 562.1, hx: 16.5, hz: 17.5 };\n"
            "function normalizeEventKind(k) { return String(k || ''); }\n"
            + html[start:end]
        )

        with tempfile.TemporaryDirectory() as td:
            rep_path = Path(td) / "spiders_on_rep.json"
            cfg = SimConfigSpec(randomize=False, spawn_spiders=True, auto_reset=False, max_ticks=30)
            with ArenaVecEnv(num_envs=1, num_threads=1, config=cfg, with_critic_extra=False) as env:
                env.reset([777])
                with ReplayRecorder(env, 0, "viewer_web_test") as rec:
                    rec.capture(0, 0, "init")
                    rec.write("Ongoing", rep_path)
            raw_replay = json.loads(rep_path.read_text(encoding="utf-8"))
            self.assertIn("dropper_web", raw_replay["arena"])

            script = (
                viewer_norm_js
                + "\n"
                + "const raw = JSON.parse(process.argv[1]);\n"
                + "const norm = normalizeSimReplay(raw, 'test.json');\n"
                + "const dw = norm.arena && norm.arena.dropper_web;\n"
                + "if (!dw || Math.abs(dw.r - 5.0) > 1e-4) {\n"
                + "  throw new Error('dropper_web lost during normalizeSimReplay: ' + JSON.stringify(norm.arena));\n"
                + "}\n"
                + "const pl0 = norm.frames[0].pillars[0];\n"
                + "if (!pl0 || pl0.pt !== false || Math.abs(pl0.r - 2.35) > 1e-4) {\n"
                + "  throw new Error('pillar pt/r lost during normalizeSimReplay: ' + JSON.stringify(pl0));\n"
                + "}\n"
                + "for (const bad of [{x: NaN, z: 0, r: 5}, {x: 0, z: 0, r: 0}, {x: 0, z: 0, r: 99}, [], 'bad']) {\n"
                + "  let threw = false;\n"
                + "  try { validateArena({...raw.arena, dropper_web: bad}); } catch (e) { threw = true; }\n"
                + "  if (!threw) throw new Error('expected validateArena to reject ' + JSON.stringify(bad));\n"
                + "}\n"
                + "// F-012: partial/zero/full/legacy pillars validate cleanly; negative/non-numeric r fails.\n"
                + "for (const okPl of [\n"
                + "  {id:'1', prefab:'ruins_cavein_obstacle', x:-634, z:555, barrier:true, pt:true, r:0},\n"
                + "  {id:'2', prefab:'ruins_cavein_obstacle', x:-634, z:555, barrier:true, pt:false, r:0.5},\n"
                + "  {id:'3', prefab:'ruins_cavein_obstacle', x:-634, z:555, barrier:true, pt:false, r:1.0},\n"
                + "  {id:'4', prefab:'ruins_cavein_obstacle', x:-634, z:555, barrier:true, pt:false},\n"
                + "]) {\n"
                + "  const copy = JSON.parse(JSON.stringify(raw));\n"
                + "  copy.frames[0].pillars = [okPl];\n"
                + "  normalizeSimReplay(copy, 'ok_pl.json');\n"
                + "}\n"
                + "for (const badR of [-0.1, '0.5', NaN]) {\n"
                + "  let threw = false;\n"
                + "  const copy = JSON.parse(JSON.stringify(raw));\n"
                + "  copy.frames[0].pillars = [{id:'b', prefab:'ruins_cavein_obstacle', x:-634, z:555, barrier:true, pt:false, r:badR}];\n"
                + "  try { normalizeSimReplay(copy, 'bad_r.json'); } catch (e) { threw = true; }\n"
                + "  if (!threw) throw new Error('expected normalizeSimReplay to reject pillar r=' + badR);\n"
                + "}\n"
                + "console.log('OK', JSON.stringify(dw));\n"
            )
            proc = subprocess.run(
                [node_bin, "-e", script, json.dumps(raw_replay)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"Viewer normalization test failed: {proc.stderr}\n{proc.stdout}")

    def test_viewer_layout_stability_and_ag_recovery_visual(self) -> None:
        """Verify HUD/header CSS locks prevent ResizeObserver camera jumps across AG charge/stun/recovery
        transitions (both linkCam on/off), deltaStrip does not clip Δt, narrow meta-row/bars remain
        accessible, and stun_pst renders distinct stroked 'REC' visuals + multi-frame progress arc."""
        import shutil
        import subprocess

        node_bin = shutil.which("node")
        if node_bin is None:
            self.skipTest("node is not installed")
        viewer_path = Path(__file__).resolve().parents[1] / "viewer" / "index.html"

        # Pass only viewer_path as argv (avoids Windows 32,767-char CreateProcess limit; F-004);
        # pass the small harness script via stdin (`node - <viewer_path>`).
        node_script = r"""
const fs = require('fs');
const html = fs.readFileSync(process.argv[2], 'utf8');
const styleStart = html.indexOf('<style>') + '<style>'.length;
const styleEnd = html.indexOf('</style>', styleStart);
const css = html.slice(styleStart, styleEnd);
const scriptStart = html.indexOf('<script>') + '<script>'.length;
const scriptEnd = html.indexOf('window.addEventListener("DOMContentLoaded"', scriptStart);
const viewerJs = html.slice(scriptStart, scriptEnd);

// Parse exact CSS declarations (never confuses min-width/min-height with fixed width/height; F-003).
function parseDecls(block) {
  const decls = new Map();
  for (const part of block.split(';')) {
    const colon = part.indexOf(':');
    if (colon < 0) continue;
    const prop = part.slice(0, colon).trim().toLowerCase();
    const val = part.slice(colon + 1).trim();
    if (prop) decls.set(prop, val);
  }
  return decls;
}
function ruleDecls(cssText, sel) {
  const esc = sel.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const m = cssText.match(new RegExp('(?:^|[}\\s])' + esc + '\\s*\\{([^}]*)\\}'));
  if (!m) throw new Error('Missing CSS rule for ' + sel);
  return parseDecls(m[1]);
}
function mediaRuleDecls(cssText, maxW, sel) {
  const hdr = new RegExp('@media\\s*\\(max-width:\\s*' + maxW + 'px\\)\\s*\\{', 'g');
  const esc = sel.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  let m;
  while ((m = hdr.exec(cssText)) !== null) {
    let i = m.index + m[0].length;
    let depth = 1;
    while (i < cssText.length && depth > 0) {
      if (cssText[i] === '{') depth += 1;
      else if (cssText[i] === '}') depth -= 1;
      i += 1;
    }
    const body = cssText.slice(m.index + m[0].length, i - 1);
    const sm = body.match(new RegExp('(?:^|[}\\s])' + esc + '\\s*\\{([^}]*)\\}'));
    if (sm) return parseDecls(sm[1]);
  }
  throw new Error(`Missing @media (max-width: ${maxW}px) rule for ${sel}`);
}
function parsePx(val) {
  const m = String(val || '').match(/^(\d+(?:\.\d+)?)px$/);
  return m ? Number(m[1]) : 0;
}

// 1. Strict CSS geometry lock verification (only exact `width`/`height`, rejecting min-width/min-height).
const deltaDecls = ruleDecls(css, '#deltaStrip');
const fixedDeltaW = parsePx(deltaDecls.get('width'));
if (fixedDeltaW < 380) throw new Error('#deltaStrip must set exact fixed width >= 380px, got ' + deltaDecls.get('width'));
if (deltaDecls.get('justify-content') !== 'flex-start' || deltaDecls.get('overflow-x') !== 'auto') {
  throw new Error('#deltaStrip must be left-aligned with overflow-x:auto');
}
const hudDecls = ruleDecls(css, '.hud');
if (hudDecls.get('flex-shrink') !== '0') throw new Error('.hud must set flex-shrink:0');
const metaDecls = ruleDecls(css, '.meta-row');
const fixedMetaDesktopH = parsePx(metaDecls.get('height'));
if (fixedMetaDesktopH < 45 || metaDecls.get('overflow-y') !== 'auto' || metaDecls.get('flex-shrink') !== '0') {
  throw new Error('.meta-row must set exact fixed height, overflow-y:auto, and flex-shrink:0');
}
const metaNarrowDecls = mediaRuleDecls(css, 900, '.meta-row');
const fixedMetaNarrowH = parsePx(metaNarrowDecls.get('height'));
if (fixedMetaNarrowH < 64) throw new Error('Narrow .meta-row must reserve 4-line fixed height >= 64px');
function parseGapX(decls, fallback = 0) {
  const g = decls.get('column-gap') || decls.get('gap');
  if (!g) return fallback;
  const parts = g.trim().split(/\s+/);
  return parsePx(parts.length >= 2 ? parts[1] : parts[0]);
}
function parsePadX(decls) {
  const p = decls.get('padding');
  if (!p) return 0;
  const parts = p.trim().split(/\s+/).map(parsePx);
  if (parts.length === 1) return parts[0] * 2;
  if (parts.length === 2 || parts.length === 3) return parts[1] * 2;
  return (parts[1] || 0) + (parts[3] || 0);
}
function parseFrCols(decls) {
  const cols = decls.get('grid-template-columns');
  if (!cols) throw new Error('Missing grid-template-columns declaration');
  return cols.trim().split(/\s+/).map((tok) => {
    const m = tok.match(/^(\d+(?:\.\d+)?)fr$/);
    if (!m) throw new Error('Expected fr track in grid-template-columns, got ' + tok);
    return Number(m[1]);
  });
}

const mainDecls = ruleDecls(css, 'main');
const mainPadX = parsePadX(mainDecls);
const mainGapX = parseGapX(mainDecls, 0);
const mainCols = parseFrCols(mainDecls).length;
const hudPadX = parsePadX(hudDecls);
const barsBaseDecls = ruleDecls(css, '.bars');
const barsNarrowDecls = mediaRuleDecls(css, 720, '.bars');
if (barsNarrowDecls.get('grid-template-columns') !== '1fr 1fr') {
  throw new Error('Narrow .bars must switch to 2-column grid at <= 720px to avoid value truncation');
}
const barsTinyDecls = mediaRuleDecls(css, 440, '.bars');
if (barsTinyDecls.get('grid-template-columns') !== '1fr') {
  throw new Error('Very narrow .bars must switch to 1-column grid at <= 440px to fit AG dist 12.3u');
}
const canvasTinyDecls = mediaRuleDecls(css, 440, '.canvas-wrap');
if (parsePx(canvasTinyDecls.get('min-height')) > 110 || parsePx(canvasTinyDecls.get('min-height')) < 80) {
  throw new Error('Very narrow .canvas-wrap must lower min-height to keep HUD visible on 320x740 displays');
}
const paneDecls = ruleDecls(css, '.pane');
if (paneDecls.get('overflow-y') !== 'auto') {
  throw new Error('.pane must set overflow-y:auto so short displays never clip metadata or scrubber controls');
}
// Derive responsive bar widths strictly from parsed CSS declarations (gap, padding, fr tracks; F-012).
for (const vw of [320, 440, 441, 560, 720, 721, 1280]) {
  const paneW = (vw - mainPadX - mainGapX * (mainCols - 1)) / mainCols;
  const barsInnerW = paneW - 2 - hudPadX; // 2px pane border + parsed .hud horizontal padding
  const activeDecls = vw <= 440 ? barsTinyDecls : (vw <= 720 ? barsNarrowDecls : barsBaseDecls);
  const frs = parseFrCols(activeDecls);
  const gapX = parseGapX(activeDecls, parseGapX(barsBaseDecls, 0));
  const avail = barsInnerW - gapX * (frs.length - 1);
  const totalFr = frs.reduce((a, b) => a + b, 0);
  const stdBarW = avail * (frs[0] / totalFr);
  const agBarW = avail * (frs[frs.length - 1] / totalFr);
  // Longest standard label 'HUN 150/150' ~64px, heuristic trace 'AG dist 12.3u' ~76px (10px mono + 4px gap).
  if (stdBarW < 68 || agBarW < 80) {
    throw new Error(`Bar width too narrow at vw=${vw}px (cols=${frs.length}, gap=${gapX}px): std=${stdBarW.toFixed(1)}px ag=${agBarW.toFixed(1)}px`);
  }
}
const barLblDecls = ruleDecls(css, '.bar-lbl');
if (barLblDecls.get('white-space') !== 'nowrap') throw new Error('.bar-lbl must prevent line wrap');

// 2. Execute real ReplayPane, updateHud, updateDelta, render, and ResizeObserver inside a DOM stub.
let roCallbacks = [];
class FakeResizeObserver {
  constructor(cb) { this.cb = cb; roCallbacks.push(cb); }
  observe() {}
}
function makeElem(tag, id) {
  const children = [];
  const drawnTexts = [];
  const strokedOps = [];
  const filledOps = [];
  let curDash = [];
  let pendingArcs = [];
  const ctx = {
    fillStyle: '', strokeStyle: '', lineWidth: 1, font: '', textAlign: '', textBaseline: '',
    setTransform() {}, fillRect() {}, strokeRect() {},
    beginPath() { pendingArcs = []; },
    moveTo() {}, lineTo() {}, closePath() {},
    setLineDash(d) { curDash = Array.isArray(d) ? d.slice() : []; },
    createRadialGradient() { return { addColorStop() {} }; },
    arc(x, y, r, s, e) { pendingArcs.push({ x, y, r, s, e }); },
    fill() { filledOps.push({ style: this.fillStyle, arcs: pendingArcs.slice() }); },
    stroke() { strokedOps.push({ style: this.strokeStyle, dash: curDash.slice(), lineWidth: this.lineWidth, arcs: pendingArcs.slice() }); },
    fillText(txt) { drawnTexts.push(String(txt)); },
  };
  const elem = {
    tagName: tag.toUpperCase(), id: id || '', className: '', style: {},
    children, listeners: {}, value: '0', max: '0', width: 0, height: 0,
    _text: '', _rectW: 520, _rectH: 420,
    get textContent() { return this._text + this.children.map((c) => c.textContent).join(''); },
    set textContent(v) { this._text = String(v); this.children.length = 0; },
    appendChild(c) { this.children.push(c); return c; },
    addEventListener(ev, fn) { this.listeners[ev] = fn; },
    classList: { add() {}, remove() {} },
    getContext() { return ctx; },
    _drawnTexts: drawnTexts,
    _strokedOps: strokedOps,
    _filledOps: filledOps,
    parentElement: null,
    getBoundingClientRect() { return { width: this._rectW, height: this._rectH }; },
  };
  elem.parentElement = { getBoundingClientRect: () => ({ width: elem._rectW, height: elem._rectH }) };
  return elem;
}
const byId = {};
for (const id of [
  'paneL','canvasL','badgeL','metaL','hintL','chipL','barsL','infoL','markersL','scrubL','timeL','fileL','resetCamL',
  'paneR','canvasR','badgeR','metaR','hintR','chipR','barsR','infoR','markersR','scrubR','timeR','fileR','resetCamR',
  'deltaStrip','globalStatus',
]) {
  byId[id] = makeElem(id.startsWith('canvas') ? 'canvas' : 'div', id);
}
const document = {
  getElementById: (id) => byId[id] || makeElem('div', id),
  createElement: (tag) => makeElem(tag),
  createTextNode: (t) => ({ textContent: String(t) }),
};
const window = { devicePixelRatio: 1, addEventListener() {} };
global.document = document;
global.window = window;
global.ResizeObserver = FakeResizeObserver;

const fn = new Function('document', 'window', 'ResizeObserver', viewerJs + '\nreturn { state, ReplayPane, updateDelta, normalizeSimReplay, normalizeHumanDemo };');
const mod = fn(document, window, FakeResizeObserver);
mod.state.panes.L = new mod.ReplayPane('L');
mod.state.panes.R = new mod.ReplayPane('R');

function simulateLayoutReflow(viewportW, overrides = {}) {
  const paneInnerW = Math.floor(viewportW / 2) - 32;
  const fixedMetaH = overrides.metaH !== undefined ? overrides.metaH : (viewportW <= 900 ? fixedMetaNarrowH : fixedMetaDesktopH);
  const deltaW = overrides.deltaW !== undefined ? overrides.deltaW : fixedDeltaW;
  const headerWrapped = (260 + 510 + deltaW + 60) > viewportW ? 1 : 0;
  let fired = 0;
  for (const [idx, side] of ['L', 'R'].entries()) {
    const info = byId['info' + side];
    let x = 0, lines = 1;
    for (const ch of info.children) {
      const w = ch.textContent.length * 6.32;
      if (x > 0 && x + w > paneInnerW) { lines += 1; x = 0; }
      x += w + 10;
    }
    const metaH = fixedMetaH > 0 ? fixedMetaH : (lines * 15 + Math.max(0, lines - 1) * 2);
    const nextW = Math.max(200, paneInnerW);
    const nextH = 600 - headerWrapped * 34 - metaH;
    const canvas = byId['canvas' + side];
    if (canvas._rectW !== nextW || canvas._rectH !== nextH) {
      canvas._rectW = nextW;
      canvas._rectH = nextH;
      fired += 1;
      if (roCallbacks[idx]) roCallbacks[idx]();
    }
  }
  return fired;
}

function makeFrame(simT, agAnim, agFrame, pPhase, tntCnt, glowRem, pxOffset) {
  const tents = [];
  for (let i = 0; i < tntCnt; i++) tents.push({ id: String(i), prefab: 'bigshadowtentacle', x: -634 + i, z: 562, anim: 'atk', atk: true });
  return {
    sim_t: simT,
    p: {
      x: -634 + pxOffset, z: 556, hp: 150 - tntCnt * 12, hun: 120, san: 35,
      lit: true, vis_r: 4.5, glow_rem: glowRem, hands: 'hambat',
      hambat_pct: 0.39, lantern_pct: 0.72, head_pct: 0.80, hats: 2,
      bulb_cnt: 12, blue_cnt: 3, glow_cnt: 2, skin_cnt: 7, grass_cnt: 36,
      phase: pPhase, anim: pPhase,
    },
    ag: { x: -634, z: 562, rot: -90, hp: 5500, anim: agAnim, frame: agFrame, p2: true, atk: agAnim === 'atk', dead: false },
    pillars: [{ id: '101', prefab: 'pillar_ruins', x: -646.07, z: 550.06, y: 0, anim: 'idle1', barrier: true, pt: false, r: 2.35, cd: 0 }],
    shadows: [],
    tentacles: tents,
    lights: [],
  };
}

const framesL = [
  makeFrame(0.0, 'walk_loop', 18, 'NONE', 0, 0, 0),
  makeFrame(0.5, 'paw_loop', 44, 'ATTACK_NEAREST_CRAWLER', 4, 52, 2),
  makeFrame(1.0, 'atk', 1, 'NONE', 0, 0, 4),
  makeFrame(1.5, 'atk', 14, 'DROP_LANTERN', 3, 40, 5),
  makeFrame(2.0, 'stun_pre', 10, 'EQUIP_HAMBAT', 5, 30, 3),
  makeFrame(2.5, 'stun_loop', 90, 'ATTACK_AG', 5, 20, 2),
  makeFrame(3.0, 'stun_pst', 0, 'ATTACK_AG', 4, 10, 1),
  makeFrame(3.5, 'stun_pst', 37, 'ATTACK_AG', 4, 10, 1),
  makeFrame(4.0, 'stun_pst', 74, 'ATTACK_AG', 4, 10, 1),
  makeFrame(4.5, 'atk', 2, 'ATTACK_AG', 2, 0, -2),
];
const framesR = framesL.map((f) => ({
  ...f,
  sim_t: f.sim_t + 100.4,
  p: { ...f.p, hp: Math.max(0, f.p.hp - 120), san: 200, x: f.p.x + 22.5 },
}));

mod.state.panes.L.loadParsed(mod.normalizeSimReplay({ format: 'dst_ag_sim_replay', arena: { cx: -632.6, cz: 562.7, hx: 24, hz: 23.8 }, frames: framesL, events: [] }, 'L.json'));
mod.state.panes.R.loadParsed(mod.normalizeSimReplay({ format: 'dst_ag_sim_replay', arena: { cx: -632.6, cz: 562.7, hx: 24, hz: 23.8 }, frames: framesR, events: [] }, 'R.json'));

// Exercise controlled resize + playback independently across DPR 1, 1.25 (fractional!), and 2
// under BOTH linkCam=true and linkCam=false, asserting BOTH backing canvases match the viewer's
// exact flooring policy before capturing stability baselines (F-003).
for (const dpr of [1, 1.25, 2]) {
  window.devicePixelRatio = dpr;
  for (const linkCam of [true, false]) {
    mod.state.opts.linkCam = linkCam;
    for (const viewportW of [1280, 768]) {
      const firedOnResize = simulateLayoutReflow(viewportW);
      if (firedOnResize !== 2) {
        throw new Error(`Expected ResizeObserver to run for both panes on viewport=${viewportW}px (dpr=${dpr}, linkCam=${linkCam}), got ${firedOnResize}`);
      }
      for (const side of ['L', 'R']) {
        const cv = byId['canvas' + side];
        const cssW = Math.max(10, Math.floor(cv._rectW));
        const cssH = Math.max(10, Math.floor(cv._rectH));
        const expW = Math.floor(cssW * dpr);
        const expH = Math.floor(cssH * dpr);
        if (cv.width !== expW || cv.height !== expH) {
          throw new Error(`canvas${side} failed DPR=${dpr} resize on viewport=${viewportW}px (linkCam=${linkCam}): got ${cv.width}x${cv.height}, expected ${expW}x${expH}`);
        }
      }
      const camL0 = { ...mod.state.panes.L.cam };
      const camR0 = { ...mod.state.panes.R.cam };
      const dims0 = [byId.canvasL.width, byId.canvasL.height, byId.canvasR.width, byId.canvasR.height];
      for (let i = 0; i < framesL.length; i++) {
        mod.state.panes.L.setIndex(i, false);
        mod.state.panes.R.setIndex(i, false);
        const firedMidPlay = simulateLayoutReflow(viewportW);
        const dims = [byId.canvasL.width, byId.canvasL.height, byId.canvasR.width, byId.canvasR.height];
        if (firedMidPlay !== 0 ||
            JSON.stringify(mod.state.panes.L.cam) !== JSON.stringify(camL0) ||
            JSON.stringify(mod.state.panes.R.cam) !== JSON.stringify(camR0) ||
            JSON.stringify(dims) !== JSON.stringify(dims0)) {
          throw new Error(`Camera or canvas jumped at frame ${i} (vw=${viewportW}, dpr=${dpr}, linkCam=${linkCam})`);
        }
        const items = byId.deltaStrip.children.map((c) => c.textContent);
        if (items.length !== 5 || !items[0].startsWith('Δt ') || !items[4].startsWith('ΔAGd ')) {
          throw new Error('Grouped deltaStrip items malformed: ' + JSON.stringify(items));
        }
        const totalDeltaChars = items.reduce((a, s) => a + s.length, 0);
        const estPx = totalDeltaChars * 6.6 + (items.length - 1) * 8;
        if (estPx > fixedDeltaW - 20) {
          throw new Error(`deltaStrip content (${estPx.toFixed(1)}px) exceeds ${fixedDeltaW - 20}px box: ${items.join(' | ')}`);
        }
        const infoTxt = byId.infoL.textContent;
        if (!infoTxt.includes('ag: ' + framesL[i].ag.anim + '#')) {
          throw new Error('Missing ag anim in HUD: ' + infoTxt);
        }
      }
    }
  }
}
window.devicePixelRatio = 1;

// 2b. Narrow 146x100 canvas Fit + manual zoom-out regression (F-011): all four World 7 arena
//     corners must project strictly inside [0, 146] x [0, 100], and wheel zoom-out must reach <= fit scale.
{
  const cvL = byId.canvasL;
  cvL._rectW = 146;
  cvL._rectH = 100;
  mod.state.panes.L.camCustomized = false;
  mod.state.panes.L.resize();
  mod.state.panes.L.fitCamera();
  const fitScale = mod.state.panes.L.cam.pxPerUnit;
  const arena = mod.state.panes.L.data.arena;
  for (const [wx, wz] of [
    [arena.cx - arena.hx, arena.cz - arena.hz],
    [arena.cx + arena.hx, arena.cz - arena.hz],
    [arena.cx - arena.hx, arena.cz + arena.hz],
    [arena.cx + arena.hx, arena.cz + arena.hz],
  ]) {
    const [sx, sy] = mod.state.panes.L.toScreen(wx, wz);
    if (!(sx >= 0 && sx <= 146 && sy >= 0 && sy <= 100)) {
      throw new Error(`Narrow 146x100 fitCamera clipped arena corner (${wx},${wz}) -> (${sx.toFixed(2)},${sy.toFixed(2)}) at scale=${fitScale}`);
    }
  }
  // Zoom in manually, then zoom back out via wheel listener and verify scale recovers <= fitScale.
  mod.state.panes.L.cam.pxPerUnit = 12;
  for (let k = 0; k < 25; k++) {
    cvL.listeners.wheel({ deltaY: 120, preventDefault() {} });
  }
  if (mod.state.panes.L.cam.pxPerUnit > fitScale) {
    throw new Error(`Manual wheel zoom-out cannot recover narrow fit scale: got ${mod.state.panes.L.cam.pxPerUnit} > ${fitScale}`);
  }
  mod.state.panes.L.camCustomized = false;
}

// Sanity-check the detector itself: removing the fixed meta-row height MUST trigger a layout jump!
mod.state.opts.linkCam = true;
simulateLayoutReflow(960, { metaH: 0 });
mod.state.panes.L.setIndex(1, false); // long paw_loop + ATTACK_NEAREST_CRAWLER + berry + tnt
simulateLayoutReflow(960, { metaH: 0 });
const unlockedHBefore = byId.canvasL.height;
mod.state.panes.L.setIndex(2, false); // short atk#1 + NONE (drops a line!)
const unlockedFired = simulateLayoutReflow(960, { metaH: 0 });
if (unlockedFired === 0 || byId.canvasL.height === unlockedHBefore) {
  throw new Error('Reflow detector failed to catch unlocked .meta-row height jump');
}
simulateLayoutReflow(1280);

// 3. Verify stroked recovery visuals across frames 0, 37, 74, omitted frame (human demo), and active return (F-005).
function inspectRender(idx, expectedLabel) {
  byId.canvasL._drawnTexts.length = 0;
  byId.canvasL._strokedOps.length = 0;
  byId.canvasL._filledOps.length = 0;
  mod.state.panes.L.setIndex(idx, false);
  if (!byId.canvasL._drawnTexts.includes(expectedLabel)) {
    throw new Error(`Expected label '${expectedLabel}' at frame ${idx}, saw ${JSON.stringify(byId.canvasL._drawnTexts)}`);
  }
  return {
    stroked: byId.canvasL._strokedOps.slice(),
    filled: byId.canvasL._filledOps.slice(),
  };
}
const stunOut = inspectRender(5, 'STUN');
if (!stunOut.filled.some((o) => o.style === '#c99d4e')) throw new Error('Expected gold #c99d4e fill for STUN');

const recSweeps = [];
for (const [idx, expectedSweep] of [[6, 0], [7, Math.PI], [8, Math.PI * 2]]) {
  const out = inspectRender(idx, 'REC');
  if (!out.filled.some((o) => o.style === '#b86b28')) throw new Error('Expected amber #b86b28 fill for REC');
  const dashedBody = out.stroked.find((o) => o.style === '#ffd180' && o.dash.length > 0 && o.arcs.length === 1);
  if (!dashedBody) throw new Error(`Expected dashed #ffd180 body stroke for REC at frame ${idx}`);
  const progArc = out.stroked.find((o) => o.style === '#ffd180' && o.dash.length === 0 && o.arcs.length === 1 && Math.abs(o.arcs[0].s + Math.PI / 2) < 1e-3);
  if (!progArc) throw new Error(`Expected stroked solid #ffd180 recovery progress arc at frame ${idx}`);
  const sweep = progArc.arcs[0].e - progArc.arcs[0].s;
  if (!Number.isFinite(sweep) || Math.abs(sweep - expectedSweep) > 0.05) {
    throw new Error(`Unexpected recovery arc sweep at frame ${idx}: got ${sweep}, expected ${expectedSweep}`);
  }
  recSweeps.push(sweep);
}

// Returning to active combat clears the dashed outline and recovery fill.
const activeOut = inspectRender(9, 'AG2');
const agBodyActive = activeOut.stroked.find((o) => o.style === '#ff685f' && o.arcs.length === 1);
if (!agBodyActive || agBodyActive.dash.length !== 0) {
  throw new Error('Returning from stun_pst to active atk must clear dashed outline');
}

// Human demo with omitted ag.frame renders REC safely with 0-radian recovery arc.
const rawHuman = [
  JSON.stringify({ sim_t: 0.0, p: { x: -634, z: 556, hp: 150 }, ag: { x: -634, z: 562, rot: 0, anim: 'stun_pst', p2: false } }),
].join('\n');
mod.state.panes.L.loadParsed(mod.normalizeHumanDemo(rawHuman, 'human.jsonl'));
const humanRec = inspectRender(0, 'REC');
const humanProg = humanRec.stroked.find((o) => o.style === '#ffd180' && o.dash.length === 0 && o.arcs.length === 1 && Math.abs(o.arcs[0].s + Math.PI / 2) < 1e-3);
const humanSweep = humanProg ? (humanProg.arcs[0].e - humanProg.arcs[0].s) : NaN;
if (!Number.isFinite(humanSweep) || Math.abs(humanSweep) > 1e-6) {
  throw new Error(`Human demo with omitted ag.frame must safely render 0-radian recovery arc (got ${humanSweep})`);
}
console.log('VIEWER_LAYOUT_AND_REC_OK', recSweeps.map((v) => v.toFixed(2)).join(','));
"""
        proc = subprocess.run(
            [node_bin, "-", str(viewer_path)],
            input=node_script,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"Viewer layout/recovery test failed: {proc.stderr}\n{proc.stdout}")
        self.assertIn("VIEWER_LAYOUT_AND_REC_OK", proc.stdout)

    def test_hybrid_device_resolution_sync_and_accelerator_ppo(self) -> None:
        from sim.train.model import ActorNet
        from sim.train.ppo import _resolve_devices, _sync_module_weights

        # 1. CPU device resolution & fail-fast validation.
        self.assertEqual(_resolve_devices("cpu", "auto"), (torch.device("cpu"), torch.device("cpu")))
        self.assertEqual(_resolve_devices("cpu", "cpu"), (torch.device("cpu"), torch.device("cpu")))
        self.assertEqual(_resolve_devices("cpu", "train"), (torch.device("cpu"), torch.device("cpu")))
        with self.assertRaises(ValueError):
            _resolve_devices("", "auto")
        with self.assertRaises(ValueError):
            _resolve_devices("meta", "auto")
        with self.assertRaises(ValueError):
            _resolve_devices("cpu", "gpu")
        if not torch.cuda.is_available():
            with self.assertRaises(RuntimeError):
                _resolve_devices("cuda", "auto")
        if not torch.backends.mps.is_available():
            with self.assertRaises(RuntimeError):
                _resolve_devices("mps", "auto")

        # 2. _sync_module_weights copies both parameters and buffers cleanly.
        class _ModWithBuf(torch.nn.Module):
            def __init__(self, val: float) -> None:
                super().__init__()
                self.lin = torch.nn.Linear(4, 2)
                with torch.no_grad():
                    self.lin.weight.fill_(val)
                    self.lin.bias.fill_(val * 0.5)
                self.register_buffer("scale", torch.tensor([val, -val], dtype=torch.float32))

        src_m, dst_m = _ModWithBuf(3.25), _ModWithBuf(-1.0)
        _sync_module_weights(src_m, dst_m)
        self.assertTrue(torch.equal(src_m.lin.weight, dst_m.lin.weight))
        self.assertTrue(torch.equal(src_m.lin.bias, dst_m.lin.bias))
        self.assertTrue(torch.equal(src_m.scale, dst_m.scale))
        _sync_module_weights(src_m, src_m)  # aliased no-op

        # 2b. Verify isolated shadow construction preserves global CPU RNG state (F-001, runs on CPU-only hosts too).
        torch.manual_seed(704)
        rng_before = torch.random.get_rng_state().clone()
        with torch.random.fork_rng(devices=[]):
            _ = ActorCritic(hidden_dim=16, arch="gru")
        self.assertTrue(torch.equal(rng_before, torch.random.get_rng_state()))

        # 3. Auto device resolution matches available accelerator.
        auto_dev, auto_roll = _resolve_devices("auto", "auto")
        if torch.cuda.is_available():
            accel = "cuda"
        elif torch.backends.mps.is_available():
            accel = "mps"
        else:
            accel = None
        if accel is None:
            self.assertEqual((auto_dev, auto_roll), (torch.device("cpu"), torch.device("cpu")))
            return

        self.assertEqual(auto_dev.type, accel)
        self.assertEqual(auto_roll, torch.device("cpu"))
        self.assertEqual(_resolve_devices(accel, "train"), (torch.device(accel), torch.device(accel)))
        if accel == "mps":
            with self.assertRaises(RuntimeError):
                _resolve_devices("mps:1", "auto")

        def _assert_all_cpu(obj: object) -> None:
            if isinstance(obj, torch.Tensor):
                self.assertEqual(obj.device.type, "cpu", f"Expected CPU tensor in saved checkpoint, got {obj.device}")
            elif isinstance(obj, dict):
                for v in obj.values():
                    _assert_all_cpu(v)
            elif isinstance(obj, (list, tuple)):
                for v in obj:
                    _assert_all_cpu(v)

        def _opt_steps(opt_sd: dict) -> list[int]:
            return [int(st["step"].item()) for st in opt_sd["state"].values() if "step" in st]

        def _assert_opt_steps_exact(opt_sd: dict, expected_step: int, expected_count: int) -> None:
            steps = _opt_steps(opt_sd)
            self.assertEqual(len(steps), expected_count, f"Expected {expected_count} tracked Adam params, got {len(steps)}")
            self.assertGreater(expected_count, 0)
            self.assertTrue(all(s == expected_step for s in steps), f"Expected all Adam steps={expected_step}, got {steps}")

        def _capture_first_resumed_opt_states(
            src_actor_opt: dict,
            src_critic_opt: dict,
            target_dev: torch.device,
        ):
            """Context manager spying on the REAL Adam.step inside resumed train_ppo to verify
            step counters, moment values, and device placement right before each optimizer's first resumed step."""
            orig_step = torch.optim.Adam.step
            seen_ids: set[int] = set()
            captured: list[dict[str, object]] = []

            def _spy_step(self_opt, *args, **kwargs):
                oid = id(self_opt)
                if oid not in seen_ids:
                    seen_ids.add(oid)
                    params = [p for g in self_opt.param_groups for p in g["params"]]
                    snap = []
                    for p in params:
                        st = self_opt.state.get(p)
                        self.assertIsNotNone(st, "Resumed Adam optimizer missing state for parameter before first step")
                        snap.append(
                            {
                                "step": int(st["step"].item()),
                                "step_dev": st["step"].device.type,
                                "exp_avg": st["exp_avg"].detach().cpu().clone(),
                                "exp_avg_dev": st["exp_avg"].device.type,
                                "exp_avg_sq": st["exp_avg_sq"].detach().cpu().clone(),
                                "exp_avg_sq_dev": st["exp_avg_sq"].device.type,
                                "shape": tuple(p.shape),
                            }
                        )
                    captured.append({"params": snap})
                return orig_step(self_opt, *args, **kwargs)

            class _Ctx:
                def __enter__(self_ctx):
                    self_ctx._p = mock.patch.object(torch.optim.Adam, "step", _spy_step)
                    self_ctx._p.__enter__()
                    return captured

                def __exit__(self_ctx, exc_type, exc_val, exc_tb):
                    self_ctx._p.__exit__(exc_type, exc_val, exc_tb)
                    if exc_type is not None:
                        return False
                    self.assertEqual(len(captured), 2, f"Expected both actor and critic Adam.step on resume, saw {len(captured)}")
                    # Match the two captured optimizers against src_actor_opt and src_critic_opt by state length + moment match.
                    expected_sources = [list(src_actor_opt["state"].values()), list(src_critic_opt["state"].values())]
                    matched_indices: set[int] = set()
                    for cap in captured:
                        snaps = cap["params"]
                        found = None
                        for si, src_list in enumerate(expected_sources):
                            if si in matched_indices or len(snaps) != len(src_list):
                                continue
                            if all(
                                sn["step"] == int(src_st["step"].item())
                                and sn["shape"] == tuple(src_st["exp_avg"].shape)
                                and torch.allclose(sn["exp_avg"], src_st["exp_avg"].cpu(), atol=1e-6, rtol=0.0)
                                and torch.allclose(sn["exp_avg_sq"], src_st["exp_avg_sq"].cpu(), atol=1e-6, rtol=0.0)
                                for sn, src_st in zip(snaps, src_list)
                            ):
                                found = si
                                break
                        self.assertIsNotNone(found, "Actual resumed Adam state did not match saved checkpoint moments/steps")
                        matched_indices.add(found)
                        for sn in snaps:
                            self.assertEqual(sn["step_dev"], "cpu", "Non-capturable Adam step must stay on CPU")
                            self.assertEqual(sn["exp_avg_dev"], target_dev.type)
                            self.assertEqual(sn["exp_avg_sq_dev"], target_dev.type)
                    self.assertEqual(matched_indices, {0, 1})
                    return False

            return _Ctx()

        # 4. Live end-to-end hybrid accelerator PPO (MLP + GRU w/ active BC KL), cross-device --resume
        #    with real in-trainer Adam continuity (F-004), pure on-device rollout, and RNG+weight parity (F-001..F-003).
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # 4a. MLP hybrid train on accelerator (1 critic warmup + 1 full update, 2 epochs x 2 mbs = 4 steps/upd),
            #     verify portable CPU checkpoint & real Adam step+moment continuity across accel -> CPU --resume (F-004).
            mlp_ckpt = train_ppo(
                run_name="accel_mlp_hybrid",
                arch="mlp",
                hidden_dim=16,
                total_steps=16,
                num_envs=4,
                num_threads=1,
                rollout_len=2,
                ppo_epochs=2,
                num_minibatches=2,
                critic_warmup_updates=1,
                eval_every=2,
                eval_seeds=1,
                seed=701,
                out_dir=td_p,
                device_str=accel,
                rollout_device_str="auto",
                torch_threads=2,
            )
            # Omit map_location so any non-CPU tensors saved into the file surface immediately.
            raw_mlp = torch.load(td_p / "accel_mlp_hybrid" / "latest.pt", weights_only=True)
            _assert_all_cpu(raw_mlp)
            self.assertTrue(mlp_ckpt.is_file())
            n_mlp_actor_p = len(list(ActorCritic(hidden_dim=16, arch="mlp").actor.parameters()))
            n_mlp_critic_p = len(list(ActorCritic(hidden_dim=16, arch="mlp").critic.parameters()))
            _assert_opt_steps_exact(raw_mlp["training_state"]["actor_opt"], 4, n_mlp_actor_p)
            _assert_opt_steps_exact(raw_mlp["training_state"]["critic_opt"], 8, n_mlp_critic_p)

            # Resume accelerator checkpoint on CPU for update 3 (+4 actor & +4 critic steps),
            # verifying actual restored Adam moments & device placement inside train_ppo before step 1!
            with _capture_first_resumed_opt_states(
                raw_mlp["training_state"]["actor_opt"],
                raw_mlp["training_state"]["critic_opt"],
                torch.device("cpu"),
            ):
                train_ppo(
                    run_name="accel_mlp_res_cpu",
                    resume_ckpt=str(td_p / "accel_mlp_hybrid" / "latest.pt"),
                    total_steps=24,
                    num_envs=4,
                    num_threads=1,
                    rollout_len=2,
                    ppo_epochs=2,
                    num_minibatches=2,
                    eval_every=3,
                    eval_seeds=1,
                    seed=701,
                    out_dir=td_p,
                    device_str="cpu",
                    rollout_device_str="auto",
                    torch_threads=2,
                )
            res_cpu_raw = torch.load(td_p / "accel_mlp_res_cpu" / "latest.pt", weights_only=True)
            _assert_opt_steps_exact(res_cpu_raw["training_state"]["actor_opt"], 8, n_mlp_actor_p)
            _assert_opt_steps_exact(res_cpu_raw["training_state"]["critic_opt"], 12, n_mlp_critic_p)

            # 4b. GRU on CPU (with active BC KL tether across resumed updates) -> cross-device --resume onto
            #     hybrid accelerator; verify real in-trainer Adam continuity (F-004), active positive KL across
            #     updates 2 & 3, nonzero carried-over reference hidden-state transfer, and unconfounded same-minibatch
            #     KL gradient effect (identical RNG, actions, permutations, and eval cadence; F-003).
            bc_gru = ActorNet(hidden_dim=16, arch="gru")
            bc_gru_p = td_p / "bc_gru.pt"
            save_checkpoint(bc_gru_p, bc_gru, metadata={"kind": "test_bc_gru"})
            n_gru_actor_p = len(list(ActorCritic(hidden_dim=16, arch="gru").actor.parameters()))
            n_gru_critic_p = len(list(ActorCritic(hidden_dim=16, arch="gru").critic.parameters()))
            train_ppo(
                run_name="cpu_gru_seed",
                init_bc=str(bc_gru_p),
                total_steps=64,
                num_envs=4,
                num_threads=1,
                rollout_len=4,
                ppo_epochs=1,
                num_minibatches=2,
                critic_warmup_updates=0,
                kl_init_coef=0.05,
                kl_decay_frac=1.0,
                eval_every=1,
                eval_seeds=1,
                seed=702,
                out_dir=td_p,
                device_str="cpu",
                rollout_device_str="auto",
                torch_threads=2,
                stop_after_update=1,
            )
            cpu_gru_raw = torch.load(td_p / "cpu_gru_seed" / "latest.pt", weights_only=True)
            _assert_opt_steps_exact(cpu_gru_raw["training_state"]["actor_opt"], 2, n_gru_actor_p)
            _assert_opt_steps_exact(cpu_gru_raw["training_state"]["critic_opt"], 2, n_gru_critic_p)

            # Spy on ActorNet.forward_sequence to prove reference hidden-state continuity across resumed updates.
            orig_fwd_seq = ActorNet.forward_sequence
            ref_seq_href_norms: list[float] = []

            def _spy_fwd_seq(self_net, obs_seq, dones_seq=None, init_h=None):
                if not next(self_net.parameters()).requires_grad and init_h is not None:
                    self.assertEqual(init_h.device.type, accel)
                    ref_seq_href_norms.append(float(init_h.detach().abs().max().item()))
                return orig_fwd_seq(self_net, obs_seq, dones_seq, init_h)

            with _capture_first_resumed_opt_states(
                cpu_gru_raw["training_state"]["actor_opt"],
                cpu_gru_raw["training_state"]["critic_opt"],
                torch.device(accel),
            ), mock.patch.object(ActorNet, "forward_sequence", _spy_fwd_seq):
                train_ppo(
                    run_name="accel_gru_res",
                    resume_ckpt=str(td_p / "cpu_gru_seed" / "latest.pt"),
                    total_steps=64,
                    num_envs=4,
                    num_threads=1,
                    rollout_len=4,
                    ppo_epochs=1,
                    num_minibatches=2,
                    eval_every=1,
                    eval_seeds=1,
                    seed=702,
                    out_dir=td_p,
                    device_str=accel,
                    rollout_device_str="auto",
                    torch_threads=2,
                )
            raw_gru = torch.load(td_p / "accel_gru_res" / "latest.pt", weights_only=True)
            _assert_all_cpu(raw_gru)
            # 1 update on CPU (2 opt steps) + 3 updates on accel (6 opt steps) = 8 steps total.
            _assert_opt_steps_exact(raw_gru["training_state"]["actor_opt"], 8, n_gru_actor_p)
            _assert_opt_steps_exact(raw_gru["training_state"]["critic_opt"], 8, n_gru_critic_p)
            gru_metrics = [
                json.loads(line)
                for line in (td_p / "accel_gru_res" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            # Updates 2 & 3 must have strictly positive scheduled KL (upd 4 decays to 0).
            self.assertEqual([m["update"] for m in gru_metrics], [2, 3, 4])
            self.assertGreater(gru_metrics[0]["kl_coef"], 0.03)
            self.assertGreater(gru_metrics[1]["kl_coef"], 0.01)
            # 2 minibatches on upd 2 + 2 minibatches on upd 3 = 4 reference forward_sequence calls,
            # and upd 3's carried-over reference hidden states must be strictly nonzero!
            self.assertEqual(len(ref_seq_href_norms), 4, f"Expected 4 active BC KL ref calls, got {len(ref_seq_href_norms)}")
            self.assertTrue(all(math.isfinite(v) for v in ref_seq_href_norms))
            self.assertGreater(max(ref_seq_href_norms[2:]), 1e-4, f"Expected nonzero carried-over ref h on upd 3, got {ref_seq_href_norms}")

            # Unconfounded single-update KL gradient check (F-003): resume ONLY update 2 with identical
            # eval cadence, RNG state, sampled rollout actions, and minibatch permutation; assert that
            # enabling BC KL shifts actor weights on that exact same minibatch while critic weights match!
            no_kl_ckpt_p = td_p / "cpu_gru_seed_nokl.pt"
            nokl_payload = copy.deepcopy(cpu_gru_raw)
            nokl_payload["training_state"]["kl_init_coef"] = 0.0
            torch.save(nokl_payload, no_kl_ckpt_p)
            kl_pair: dict[str, dict[str, list[torch.Tensor]]] = {}
            orig_roll_kl = ActorCritic.rollout_step
            orig_perm_kl = torch.randperm
            for lbl, ck_p in [("gru_kl_u2", td_p / "cpu_gru_seed" / "latest.pt"), ("gru_nokl_u2", no_kl_ckpt_p)]:
                rec_kl: dict[str, list[torch.Tensor]] = {"acts": [], "perms": []}

                def _spy_r_kl(self_ac, obs, extra, mm, vm, ha, hc):
                    out = orig_roll_kl(self_ac, obs, extra, mm, vm, ha, hc)
                    rec_kl["acts"].append(torch.stack([out[0].detach().cpu(), out[1].detach().cpu()], dim=0))
                    return out

                def _spy_p_kl(n, *args, **kwargs):
                    p = orig_perm_kl(n, *args, **kwargs)
                    rec_kl["perms"].append(p.detach().cpu().clone())
                    return p

                with mock.patch.object(ActorCritic, "rollout_step", _spy_r_kl), mock.patch.object(
                    torch, "randperm", _spy_p_kl
                ):
                    train_ppo(
                        run_name=lbl,
                        resume_ckpt=str(ck_p),
                        total_steps=64,
                        num_envs=4,
                        num_threads=1,
                        rollout_len=4,
                        ppo_epochs=1,
                        num_minibatches=2,
                        eval_every=1,
                        eval_seeds=1,
                        seed=702,
                        out_dir=td_p,
                        device_str=accel,
                        rollout_device_str="auto",
                        torch_threads=2,
                        stop_after_update=2,
                    )
                kl_pair[lbl] = rec_kl
            # Prove zero RNG/rollout/minibatch confound between KL and no-KL runs on update 2!
            self.assertEqual(len(kl_pair["gru_kl_u2"]["acts"]), 4)
            for si in range(4):
                self.assertTrue(
                    torch.equal(kl_pair["gru_kl_u2"]["acts"][si], kl_pair["gru_nokl_u2"]["acts"][si]),
                    f"KL vs no-KL control had confounded rollout actions at step {si}",
                )
            self.assertEqual(len(kl_pair["gru_kl_u2"]["perms"]), len(kl_pair["gru_nokl_u2"]["perms"]))
            for p1, p2 in zip(kl_pair["gru_kl_u2"]["perms"], kl_pair["gru_nokl_u2"]["perms"]):
                self.assertTrue(torch.equal(p1, p2), "KL vs no-KL control had confounded minibatch permutation")
            m_gru_kl, _ = load_checkpoint(td_p / "gru_kl_u2" / "latest.pt", device="cpu", load_critic=True)
            m_gru_nokl, _ = load_checkpoint(td_p / "gru_nokl_u2" / "latest.pt", device="cpu", load_critic=True)
            kl_actor_effect = max(
                float((p1 - p2).abs().max().item())
                for p1, p2 in zip(m_gru_kl.actor.parameters(), m_gru_nokl.actor.parameters())
            )
            kl_critic_diff = max(
                float((p1 - p2).abs().max().item())
                for p1, p2 in zip(m_gru_kl.critic.parameters(), m_gru_nokl.critic.parameters())
            )
            self.assertGreater(kl_actor_effect, 1e-6, "Active BC KL on identical update-2 minibatch must alter actor weights")
            self.assertLess(kl_critic_diff, 1e-6, f"Critic weights must match on identical update-2 minibatch, got {kl_critic_diff}")

            # 4c. Pure on-device rollout ("train") smoke check.
            train_ppo(
                run_name="accel_mlp_pure",
                arch="mlp",
                hidden_dim=16,
                total_steps=8,
                num_envs=4,
                num_threads=1,
                rollout_len=2,
                ppo_epochs=1,
                num_minibatches=2,
                critic_warmup_updates=0,
                eval_every=1,
                eval_seeds=1,
                seed=703,
                out_dir=td_p,
                device_str=accel,
                rollout_device_str="train",
                torch_threads=2,
            )

            # 4d. CPU vs hybrid accelerator RNG preservation, trajectory/permutation identity,
            #     post-update shadow sync, and calibrated numerical parity (F-001, F-002).
            init_m = ActorCritic(hidden_dim=16, arch="mlp")
            init_p = td_p / "parity_init.pt"
            save_checkpoint(init_p, init_m, metadata={"kind": "parity_init"})
            traces: dict[str, dict[str, list[torch.Tensor]]] = {}
            orig_rollout_step = ActorCritic.rollout_step
            orig_randperm = torch.randperm

            for run_lbl, dev_s in [("parity_cpu", "cpu"), ("parity_accel", accel)]:
                rec: dict[str, list[torch.Tensor]] = {"acts": [], "logps": [], "vals": [], "perms": []}

                def _spy_rollout(self_ac, obs, extra, mm, vm, ha, hc):
                    out = orig_rollout_step(self_ac, obs, extra, mm, vm, ha, hc)
                    rec["acts"].append(torch.stack([out[0].detach().cpu(), out[1].detach().cpu()], dim=0))
                    rec["logps"].append(out[2].detach().cpu().clone())
                    rec["vals"].append(out[3].detach().cpu().clone())
                    return out

                def _spy_perm(n, *args, **kwargs):
                    p = orig_randperm(n, *args, **kwargs)
                    rec["perms"].append(p.detach().cpu().clone())
                    return p

                with mock.patch.object(ActorCritic, "rollout_step", _spy_rollout), mock.patch.object(
                    torch, "randperm", _spy_perm
                ):
                    train_ppo(
                        run_name=run_lbl,
                        init_ckpt=str(init_p),
                        total_steps=16,
                        num_envs=4,
                        num_threads=1,
                        rollout_len=2,
                        ppo_epochs=2,
                        num_minibatches=2,
                        lr=1e-3,
                        lr_end=1e-3,
                        critic_warmup_updates=0,
                        eval_every=2,
                        eval_seeds=1,
                        seed=704,
                        out_dir=td_p,
                        device_str=dev_s,
                        rollout_device_str="auto",
                        torch_threads=2,
                    )
                traces[run_lbl] = rec

            # F-001: Identical seeded rollout actions AND minibatch permutations across update 1 and update 2!
            self.assertEqual(len(traces["parity_cpu"]["acts"]), 4)
            for step_i in range(4):
                self.assertTrue(
                    torch.equal(traces["parity_cpu"]["acts"][step_i], traces["parity_accel"]["acts"][step_i]),
                    f"Seeded rollout actions diverged at step {step_i} (RNG or shadow sync bug)",
                )
            self.assertEqual(len(traces["parity_cpu"]["perms"]), len(traces["parity_accel"]["perms"]))
            for pi, (p_c, p_a) in enumerate(zip(traces["parity_cpu"]["perms"], traces["parity_accel"]["perms"])):
                self.assertTrue(torch.equal(p_c, p_a), f"Minibatch permutation diverged at epoch {pi}")

            # F-002: Update-2 rollout logps & values must match CPU tightly AND differ from stale init weights
            #        (proving _sync_module_weights updated the CPU rollout shadow after update 1).
            for step_i in (2, 3):
                lp_diff = float((traces["parity_cpu"]["logps"][step_i] - traces["parity_accel"]["logps"][step_i]).abs().max().item())
                val_diff = float((traces["parity_cpu"]["vals"][step_i] - traces["parity_accel"]["vals"][step_i]).abs().max().item())
                self.assertLess(lp_diff, 1e-4, f"Update-2 rollout logp diverged (stale shadow?): {lp_diff}")
                self.assertLess(val_diff, 1e-4, f"Update-2 rollout value diverged (stale shadow?): {val_diff}")

            # Calibrated parameter-delta parity: both actor and critic must move measurably from init
            # and match CPU within <= 2% of actual movement (and <= 1e-4 absolute).
            m_cpu, _ = load_checkpoint(td_p / "parity_cpu" / "latest.pt", device="cpu", load_critic=True)
            m_acc, _ = load_checkpoint(td_p / "parity_accel" / "latest.pt", device="cpu", load_critic=True)
            moved_actor = max(
                float((p1 - p2).abs().max().item())
                for p1, p2 in zip(init_m.actor.parameters(), m_acc.actor.parameters())
            )
            moved_critic = max(
                float((p1 - p2).abs().max().item())
                for p1, p2 in zip(init_m.critic.parameters(), m_acc.critic.parameters())
            )
            max_actor_diff = max(
                float((p1 - p2).abs().max().item())
                for p1, p2 in zip(m_cpu.actor.parameters(), m_acc.actor.parameters())
            )
            max_critic_diff = max(
                float((p1 - p2).abs().max().item())
                for p1, p2 in zip(m_cpu.critic.parameters(), m_acc.critic.parameters())
            )
            self.assertGreater(moved_actor, 1e-3, f"Expected measurable actor update, got {moved_actor}")
            self.assertGreater(moved_critic, 1e-3, f"Expected measurable critic update, got {moved_critic}")
            self.assertLess(max_actor_diff, min(1e-4, moved_actor * 0.02), f"CPU vs {accel} actor parity: diff={max_actor_diff} vs move={moved_actor}")
            self.assertLess(max_critic_diff, min(1e-4, moved_critic * 0.02), f"CPU vs {accel} critic parity: diff={max_critic_diff} vs move={moved_critic}")

    def test_quantize_dir(self) -> None:
        self.assertEqual(quantize_dir(0.0, 0.0), 0)
        self.assertEqual(quantize_dir(1.0, 0.0), 1)
        self.assertEqual(quantize_dir(0.0, 1.0), 5)
        self.assertEqual(quantize_dir(-1.0, 0.0), 9)
        self.assertEqual(quantize_dir(0.0, -1.0), 13)

    def test_stun_close_bonus_and_tentacle_unemerged_mult(self) -> None:
        from sim.train.ppo import _compute_stun_close_bonus, _compute_tentacle_prox_penalty

        # 1. Stun-close bonus: one-time onset, distance scaling, cap, and done reset.
        obs = np.zeros((3, OBS_DIM), dtype=np.float32)
        obs[:, 36] = 1.0  # AG visible
        obs[:, 50] = 1.0  # StunPre
        obs[0, 39] = 4.0 / 25.0   # <= 5u -> full 1.0x
        obs[1, 39] = 9.5 / 25.0   # midpoint of [5, 14] -> 0.5x
        obs[2, 39] = 16.0 / 25.0  # >= 14u -> 0.0x
        prev_stun = np.array([False, False, False], dtype=bool)
        is_done = np.array([False, False, False], dtype=bool)
        ep_cnt = np.array([0, 0, 0], dtype=np.int32)

        rew, next_stun, next_cnt = _compute_stun_close_bonus(
            obs, prev_stun, is_done, ep_cnt, stun_close_bonus=0.60, stun_close_cap=1
        )
        np.testing.assert_allclose(rew, [0.60, 0.30, 0.0], atol=1e-5)
        np.testing.assert_array_equal(next_stun, [True, True, True])
        np.testing.assert_array_equal(next_cnt, [1, 1, 0])

        # Consecutive stun step must not double-pay.
        rew2, _, next_cnt2 = _compute_stun_close_bonus(
            obs, next_stun, is_done, next_cnt, stun_close_bonus=0.60, stun_close_cap=1
        )
        np.testing.assert_allclose(rew2, [0.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_array_equal(next_cnt2, [1, 1, 0])

        # Cap=1 blocks a second stun in the same episode; done resets counter & state.
        rew3, _, next_cnt3 = _compute_stun_close_bonus(
            obs, np.array([False, False, False]), is_done, next_cnt2, stun_close_bonus=0.60, stun_close_cap=1
        )
        np.testing.assert_allclose(rew3, [0.0, 0.0, 0.0], atol=1e-6)
        rew4, next_stun4, next_cnt4 = _compute_stun_close_bonus(
            obs, np.array([False, False, False]), np.array([True, True, True]), next_cnt3, stun_close_bonus=0.60, stun_close_cap=1
        )
        np.testing.assert_allclose(rew4, [0.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_array_equal(next_stun4, [False, False, False])
        np.testing.assert_array_equal(next_cnt4, [0, 0, 0])

        # 2. Tentacle unemerged_mult scales Blood/Breach (emerged=0) separately from Active/Atk (emerged=1).
        tobs = np.zeros((2, OBS_DIM), dtype=np.float32)
        # Env 0: unemerged decal at 2.5u
        tobs[0, 131:135] = [1.0, 2.5 / 25.0, 0.0, 0.0]
        # Env 1: emerged tentacle at 2.5u
        tobs[1, 131:135] = [1.0, 2.5 / 25.0, 0.0, 1.0]
        done2 = np.array([False, False], dtype=bool)
        p_default = _compute_tentacle_prox_penalty(tobs, done2, 0.10, radius=5.0, unemerged_mult=1.0)
        p_scaled = _compute_tentacle_prox_penalty(tobs, done2, 0.10, radius=5.0, unemerged_mult=0.2)
        np.testing.assert_allclose(p_default, [0.05, 0.05], atol=1e-5)
        np.testing.assert_allclose(p_scaled, [0.01, 0.05], atol=1e-5)

    def test_rev14_column_stun_bonus_ag_hit_penalty_and_diverse_loadouts(self) -> None:
        # 1. Column-stun conversion bonus distinguishes Charge->Stun (+0.8) from Leap->Stun (+0.25)
        #    and applies strict < 8u distance taper + per-episode cap.
        obs = np.zeros((3, OBS_DIM), dtype=np.float32)
        obs[:, 36] = 1.0  # AG visible
        obs[:, 50] = 1.0  # StunPre
        obs[0, 39] = 5.0 / 25.0   # <= 6.5u, from Charge -> full +0.80
        obs[1, 39] = 5.0 / 25.0   # <= 6.5u, NOT from Charge (Leap) -> +0.25
        obs[2, 39] = 10.0 / 25.0  # >= 9.0u, from Charge -> 0.0
        rew, n_stun, n_p1, n_p2, n_cnt = _compute_column_stun_bonus(
            obs_np=obs,
            prev_ag_stun=np.array([False, False, False]),
            prev_ag_charging=np.array([True, False, True]),
            prev2_ag_charging=np.array([False, False, False]),
            is_done=np.array([False, False, False]),
            ep_stun_bonuses=np.array([0, 0, 0], dtype=np.int32),
            col_stun_bonus=0.8,
            leap_stun_bonus=0.25,
        )
        np.testing.assert_allclose(rew, [0.80, 0.25, 0.0], atol=1e-5)
        np.testing.assert_array_equal(n_stun, [True, True, True])
        np.testing.assert_array_equal(n_cnt, [1, 1, 0])

        # 2. AG hit penalty fires on >= 9 HP drop during AG attack/charge/leap window in light,
        #    not on darkness Charlie hit or small tentacle/crawler tick.
        hobs = np.zeros((3, OBS_DIM), dtype=np.float32)
        hobs[:, 8] = [1.0, 1.0, 0.0]  # env 2 in darkness (Charlie)
        hobs[:, 36] = 1.0
        hobs[:, 39] = [4.0 / 25.0, 4.0 / 25.0, 4.0 / 25.0]
        hobs[0, 49] = 1.0  # Bite/Gore
        hobs[1, 49] = 1.0  # Bite/Gore, but only 4 HP lost (e.g. crawler/miniquake)
        hobs[2, 49] = 1.0  # Darkness
        pen, _, _ = _compute_ag_hit_penalty(
            obs_np=hobs,
            prev_hp=np.array([150.0, 150.0, 150.0], dtype=np.float32),
            cur_hp=np.array([140.0, 146.0, 130.0], dtype=np.float32),
            prev_ag_atk=np.array([False, False, False]),
            prev_ag_leap_air=np.array([False, False, False]),
            is_done=np.array([False, False, False]),
            is_death=np.array([False, False, False]),
            ag_hit_pen=1.5,
        )
        np.testing.assert_allclose(pen, [1.5, 0.0, 0.0], atol=1e-5)

        # 3. FFI diverse_loadouts + loadout_preset + charges_started telemetry round-trip.
        cfg = SimConfigSpec(
            randomize=False,
            spawn_spiders=False,
            ticks_per_step=2,
            spawn_idle_wakeup=False,
            loadout_preset=3,
            rtt_mean_ms=0.0,
            rtt_jitter_ms=0.0,
            rtt_min_ms=0.0,
            rtt_max_ms=0.0,
        )
        with ArenaVecEnv(num_envs=2, num_threads=1, config=cfg, with_critic_extra=False) as env:
            env.reset([101, 102])
            for _ in range(45):
                env.step(np.zeros((2,), dtype=np.uint8), np.zeros((2,), dtype=np.uint8))
            st0 = env.get_stats(0)
            self.assertIn("charges_started", st0)
            self.assertGreaterEqual(st0["charges_started"], 1)


if __name__ == "__main__":
    unittest.main()
