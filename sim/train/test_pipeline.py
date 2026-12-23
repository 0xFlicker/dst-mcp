"""Automated unit tests for `sim/train` (Truth Gate #6 lock, FFI safety/determinism,
Actor isolation, GRU resets, BC dataset parity, PPO schedules/resumes, and Behavior Runner)."""

from __future__ import annotations

import copy
import ctypes
import json
import pickle
import tempfile
import threading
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
from sim.train.bc import _build_chunks
from sim.train.dataset import (
    HumanBCDataset,
    V_ATTACK_AG,
    V_NONE,
    V_OPEN_CHEST,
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
    load_sim_lib,
)
from sim.train.eval import (
    QueueReport,
    _run_queue,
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
from sim.train.ppo import compute_update_schedule, train_ppo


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
        self.assertEqual(ctypes.sizeof(CEpisodeStats), 128)
        self.assertEqual(ctypes.sizeof(CSimConfig), 36)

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

            # Construct intentionally misaligned float32 array (1-byte offset inside raw byte buffer)
            raw = np.zeros(3 * OBS_DIM * 4 + 1, dtype=np.uint8)
            unaligned = np.ndarray(shape=(3, OBS_DIM), dtype=np.float32, buffer=raw[1:])
            self.assertFalse(unaligned.flags.aligned)
            moves, verbs = bot.act_batch(unaligned)
            self.assertEqual(moves.shape, (3,))
            self.assertEqual(verbs.shape, (3,))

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
                    "best_score": [0.99, 0.99, 9999.0],
                    "cur_dmg_scale": 2.5,
                    "anneal_unlocked": False,
                },
            )

            # Run 1 tiny update via resume_ckpt (update 2, 4 envs x 16 steps = 64 steps, 1 eval seed)
            train_ppo(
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
            _, preserved_meta = load_checkpoint(best_ckpt, load_critic=False)
            self.assertEqual(preserved_meta.get("tag"), "superior_original")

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

        # F-014 & F-017: stochastic random & neural replay export MUST match scored queue stats across batch sizes!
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
            )
            rep_rand = Path(td) / "rand.json"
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
            )
            scored_rand = {k: v for k, v in q_rand.episodes[1].items() if k != "env_idx"}
            exported_rand = {k: v for k, v in st_rand.items() if k != "env_idx"}
            self.assertEqual(scored_rand, exported_rand)

            # Stochastic neural policy across batch size 3 vs single-episode replay export of seed 10_002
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
            )
            rep_pol = Path(td) / "pol.json"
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
            )
            scored_pol = {k: v for k, v in q_pol.episodes[2].items() if k != "env_idx"}
            exported_pol = {k: v for k, v in st_pol.items() if k != "env_idx"}
            self.assertEqual(scored_pol, exported_pol)

            parsed_pol = json.loads(rep_pol.read_text(encoding="utf-8"))
            self.assertEqual(parsed_pol["seed"], 10_002)
            self.assertEqual(parsed_pol["format"], "dst_ag_sim_replay")

    def test_quantize_dir(self) -> None:
        self.assertEqual(quantize_dir(0.0, 0.0), 0)
        self.assertEqual(quantize_dir(1.0, 0.0), 1)
        self.assertEqual(quantize_dir(0.0, 1.0), 5)
        self.assertEqual(quantize_dir(-1.0, 0.0), 9)
        self.assertEqual(quantize_dir(0.0, -1.0), 13)


if __name__ == "__main__":
    unittest.main()
