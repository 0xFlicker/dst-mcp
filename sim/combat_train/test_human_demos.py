"""Unit & local-demo integration tests for `sim/combat_train/human_demos.py`."""

from __future__ import annotations

import math
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from sim.combat_train import (
    ATTACK_SLOT_OFFSET,
    LOOT_SLOT_OFFSET,
    MAX_LOOT,
    MAX_MOBS,
    MOB_OFFSET,
    MOVE_ACTIONS,
    OBS_DIM,
    SELF_OFFSET,
    V_DROP_LANTERN,
    V_EQUIP_BEST_WEAPON,
    V_EQUIP_SPEED_ITEM,
    V_NONE,
    V_PICKUP_LANTERN,
    V_TOSS_TORCH,
    VERB_ACTIONS,
)
from sim.combat_train.human_demos import (
    DEFAULT_HUMAN_DEMOS_DIR,
    KEY_ATTACK_START,
    KEY_SIDESTEP,
    KEY_SYNC_HOLD,
    KEY_UTILITY_LIGHT,
    HumanDemoBatcher,
    HumanDemoMeta,
    compute_human_bc_loss,
    discover_human_demos,
    escape_angle_deg,
    load_human_demo_dataset,
    move_dir_to_vec,
    normalize_human_frame,
    project_human_frames,
    summarize_human_dataset,
    vec_to_move_dir,
)
from sim.combat_train.lua_student import CombatLuaStudent
from sim.combat_train.model import CombatActorCritic


def _make_synthetic_frame(
    *,
    seq: int = 1,
    sim_t: float = 0.0,
    px: float = 0.0,
    pz: float = 0.0,
    vx: float = 0.0,
    vz: float = 0.0,
    rot: float = 0.0,
    hands: str | None = "hambat",
    anim: str = "idle_loop",
    atk: bool = False,
    busy: bool = False,
    goal_mode: str = "defend_only",
    phase: str = "day",
    mobs: list[dict[str, Any]] | None = None,
    hazards: list[dict[str, Any]] | None = None,
    loot: list[dict[str, Any]] | None = None,
    rpcs: list[dict[str, Any]] | None = None,
    inv_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    inv: dict[str, Any] = {
        "has_hambat": hands == "hambat",
        "hambat_pct": 1.0 if hands == "hambat" else 0.0,
        "has_lantern": True,
        "lantern_pct": 1.0,
        "torch_cnt": 1,
        "torch_skill": True,
        "has_cane": True,
        "has_speed_item": True,
        "speed_item_bonus": 0.25,
        "quick_heal_cnt": 0,
        "slow_heal_cnt": 0,
        "glow_cnt": 0,
        "free_slots": 10,
        "items": [],
    }
    if inv_overrides:
        inv.update(inv_overrides)

    return {
        "seq": seq,
        "t": sim_t,
        "sim_t": sim_t,
        "world": {"phase": phase, "day": 1},
        "goal": {"mode": goal_mode, "loot_mode": "all_drops"},
        "p": {
            "x": px,
            "z": pz,
            "vx": vx,
            "vz": vz,
            "rot": rot,
            "hp": 150.0,
            "max_hp": 150.0,
            "hun": 150.0,
            "san": 200.0,
            "hands": hands,
            "hands_pct": 1.0 if hands else 0.0,
            "eq_uses_pct": 1.0 if hands else 0.0,
            "eq_dmg": 59.5 if hands == "hambat" else (17.0 if hands == "hammer" else 0.0),
            "eq_range": 2.0,
            "body": "armorwood",
            "body_absorb": 0.8,
            "body_dur_pct": 1.0,
            "head": None,
            "head_absorb": 0.0,
            "head_dur_pct": 0.0,
            "anim": anim,
            "frame": 4 if anim == "atk" else 1,
            "atk": atk,
            "busy": busy,
            "flinching": False,
            "frozen": False,
            "in_light": True,
            "light_val": 1.0,
            "move_speed_mult": 1.0,
            "inv": inv,
        },
        "mobs": mobs or [],
        "hazards": hazards or [],
        "loot": loot or [],
        "rpcs": rpcs or [],
    }


class TestHumanDemosSynthetic(unittest.TestCase):
    def test_move_vec_roundtrip_and_escape_angle(self) -> None:
        self.assertEqual(vec_to_move_dir(0.0, 0.0), 0)
        self.assertEqual(move_dir_to_vec(0), (0.0, 0.0))
        for d in range(1, MOVE_ACTIONS):
            vx, vz = move_dir_to_vec(d)
            self.assertEqual(vec_to_move_dir(vx, vz), d)
        # Mob at (+3, 0): away vector is (-3, 0)
        self.assertAlmostEqual(escape_angle_deg(-6.0, 0.0, 3.0, 0.0), 0.0, places=3)
        self.assertAlmostEqual(escape_angle_deg(0.0, 6.0, 3.0, 0.0), 90.0, places=3)
        self.assertAlmostEqual(escape_angle_deg(6.0, 0.0, 3.0, 0.0), 180.0, places=3)

    def test_goal_mode_normalization(self) -> None:
        raw = _make_synthetic_frame(goal_mode="defend_only")
        norm = normalize_human_frame(raw, scenario="tallbird")
        self.assertEqual(norm["goal"]["mode"], "clear_hostiles")
        # Must not mutate caller dict
        self.assertEqual(raw["goal"]["mode"], "defend_only")
        # Escape scenarios must NOT be rewritten to clear_hostiles
        esc = normalize_human_frame(raw, scenario="evade_ruins")
        self.assertEqual(esc["goal"]["mode"], "defend_only")

    def test_pre_hammer_trim_sidestep_attack_hold_and_utilities(self) -> None:
        mob1 = {
            "id": "m1",
            "prefab": "pigman",
            "monster": True,
            "x": 2.0,
            "z": 0.0,
            "vx": 0.0,
            "vz": 0.0,
            "anim": "atk",
            "can_attack": True,
            "can_see": True,
            "hostile": True,
            "targeting_player": True,
        }
        mob2 = {
            "id": "m2",
            "prefab": "beefalo",
            "x": 3.5,
            "z": 1.0,
            "vx": 0.0,
            "vz": 0.0,
            "anim": "idle_loop",
            "can_attack": True,
            "can_see": True,
            "hostile": True,
            "targeting_player": True,
        }
        meat_drop = {"id": "l1", "prefab": "meat", "x": 1.0, "z": 0.0}
        frames = [
            # Frames 0..1: pre-combat house hammering -> MUST be trimmed!
            _make_synthetic_frame(seq=1, sim_t=0.00, hands="hammer", rpcs=[{"rpc": "ActionButton", "action": "HAMMER", "target": {"id": "h1", "prefab": "pighouse"}}]),
            _make_synthetic_frame(seq=2, sim_t=0.07, hands="hammer"),
            # Frame 2 (kept 0): equips hambat + mob attacks, player sidesteps perpendicular (0, +1) -> ray 5!
            _make_synthetic_frame(
                seq=3, sim_t=0.13, hands="hambat", vx=0.0, vz=6.0, mobs=[mob1],
                rpcs=[{"rpc": "DirectWalking", "x": 0.0, "z": 1.0}],
            ),
            # Frame 3 (kept 1): drops lantern at night -> V_DROP_LANTERN + KEY_UTILITY_LIGHT
            _make_synthetic_frame(
                seq=4, sim_t=0.20, hands="hambat", phase="night", mobs=[mob1],
                rpcs=[{"rpc": "DropItemFromInvTile", "item": {"prefab": "lantern"}}],
            ),
            # Frame 4 (kept 2): presses AttackButton with explicit target m1 -> ATTACK_SLOT_0 + KEY_ATTACK_START
            _make_synthetic_frame(
                seq=5, sim_t=0.27, hands="hambat", mobs=[mob1],
                rpcs=[{"rpc": "AttackButton", "target": {"id": "m1", "prefab": "pigman"}}],
            ),
            # Frame 5 (kept 3): holds F during swing -> continues ATTACK_SLOT_0
            _make_synthetic_frame(
                seq=6, sim_t=0.33, hands="hambat", anim="atk", atk=True, mobs=[mob1],
            ),
            # Frame 6 (kept 4): releases F (`StopControl [2]`) + retreats while 2 mobs nearby -> KEY_SYNC_HOLD
            _make_synthetic_frame(
                seq=7, sim_t=0.40, hands="hambat", vx=-6.0, vz=0.0, mobs=[mob1, mob2],
                rpcs=[{"rpc": "StopControl", "args": [2]}, {"rpc": "DirectWalking", "x": -1.0, "z": 0.0}],
            ),
            # Frame 7 (kept 5): swaps to Lazy Explorer (`orangestaff`) -> V_EQUIP_SPEED_ITEM
            _make_synthetic_frame(
                seq=8, sim_t=0.47, hands="hambat", mobs=[mob1],
                rpcs=[{"rpc": "UseItemFromInvTile", "action": "EQUIP", "item": {"prefab": "orangestaff"}}],
            ),
            # Frame 8 (kept 6): tosses torch -> V_TOSS_TORCH
            _make_synthetic_frame(
                seq=9, sim_t=0.53, hands="torch", phase="night", mobs=[mob1],
                rpcs=[{"rpc": "RightClick", "action": "TOSS"}],
            ),
            # Frame 9 (kept 7): post-kill loot pickup meat -> PICKUP_LOOT_0
            _make_synthetic_frame(
                seq=10, sim_t=0.60, hands="hambat", mobs=[], loot=[meat_drop],
                rpcs=[{"rpc": "ActionButton", "action": "PICKUP", "target": {"id": "l1", "prefab": "meat"}}],
            ),
            # Frame 10 (kept 8): picks up dropped lantern -> V_PICKUP_LANTERN
            _make_synthetic_frame(
                seq=11, sim_t=0.67, hands="hambat", phase="night", mobs=[],
                hazards=[{"id": "hz1", "prefab": "lantern", "x": 1.0, "z": 0.0, "lit": True}],
                rpcs=[{"rpc": "ActionButton", "action": "PICKUP", "target": {"id": "hz1", "prefab": "lantern"}}],
            ),
            # Frame 11 (kept 9): eats unmapped tallbirdegg -> verb_valid MUST be False!
            _make_synthetic_frame(
                seq=12, sim_t=0.73, hands="hambat", mobs=[],
                rpcs=[{"rpc": "UseItemFromInvTile", "action": "EAT", "item": {"prefab": "tallbirdegg"}}],
            ),
        ]

        meta = HumanDemoMeta(
            run_id="synth-frankenpig",
            scenario="frankenpig_house",
            weapon="hambat",
            verdict="keep",
            demo_path=Path("synth.jsonl"),
        )
        ep = project_human_frames(frames, meta, trim_post_combat_idle=False)

        self.assertEqual(ep.stats["trimmed_pre_hammer"], 2)
        self.assertEqual(ep.num_steps, 10)
        self.assertEqual(ep.obs_dim, OBS_DIM)
        self.assertEqual(ep.stats["goal_modes_normalized"], 10)

        # Frame 0 (sidestep): move ray 5 (0, +1), KEY_SIDESTEP set, weight >= 2.5
        self.assertEqual(int(ep.move_actions[0]), 5)
        self.assertTrue(bool(ep.move_valid[0]))
        self.assertTrue(bool(ep.key_flags[0] & KEY_SIDESTEP))
        self.assertGreaterEqual(float(ep.step_weight[0]), 2.5)

        # Frame 1: V_DROP_LANTERN + KEY_UTILITY_LIGHT
        self.assertEqual(int(ep.verb_actions[1]), V_DROP_LANTERN)
        self.assertTrue(bool(ep.verb_valid[1]))
        self.assertTrue(bool(ep.key_flags[1] & KEY_UTILITY_LIGHT))
        self.assertGreaterEqual(float(ep.step_weight[1]), 4.0)

        # Frame 2..3: ATTACK_SLOT_0 onset + hold continuation
        self.assertEqual(int(ep.verb_actions[2]), ATTACK_SLOT_OFFSET + 0)
        self.assertTrue(bool(ep.verb_valid[2]))
        self.assertTrue(bool(ep.key_flags[2] & KEY_ATTACK_START))
        self.assertEqual(int(ep.verb_actions[3]), ATTACK_SLOT_OFFSET + 0)

        # Frame 4: StopControl[2] ends attack hold; retreating from 2 mobs -> V_NONE + KEY_SYNC_HOLD
        # `#534`/`#536`: passive `V_NONE` sync-hold MUST NOT be boosted above 1.0 (only active sidestep/dodge/atk/util!)
        self.assertEqual(int(ep.verb_actions[4]), V_NONE)
        self.assertTrue(bool(ep.key_flags[4] & KEY_SYNC_HOLD))
        self.assertLessEqual(float(ep.step_weight[4]), 1.0 if not (ep.key_flags[4] & (KEY_SIDESTEP | 2)) else 2.5)

        # Frame 5: orangestaff -> V_EQUIP_SPEED_ITEM
        self.assertEqual(int(ep.verb_actions[5]), V_EQUIP_SPEED_ITEM)
        self.assertTrue(bool(ep.verb_valid[5]))

        # Frame 6: RightClick TOSS -> V_TOSS_TORCH
        self.assertEqual(int(ep.verb_actions[6]), V_TOSS_TORCH)
        self.assertTrue(bool(ep.verb_valid[6]))

        # Frame 7: meat pickup -> PICKUP_LOOT_0
        self.assertEqual(int(ep.verb_actions[7]), LOOT_SLOT_OFFSET + 0)
        self.assertTrue(bool(ep.verb_valid[7]))

        # Frame 8: lantern pickup -> V_PICKUP_LANTERN
        self.assertEqual(int(ep.verb_actions[8]), V_PICKUP_LANTERN)
        self.assertTrue(bool(ep.verb_valid[8]))

        # Frame 9: unmapped tallbirdegg EAT -> verb_valid False (not silently labeled V_NONE!)
        self.assertFalse(bool(ep.verb_valid[9]))

    def test_pluggable_rev13_obs_tracker_compatibility(self) -> None:
        """Verify zero rewrite is needed when `rev 13` changes `obs_dim` (e.g. 981)."""

        @dataclass
        class _FakeResult:
            obs: np.ndarray
            move_mask: np.ndarray
            verb_mask: np.ndarray
            slot_guids: list[str | None]
            loot_guids: list[str | None]
            loot_prefabs: list[str | None]

        class _Rev13MockTracker:
            def reset(self) -> None:
                pass

            def extract_frame(self, frame: dict[str, Any]) -> _FakeResult:
                vm = np.zeros((VERB_ACTIONS,), dtype=np.uint8)
                vm[V_NONE] = 1
                vm[ATTACK_SLOT_OFFSET] = 1
                return _FakeResult(
                    obs=np.zeros((981,), dtype=np.float32),
                    move_mask=np.ones((MOVE_ACTIONS,), dtype=np.uint8),
                    verb_mask=vm,
                    slot_guids=["m1"] + [None] * (MAX_MOBS - 1),
                    loot_guids=[None] * MAX_LOOT,
                    loot_prefabs=[None] * MAX_LOOT,
                )

        mob = {"id": "m1", "prefab": "tallbird", "x": 2.0, "z": 0.0, "anim": "idle"}
        frames = [
            _make_synthetic_frame(seq=i + 1, sim_t=i / 15.0, mobs=[mob], rpcs=[{"rpc": "AttackButton", "target": {"id": "m1"}}] if i == 2 else [])
            for i in range(6)
        ]
        meta = HumanDemoMeta("rev13-mock", "tallbird", "hambat", "keep", Path("mock.jsonl"))
        ep = project_human_frames(frames, meta, tracker_factory=_Rev13MockTracker, trim_post_combat_idle=False)
        self.assertEqual(ep.obs_dim, 981)
        batcher = HumanDemoBatcher([ep], seq_len=8, batch_size=2, seed=42)
        batch = batcher.sample()
        self.assertEqual(tuple(batch.obs.shape), (8, 2, 981))
        # Padded tail [6..8) must have valid masks False and prev_dones == 1
        self.assertFalse(bool(batch.move_valid[6:].any()))
        self.assertFalse(bool(batch.verb_valid[6:].any()))
        self.assertTrue(bool((batch.prev_dones[6:] == 1.0).all()))

    def test_batcher_and_bc_loss_backward_actor_critic_and_lua_student(self) -> None:
        mob = {
            "id": "m1",
            "prefab": "werepig",
            "werepig": True,
            "x": 2.0,
            "z": 0.0,
            "anim": "atk",
            "can_attack": True,
            "can_see": True,
            "hostile": True,
            "targeting_player": True,
        }
        frames = []
        for i in range(24):
            rpcs = [{"rpc": "DirectWalking", "x": 0.0, "z": 1.0}] if i % 4 == 0 else []
            if i % 6 == 3:
                rpcs = [{"rpc": "AttackButton", "target": {"id": "m1"}}]
            frames.append(
                _make_synthetic_frame(seq=i + 1, sim_t=i / 15.0, vx=0.0, vz=5.0, mobs=[mob], rpcs=rpcs)
            )
        meta = HumanDemoMeta("bc-smoke", "werepig", "hambat", "keep", Path("bc.jsonl"))
        ep = project_human_frames(frames, meta, trim_post_combat_idle=False)
        batcher = HumanDemoBatcher([ep], seq_len=12, batch_size=4, seed=7)
        batch = batcher.sample()

        # 1. CombatActorCritic + reference KL smoke
        model = CombatActorCritic(d_model=64, hidden_dim=64, num_heads=4, num_attn_layers=1)
        ref_model = CombatActorCritic(d_model=64, hidden_dim=64, num_heads=4, num_attn_layers=1).eval()
        loss, metrics = compute_human_bc_loss(
            model, batch, label_smoothing=0.02, ref_model=ref_model, kl_coef=0.1
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(loss.item()), 0.0)
        self.assertGreater(metrics["bc_kl_loss"], 0.0)
        loss.backward()
        grad_norm = sum(float(p.grad.abs().sum().item()) for p in model.parameters() if p.grad is not None)
        self.assertGreater(grad_norm, 0.0)

        # 2. CombatLuaStudent (`self_attn_gru`) smoke
        student = CombatLuaStudent(arch_variant="self_attn_gru", d_model=64, hidden_dim=64)
        student.set_fake_int8(True)
        loss_s, metrics_s = compute_human_bc_loss(student, batch, label_smoothing=0.02)
        self.assertTrue(torch.isfinite(loss_s))
        loss_s.backward()
        grad_s = sum(float(p.grad.abs().sum().item()) for p in student.parameters() if p.grad is not None)
        self.assertGreater(grad_s, 0.0)
        self.assertGreaterEqual(metrics_s["verb_valid_frac"], 0.5)

    def test_discover_missing_dir_returns_empty(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(discover_human_demos(Path(td)), [])


@unittest.skipUnless(
    (DEFAULT_HUMAN_DEMOS_DIR / "trial_log.jsonl").exists(),
    "Local `.local/human-demos/trial_log.jsonl` not present (CI portable skip)",
)
class TestHumanDemosRealLocalDataset(unittest.TestCase):
    def test_load_all_kept_demos_and_optional_retry(self) -> None:
        eps_kept = load_human_demo_dataset(DEFAULT_HUMAN_DEMOS_DIR, verdicts=("keep",))
        self.assertGreaterEqual(len(eps_kept), 20)
        summary = summarize_human_dataset(eps_kept)

        self.assertEqual(summary["obs_nans"], 0)
        self.assertEqual(summary["obs_dim"], OBS_DIM)
        self.assertGreater(summary["kept_frames"], 15000)
        self.assertGreater(summary["trimmed_pre_hammer"], 0)
        self.assertGreater(summary["goal_modes_normalized"], 0)
        self.assertGreater(summary["move_valid_frac"], 0.45)
        self.assertGreater(summary["verb_valid_frac"], 0.90)
        self.assertGreater(summary["key_breakdown"]["sidestep"], 50)
        self.assertGreater(summary["key_breakdown"]["sync_hold"], 50)
        self.assertGreater(summary["key_breakdown"]["utility_light"], 5)
        self.assertGreater(summary["key_breakdown"]["attack_start"], 200)

        # Verify `rev 13` retroactive client-visible obs features on real `.local/human-demos/`!
        lg_eps = [ep for ep in eps_kept if ep.meta.scenario == "lightninggoat_charged_night"]
        self.assertEqual(len(lg_eps), 2)
        for ep in lg_eps:
            self.assertTrue(bool((ep.obs[:, SELF_OFFSET + 68] == 1.0).all()), f"eyebrellahat insulation missing on {ep.meta.run_id}")
        tb_eps = [ep for ep in eps_kept if ep.meta.scenario == "tallbird"]
        self.assertEqual(len(tb_eps), 2)
        for ep in tb_eps:
            self.assertTrue(bool((ep.obs[:, SELF_OFFSET + 68] == 0.0).all()))
            # Mob 0 secs_since_last_attack resets to 0.0 during pecks and advances > 0.25 between pecks
            slot0_valid = ep.obs[:, MOB_OFFSET] > 0.5
            s_vals = ep.obs[slot0_valid, MOB_OFFSET + 32]
            self.assertTrue(bool((s_vals == 0.0).any()))
            self.assertTrue(bool((s_vals > 0.25).any()))
            self.assertTrue(bool(((s_vals >= 0.0) & (s_vals <= 2.0)).all()))

        # Opt-in annotated retry (`beefalo_pair-axe-try2`)
        eps_plus = load_human_demo_dataset(
            DEFAULT_HUMAN_DEMOS_DIR,
            verdicts=("keep",),
            include_run_ids=("human-beefalo_pair-axe-try2",),
        )
        self.assertEqual(len(eps_plus), len(eps_kept) + 1)

        # Shard filtering (`#536`): surface = 18 Overworld kept (+ try2 = 19), caves = worm_wave + spider_warrior
        surf_metas = discover_human_demos(
            DEFAULT_HUMAN_DEMOS_DIR,
            verdicts=("keep",),
            include_run_ids=("human-beefalo_pair-axe-try2",),
            shard="surface",
        )
        self.assertEqual(len(surf_metas), 19)
        self.assertTrue(all(m.scenario != "worm_wave" for m in surf_metas))
        cave_metas = discover_human_demos(DEFAULT_HUMAN_DEMOS_DIR, verdicts=("keep",), shard="caves")
        self.assertEqual(len(cave_metas), 4)
        self.assertTrue(all(m.scenario in ("worm_wave", "spider_warrior") for m in cave_metas))

        # Verify `#534`/`#536` V_NONE passive cap: no non-dodge/non-sidestep V_NONE frame has weight > 1.0!
        for ep in eps_kept:
            passive_none = (ep.verb_actions == V_NONE) & ((ep.key_flags & (KEY_SIDESTEP | 2)) == 0)
            if passive_none.any():
                self.assertLessEqual(float(ep.step_weight[passive_none].max()), 1.0)

        # Recurrent batcher + BC loss forward/backward on real human demos
        batcher = HumanDemoBatcher(eps_kept, seq_len=16, batch_size=8, seed=123)
        batch = batcher.sample()
        student = CombatLuaStudent(arch_variant="self_attn_gru", d_model=64, hidden_dim=64)
        student.set_fake_int8(True)
        loss, metrics = compute_human_bc_loss(student, batch, label_smoothing=0.02)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertGreater(metrics["key_frac"], 0.05)


if __name__ == "__main__":
    unittest.main()
