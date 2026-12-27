"""Unit & loopback HTTP tests for `FrameObsTracker` and `sim.train.live_policy`."""

from __future__ import annotations

import json
import math
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import torch

from sim.train import MOVE_ACTIONS, OBS_DIM, VERB_ACTIONS
from sim.train.dataset import (
    FrameObsTracker,
    V_ATTACK_AG,
    V_CRAFT_HAT,
    V_DROP_LANTERN,
    V_EQUIP_LANTERN,
    V_OPEN_CHEST,
    V_PICKUP_LANTERN,
    V_REFUEL_LANTERN,
    _build_segment_transitions,
    quantize_dir,
)
from sim.train.live_policy import (
    LivePolicyEngine,
    create_policy_http_server,
    move_dir_to_vec,
)
from sim.train.model import ActorCritic, save_checkpoint


def _sample_frame(
    *,
    session: str = "dst-sess-1",
    sim_t: float = 10.0,
    lc: str = "in_game",
    px: float = -636.0,
    pz: float = 544.0,
    hands: str = "hambat",
    grass_cnt: int = 10,
    rope_cnt: int = 0,
    skin_cnt: int = 3,
    chest: bool = False,
    chest_tentacle: bool = False,
    rpcs: list[dict] | None = None,
) -> dict:
    tentacles = (
        [{"id": "901", "prefab": "bigshadowtentacle", "x": px + 1.0, "z": pz, "anim": "atk_pre", "atk": True}]
        if chest_tentacle
        else []
    )
    loot = [{"id": "999", "prefab": "minotaurchest", "x": px + 1.0, "z": pz}] if chest else []
    return {
        "session": session,
        "sim_t": sim_t,
        "lc": lc,
        "p": {
            "x": px,
            "z": pz,
            "rot": 0.0,
            "hp": 140.0,
            "hun": 145.0,
            "san": 32.0,
            "mv": False,
            "busy": False,
            "atk": False,
            "lit": True,
            "lval": 0.8,
            "anim": "idle_loop",
            "hands": hands,
            "hands_pct": 0.39,
            "head": "footballhat",
            "head_pct": 0.8,
            "hats": 2,
            "hambat_pct": 0.39,
            "lantern_pct": 0.79,
            "torch_cnt": 1,
            "glow_cnt": 2,
            "blue_cnt": 3,
            "bulb_cnt": 18,
            "grass_cnt": grass_cnt,
            "rope_cnt": rope_cnt,
            "twigs_cnt": 19,
            "skin_cnt": skin_cnt,
        },
        "ag": {
            "id": "3001",
            "x": px + 8.0,
            "z": pz,
            "rot": 180.0,
            "anim": "paw_loop",
            "frame": 5,
            "p2": False,
            "atk": False,
            "dead": False,
            "dist": 8.0,
        },
        "pillars": [
            {"id": "4001", "prefab": "pillar_ruins", "x": -646.07, "y": 0.0, "z": 550.06, "anim": "idle1", "barrier": True},
        ],
        "shadows": [],
        "tentacles": tentacles,
        "lights": [
            {"id": "5001", "prefab": "flower_cave", "x": px, "z": pz, "r": 11.58},
        ],
        "loot": loot,
        "rpcs": rpcs or [],
    }


class LivePolicyTests(unittest.TestCase):
    def test_move_dir_roundtrip_and_dst_unit_circle_limit(self) -> None:
        self.assertEqual(move_dir_to_vec(0), (0.0, 0.0))
        for m in range(1, MOVE_ACTIONS):
            dx, dz = move_dir_to_vec(m)
            self.assertLess(dx * dx + dz * dz, 1.01)
            self.assertGreater(dx * dx + dz * dz, 0.99)
            self.assertEqual(quantize_dir(dx, dz), m)

    def test_frame_obs_tracker_rope_craft_and_chest_clear_masks(self) -> None:
        tr = FrameObsTracker()
        # With 0 grass and 1 rope + 1 pigskin, CRAFT_FOOTBALLHAT remains legal.
        res1 = tr.extract_frame(_sample_frame(grass_cnt=0, rope_cnt=1, skin_cnt=1))
        self.assertEqual(res1.obs.shape, (OBS_DIM,))
        self.assertEqual(res1.verb_mask.shape, (VERB_ACTIONS,))
        self.assertEqual(int(res1.verb_mask[V_CRAFT_HAT]), 1)
        self.assertEqual(int(res1.verb_mask[V_OPEN_CHEST]), 0)

        # Chest blocked by tentacle -> illegal; clear chest within 2.8u -> legal.
        res2 = tr.extract_frame(_sample_frame(sim_t=10.1, chest=True, chest_tentacle=True))
        self.assertEqual(int(res2.verb_mask[V_OPEN_CHEST]), 0)
        res3 = tr.extract_frame(_sample_frame(sim_t=10.2, chest=True, chest_tentacle=False))
        self.assertEqual(int(res3.verb_mask[V_OPEN_CHEST]), 1)

    def test_lantern_verbs_masked_when_missing_vs_empty_carried_vs_ground(self) -> None:
        tr = FrameObsTracker()
        # 1. Missing lantern (lantern_pct=None, no ground lantern, not in hands) -> DROP/REFUEL/EQUIP/PICKUP all 0
        f_missing = _sample_frame(sim_t=1.0, hands="hambat")
        f_missing["p"]["lantern_pct"] = None
        r_miss = tr.extract_frame(f_missing)
        self.assertEqual(int(r_miss.verb_mask[V_DROP_LANTERN]), 0)
        self.assertEqual(int(r_miss.verb_mask[V_REFUEL_LANTERN]), 0)
        self.assertEqual(int(r_miss.verb_mask[V_EQUIP_LANTERN]), 0)
        self.assertEqual(int(r_miss.verb_mask[V_PICKUP_LANTERN]), 0)

        # 2. Carried empty lantern (lantern_pct=0.0, bulbs>0) -> DROP=1, REFUEL=1, EQUIP=0
        f_empty = _sample_frame(sim_t=1.1, hands="hambat")
        f_empty["p"]["lantern_pct"] = 0.0
        r_empty = tr.extract_frame(f_empty)
        self.assertEqual(int(r_empty.verb_mask[V_DROP_LANTERN]), 1)
        self.assertEqual(int(r_empty.verb_mask[V_REFUEL_LANTERN]), 1)
        self.assertEqual(int(r_empty.verb_mask[V_EQUIP_LANTERN]), 0)

        # 3. Distant ground lantern (d=8u > 3.2u) -> DROP=0, PICKUP=0, REFUEL=0
        f_far_gl = _sample_frame(sim_t=1.2, hands="hambat")
        f_far_gl["p"]["lantern_pct"] = 0.5
        f_far_gl["lights"].append({"id": "7001", "prefab": "lantern", "x": -628.0, "z": 544.0, "r": 4.0})
        r_far = tr.extract_frame(f_far_gl)
        self.assertEqual(int(r_far.verb_mask[V_DROP_LANTERN]), 0)
        self.assertEqual(int(r_far.verb_mask[V_PICKUP_LANTERN]), 0)
        self.assertEqual(int(r_far.verb_mask[V_REFUEL_LANTERN]), 0)

        # 4. Near ground lantern (d=1.5u <= 3.2u, pct=0.5) -> PICKUP=1, REFUEL=1, DROP=0
        f_near_gl = _sample_frame(sim_t=1.3, hands="hambat")
        f_near_gl["p"]["lantern_pct"] = 0.5
        f_near_gl["lights"].append({"id": "7001", "prefab": "lantern", "x": -634.5, "z": 544.0, "r": 4.0})
        r_near = tr.extract_frame(f_near_gl)
        self.assertEqual(int(r_near.verb_mask[V_DROP_LANTERN]), 0)
        self.assertEqual(int(r_near.verb_mask[V_PICKUP_LANTERN]), 1)
        self.assertEqual(int(r_near.verb_mask[V_REFUEL_LANTERN]), 1)

        # 5. Busy (flinch/eat/craft/doshortaction/toss) masks EQUIP/DROP/PICKUP (rev 8 Klei inventory.lua)
        f_busy = _sample_frame(sim_t=1.4, hands="torch")
        f_busy["p"]["busy"] = True
        r_busy = tr.extract_frame(f_busy)
        self.assertEqual(int(r_busy.verb_mask[V_EQUIP_LANTERN]), 0)
        self.assertEqual(int(r_busy.verb_mask[V_DROP_LANTERN]), 0)
        # Also test busy PICKUP_LANTERN with a ground lantern inside 3.2u reach!
        f_busy_near = _sample_frame(sim_t=1.5, hands="hambat")
        f_busy_near["p"]["busy"] = True
        f_busy_near["p"]["lantern_pct"] = 0.5
        f_busy_near["lights"].append({"id": "7001", "prefab": "lantern", "x": -634.5, "z": 544.0, "r": 4.0})
        r_busy_near = tr.extract_frame(f_busy_near)
        self.assertEqual(int(r_busy_near.verb_mask[V_PICKUP_LANTERN]), 0)
        # 5b. Live Trial #9 regression: DST clears `p.busy` after Frame 6 of `build_pre`/`build_loop`,
        #     but `FrameObsTracker` must keep `obs[6]=1`, `obs[27]>0`, and non-NONE verbs masked so
        #     the policy does not interrupt an in-flight `footballhat` craft with ATTACK/REFUEL/EQUIP,
        #     while keeping `move_mask` all-1 (matching `obs.rs`/`lib.rs` deliberate dodge-cancel parity).
        def _near_ag_frame(sim_t: float, anim: str) -> dict:
            fr = _sample_frame(sim_t=sim_t, hands="hambat")
            fr["p"]["busy"] = False
            fr["p"]["anim"] = anim
            fr["ag"]["x"] = fr["p"]["x"] + 4.0
            fr["ag"]["dist"] = 4.0
            return fr

        # Non-vacuous baseline: idle with AG at 4u inside flower light keeps ATTACK/REFUEL/EQUIP legal.
        r_idle = tr.extract_frame(_near_ag_frame(1.54, "idle_loop"))
        self.assertEqual(float(r_idle.obs[6]), 0.0)
        self.assertEqual(int(r_idle.verb_mask[V_ATTACK_AG]), 1)
        self.assertEqual(int(r_idle.verb_mask[V_REFUEL_LANTERN]), 1)
        self.assertEqual(int(r_idle.verb_mask[V_EQUIP_LANTERN]), 1)

        for idx, craft_anim in enumerate(("build_pre", "build_loop")):
            r_craft = tr.extract_frame(_near_ag_frame(1.55 + idx * 0.005, craft_anim))
            self.assertEqual(float(r_craft.obs[6]), 1.0, f"{craft_anim} must report obs[6]=1.0")
            self.assertGreater(float(r_craft.obs[27]), 0.0, f"{craft_anim} must report craft_rem obs[27]>0")
            self.assertTrue(bool(np.all(r_craft.move_mask == 1)), f"{craft_anim} must preserve dodge-cancel move_mask")
            self.assertEqual(int(r_craft.verb_mask[V_ATTACK_AG]), 0)
            self.assertEqual(int(r_craft.verb_mask[V_REFUEL_LANTERN]), 0)
            self.assertEqual(int(r_craft.verb_mask[V_EQUIP_LANTERN]), 0)
        # Post-consumption `quick_eat` tail (`busy=False`) must NOT mask legal equips/attacks.
        r_eat_tail = tr.extract_frame(_near_ag_frame(1.56, "quick_eat"))
        self.assertEqual(float(r_eat_tail.obs[6]), 0.0)
        self.assertEqual(int(r_eat_tail.verb_mask[V_ATTACK_AG]), 1)
        self.assertEqual(int(r_eat_tail.verb_mask[V_EQUIP_LANTERN]), 1)
        # Extinguished ground lantern in pitch darkness (not visible) must mask PICKUP and REFUEL!
        f_dark_gl = _sample_frame(sim_t=1.6, hands="hambat")
        f_dark_gl["p"]["lit"] = False
        f_dark_gl["p"]["lantern_pct"] = 0.0
        f_dark_gl["lights"] = [{"id": "7002", "prefab": "lantern", "x": -634.5, "z": 544.0, "r": 0.0}]
        r_dark_gl = tr.extract_frame(f_dark_gl)
        self.assertEqual(int(r_dark_gl.verb_mask[V_PICKUP_LANTERN]), 0)
        self.assertEqual(int(r_dark_gl.verb_mask[V_REFUEL_LANTERN]), 0)
        # Extinguished ground lantern refueled to full (r=0.0, lantern_pct=1.0):
        # stays invisible in pitch darkness (does NOT emit light!), and when lit by another source
        # allows PICKUP while masking REFUEL so policy stops spending bulbs on a full unlit lantern!
        f_full_unlit_dark = _sample_frame(sim_t=1.75, hands="hambat")
        f_full_unlit_dark["p"]["lit"] = False
        f_full_unlit_dark["p"]["lantern_pct"] = 1.0
        f_full_unlit_dark["lights"] = [{"id": "7004", "prefab": "lantern", "x": -634.5, "z": 544.0, "r": 0.0}]
        r_full_unlit_dark = tr.extract_frame(f_full_unlit_dark)
        self.assertEqual(int(r_full_unlit_dark.verb_mask[V_PICKUP_LANTERN]), 0)
        self.assertEqual(int(r_full_unlit_dark.verb_mask[V_REFUEL_LANTERN]), 0)

        f_full_unlit_lit = _sample_frame(sim_t=1.80, hands="hambat")
        f_full_unlit_lit["p"]["lit"] = True
        f_full_unlit_lit["p"]["lantern_pct"] = 1.0
        f_full_unlit_lit["lights"] = [
            {"id": "7004", "prefab": "lantern", "x": -634.5, "z": 544.0, "r": 0.0},
            {"id": "7005", "prefab": "flower_cave", "x": -635.0, "z": 544.0, "r": 4.0},
        ]
        r_full_unlit_lit = tr.extract_frame(f_full_unlit_lit)
        self.assertEqual(int(r_full_unlit_lit.verb_mask[V_PICKUP_LANTERN]), 1)
        self.assertEqual(int(r_full_unlit_lit.verb_mask[V_REFUEL_LANTERN]), 0)

        # Multiple dropped lanterns: nearer unlit lantern is targeted for obs/masks while farther lit
        # lantern still counts as an ambient light source keeping the nearer lantern visible!
        # Because the nearer lantern is unlit (r=0, unverifiable ground fuel), PICKUP is legal while
        # ground REFUEL is masked out so the policy picks it up to inspect replicated fuel first.
        f_two_gl = _sample_frame(sim_t=1.82, hands="hambat")
        f_two_gl["p"]["lit"] = True
        f_two_gl["p"]["lantern_pct"] = 0.0
        f_two_gl["lights"] = [
            {"id": "7006", "prefab": "lantern", "x": -632.0, "z": 544.0, "r": 5.0},  # 4u away, lit
            {"id": "7007", "prefab": "lantern", "x": -635.0, "z": 544.0, "r": 0.0},  # 1u away, empty
        ]
        r_two_gl = tr.extract_frame(f_two_gl)
        self.assertAlmostEqual(float(r_two_gl.obs[148]), 1.0 / 25.0, places=5)
        self.assertEqual(int(r_two_gl.verb_mask[V_PICKUP_LANTERN]), 1)
        self.assertEqual(int(r_two_gl.verb_mask[V_REFUEL_LANTERN]), 0)

        # Multiple dropped lanterns where closer dark lantern is NOT visible (outside lit lantern's halo),
        # while farther lit lantern IS within 3.2u reach: must select the nearest VISIBLE lantern!
        f_vis_gl = _sample_frame(sim_t=1.83, hands="hambat")
        f_vis_gl["p"]["lit"] = True
        f_vis_gl["p"]["lantern_pct"] = 0.05
        f_vis_gl["lights"] = [
            {"id": "7008", "prefab": "lantern", "x": -637.0, "z": 544.0, "r": 0.0},  # 1u W, dark (4u from lit)
            {"id": "7009", "prefab": "lantern", "x": -633.0, "z": 544.0, "r": 3.1},  # 3u E, lit (<=3.2u)
        ]
        r_vis_gl = tr.extract_frame(f_vis_gl)
        self.assertAlmostEqual(float(r_vis_gl.obs[148]), 3.0 / 25.0, places=5)
        self.assertEqual(int(r_vis_gl.verb_mask[V_PICKUP_LANTERN]), 1)
        self.assertEqual(int(r_vis_gl.verb_mask[V_REFUEL_LANTERN]), 1)

        # Native `vis=True` from DST CanEntitySeeTarget (e.g. unrecorded campfire illuminating an
        # extinguished ground lantern) keeps PICKUP legal while masking blind ground REFUEL!
        f_native_vis = _sample_frame(sim_t=1.84, hands="hambat")
        f_native_vis["p"]["lit"] = True
        f_native_vis["p"]["lantern_pct"] = 0.0
        f_native_vis["lights"] = [
            {"id": "7010", "prefab": "lantern", "x": -635.0, "z": 544.0, "r": 0.0, "vis": True},
        ]
        r_native_vis = tr.extract_frame(f_native_vis)
        self.assertEqual(int(r_native_vis.verb_mask[V_PICKUP_LANTERN]), 1)
        self.assertEqual(int(r_native_vis.verb_mask[V_REFUEL_LANTERN]), 0)

        # Carried lantern remains legal for EQUIP/DROP/REFUEL even when an unrelated extinguished
        # ground lantern exists elsewhere in the scan radius (`has_lantern=True`).
        f_carried_and_ground = _sample_frame(sim_t=1.845, hands="hambat")
        f_carried_and_ground["p"]["has_lantern"] = True
        f_carried_and_ground["p"]["lantern_pct"] = 0.60
        f_carried_and_ground["lights"] = [
            {"id": "7011", "prefab": "lantern", "x": -620.0, "z": 544.0, "r": 0.0, "vis": False},
        ]
        r_cg = tr.extract_frame(f_carried_and_ground)
        self.assertEqual(int(r_cg.verb_mask[V_EQUIP_LANTERN]), 1)
        self.assertEqual(int(r_cg.verb_mask[V_DROP_LANTERN]), 1)
        self.assertEqual(int(r_cg.verb_mask[V_REFUEL_LANTERN]), 1)

        # Burning ground lantern as the ONLY light source (child lanternlight r=3.4, no flower/torch)
        # must remain visible and legal for both PICKUP_LANTERN and REFUEL_LANTERN!
        f_lit_gl = _sample_frame(sim_t=1.85, hands="hambat")
        f_lit_gl["p"]["lit"] = True
        f_lit_gl["p"]["lantern_pct"] = 0.20
        f_lit_gl["lights"] = [{"id": "7003", "prefab": "lantern", "x": -634.5, "z": 544.0, "r": 3.4}]
        r_lit_gl = tr.extract_frame(f_lit_gl)
        self.assertEqual(int(r_lit_gl.verb_mask[V_PICKUP_LANTERN]), 1)
        self.assertEqual(int(r_lit_gl.verb_mask[V_REFUEL_LANTERN]), 1)

        # Full ground lantern (`r=5.0`) masks REFUEL_LANTERN even if lagged `p.lantern_pct` reports 0.97!
        f_full_gl = _sample_frame(sim_t=1.86, hands="hambat")
        f_full_gl["p"]["lit"] = True
        f_full_gl["p"]["lantern_pct"] = 0.97
        f_full_gl["lights"] = [{"id": "7003", "prefab": "lantern", "x": -634.5, "z": 544.0, "r": 5.0}]
        r_full_gl = tr.extract_frame(f_full_gl)
        self.assertEqual(int(r_full_gl.verb_mask[V_PICKUP_LANTERN]), 1)
        self.assertEqual(int(r_full_gl.verb_mask[V_REFUEL_LANTERN]), 0)

        # Nearly-empty ground lantern (`r=3.01`, <1.5% burn margin) masks REFUEL_LANTERN (pick up first!)
        f_low_gl = _sample_frame(sim_t=1.87, hands="hambat")
        f_low_gl["p"]["lit"] = True
        f_low_gl["p"]["lantern_pct"] = 0.005
        f_low_gl["lights"] = [{"id": "7003", "prefab": "lantern", "x": -634.5, "z": 544.0, "r": 3.01}]
        r_low_gl = tr.extract_frame(f_low_gl)
        self.assertEqual(int(r_low_gl.verb_mask[V_PICKUP_LANTERN]), 1)
        self.assertEqual(int(r_low_gl.verb_mask[V_REFUEL_LANTERN]), 0)

    def test_map_rpc_to_verb_decodes_controller_and_wet_lantern_refuels(self) -> None:
        from sim.train.dataset import V_NONE, _map_rpc_to_verb

        for act in ("ADDFUEL", "ADDWETFUEL"):
            v, _ = _map_rpc_to_verb(
                {
                    "rpc": "ControllerUseItemOnItemFromInvTile",
                    "action": act,
                    "args": [16, {"id": "114", "prefab": "lantern"}, {"id": "407", "prefab": "lightbulb"}],
                },
                -636.0,
                544.0,
            )
            self.assertEqual(v, V_REFUEL_LANTERN)
            v2, _ = _map_rpc_to_verb(
                {
                    "rpc": "ControllerUseItemOnSceneFromInvTile",
                    "action": act,
                    "args": [16, {"id": "407", "prefab": "lightbulb"}, {"id": "3005", "prefab": "lantern"}],
                },
                -636.0,
                544.0,
            )
            self.assertEqual(v2, V_REFUEL_LANTERN)
            v3, _ = _map_rpc_to_verb(
                {"rpc": "UseItemFromInvTile", "action": act, "item": {"id": "114", "prefab": "lantern"}},
                -636.0,
                544.0,
            )
            self.assertEqual(v3, V_REFUEL_LANTERN)
            # Non-lantern refuel target (e.g. campfire) must stay V_NONE
            v_other, _ = _map_rpc_to_verb(
                {
                    "rpc": "ControllerUseItemOnSceneFromInvTile",
                    "action": act,
                    "args": [16, {"id": "407", "prefab": "lightbulb"}, {"id": "9001", "prefab": "campfire"}],
                },
                -636.0,
                544.0,
            )
            self.assertEqual(v_other, V_NONE)

    def test_frame_obs_tracker_matches_dataset_segment_builder(self) -> None:
        frames = [
            _sample_frame(sim_t=1.0 + i * 0.05, px=-636.0 + i * 0.1, rpcs=[{"rpc": "DirectWalking", "x": 1.0, "z": 0.0}] if i == 0 else [])
            for i in range(12)
        ]
        obs_l, _, _, mask_l, _, _, _ = _build_segment_transitions(frames, 0, "unit.jsonl")
        self.assertGreaterEqual(len(obs_l), 3)
        tr = FrameObsTracker()
        r0 = tr.extract_frame(frames[0])
        np.testing.assert_allclose(r0.obs, obs_l[0], atol=1e-6)
        np.testing.assert_array_equal(r0.verb_mask, mask_l[0])

    def test_gru_hidden_state_evolves_and_resets_on_session_time_ghost_and_manual(self) -> None:
        torch.manual_seed(7)
        model = ActorCritic(hidden_dim=64, arch="gru")
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "gru_test.pt"
            save_checkpoint(ckpt, model, metadata={"stage": "unit"})
            eng = LivePolicyEngine.from_checkpoint(ckpt, device="cpu", deterministic=True)

            out1 = eng.step(_sample_frame(session="s1", sim_t=10.0))
            self.assertTrue(out1["ok"] and out1["active"])
            self.assertEqual(out1["episode_id"], 0)
            self.assertEqual(out1["step"], 1)
            h1 = eng.h_actor.clone()
            self.assertGreater(float(h1.abs().sum().item()), 0.0)

            out2 = eng.step(_sample_frame(session="s1", sim_t=10.1))
            self.assertEqual(out2["step"], 2)
            self.assertFalse(torch.allclose(h1, eng.h_actor))
            h2 = eng.h_actor.clone()

            # Minor (<1s) out-of-order pipelined packet is ignored without resetting GRU hidden state.
            out_stale = eng.step(_sample_frame(session="s1", sim_t=10.0))
            self.assertFalse(out_stale["active"])
            self.assertTrue(out_stale.get("stale"))
            self.assertEqual(eng.episode_id, 0)
            self.assertEqual(eng.episode_steps, 2)
            self.assertTrue(torch.allclose(h2, eng.h_actor))

            # Genuine (>1s) backward sim_t triggers automatic episode + hidden-state reset.
            out3 = eng.step(_sample_frame(session="s1", sim_t=1.0))
            self.assertEqual(out3["episode_id"], 1)
            self.assertEqual(out3["step"], 1)

            # Session change triggers automatic reset.
            out4 = eng.step(_sample_frame(session="s2", sim_t=2.0))
            self.assertEqual(out4["episode_id"], 2)
            self.assertEqual(out4["step"], 1)

            # Non-in_game lifecycle returns inactive STOP/NONE and resets hidden state.
            out_ghost = eng.step(_sample_frame(session="s2", sim_t=2.1, lc="ghost"))
            self.assertFalse(out_ghost["active"])
            self.assertEqual(out_ghost["move"], 0)
            self.assertEqual(out_ghost["verb"], 0)
            self.assertEqual(float(eng.h_actor.abs().sum().item()), 0.0)

            # Explicit reset increments episode_id and zeroes hidden state.
            eng.step(_sample_frame(session="s2", sim_t=3.0))
            rst = eng.reset()
            self.assertTrue(rst["ok"])
            self.assertEqual(float(eng.h_actor.abs().sum().item()), 0.0)

    def test_same_frame_rpc_and_inventory_delta_confirms_glowberry_immediately(self) -> None:
        torch.manual_seed(13)
        model = ActorCritic(hidden_dim=32, arch="mlp")
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "mlp_glow.pt"
            save_checkpoint(ckpt, model, metadata={"stage": "unit"})
            eng = LivePolicyEngine.from_checkpoint(ckpt, device="cpu", deterministic=True)
            f1 = _sample_frame(session="s1", sim_t=10.0)
            f1["p"]["glow_cnt"] = 2
            eng.step(f1)
            self.assertEqual(eng.tracker.glow_rem, 0.0)

            # Next frame carries BOTH the batched EAT(wormlight_lesser) RPC AND the already-decremented glow_cnt=1!
            f2 = _sample_frame(
                session="s1",
                sim_t=10.1,
                rpcs=[{"rpc": "UseItemFromInvTile", "action": "EAT", "item": {"prefab": "wormlight_lesser"}}],
            )
            f2["p"]["glow_cnt"] = 1
            eng.step(f2)
            self.assertAlmostEqual(eng.tracker.glow_rem, 60.0, places=3)

            # Out-of-order pipelined case: newer frame (t=80.1) arrives first with glow_cnt=0,
            # then older frame (t=80.0) arrives carrying the batched EAT RPC -> still confirms glowberry!
            eng.reset()
            g1 = _sample_frame(session="s1", sim_t=79.9)
            g1["p"]["glow_cnt"] = 1
            eng.step(g1)
            g_newer = _sample_frame(session="s1", sim_t=80.1)
            g_newer["p"]["glow_cnt"] = 0
            eng.step(g_newer)
            self.assertEqual(eng.tracker.glow_rem, 0.0)
            g_older = _sample_frame(
                session="s1",
                sim_t=80.0,
                rpcs=[{"rpc": "UseItemFromInvTile", "action": "EAT", "item": {"prefab": "wormlight_lesser"}}],
            )
            g_older["p"]["glow_cnt"] = 1
            out_stale = eng.step(g_older)
            self.assertTrue(out_stale.get("stale"))
            self.assertGreater(eng.tracker.glow_rem, 59.0)

    def test_checkpoint_loads_and_serves_loopback_http(self) -> None:
        torch.manual_seed(11)
        model = ActorCritic(hidden_dim=64, arch="mlp")
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "mlp_http_test.pt"
            save_checkpoint(ckpt, model, metadata={"stage": "unit"})
            eng = LivePolicyEngine.from_checkpoint(ckpt, device="cpu", deterministic=True)
            self.assertEqual(eng.model.arch, "mlp")

            srv = create_policy_http_server(eng, host="127.0.0.1", port=0)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                # 1. GET /health
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as resp:
                    self.assertEqual(resp.status, 200)
                    health = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(health["ok"])
                    self.assertEqual(health["obs_dim"], OBS_DIM)
                    self.assertEqual(Path(health["ckpt_resolved"]).resolve(), ckpt.resolve())
                    self.assertTrue(isinstance(health["ckpt_sha256"], str) and len(health["ckpt_sha256"]) == 64)

                # 2. POST /act
                payload = json.dumps(_sample_frame(sim_t=5.0)).encode("utf-8")
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/act",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=3) as resp:
                    self.assertEqual(resp.status, 200)
                    act = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(act["ok"] and act["active"])
                    self.assertIn(act["move"], range(MOVE_ACTIONS))
                    self.assertIn(act["verb"], act["legal_verbs"])

                # 3. POST /reset
                req_r = urllib.request.Request(f"http://127.0.0.1:{port}/reset", data=b"{}", method="POST")
                with urllib.request.urlopen(req_r, timeout=3) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertTrue(json.loads(resp.read().decode("utf-8"))["ok"])

                # 4. Reject browser Origin header with 403
                req_bad = urllib.request.Request(
                    f"http://127.0.0.1:{port}/health",
                    headers={"Origin": "https://evil.example"},
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req_bad, timeout=3)
                self.assertEqual(ctx.exception.code, 403)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_live_clr8_passthrough_and_tapered_world7_fallback(self) -> None:
        tr = FrameObsTracker()
        # 1. Live `p.clr8` from adapter 0.19.67 populates obs[28:36] directly (arbitrary Ruins world!)
        fr_live = _sample_frame(sim_t=1.0)
        fr_live["p"]["x"] = 1234.5  # Completely outside World 7 coordinates!
        fr_live["p"]["z"] = -987.2
        fr_live["p"]["clr8"] = [0.25, 0.5, 0.75, 1.0, 0.0, 0.125, 0.625, 0.875]
        r_live = tr.extract_frame(fr_live)
        np.testing.assert_allclose(r_live.obs[28:36], fr_live["p"]["clr8"], atol=1e-6)

        # 2. Malformed `p.clr8` falls back safely to tapered World 7 footprint;
        # Trial #15's south-cliff spot (-638.5, 539.2) MUST report West ray (obs[32]) ~ 0.0 (not 0.90!)
        fr_legacy = _sample_frame(sim_t=2.0)
        fr_legacy["p"]["x"] = -638.5
        fr_legacy["p"]["z"] = 539.2
        fr_legacy["p"].pop("clr8", None)
        r_leg = tr.extract_frame(fr_legacy)
        self.assertLessEqual(float(r_leg.obs[32]), 0.02, "West ray at (-638.5, 539.2) must see south-notch cliff")
        self.assertGreater(float(r_leg.obs[28]), 0.75, "East ray at (-638.5, 539.2) must remain open")

    def test_stale_blood_puddles_and_atk_pst_tentacles_are_filtered_and_do_not_block_chest(self) -> None:
        tr = FrameObsTracker()
        chest = [{"id": "c1", "prefab": "minotaurchest", "x": -634.0, "z": 562.0}]

        # 1. Fresh minotaur_blood_big at t=10.0s IS visible (obs[131]=1, atk=0) and blocks chest_clear
        f0 = _sample_frame(sim_t=10.0)
        f0["p"]["x"], f0["p"]["z"] = -634.0, 563.5
        f0["ag"]["dead"] = True
        f0["loot"] = chest
        f0["tentacles"] = [{"id": "b1", "prefab": "minotaur_blood_big", "x": -633.5, "z": 562.0, "atk": False}]
        r0 = tr.extract_frame(f0)
        self.assertEqual(float(r0.obs[131]), 1.0)
        self.assertEqual(float(r0.obs[134]), 0.0)
        self.assertEqual(float(r0.obs[193]), 0.0, "Fresh blood puddle near chest blocks chest_clear")
        self.assertEqual(int(r0.verb_mask[17]), 0)

        # 2. Once a real bigshadowtentacle emerges at the same spot (t=10.7s), blood puddle is deduplicated
        f1 = _sample_frame(sim_t=10.7)
        f1["p"]["x"], f1["p"]["z"] = -634.0, 563.5
        f1["ag"]["dead"] = True
        f1["loot"] = chest
        f1["tentacles"] = [
            {"id": "b1", "prefab": "minotaur_blood_big", "x": -633.5, "z": 562.0, "atk": False},
            {"id": "t1", "prefab": "bigshadowtentacle", "x": -633.5, "z": 562.0, "anim": "atk_pre", "atk": True},
        ]
        r1 = tr.extract_frame(f1)
        self.assertEqual(float(r1.obs[131]), 1.0)
        self.assertEqual(float(r1.obs[134]), 1.0)
        self.assertEqual(float(r1.obs[135]), 0.0, "Blood puddle under emerged tentacle must not occupy slot 2")

        # 3. After t > 11.2s (stale blood decal) + baited tentacle enters atk_pst -> BOTH filtered & chest unlocks!
        f2 = _sample_frame(sim_t=15.0)
        f2["p"]["x"], f2["p"]["z"] = -634.0, 563.5
        f2["p"]["hands"] = "lantern"
        f2["p"]["lantern_pct"] = 0.8
        f2["ag"]["dead"] = True
        f2["loot"] = chest
        f2["tentacles"] = [
            {"id": "b1", "prefab": "minotaur_blood_big", "x": -633.5, "z": 562.0, "atk": False},
            {"id": "t1", "prefab": "bigshadowtentacle", "x": -633.5, "z": 562.0, "anim": "atk_pst", "atk": False},
        ]
        r2 = tr.extract_frame(f2)
        self.assertEqual(float(r2.obs[131]), 0.0, "Stale blood decal and atk_pst tentacle must be filtered out")
        self.assertEqual(float(r2.obs[193]), 1.0, "Chest must report clear once real tentacle enters atk_pst")
        self.assertEqual(int(r2.verb_mask[17]), 1, "OPEN_CHEST must unmask once real tentacle despawns")

        # 4. AG `atk_pre` (0.20s start of every ram windup before `paw_loop`) maps to PawLoop (slot 2 -> obs[47])
        f3 = _sample_frame(sim_t=16.0)
        f3["ag"]["anim"] = "atk_pre"
        r3 = tr.extract_frame(f3)
        self.assertEqual(float(r3.obs[47]), 1.0, "AG atk_pre must map to PawLoop (obs[47]) for +200ms dodge warning")
        self.assertEqual(float(r3.obs[49]), 0.0)

        # 5. Native client `can_see=False` overrides geometric flower light radius on AG and shadows (adapter >= 0.19.68)
        f4 = _sample_frame(sim_t=17.0)
        f4["ag"]["can_see"] = False
        f4["shadows"] = [
            {"id": "s1", "prefab": "terrorbeak", "x": -634.0, "z": 562.0, "atk": False, "can_hit": True, "can_see": False},
            {"id": "s2", "prefab": "crawlinghorror", "x": -633.0, "z": 562.0, "atk": False, "can_hit": True, "can_see": True},
        ]
        r4 = tr.extract_frame(f4)
        self.assertEqual(int(r4.verb_mask[1]), 0, "ag.can_see=False must mask V_ATTACK_AG even near flower_cave edge")
        self.assertEqual(int(r4.verb_mask[2]), 0, "beak.can_see=False must mask V_ATTACK_BEAK")
        self.assertEqual(int(r4.verb_mask[3]), 1, "crawler.can_see=True must allow V_ATTACK_CRAWLER")
        self.assertEqual(float(r4.obs[95 + 7]), 0.0, "shadow obs can_see slot must reflect native can_see=False")
        self.assertEqual(float(r4.obs[95 + 9 + 7]), 1.0, "shadow obs can_see slot must reflect native can_see=True")

        # 6. Falling ruins_cavein_obstacle (y > 0.3 / anim=fall*) must report barrier=0.0 matching arena.rs
        f5 = _sample_frame(sim_t=18.0)
        f5["pillars"] = [
            {"id": "c1", "prefab": "ruins_cavein_obstacle", "x": -635.0, "z": 545.0, "y": 14.0, "anim": "fall1", "barrier": True},
            {"id": "p1", "prefab": "pillar_ruins", "x": -646.0, "z": 550.0, "y": 0.0, "barrier": True},
        ]
        r5 = tr.extract_frame(f5)
        self.assertEqual(float(r5.obs[59 + 4]), 1.0, "Falling cave-in must sort into slot 0 with falling=1")
        self.assertEqual(float(r5.obs[59 + 5]), 0.0, "Falling cave-in must emit barrier=0 (matching arena.rs)")
        self.assertEqual(float(r5.obs[59 + 6 + 4]), 0.0)
        self.assertEqual(float(r5.obs[59 + 6 + 5]), 1.0, "Settled permanent pillar keeps barrier=1")

        # 7. Distant off-island corridor flower_cave (> 18u) must not populate obs[150..156] during dark windows
        f6 = _sample_frame(sim_t=19.0)
        f6["p"]["x"], f6["p"]["z"] = -643.5, 576.8
        f6["lights"] = [
            {"id": "far1", "prefab": "flower_cave", "x": -648.1, "z": 595.6, "r": 11.58},
            {"id": "far2", "prefab": "flower_cave", "x": -640.2, "z": 608.8, "r": 11.58},
        ]
        r6 = tr.extract_frame(f6)
        self.assertEqual(float(r6.obs[152]), 0.0, "Off-arena 19.4u flower_cave must not leak into fl0 radius")
        self.assertEqual(float(r6.obs[155]), 0.0, "Off-arena 32.2u flower_cave must not leak into fl1 radius")
        f6["lights"].append({"id": "near1", "prefab": "flower_cave", "x": -640.0, "z": 569.4, "r": 11.58})
        r6_near = tr.extract_frame(f6)
        self.assertGreater(float(r6_near.obs[152]), 0.8, "In-arena 8.2u flower_cave populates fl0 cleanly")

        # 8. AG stun_loop <-> stun_hit (and atk_pre -> paw_loop) must not reset obs[56] state_timer
        f7a = _sample_frame(sim_t=30.0)
        f7a["ag"]["anim"] = "stun_loop"
        r7a = tr.extract_frame(f7a)
        self.assertAlmostEqual(float(r7a.obs[56]), 0.0, places=4)
        f7b = _sample_frame(sim_t=32.5)
        f7b["ag"]["anim"] = "stun_hit"
        r7b = tr.extract_frame(f7b)
        self.assertAlmostEqual(float(r7b.obs[56]), 0.25, places=4, msg="stun_hit must preserve stun_loop timer")
        f7c = _sample_frame(sim_t=35.0)
        f7c["ag"]["anim"] = "stun_loop"
        r7c = tr.extract_frame(f7c)
        self.assertAlmostEqual(float(r7c.obs[56]), 0.50, places=4, msg="returning to stun_loop must keep climbing")
        f7d = _sample_frame(sim_t=35.5)
        f7d["ag"]["anim"] = "stun_pst"
        r7d = tr.extract_frame(f7d)
        self.assertAlmostEqual(float(r7d.obs[56]), 0.0, places=4, msg="stun_pst must reset state_timer")

    def test_fresh_world_coords_dropperwebs_and_thulecite_kit_parity(self) -> None:
        from sim.train.dataset import V_EQUIP_HAMBAT

        tr = FrameObsTracker()
        # 1. Fresh Ruins world far from World 7 (-632.6, 562.7): Phase 2 leap lock must stay purely relative!
        fx, fz = 320.0, -210.0
        for step_i, t_val in enumerate((10.0, 10.6, 11.1, 11.4)):
            fr = _sample_frame(sim_t=t_val, px=fx, pz=fz, hands="ruins_bat")
            fr["p"].pop("hambat_pct", None)
            fr["p"]["hands_pct"] = 0.88
            fr["p"]["head"] = "ruinshat"
            fr["p"]["head_pct"] = 0.72
            fr["p"]["body"] = "armorruins"
            fr["p"]["body_pct"] = 0.95
            fr["p"]["hats"] = 0
            fr["p"]["clr8"] = [0.6, 0.7, 0.8, 0.9, 0.8, 0.7, 0.6, 0.5]
            fr["ag"]["x"] = fx + 6.0
            fr["ag"]["z"] = fz - 4.0
            fr["ag"]["p2"] = True
            fr["ag"]["anim"] = "jump_atk_pre" if step_i < 3 else "jump_atk_loop"
            if step_i == 0:
                fr["dropperwebs"] = [{"id": "dw1", "x": fx + 10.0, "z": fz}]
            res = tr.extract_frame(fr)

            # Holding ruins_bat -> melee slot obs[11]=1.0, obs[14]=0.88, EQUIP_HAMBAT=0
            self.assertEqual(float(res.obs[11]), 1.0)
            self.assertAlmostEqual(float(res.obs[14]), 0.88, places=5)
            self.assertEqual(int(res.verb_mask[V_EQUIP_HAMBAT]), 0)
            # Ruinshat + Armorruins -> armor_pct=0.95, total_armor=2 (obs[17]=0.5)
            self.assertAlmostEqual(float(res.obs[16]), 0.95, places=5)
            self.assertAlmostEqual(float(res.obs[17]), 0.5, places=5)
            # Dropperwebs: real distance 10/25=0.4 when present, clean 2.0 when absent (never World 7!)
            if step_i == 0:
                self.assertAlmostEqual(float(res.obs[195]), 0.4, places=5)
            else:
                self.assertAlmostEqual(float(res.obs[195]), 2.0, places=5)
            # Leap locked at t>=11.0 (ag_el>=1.0s) must stay cleanly bounded (|obs[57..58]| <= 1.0)
            if step_i >= 2:
                self.assertLessEqual(abs(float(res.obs[57])), 1.0)
                self.assertLessEqual(abs(float(res.obs[58])), 1.0)
                self.assertGreater(abs(float(res.obs[57])) + abs(float(res.obs[58])), 0.01)

        # 2. Missing melee weapon (`has_melee=False` or absent `hambat_pct` while holding lantern) must NEVER unmask EQUIP_HAMBAT!
        fr_none = _sample_frame(sim_t=12.0, px=fx, pz=fz, hands="lantern")
        fr_none["p"].pop("hambat_pct", None)
        fr_none["p"]["has_melee"] = False
        r_none = tr.extract_frame(fr_none)
        self.assertEqual(float(r_none.obs[11]), 0.0)
        self.assertEqual(float(r_none.obs[14]), 0.0)
        self.assertEqual(int(r_none.verb_mask[V_EQUIP_HAMBAT]), 0)

        # 3. Carried melee weapon while holding lantern (`has_melee=True, melee_pct=0.91`) unmasks EQUIP_HAMBAT!
        fr_bag = _sample_frame(sim_t=12.1, px=fx, pz=fz, hands="lantern")
        fr_bag["p"].pop("hambat_pct", None)
        fr_bag["p"]["has_melee"] = True
        fr_bag["p"]["melee_pct"] = 0.91
        fr_bag["p"]["head"] = "molehat"  # non-armor hat fuel must not count as armor
        fr_bag["p"]["head_pct"] = 0.90
        fr_bag["p"]["body"] = "armorruins"
        fr_bag["p"]["body_pct"] = 0.80
        fr_bag["p"]["hats"] = 0
        r_bag = tr.extract_frame(fr_bag)
        self.assertEqual(float(r_bag.obs[11]), 0.0)
        self.assertAlmostEqual(float(r_bag.obs[14]), 0.91, places=5)
        self.assertEqual(int(r_bag.verb_mask[V_EQUIP_HAMBAT]), 1)
        self.assertAlmostEqual(float(r_bag.obs[16]), 0.80, places=5)
        self.assertAlmostEqual(float(r_bag.obs[17]), 0.25, places=5)


if __name__ == "__main__":
    unittest.main()
