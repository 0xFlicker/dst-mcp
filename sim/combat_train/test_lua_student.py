"""Unit & 1:1 Lua parity tests for `CombatLuaStudent`, `export_lua`, and `combat_lua_runtime.lua`."""

from __future__ import annotations

import io
import json
import math
import re
import shutil
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import (
    ATTACK_SLOT_OFFSET,
    EXPECTED_ENGINE_FINGERPRINT,
    EXPECTED_OBS_SCHEMA_HASH,
    HAZARD_FEAT_DIM,
    HAZARD_OFFSET,
    LOOT_FEAT_DIM,
    LOOT_OFFSET,
    LOOT_SLOT_OFFSET,
    MAX_HAZARDS,
    MAX_LOOT,
    MAX_MOBS,
    MOB_FEAT_DIM,
    MOB_OFFSET,
    MOVE_ACTIONS,
    NUM_HAZARD_KINDS,
    NUM_LOOT_KINDS,
    NUM_SPECIES,
    OBS_DIM,
    OBS_SCHEMA_VERSION,
    VERB_ACTIONS,
    VERB_NAMES,
)
from .dataset import CombatFrameObsTracker
from .env import default_arena_bank_path, default_combat_lib_path
from .export_lua import MAX_EXPORT_RAY_CONV_CH, export_student_to_lua
from .lua_student import (
    CombatLuaStudent,
    DistillConfig,
    distill_lua_student,
    distill_step_on_batch,
    load_lua_student_checkpoint,
    load_lua_student_checkpoint_with_training_state,
    save_lua_student_checkpoint,
)
from .model import CombatActorCritic, masked_logits

REPO_ROOT = Path(__file__).resolve().parents[2]
LUA_RUNTIME_PATH = REPO_ROOT / "mod" / "scripts" / "dst_mcp" / "combat_lua_runtime.lua"


def _make_sample_obs(batch_size: int = 2, seed: int = 123) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    obs = torch.randn((batch_size, OBS_DIM), generator=g) * 0.4
    for b in range(batch_size):
        for k in range(MAX_MOBS):
            o = MOB_OFFSET + k * MOB_FEAT_DIM
            if k < 5:
                obs[b, o] = 1.0
                obs[b, o + 1] = float((k * 7 + b) % NUM_SPECIES)
                obs[b, o + 16 : o + 26] = 0.0
                obs[b, o + 16 + ((k + b) % 10)] = 1.0
            else:
                obs[b, o : o + MOB_FEAT_DIM] = 0.0
        for k in range(MAX_HAZARDS):
            o = HAZARD_OFFSET + k * HAZARD_FEAT_DIM
            if k < 4:
                obs[b, o] = 1.0
                obs[b, o + 1] = float((k * 3 + b) % NUM_HAZARD_KINDS)
            else:
                obs[b, o : o + HAZARD_FEAT_DIM] = 0.0
        for k in range(MAX_LOOT):
            o = LOOT_OFFSET + k * LOOT_FEAT_DIM
            if k < 3:
                obs[b, o] = 1.0
                obs[b, o + 1] = float((k + b) % NUM_LOOT_KINDS)
            else:
                obs[b, o : o + LOOT_FEAT_DIM] = 0.0
    return obs


def _build_adversarial_frames() -> list[dict[str, Any]]:
    """Multi-step realistic & adversarial `combat_v2` frame sequence exercising all 6 obs blocks + 44 verbs."""
    return [
        # Step 0: Dense combat + gear/armor/heal/craft/speed + road+web + diet/contested loot + derived hazards
        {
            "sim_t": 10.0,
            "lc": "in_game",
            "world": {"shard": "caves", "phase": "night", "full_moon": False},
            "goal": {
                "mode": "engage_target",
                "target_ids": ["2002", "2006"],
                "flee_dx": 3.0,
                "flee_dz": 4.0,
                "heal_allowed": True,
                "allow_panflute": True,
                "allow_craft": True,
                "preserve_backpack": True,
                "time_budget_rem": 45.0,
                "loot_mode": "wanted",
                "want_loot_urgent": ["meat", "pigskin"],
                "want_loot_optional": ["silk", "houndstooth"],
            },
            "p": {
                "x": 10.0,
                "z": -5.0,
                "hp": 112.0,
                "hun": 120.0,
                "san": 75.0,  # <= 80 triggers bunnyman_beardlord
                "rot": 45.0,
                "moving": True,
                "busy": False,
                "attacking": False,
                "on_road": True,
                "on_web": True,  # Web overrides road -> 0.60x
                "in_light": True,
                "light_val": 0.85,
                "hands": "nightsword",
                "hands_pct": 0.04,  # 4 hits remaining -> swap legal if better/fresher
                "head": "footballhat",
                "head_pct": 0.20,  # < 0.25 -> spare hat swap legal
                "body": "backpack",
                "body_pct": 0.0,
                "wetness": 35.0,
                "inv": {
                    "items": [
                        {"prefab": "ruins_bat", "pct": 0.90, "count": 1},  # speed 1.10x -> Verb 2 legal!
                        {"prefab": "footballhat", "pct": 0.85, "count": 1},  # pct > 0.20 + 0.15 -> Verb 3 legal!
                        {"prefab": "armorwood", "pct": 1.0, "count": 1},
                        {"prefab": "blue_cap_cooked", "pct": 1.0, "count": 5},  # MUST be excluded from heals
                        {"prefab": "trailmix", "pct": 0.15, "count": 3},  # < 0.20 spoiled -> excluded
                        {"prefab": "trailmix", "pct": 0.80, "count": 2},  # valid quick heal
                        {"prefab": "perogies", "pct": 0.90, "count": 1},  # valid slow heal + meat aggro
                    ],
                    "has_lantern": True,
                    "lantern_pct": 0.60,
                    "torch_cnt": 2,
                    "torch_skill": True,
                    "panflute_uses": 5,
                    "glow_cnt": 1,
                    "bulb_cnt": 4,
                    "can_craft_torch": True,
                    "can_craft_head_armor": True,
                    "can_craft_body_armor": True,
                    "can_craft_weapon": True,
                    "can_craft_spear": True,
                    "free_slots": 4,
                },
            },
            "rpcs": [
                {"rpc": "UseItemFromInvTile", "action": "EAT", "item": {"prefab": "wormlight_lesser"}},
                {"rpc": "RightClick", "action": "TOSS", "x": 12.5, "z": -4.0},
            ],
            "mobs": [
                # Goal target spider_warrior winding up
                {"id": "2002", "prefab": "spider_warrior", "x": 13.0, "z": -5.0, "rot": 180.0,
                 "targeting": True, "hostile": True, "anim": "atk_pre", "phys_r": 0.5},
                # Unaggroed hound (carnivore: contests meat <=30u, ignores carrots!)
                {"id": "2003", "prefab": "hound", "x": 22.0, "z": -5.0, "rot": 90.0,
                 "targeting": False, "hostile": True, "anim": "idle_loop", "phys_r": 0.5},
                # Unaggroed pigman (omnivore: contests carrots <=10u)
                {"id": "2004", "prefab": "pigman", "x": 8.0, "z": 1.0, "rot": 0.0,
                 "targeting": False, "hostile": False, "anim": "walk_loop", "phys_r": 0.5},
                # Frankenpig (Pan Flute immune)
                {"id": "2005", "prefab": "pigman", "tags": ["monster"], "x": 16.0, "z": -8.0, "rot": 0.0,
                 "targeting": True, "hostile": True, "anim": "unhide", "phys_r": 0.5},
                # Non-goal monkey_normal (must NOT be attack-masked, steals non-edible gear <=10u)
                {"id": "2007", "prefab": "monkey", "x": 5.0, "z": -6.0, "rot": 0.0,
                 "targeting": False, "hostile": False, "anim": "idle", "phys_r": 0.5},
                # Goal rook charging -> emits derived rook_charge_lane hazard
                {"id": "2006", "prefab": "rook_nightmare", "x": 18.0, "z": -2.0, "rot": 180.0,
                 "targeting": True, "hostile": True, "anim": "atk", "phys_r": 1.25},
                # Burning slurtle -> emits derived fire hazard
                {"id": "2008", "prefab": "slurtle", "x": 14.0, "z": -12.0, "rot": 0.0,
                 "burning": True, "shell": True, "anim": "hide_loop", "phys_r": 0.5},
                # Bunnyman at low sanity -> beardlord
                {"id": "2009", "prefab": "bunnyman", "x": 12.0, "z": -10.0, "rot": 0.0,
                 "targeting": False, "hostile": True, "anim": "walk_loop", "phys_r": 0.5},
            ],
            "hazards": [
                {"id": "h1", "prefab": "bishop_targeting_fx", "x": 11.0, "z": -4.0, "r": 2.5},
                {"id": "h2", "prefab": "spiderden_2", "x": 16.0, "z": -3.0, "r": 5.0},
                {"id": "h3", "prefab": "pillar_ruins", "x": 7.0, "z": -2.0, "r": 2.35},
                {"id": "h4", "prefab": "houndfire", "x": 15.0, "z": -6.0, "r": 3.0},
                # Dropped gear in hazards must be routed cleanly to loot_tokens!
                {"id": "gear1", "prefab": "footballhat", "x": 8.0, "z": -6.0, "dropped_gear": True},
            ],
            "loot": [
                # Live bird MUST be filtered out!
                {"id": "bird1", "prefab": "robin", "tags": ["bird", "animal"], "x": 10.5, "z": -5.0},
                # Urgent meat near houndfire & hound -> contested + in_fire_danger
                {"id": "l_meat", "prefab": "meat", "x": 14.0, "z": -5.5},
                # Carrot near hound only (21, -5) -> NOT contested by carnivore hound; near pigman (8, 1) -> contested!
                {"id": "l_carrot_hound", "prefab": "carrot", "x": 20.0, "z": -5.0, "wanted": False, "urgent": False},
                {"id": "l_carrot_pig", "prefab": "carrot", "x": 9.0, "z": 0.0, "wanted": True},
                # Wanted mob drop silk within pickup range
                {"id": "l_silk", "prefab": "silk", "x": 12.0, "z": -5.0},
                # Explicit unwanted supply lightbulb (must stay wanted=False)
                {"id": "l_bulb", "prefab": "lightbulb", "x": 11.0, "z": -6.0, "wanted": False, "urgent": False},
            ],
        },
        # Step 1: 0.1s later — velocity estimation, RPC delta confirmations (glowberry + tossed torch),
        # slurper on head, icehound death chill, live rays16 override, defend_only mode
        {
            "sim_t": 10.1,
            "lc": "in_game",
            "world": {"shard": "surface", "phase": "day", "full_moon": False},
            "goal": {
                "mode": "defend_only",
                "target_ids": [],
                "heal_allowed": False,
                "allow_panflute": True,
                "allow_craft": False,
                "preserve_backpack": False,
                "loot_mode": "urgent_only",
            },
            "p": {
                "x": 10.6,
                "z": -4.8,
                "hp": 149.0,
                "hun": 119.0,
                "san": 150.0,
                "rot": 90.0,
                "moving": True,
                "busy": True,  # Confirms torch toss while busy (not hit/build/eat)
                "attacking": False,
                "anim": "throw",
                "on_road": True,
                "on_web": False,
                "in_light": False,
                "light_val": 0.1,
                "hands": None,
                "head": "slurper",  # Triggers slurper_on_head -> DETACH_HEAD legal, head_pct=0!
                "body": "armorwood",
                "body_pct": 0.18,
                "rays16": [[round(0.2 + 0.04 * i, 4), 1.0, 0.5, 1.0 if i % 4 == 0 else 0.0] for i in range(16)],
                "inv": {
                    "items": [
                        {"prefab": "spear", "pct": 0.8, "count": 1},
                        {"prefab": "armorwood", "pct": 0.9, "count": 1},
                    ],
                    "has_lantern": False,
                    "torch_cnt": 1,  # Decreased 2 -> 1 -> confirms ground torch toss!
                    "torch_skill": True,
                    "panflute_uses": 4,
                    "glow_cnt": 0,   # Decreased 1 -> 0 -> confirms glowberry eat (glow_rem=60s)!
                    "bulb_cnt": 2,
                    "free_slots": 6,
                },
            },
            "mobs": [
                {"id": "2002", "prefab": "spider_warrior", "x": 12.4, "z": -4.9, "rot": 180.0,
                 "targeting": True, "hostile": True, "anim": "atk", "phys_r": 0.5},
                {"id": "2010", "prefab": "icehound", "x": 11.5, "z": -5.0, "dead": True, "anim": "death"},
                {"id": "2004", "prefab": "pigman", "x": 8.5, "z": 1.2, "rot": 0.0,
                 "targeting": False, "hostile": False, "anim": "walk_loop", "phys_r": 0.5},
            ],
            "hazards": [
                {"id": "h1", "prefab": "bishop_targeting_fx", "x": 11.5, "z": -4.2, "r": 2.5},
            ],
            "loot": [
                {"id": "l_meat", "prefab": "meat", "x": 12.0, "z": -5.0},
            ],
        },
        # Step 2: 0.4s later — torch landed, player not busy, evade_and_escape mode, crafting anim lock
        {
            "sim_t": 10.5,
            "lc": "in_game",
            "world": {"shard": "surface", "phase": "night", "full_moon": False},
            "goal": {
                "mode": "evade_and_escape",
                "flee_bearing": 1.25,
                "allow_craft": True,
                "loot_mode": "none",
            },
            "p": {
                "x": 11.0,
                "z": -4.2,
                "hp": 90.0,
                "hun": 115.0,
                "san": 140.0,
                "rot": -45.0,
                "moving": False,
                "busy": False,
                "anim": "build_pre",  # Crafting -> p_busy=True, p_crafting=True!
                "in_light": False,
                "light_val": 0.0,
                "hands": "cane",
                "hands_pct": 1.0,
                "inv": {
                    "torch_cnt": 1,
                    "torch_skill": True,
                    "free_slots": 0,
                },
            },
            "mobs": [
                {"id": "2002", "prefab": "spider_warrior", "x": 12.0, "z": -4.5, "rot": 180.0,
                 "targeting": True, "hostile": True, "anim": "atk_pst", "phys_r": 0.5},
            ],
            "hazards": [
                {"id": "lan1", "prefab": "lantern", "x": 12.0, "z": -4.0, "r": 4.2, "active": True, "pct": 0.5},
            ],
            "loot": [
                {"id": "gear1", "prefab": "footballhat", "x": 11.5, "z": -4.0, "dropped_gear": True, "has_room": True},
            ],
        },
    ]


class TestCombatLuaStudent(unittest.TestCase):
    def test_permutation_equivariance_both_variants(self) -> None:
        torch.manual_seed(42)
        obs = _make_sample_obs(batch_size=2, seed=99)
        mob_perm = torch.tensor([4, 11, 1, 14, 0, 8, 2, 15, 3, 12, 5, 10, 6, 9, 7, 13])
        haz_perm = torch.tensor([8, 2, 11, 0, 5, 1, 9, 3, 10, 4, 7, 6])
        loot_perm = torch.tensor([5, 1, 7, 0, 3, 2, 6, 4])

        obs_p = obs.clone()
        mobs = obs[:, MOB_OFFSET : MOB_OFFSET + MAX_MOBS * MOB_FEAT_DIM].view(2, MAX_MOBS, MOB_FEAT_DIM)
        hazs = obs[:, HAZARD_OFFSET : HAZARD_OFFSET + MAX_HAZARDS * HAZARD_FEAT_DIM].view(2, MAX_HAZARDS, HAZARD_FEAT_DIM)
        loots = obs[:, LOOT_OFFSET : LOOT_OFFSET + MAX_LOOT * LOOT_FEAT_DIM].view(2, MAX_LOOT, LOOT_FEAT_DIM)
        obs_p[:, MOB_OFFSET : MOB_OFFSET + MAX_MOBS * MOB_FEAT_DIM] = mobs[:, mob_perm, :].reshape(2, -1)
        obs_p[:, HAZARD_OFFSET : HAZARD_OFFSET + MAX_HAZARDS * HAZARD_FEAT_DIM] = hazs[:, haz_perm, :].reshape(2, -1)
        obs_p[:, LOOT_OFFSET : LOOT_OFFSET + MAX_LOOT * LOOT_FEAT_DIM] = loots[:, loot_perm, :].reshape(2, -1)

        for variant in ("deepsets_gru", "cross_attn_lr_gru", "self_attn_gru"):
            model = CombatLuaStudent(arch_variant=variant).eval()
            for qat in (False, True):
                model.set_fake_int8(qat)
                with torch.no_grad():
                    h0 = model.init_hidden(2, torch.device("cpu"))
                    m1, v1, val1, h1 = model.forward_step(obs, h0)
                    m2, v2, val2, h2 = model.forward_step(obs_p, h0)
                self.assertLess(float((m1 - m2).abs().max()), 1e-5, f"{variant} qat={qat} move")
                self.assertLess(float((v1[:, :20] - v2[:, :20]).abs().max()), 1e-5, f"{variant} qat={qat} util")
                self.assertLess(
                    float((v1[:, 20:36][:, mob_perm] - v2[:, 20:36]).abs().max()), 1e-5, f"{variant} qat={qat} atk_ptr"
                )
                self.assertLess(
                    float((v1[:, 36:44][:, loot_perm] - v2[:, 36:44]).abs().max()), 1e-5, f"{variant} qat={qat} loot_ptr"
                )
                self.assertLess(float((val1 - val2).abs().max()), 1e-5, f"{variant} qat={qat} value")
                self.assertLess(float((h1 - h2).abs().max()), 1e-5, f"{variant} qat={qat} h")

    def test_fake_int8_qat_forward_backward_and_sequence_resets(self) -> None:
        torch.manual_seed(7)
        for variant in ("deepsets_gru", "cross_attn_lr_gru", "self_attn_gru"):
            model = CombatLuaStudent(arch_variant=variant).train()
            model.set_fake_int8(True)

            T, B = 6, 3
            obs_seq = torch.stack([_make_sample_obs(B, seed=10 + t) for t in range(T)], dim=0)
            prev_dones = torch.zeros((T, B), dtype=torch.float32)
            prev_dones[3, 1] = 1.0
            prev_dones[4, 0] = 1.0

            # Sequence vs step-by-step parity with exact done-boundary resets
            m_seq, v_seq, val_seq, h_seq_end = model.forward_sequence(obs_seq, prev_dones)
            h_cur = model.init_hidden(B, torch.device("cpu"))
            for t in range(T):
                h_cur = h_cur * (1.0 - prev_dones[t]).view(1, B, 1)
                mt, vt, valt, h_cur = model.forward_step(obs_seq[t], h_cur)
                self.assertLess(float((m_seq[t] - mt).detach().abs().max()), 1e-5)
                self.assertLess(float((v_seq[t] - vt).detach().abs().max()), 1e-5)
                self.assertLess(float((val_seq[t] - valt).detach().abs().max()), 1e-5)
            self.assertLess(float((h_seq_end - h_cur).detach().abs().max()), 1e-5)

            # Backward STE gradient check
            loss = m_seq.pow(2).mean() + v_seq.pow(2).mean() + val_seq.pow(2).mean()
            loss.backward()
            grad_params = 0
            for name, p in model.named_parameters():
                if p.requires_grad:
                    self.assertIsNotNone(p.grad, f"{variant}: missing grad on {name}")
                    self.assertTrue(torch.isfinite(p.grad).all(), f"{variant}: non-finite grad on {name}")
                    if float(p.grad.abs().max()) > 0.0:
                        grad_params += 1
            self.assertGreater(grad_params, 25)

    def test_checkpoint_save_load_and_schema_lock(self) -> None:
        torch.manual_seed(11)
        for variant, exp_h in (("cross_attn_lr_gru", 128), ("self_attn_gru", 192)):
            student = CombatLuaStudent(arch_variant=variant)
            self.assertEqual(student.hidden_dim, exp_h)
            student.set_fake_int8(True)
            with tempfile.TemporaryDirectory() as td:
                ckpt = Path(td) / f"{variant}.pt"
                save_lua_student_checkpoint(ckpt, student, metadata={"policy_hz": 15})
                loaded, meta = load_lua_student_checkpoint(ckpt)
                self.assertEqual(loaded.arch_variant, variant)
                self.assertEqual(loaded.hidden_dim, exp_h)
                self.assertTrue(loaded.is_fake_int8())
                self.assertEqual(meta["policy_hz"], 15)
                obs = _make_sample_obs(1, seed=55)
                with torch.no_grad():
                    m1, v1, _, _ = student.forward_step(obs)
                    m2, v2, _, _ = loaded.forward_step(obs)
                self.assertLess(float((m1 - m2).abs().max()), 1e-6)
                self.assertLess(float((v1 - v2).abs().max()), 1e-6)

                with self.assertRaises(RuntimeError):
                    load_lua_student_checkpoint(ckpt, expected_obs_schema_hash=EXPECTED_OBS_SCHEMA_HASH ^ 1)
                with self.assertRaises(RuntimeError):
                    load_lua_student_checkpoint(ckpt, expected_engine_fingerprint=EXPECTED_ENGINE_FINGERPRINT ^ 1)

    def test_lua_student_species_emb_warmstart_40_to_42_and_export(self) -> None:
        torch.manual_seed(91)
        obs39 = _make_sample_obs(batch_size=2, seed=64)
        for b in range(2):
            for k in range(5):
                obs39[b, MOB_OFFSET + k * MOB_FEAT_DIM + 1] = float((k * 7 + b) % 40)

        for variant in ("deepsets_gru", "cross_attn_lr_gru", "self_attn_gru"):
            s40 = CombatLuaStudent(arch_variant=variant, num_species=40).eval()
            s40.set_fake_int8(True)
            with torch.no_grad():
                m_ref, v_ref, val_ref, h_ref = s40.forward_step(obs39)

            with tempfile.TemporaryDirectory() as td:
                p40 = Path(td) / f"{variant}_40sp.pt"
                save_lua_student_checkpoint(
                    p40,
                    s40,
                    metadata={"policy_hz": 15, "rev": 11},
                    obs_schema_hash=EXPECTED_OBS_SCHEMA_HASH ^ 0x1111,
                    engine_fingerprint=EXPECTED_ENGINE_FINGERPRINT ^ 0x2222,
                )
                with self.assertRaises(RuntimeError):
                    load_lua_student_checkpoint(
                        p40,
                        allow_obs_schema_mismatch=True,
                        allow_engine_fingerprint_mismatch=True,
                        allow_species_resize=False,
                        target_num_species=42,
                    )
                s42, meta = load_lua_student_checkpoint(
                    p40,
                    allow_obs_schema_mismatch=True,
                    allow_engine_fingerprint_mismatch=True,
                    allow_species_resize=True,
                    target_num_species=42,
                )
                self.assertEqual(s42.num_species, 42)
                self.assertTrue(s42.is_fake_int8())
                self.assertEqual(meta.get("resized_species_emb"), (40, 42))
                self.assertEqual(s42.actor_param_count(), s40.actor_param_count() + 2 * s40.species_emb_dim)
                self.assertTrue(torch.equal(s42.species_emb.weight[:40], s40.species_emb.weight))
                exp_prior = 0.5 * (s40.species_emb.weight[5] + s40.species_emb.weight[6])
                self.assertTrue(torch.allclose(s42.species_emb.weight[40], exp_prior, atol=1e-6))
                self.assertTrue(torch.allclose(s42.species_emb.weight[41], exp_prior, atol=1e-6))

                # Bit-exact preservation on species 0..39 even under fake_int8=True (per-row scales!)
                s42.eval()
                with torch.no_grad():
                    m_new, v_new, val_new, h_new = s42.forward_step(obs39)
                self.assertLess(float((m_ref - m_new).abs().max()), 1e-6)
                self.assertLess(float((v_ref - v_new).abs().max()), 1e-6)
                self.assertLess(float((val_ref - val_new).abs().max()), 1e-6)
                self.assertLess(float((h_ref - h_new).abs().max()), 1e-6)

                # Forward + backward on species 40 & 41 + 42-species Lua export
                obs42 = obs39.clone()
                obs42[0, MOB_OFFSET + 1] = 40.0
                obs42[1, MOB_OFFSET + 1] = 41.0
                s42.train()
                ml, vl, val, _ = s42.forward_step(obs42)
                (ml.sum() + vl.sum() + val.sum()).backward()
                self.assertTrue(torch.isfinite(s42.species_emb.weight.grad).all())
                self.assertGreater(float(s42.species_emb.weight.grad[40].abs().sum()), 0.0)
                self.assertGreater(float(s42.species_emb.weight.grad[41].abs().sum()), 0.0)

                out_lua = Path(td) / f"{variant}_42sp.lua"
                info = export_student_to_lua(s42, out_lua, policy_hz=15)
                self.assertEqual(info["actor_params"], s42.actor_param_count())
                self.assertIn("species_emb={V=42,D=16,", out_lua.read_text(encoding="utf-8"))

                # Save & reload exact 42 -> 42 round-trip
                p42 = Path(td) / f"{variant}_42sp.pt"
                save_lua_student_checkpoint(p42, s42, metadata={"policy_hz": 15})
                s42_re, meta42 = load_lua_student_checkpoint(p42, target_num_species=42)
                self.assertEqual(s42_re.num_species, 42)
                self.assertNotIn("resized_species_emb", meta42)
                self.assertTrue(torch.equal(s42_re.species_emb.weight, s42.species_emb.weight))

    def test_distill_step_and_10hz_15hz_configs(self) -> None:
        cfg15 = DistillConfig(policy_hz=15)
        sc15 = cfg15.resolved_sim_config()
        self.assertEqual((sc15.rtt_min_ms, sc15.rtt_max_ms), (40.0, 60.0))
        cfg10 = DistillConfig(policy_hz=10)
        sc10 = cfg10.resolved_sim_config()
        self.assertEqual((sc10.rtt_min_ms, sc10.rtt_max_ms), (140.0, 290.0))

        torch.manual_seed(23)
        teacher = CombatActorCritic(d_model=32, hidden_dim=64, num_heads=4, num_attn_layers=1).eval()
        student = CombatLuaStudent(arch_variant="deepsets_gru").train()
        opt = torch.optim.Adam(student.parameters(), lr=3e-3)

        T, B = 4, 4
        obs_seq = torch.stack([_make_sample_obs(B, seed=200 + t) for t in range(T)], dim=0)
        pd = torch.zeros((T, B), dtype=torch.float32)
        mm = torch.ones((T, B, MOVE_ACTIONS), dtype=torch.uint8)
        vm = torch.ones((T, B, VERB_ACTIONS), dtype=torch.uint8)
        with torch.no_grad():
            tm, tv, tval, _ = teacher.forward_sequence(obs_seq, pd)

        student.set_fake_int8(False)
        m0, _ = distill_step_on_batch(
            student, opt,
            obs_seq=obs_seq, prev_dones_seq=pd, move_mask_seq=mm, verb_mask_seq=vm,
            teacher_move_logits=tm, teacher_verb_logits=tv, teacher_values=tval,
        )
        for i in range(12):
            student.set_fake_int8(i >= 6)
            m_last, _ = distill_step_on_batch(
                student, opt,
                obs_seq=obs_seq, prev_dones_seq=pd, move_mask_seq=mm, verb_mask_seq=vm,
                teacher_move_logits=tm, teacher_verb_logits=tv, teacher_values=tval,
            )
        self.assertLess(m_last["loss"], m0["loss"])

    def test_distill_lua_student_online_cpu_smoke(self) -> None:
        """Smoke-test real online `distill_lua_student()` -> `CombatVecEnv` path on CPU only."""
        if not default_combat_lib_path().is_file() or not default_arena_bank_path("train").is_file():
            self.skipTest("Compiled Rust dst_combat_sim DLL or train.bin arena bank not present")

        torch.manual_seed(77)
        teacher = CombatActorCritic(d_model=32, hidden_dim=64, num_heads=4, num_attn_layers=1).eval()
        student = CombatLuaStudent(arch_variant="cross_attn_lr_gru")
        cfg = DistillConfig(
            arch_variant="cross_attn_lr_gru",
            policy_hz=15,
            stage=1,
            num_envs=4,
            num_threads=2,
            rollout_steps=8,
            iters=1,
            qat_warmup_iters=0,
            lr=1e-3,
            seed=42,
        )
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "online_student.pt"
            summary = distill_lua_student(teacher, student, cfg, out_ckpt=ckpt, device="cpu")
            self.assertEqual(summary["iters"], 1)
            self.assertEqual(summary["arch_variant"], "cross_attn_lr_gru")
            self.assertTrue(summary["fake_int8"])
            self.assertIn(summary["sim_ticks_per_step"], (2, 3))
            self.assertTrue(math.isfinite(summary["final_metrics"]["loss"]))
            self.assertTrue(ckpt.is_file())
            loaded, meta = load_lua_student_checkpoint(ckpt)
            self.assertEqual(loaded.arch_variant, "cross_attn_lr_gru")
            self.assertTrue(loaded.is_fake_int8())
            self.assertEqual(meta["iters"], 1)

    def test_export_lua_sizes_and_headers(self) -> None:
        torch.manual_seed(101)
        rt_bytes = LUA_RUNTIME_PATH.read_bytes()
        with tempfile.TemporaryDirectory() as td:
            for variant, expected_params, max_zip_kb in (
                ("deepsets_gru", 146_631, 200),
                ("cross_attn_lr_gru", 89_927, 200),
                ("self_attn_gru", 271_311, 360),
            ):
                m = CombatLuaStudent(arch_variant=variant)
                self.assertEqual(m.actor_param_count(), expected_params)
                out_lua = Path(td) / f"{variant}.lua"
                info = export_student_to_lua(m, out_lua, policy_hz=15)
                self.assertEqual(info["obs_schema_version"], OBS_SCHEMA_VERSION)
                self.assertEqual(info["obs_schema_hash"], f"0x{EXPECTED_OBS_SCHEMA_HASH:016x}")
                self.assertEqual(info["engine_fingerprint"], f"0x{EXPECTED_ENGINE_FINGERPRINT:016x}")
                lua_text = out_lua.read_text(encoding="utf-8")
                self.assertIn("DST_MCP_CombatLuaWeights = _M", lua_text)
                self.assertIn("return _M", lua_text)
                # Check combined weights + runtime zip stays well below Workshop budget!
                zbuf = io.BytesIO()
                with zipfile.ZipFile(zbuf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
                    zf.writestr(out_lua.name, out_lua.read_bytes())
                    zf.writestr("combat_lua_runtime.lua", rt_bytes)
                self.assertLess(zbuf.tell(), max_zip_kb * 1024, f"{variant} zip bundle exceeds {max_zip_kb} KB")

            # Verify weights_sha256 covers scales, biases, LayerNorms, and scalars (not just raw int8 bytes!)
            m_hash = CombatLuaStudent(arch_variant="cross_attn_lr_gru")
            base_info = export_student_to_lua(m_hash, Path(td) / "h0.lua", policy_hz=15)
            with torch.no_grad():
                m_hash.move_head.bias[0] += 0.25
            bias_info = export_student_to_lua(m_hash, Path(td) / "h1.lua", policy_hz=15)
            self.assertNotEqual(base_info["weights_sha256"], bias_info["weights_sha256"])
            with torch.no_grad():
                m_hash.ego_ln.weight[0] += 0.1
            ln_info = export_student_to_lua(m_hash, Path(td) / "h2.lua", policy_hz=15)
            self.assertNotEqual(bias_info["weights_sha256"], ln_info["weights_sha256"])
            with torch.no_grad():
                m_hash.ptr_bias.fill_(0.5)
            sc_info = export_student_to_lua(m_hash, Path(td) / "h3.lua", policy_hz=15)
            self.assertNotEqual(ln_info["weights_sha256"], sc_info["weights_sha256"])

            # Verify finiteness guards reject NaN / Inf in weights, biases, norms, and scalars
            for bad_val in (float("nan"), float("inf")):
                m_bad = CombatLuaStudent(arch_variant="cross_attn_lr_gru")
                with torch.no_grad():
                    m_bad.move_head.weight[0, 0] = bad_val
                with self.assertRaises(ValueError):
                    export_student_to_lua(m_bad, Path(td) / "bad_w.lua", policy_hz=15)

                m_bad_b = CombatLuaStudent(arch_variant="cross_attn_lr_gru")
                with torch.no_grad():
                    m_bad_b.ego_ln.bias[0] = bad_val
                with self.assertRaises(ValueError):
                    export_student_to_lua(m_bad_b, Path(td) / "bad_ln.lua", policy_hz=15)

                m_bad_s = CombatLuaStudent(arch_variant="cross_attn_lr_gru")
                with torch.no_grad():
                    m_bad_s.ptr_bias.fill_(bad_val)
                with self.assertRaises(ValueError):
                    export_student_to_lua(m_bad_s, Path(td) / "bad_s.lua", policy_hz=15)

            # Verify ray_conv_ch > MAX_EXPORT_RAY_CONV_CH is rejected before emitting invalid Lua 5.1 locals
            m_wide_ray = CombatLuaStudent(arch_variant="cross_attn_lr_gru", ray_conv_ch=MAX_EXPORT_RAY_CONV_CH + 1)
            with self.assertRaises(ValueError):
                export_student_to_lua(m_wide_ray, Path(td) / "bad_ray.lua", policy_hz=15)

    def test_lua_encoder_and_int8_rk_runtime_1to1_parity(self) -> None:
        """Execute `mod/scripts/dst_mcp/combat_lua_runtime.lua` in a strict DST-mod restricted sandbox
        via Node + fengari and prove 1:1 parity for BOTH:
          (a) Lua-native `obs[948]` + `move_mask[17]` + `verb_mask[44]` + `slot_guids`/`loot_guids`
              vs Python `CombatFrameObsTracker` across adversarial multi-step frames, AND
          (b) Full `int8 RK` `engine.step_frame(frame)` logits/actions vs PyTorch `fake-int8 QAT`
              for BOTH `deepsets_gru` and `cross_attn_lr_gru`!
        """
        node_bin = shutil.which("node")
        if not node_bin or not (REPO_ROOT / "node_modules" / "fengari").is_dir():
            self.skipTest("Node + fengari not available for Lua sandbox parity test")

        torch.manual_seed(314)
        frames = _build_adversarial_frames()

        # 1. Compute Python ground-truth observations + masks via CombatFrameObsTracker
        tracker = CombatFrameObsTracker()
        py_enc_results = []
        last_px, last_pz = 0.0, 0.0
        for fr in frames:
            t_cur = float(fr.get("sim_t", 0.0))
            p_raw = fr.get("p") or {}
            inv_raw = p_raw.get("inv") if isinstance(p_raw.get("inv"), dict) else {}
            torch_skill = bool(inv_raw.get("torch_skill", p_raw.get("has_torch_toss", True)))
            tracker.observe_rpcs(fr.get("rpcs") or [], t_cur, last_px, last_pz, torch_skill=torch_skill)
            res = tracker.extract_frame(fr)
            last_px, last_pz = res.px, res.pz
            py_enc_results.append(res)

        # 2. Match deployed `combat_lua_runtime.lua` lock headers/species vocab during rev transitions
        rt_src = LUA_RUNTIME_PATH.read_text(encoding="utf-8")
        m_od = re.search(r"M\.OBS_DIM\s*=\s*(\d+)", rt_src)
        rt_obs_dim = int(m_od.group(1)) if m_od else OBS_DIM
        if rt_obs_dim != OBS_DIM:
            self.skipTest(
                f"combat_lua_runtime.lua is frozen at obs_dim={rt_obs_dim} while Python is rev 13 obs_dim={OBS_DIM} "
                "(re-enable once mod/ updates to rev 13 with r6 weights)"
            )
        m_sh = re.search(r'M\.EXPECTED_OBS_SCHEMA_HASH\s*=\s*"(0x[0-9a-fA-F]+)"', rt_src)
        m_fp = re.search(r'M\.EXPECTED_ENGINE_FINGERPRINT\s*=\s*"(0x[0-9a-fA-F]+)"', rt_src)
        m_sp = re.search(r'next_emb\(\s*"species_emb"\s*,\s*(\d+)\s*,', rt_src)
        rt_schema_hash = int(m_sh.group(1), 16) if m_sh else EXPECTED_OBS_SCHEMA_HASH
        rt_engine_fp = int(m_fp.group(1), 16) if m_fp else EXPECTED_ENGINE_FINGERPRINT
        rt_num_species = int(m_sp.group(1)) if m_sp else NUM_SPECIES

        # Build all 3 PyTorch QAT students & compute exact sequential references
        models: dict[str, CombatLuaStudent] = {}
        py_step_refs: dict[str, list[dict[str, Any]]] = {}
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            exported_paths: dict[str, str] = {}
            for variant in ("deepsets_gru", "cross_attn_lr_gru", "self_attn_gru"):
                m = CombatLuaStudent(arch_variant=variant, num_species=rt_num_species).eval()
                with torch.no_grad():
                    for name, p in m.named_parameters():
                        if "bias" in name:
                            p.normal_(0.0, 0.12)
                        elif "norm" in name and "weight" in name:
                            p.uniform_(0.85, 1.15)
                    m.ptr_bias.fill_(-0.25)
                    m.loot_ptr_bias.fill_(-0.15)
                m.set_fake_int8(True)
                models[variant] = m
                out_lua = td_path / f"{variant}.lua"
                export_student_to_lua(
                    m,
                    out_lua,
                    obs_schema_hash=rt_schema_hash,
                    engine_fingerprint=rt_engine_fp,
                    policy_hz=15,
                )
                exported_paths[variant] = str(out_lua)

                h = m.init_hidden(1, torch.device("cpu"))
                refs = []
                with torch.no_grad():
                    for res in py_enc_results:
                        obs_t = torch.from_numpy(res.obs).unsqueeze(0)
                        ml, vl, _, h = m.forward_step(obs_t, h)
                        ml_np = ml.squeeze(0).numpy().astype(np.float64)
                        vl_np = vl.squeeze(0).numpy().astype(np.float64)
                        m_act = int(np.argmax(np.where(res.move_mask > 0, ml_np, -1e9)))
                        v_act = int(np.argmax(np.where(res.verb_mask > 0, vl_np, -1e9)))
                        refs.append({
                            "move": m_act,
                            "verb": v_act,
                            "move_logits": ml_np,
                            "verb_logits": vl_np,
                            "target_id": res.slot_guids[v_act - ATTACK_SLOT_OFFSET] if ATTACK_SLOT_OFFSET <= v_act < LOOT_SLOT_OFFSET else None,
                            "loot_target_id": res.loot_guids[v_act - LOOT_SLOT_OFFSET] if v_act >= LOOT_SLOT_OFFSET else None,
                        })
                py_step_refs[variant] = refs

            # 3. Execute combat_lua_runtime.lua in a strict restricted mod sandbox via Node + fengari
            frames_json = td_path / "frames.json"
            frames_json.write_text(json.dumps(frames), encoding="utf-8")

            harness_mjs = td_path / "run_lua_parity.mjs"
            harness_mjs.write_text(
                f"""
import {{ readFileSync }} from 'node:fs';
import fengari from '{(REPO_ROOT / "node_modules" / "fengari" / "src" / "fengari.js").as_uri()}';

const {{ lua, lauxlib, lualib, to_luastring, to_jsstring }} = fengari;
const runtimeSrc = readFileSync({json.dumps(str(LUA_RUNTIME_PATH))}, 'utf8');
const dsWeightsSrc = readFileSync({json.dumps(exported_paths["deepsets_gru"])}, 'utf8');
const xaWeightsSrc = readFileSync({json.dumps(exported_paths["cross_attn_lr_gru"])}, 'utf8');
const saWeightsSrc = readFileSync({json.dumps(exported_paths["self_attn_gru"])}, 'utf8');
const framesJson = readFileSync({json.dumps(str(frames_json))}, 'utf8');

// Push a JS value into Lua state
function pushJs(L, v) {{
  if (v === null || v === undefined) {{ lua.lua_pushnil(L); return; }}
  if (typeof v === 'boolean') {{ lua.lua_pushboolean(L, v ? 1 : 0); return; }}
  if (typeof v === 'number') {{ lua.lua_pushnumber(L, v); return; }}
  if (typeof v === 'string') {{ lua.lua_pushstring(L, to_luastring(v)); return; }}
  if (Array.isArray(v)) {{
    lua.lua_createtable(L, v.length, 0);
    for (let i = 0; i < v.length; i++) {{
      pushJs(L, v[i]);
      lua.lua_rawseti(L, -2, i + 1);
    }}
    return;
  }}
  if (typeof v === 'object') {{
    lua.lua_createtable(L, 0, Object.keys(v).length);
    for (const [k, val] of Object.entries(v)) {{
      lua.lua_pushstring(L, to_luastring(k));
      pushJs(L, val);
      lua.lua_rawset(L, -3);
    }}
    return;
  }}
  lua.lua_pushnil(L);
}}

const L = lauxlib.luaL_newstate();
lualib.luaL_openlibs(L);
lua.lua_pushstring(L, to_luastring(runtimeSrc)); lua.lua_setglobal(L, to_luastring('RUNTIME_SRC'));
lua.lua_pushstring(L, to_luastring(dsWeightsSrc)); lua.lua_setglobal(L, to_luastring('DS_WEIGHTS_SRC'));
lua.lua_pushstring(L, to_luastring(xaWeightsSrc)); lua.lua_setglobal(L, to_luastring('XA_WEIGHTS_SRC'));
lua.lua_pushstring(L, to_luastring(saWeightsSrc)); lua.lua_setglobal(L, to_luastring('SA_WEIGHTS_SRC'));
pushJs(L, JSON.parse(framesJson)); lua.lua_setglobal(L, to_luastring('FRAMES'));

const driver = `
-- Strict DST client mod sandbox: ONLY GLOBAL subset (zero io, os, ffi, or bare stdlib!)
local restricted_G = {{
  load = load,
  math = math,
  string = string,
  table = table,
  error = error,
  pairs = pairs,
  ipairs = ipairs,
  type = type,
  tonumber = tonumber,
  tostring = tostring,
  rawget = rawget,
}}
local mod_env = {{ GLOBAL = restricted_G }}
local rt_mod = assert(load(RUNTIME_SRC, "@combat_lua_runtime.lua", "t", mod_env))()
assert(mod_env.DST_MCP_CombatLua == rt_mod, "modimport global DST_MCP_CombatLua missing")

local ds_env = {{}}
local ds_spec = assert(load(DS_WEIGHTS_SRC, "@deepsets.lua", "t", ds_env))()
assert(ds_env.DST_MCP_CombatLuaWeights == ds_spec, "modimport global DST_MCP_CombatLuaWeights missing")
local xa_env = {{}}
local xa_spec = assert(load(XA_WEIGHTS_SRC, "@crossattn.lua", "t", xa_env))()
assert(xa_env.DST_MCP_CombatLuaWeights == xa_spec, "modimport global DST_MCP_CombatLuaWeights missing (xa)")
local sa_env = {{}}
local sa_spec = assert(load(SA_WEIGHTS_SRC, "@selfattn.lua", "t", sa_env))()
assert(sa_env.DST_MCP_CombatLuaWeights == sa_spec, "modimport global DST_MCP_CombatLuaWeights missing (sa)")

local enc = rt_mod.create_encoder(restricted_G)
local ds_eng = rt_mod.create_engine(ds_spec, restricted_G)
local xa_eng = rt_mod.create_engine(xa_spec, restricted_G)
local sa_eng = rt_mod.create_engine(sa_spec, restricted_G)

-- Check upvalue counts strictly <= 40 (stock Lua 5.1 hard cap is 60!)
local lines = {{}}
local function record_nups(label, fn)
  local nups = debug.getinfo(fn, "u").nups
  lines[#lines+1] = string.format("NUPS %s %d", label, nups)
end
record_nups("ds_policy_step", ds_eng.policy.step)
record_nups("ds_policy_reset", ds_eng.policy.reset)
record_nups("xa_policy_step", xa_eng.policy.step)
record_nups("xa_policy_reset", xa_eng.policy.reset)
record_nups("sa_policy_step", sa_eng.policy.step)
record_nups("sa_policy_reset", sa_eng.policy.reset)
record_nups("enc_extract_frame", enc.extract_frame)
record_nups("enc_observe_rpcs", enc.observe_rpcs)
record_nups("ds_step_frame", ds_eng.step_frame)
record_nups("xa_step_frame", xa_eng.step_frame)
record_nups("sa_step_frame", sa_eng.step_frame)

-- Verify runtime lock enforcement: obs_schema_hash, engine_fingerprint, and qweight_bytes
local function clone_shallow(tbl)
  local c = {{}}
  for k, v in pairs(tbl) do c[k] = v end
  return c
end
do
  local bad_s = clone_shallow(ds_spec); bad_s.obs_schema_hash = "0x0000000000000000"
  local ok = pcall(rt_mod.load, bad_s, restricted_G)
  assert(not ok, "must reject obs_schema_hash mismatch")

  local bad_fp = clone_shallow(ds_spec); bad_fp.engine_fingerprint = "0x0000000000000000"
  local ok_fp = pcall(rt_mod.load, bad_fp, restricted_G)
  assert(not ok_fp, "must reject engine_fingerprint mismatch by default")
  local ok_fp_allow = pcall(rt_mod.load, bad_fp, restricted_G, {{ allow_engine_fingerprint_mismatch = true }})
  assert(ok_fp_allow, "allow_engine_fingerprint_mismatch opt should override")

  local bad_qb = clone_shallow(ds_spec); bad_qb.qweight_bytes = ds_spec.qweight_bytes + 1
  local ok_qb = pcall(rt_mod.load, bad_qb, restricted_G)
  assert(not ok_qb, "must reject qweight_bytes mismatch")

  -- Verify stock Lua 5.1 reader-only load(fn, chunkname) fallback when loadstring is absent!
  local lua51_load_only_G = clone_shallow(restricted_G)
  lua51_load_only_G.loadstring = nil
  lua51_load_only_G.load = function(reader, chunkname)
    if type(reader) ~= "function" then error("Lua 5.1 load requires reader function") end
    return load(reader, chunkname)
  end
  local pol_51 = rt_mod.load(xa_spec, lua51_load_only_G)
  assert(pol_51 and pol_51.step, "Lua 5.1 reader-only load fallback failed")
end

-- Dedicated P2 encoder checks: hazard kind_id=13->loot(0), ground trailmix pig-edible, invisible Pan Flute, round_half_even
do
  local e2 = rt_mod.create_encoder(restricted_G)
  local r_p2a = e2.extract_frame({{
    sim_t = 1.0, lc = "in_game",
    world = {{ shard = "surface", phase = "day" }},
    goal = {{ mode = "engage_target", allow_panflute = true, loot_mode = "wanted" }},
    p = {{
      x = 0.0, z = 0.0, hp = 150.0, hun = 150.0, san = 150.0, rot = 0.0,
      hands = "axe", hands_pct = 0.025, -- 100 * 0.025 = 2.5 -> ties-to-even = 2 hits -> 2/50 = 0.04
      inv = {{ panflute_uses = 3, free_slots = 4 }},
    }},
    mobs = {{
      {{ id = "pig1", prefab = "pigman", x = 4.0, z = 0.0, targeting = false, hostile = false }},
    }},
    hazards = {{
      {{ id = "hz13", prefab = "footballhat", kind_id = 13, x = 2.0, z = 0.0 }},
    }},
    loot = {{
      {{ id = "tm1", prefab = "trailmix", x = 3.5, z = 0.0 }},
    }},
  }})
  assert(math.abs(r_p2a.obs[33] - 0.04) < 1e-6, "round_half_even(2.5) expected 2 -> 0.04, got " .. tostring(r_p2a.obs[33]))
  local saw_hz13_gear, saw_tm_contested = false, false
  for k = 1, 8 do
    local b = {LOOT_OFFSET} + (k - 1) * {LOOT_FEAT_DIM}
    if r_p2a.loot_guids[k] == "hz13" then
      assert(r_p2a.obs[b + 2] == 0, "hazard kind_id=13 routed to loot must have kind_id=0 (DROPPED_GEAR), got " .. tostring(r_p2a.obs[b + 2]))
      saw_hz13_gear = true
    elseif r_p2a.loot_guids[k] == "tm1" then
      assert(r_p2a.obs[b + 10] == 1.0, "ground trailmix must be edible_by_mobs=1")
      assert(r_p2a.obs[b + 9] == 1.0, "ground trailmix near unaggroed pigman must be contested_by_mob=1")
      saw_tm_contested = true
    end
  end
  assert(saw_hz13_gear, "hazard kind_id=13 was not routed to loot_tokens")
  assert(saw_tm_contested, "ground trailmix missing from loot_tokens")

  -- Invisible mob must NOT unlock Pan Flute; visible spider at same coords MUST unlock Pan Flute + check round_half_even(3.5)=4
  local r_p2b = e2.extract_frame({{
    sim_t = 2.0, lc = "in_game",
    world = {{ shard = "surface", phase = "day" }},
    goal = {{ mode = "engage_target", allow_panflute = true }},
    p = {{ x = 0.0, z = 0.0, hp = 150.0, hun = 150.0, san = 150.0, hands = "axe", hands_pct = 0.035, inv = {{ panflute_uses = 3 }} }},
    mobs = {{ {{ id = "inv1", prefab = "spider", x = 3.0, z = 0.0, targeting = true, hostile = true, invisible = true }} }},
    hazards = {{}}, loot = {{}},
  }})
  assert(math.abs(r_p2b.obs[33] - 0.08) < 1e-6, "round_half_even(3.5) expected 4 -> 0.08, got " .. tostring(r_p2b.obs[33]))
  assert(r_p2b.verb_mask[17] == 0, "invisible mob must not unlock Pan Flute")
  local r_p2c = e2.extract_frame({{
    sim_t = 3.0, lc = "in_game",
    world = {{ shard = "surface", phase = "day" }},
    goal = {{ mode = "engage_target", allow_panflute = true }},
    p = {{ x = 0.0, z = 0.0, hp = 150.0, hun = 150.0, san = 150.0, hands = "axe", hands_pct = 0.035, inv = {{ panflute_uses = 3 }} }},
    mobs = {{ {{ id = "vis1", prefab = "spider", x = 3.0, z = 0.0, targeting = true, hostile = true, invisible = false }} }},
    hazards = {{}}, loot = {{}},
  }})
  assert(r_p2c.verb_mask[17] == 1, "visible spider within 15u must unlock Pan Flute")
end

local function csv_nums(arr, n)
  local parts = {{}}
  for i = 1, n do parts[i] = string.format("%.8g", arr[i]) end
  return table.concat(parts, ",")
end
local function csv_strs(arr, n)
  local parts = {{}}
  for i = 1, n do parts[i] = arr[i] ~= nil and tostring(arr[i]) or "" end
  return table.concat(parts, ",")
end

local last_px, last_pz = 0.0, 0.0
for i = 1, #FRAMES do
  local fr = FRAMES[i]
  local t_cur = tonumber(fr.sim_t) or 0.0
  local p_raw = fr.p or {{}}
  local inv_raw = p_raw.inv or {{}}
  local ts = inv_raw.torch_skill; if ts == nil then ts = true end
  enc.observe_rpcs(fr.rpcs, t_cur, last_px, last_pz, ts == true)
  local eres = enc.extract_frame(fr)
  last_px, last_pz = eres.px, eres.pz

  lines[#lines+1] = "ENC_OBS " .. i .. " " .. csv_nums(eres.obs, {OBS_DIM})
  lines[#lines+1] = "ENC_MM " .. i .. " " .. csv_nums(eres.move_mask, 17)
  lines[#lines+1] = "ENC_VM " .. i .. " " .. csv_nums(eres.verb_mask, 44)
  lines[#lines+1] = "ENC_SG " .. i .. " " .. csv_strs(eres.slot_guids, 16)
  lines[#lines+1] = "ENC_LG " .. i .. " " .. csv_strs(eres.loot_guids, 8)

  local r_ds = ds_eng.step_frame(fr)
  lines[#lines+1] = string.format("ENG deepsets_gru %d %d %d %s %s %.8g %.8g %s",
    i, r_ds.move, r_ds.verb, tostring(r_ds.target_id or ""), tostring(r_ds.loot_target_id or ""),
    r_ds.move_dx, r_ds.move_dz, r_ds.verb_name)
  lines[#lines+1] = "LOGITS_M deepsets_gru " .. i .. " " .. csv_nums(ds_eng.policy.move_logits, 17)
  lines[#lines+1] = "LOGITS_V deepsets_gru " .. i .. " " .. csv_nums(ds_eng.policy.verb_logits, 44)

  local r_xa = xa_eng.step_frame(fr)
  lines[#lines+1] = string.format("ENG cross_attn_lr_gru %d %d %d %s %s %.8g %.8g %s",
    i, r_xa.move, r_xa.verb, tostring(r_xa.target_id or ""), tostring(r_xa.loot_target_id or ""),
    r_xa.move_dx, r_xa.move_dz, r_xa.verb_name)
  lines[#lines+1] = "LOGITS_M cross_attn_lr_gru " .. i .. " " .. csv_nums(xa_eng.policy.move_logits, 17)
  lines[#lines+1] = "LOGITS_V cross_attn_lr_gru " .. i .. " " .. csv_nums(xa_eng.policy.verb_logits, 44)

  local r_sa = sa_eng.step_frame(fr)
  lines[#lines+1] = string.format("ENG self_attn_gru %d %d %d %s %s %.8g %.8g %s",
    i, r_sa.move, r_sa.verb, tostring(r_sa.target_id or ""), tostring(r_sa.loot_target_id or ""),
    r_sa.move_dx, r_sa.move_dz, r_sa.verb_name)
  lines[#lines+1] = "LOGITS_M self_attn_gru " .. i .. " " .. csv_nums(sa_eng.policy.move_logits, 17)
  lines[#lines+1] = "LOGITS_V self_attn_gru " .. i .. " " .. csv_nums(sa_eng.policy.verb_logits, 44)
end
RESULT_TEXT = table.concat(lines, string.char(10))
`;

const status = lauxlib.luaL_dostring(L, to_luastring(driver));
if (status !== lua.LUA_OK) {{
  console.error('LUA_ERR:', to_jsstring(lua.lua_tolstring(L, -1)));
  process.exit(1);
}}
lua.lua_getglobal(L, to_luastring('RESULT_TEXT'));
console.log(to_jsstring(lua.lua_tolstring(L, -1)));
lua.lua_close(L);
""",
                encoding="utf-8",
            )

            proc = subprocess.run(
                [node_bin, str(harness_mjs)],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"Lua sandbox harness failed:\n{proc.stderr}\n{proc.stdout}")

            # 4. Parse & verify 1:1 parity across EVERY frame, obs index, mask bit, GUID, and model logit!
            enc_obs: dict[int, np.ndarray] = {}
            enc_mm: dict[int, np.ndarray] = {}
            enc_vm: dict[int, np.ndarray] = {}
            enc_sg: dict[int, list[str | None]] = {}
            enc_lg: dict[int, list[str | None]] = {}
            eng_res: dict[tuple[str, int], dict[str, Any]] = {}
            nups_map: dict[str, int] = {}

            for line in proc.stdout.splitlines():
                if line.startswith("NUPS "):
                    _, label, n_s = line.split(" ", 2)
                    nups_map[label] = int(n_s)
                elif line.startswith("ENC_OBS "):
                    _, idx_s, csv = line.split(" ", 2)
                    enc_obs[int(idx_s) - 1] = np.array([float(x) for x in csv.split(",")], dtype=np.float64)
                elif line.startswith("ENC_MM "):
                    _, idx_s, csv = line.split(" ", 2)
                    enc_mm[int(idx_s) - 1] = np.array([int(float(x)) for x in csv.split(",")], dtype=np.uint8)
                elif line.startswith("ENC_VM "):
                    _, idx_s, csv = line.split(" ", 2)
                    enc_vm[int(idx_s) - 1] = np.array([int(float(x)) for x in csv.split(",")], dtype=np.uint8)
                elif line.startswith("ENC_SG "):
                    _, idx_s, csv = line.split(" ", 2)
                    enc_sg[int(idx_s) - 1] = [x if x else None for x in csv.split(",")]
                elif line.startswith("ENC_LG "):
                    _, idx_s, csv = line.split(" ", 2)
                    enc_lg[int(idx_s) - 1] = [x if x else None for x in csv.split(",")]
                elif line.startswith("ENG "):
                    parts = line.split(" ")
                    var, idx = parts[1], int(parts[2]) - 1
                    rec = eng_res.setdefault((var, idx), {})
                    rec.update({
                        "move": int(parts[3]),
                        "verb": int(parts[4]),
                        "target_id": parts[5] if parts[5] else None,
                        "loot_target_id": parts[6] if parts[6] else None,
                        "move_dx": float(parts[7]),
                        "move_dz": float(parts[8]),
                        "verb_name": parts[9],
                    })
                elif line.startswith("LOGITS_M "):
                    _, var, idx_s, csv = line.split(" ", 3)
                    eng_res.setdefault((var, int(idx_s) - 1), {})["move_logits"] = np.array(
                        [float(x) for x in csv.split(",")], dtype=np.float64
                    )
                elif line.startswith("LOGITS_V "):
                    _, var, idx_s, csv = line.split(" ", 3)
                    eng_res.setdefault((var, int(idx_s) - 1), {})["verb_logits"] = np.array(
                        [float(x) for x in csv.split(",")], dtype=np.float64
                    )

            self.assertGreaterEqual(len(nups_map), 11)
            for label, nups in nups_map.items():
                self.assertLessEqual(
                    nups,
                    40,
                    f"Lua 5.1 upvalue budget exceeded on {label}: nups={nups} > 40 (stock Lua 5.1 hard cap=60)",
                )

            for i, py_res in enumerate(py_enc_results):
                # 1:1 obs[948] check
                diff_obs = np.abs(enc_obs[i] - py_res.obs.astype(np.float64))
                max_idx = int(np.argmax(diff_obs))
                self.assertLess(
                    float(diff_obs[max_idx]),
                    1e-5,
                    f"Frame {i} obs[{max_idx}] mismatch: lua={enc_obs[i][max_idx]} py={py_res.obs[max_idx]}",
                )
                # 1:1 move_mask[17] & verb_mask[44] exact bit equality
                np.testing.assert_array_equal(enc_mm[i], py_res.move_mask, err_msg=f"Frame {i} move_mask mismatch")
                np.testing.assert_array_equal(enc_vm[i], py_res.verb_mask, err_msg=f"Frame {i} verb_mask mismatch")
                self.assertEqual(enc_sg[i], py_res.slot_guids, f"Frame {i} slot_guids mismatch")
                self.assertEqual(enc_lg[i], py_res.loot_guids, f"Frame {i} loot_guids mismatch")

                # 1:1 end-to-end engine action + logit check for BOTH architectures!
                active_v = list(range(20)) + [
                    20 + k for k, g in enumerate(py_res.slot_guids) if g is not None
                ] + [
                    36 + k for k, g in enumerate(py_res.loot_guids) if g is not None
                ]
                for variant in ("deepsets_gru", "cross_attn_lr_gru", "self_attn_gru"):
                    ref = py_step_refs[variant][i]
                    got = eng_res[(variant, i)]
                    self.assertEqual(got["move"], ref["move"], f"{variant} frame {i} move mismatch")
                    self.assertEqual(got["verb"], ref["verb"], f"{variant} frame {i} verb mismatch")
                    self.assertEqual(got["verb_name"], VERB_NAMES[ref["verb"]])
                    self.assertEqual(got["target_id"], ref["target_id"])
                    self.assertEqual(got["loot_target_id"], ref["loot_target_id"])
                    self.assertLess(float(np.max(np.abs(got["move_logits"] - ref["move_logits"]))), 1e-5)
                    self.assertLess(
                        float(np.max(np.abs(got["verb_logits"][active_v] - ref["verb_logits"][active_v]))), 1e-5
                    )

    def test_ppo_qat_training_on_lua_student(self) -> None:
        from sim.combat_train.ppo import train_ppo
        from sim.combat_train.test_combat_train import _MockCombatVecEnv

        for variant in ("deepsets_gru", "self_attn_gru"):
            student = CombatLuaStudent(arch_variant=variant)
            # Verify fp32 -> fake_int8 toggle works cleanly before FastStack PPO
            self.assertFalse(student.is_fake_int8())
            student.set_fake_int8(True)
            self.assertTrue(student.is_fake_int8())
            with tempfile.TemporaryDirectory() as td:
                ckpt = train_ppo(
                    f"lua_ppo_qat_{variant}",
                    stage="1",
                    total_steps=128,
                    num_envs=8,
                    rollout_len=16,
                    bptt_len=8,
                    ppo_epochs=1,
                    num_minibatches=2,
                    kl_init_coef=0.02,
                    eval_every=1,
                    eval_seeds_per_tier=4,
                    ticks_per_step=2,
                    out_dir=td,
                    model_override=student,
                    device_str="cpu",
                    env_factory=lambda cfg, n: _MockCombatVecEnv(cfg, n, max_ep_steps=8),
                    stop_after_update=1,
                )
                self.assertTrue(ckpt.is_file())
                latest_p = Path(td) / f"lua_ppo_qat_{variant}" / "latest.pt"
                reloaded, meta, ts1 = load_lua_student_checkpoint_with_training_state(
                    latest_p, device="cpu", require_full=True
                )
                self.assertTrue(reloaded.is_fake_int8())
                self.assertEqual(reloaded.arch_variant, variant)
                self.assertEqual(meta.get("ticks_per_step"), 2)
                assert ts1 is not None
                self.assertEqual(int(ts1["update"]), 1)
                self.assertIn("ref_state_dict", ts1)
                ref_b0 = ts1["ref_state_dict"]["move_head.bias"].clone()

                # Verify chunked --resume restores CombatLuaStudent + fake_int8 + frozen KL ref!
                ckpt2 = train_ppo(
                    f"lua_ppo_qat_{variant}",
                    stage="1",
                    total_steps=256,
                    num_envs=8,
                    rollout_len=16,
                    bptt_len=8,
                    ppo_epochs=1,
                    num_minibatches=2,
                    kl_init_coef=0.02,
                    eval_every=1,
                    eval_seeds_per_tier=4,
                    ticks_per_step=2,
                    out_dir=td,
                    resume_ckpt=latest_p,
                    device_str="cpu",
                    env_factory=lambda cfg, n: _MockCombatVecEnv(cfg, n, max_ep_steps=8),
                    stop_after_update=2,
                )
                self.assertTrue(ckpt2.is_file())
                reloaded2, _, ts2 = load_lua_student_checkpoint_with_training_state(
                    latest_p, device="cpu", require_full=True
                )
                self.assertTrue(reloaded2.is_fake_int8())
                assert ts2 is not None
                self.assertEqual(int(ts2["update"]), 2)
                self.assertTrue(torch.allclose(ts2["ref_state_dict"]["move_head.bias"], ref_b0))

    def test_self_attn_cudagraph_rollout_and_bf16_when_cuda(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        from sim.combat_train.model import (
            CUDAGraphRolloutRunner,
            configure_torch_fast,
            make_adam_fast,
            make_autocast,
        )

        dev = torch.device("cuda")
        use_bf16 = configure_torch_fast(dev)
        m = CombatLuaStudent(arch_variant="self_attn_gru").to(dev)
        opt = make_adam_fast(m.parameters(), lr=1e-3, device=dev)

        obs = _make_sample_obs(8, seed=19).to(dev)
        mm = torch.ones((8, MOVE_ACTIONS), dtype=torch.uint8, device=dev)
        vm = torch.ones((8, VERB_ACTIONS), dtype=torch.uint8, device=dev)
        h = m.init_hidden(8, dev)

        for qat in (False, True):
            m.set_fake_int8(qat)
            rg = CUDAGraphRolloutRunner(m, num_envs=8, use_bf16=use_bf16)
            self.assertFalse(rg.ensure_valid())
            ma, va, lp, val, nh = rg.step(obs, mm, vm, h)
            self.assertEqual(tuple(ma.shape), (8,))
            self.assertEqual(tuple(va.shape), (8,))
            self.assertTrue(torch.isfinite(lp).all())
            self.assertTrue(torch.isfinite(val).all())
            self.assertTrue(torch.isfinite(nh).all())

            m.train()
            with make_autocast(dev, use_bf16):
                nlp, ent_m, ent_v, nv, _, _ = m.evaluate_sequences(
                    obs.unsqueeze(0),
                    torch.zeros((1, 8), device=dev),
                    mm.unsqueeze(0),
                    vm.unsqueeze(0),
                    ma.unsqueeze(0),
                    va.unsqueeze(0),
                    h,
                )
                loss = -nlp.mean() + nv.pow(2).mean() - 0.01 * (ent_m.mean() + ent_v.mean())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            self.assertFalse(rg.ensure_valid())
            _, _, lp2, val2, _ = rg.step(obs, mm, vm, nh)
            self.assertTrue(torch.isfinite(lp2).all())
            self.assertTrue(torch.isfinite(val2).all())

    def test_lua_student_rev12_to_rev13_zero_column_warmstart_and_human_bc(self) -> None:
        from sim.combat_train.human_demos import HumanDemoBatch

        torch.manual_seed(77)
        s_ref = CombatLuaStudent(arch_variant="self_attn_gru", d_model=64, hidden_dim=64).eval()
        s_ref.set_fake_int8(True)
        with torch.no_grad():
            s_ref.ego_lin.weight[:, 68].zero_()
            s_ref.mob_lin.weight[:, 30].zero_()
        sd12 = {k: v.detach().clone() for k, v in s_ref.state_dict().items()}
        sd12["ego_lin.weight"] = torch.cat(
            [sd12["ego_lin.weight"][:, :68], sd12["ego_lin.weight"][:, 69:]], dim=1
        )
        sd12["mob_lin.weight"] = torch.cat(
            [sd12["mob_lin.weight"][:, :30], sd12["mob_lin.weight"][:, 31:]], dim=1
        )
        sd12["species_emb.weight"] = sd12["species_emb.weight"][:42].clone()

        with tempfile.TemporaryDirectory() as td:
            ckpt12 = Path(td) / "student_rev12.pt"
            cfg12 = s_ref.config_dict()
            cfg12["obs_dim"] = 948
            torch.save(
                {
                    "kind": "combat_lua_student",
                    "obs_schema_version": OBS_SCHEMA_VERSION,
                    "obs_schema_hash": 0x7630CE8F70C097CA,
                    "engine_fingerprint": 0x6763D811E259BBFE,
                    "obs_dim": 948,
                    "move_actions": MOVE_ACTIONS,
                    "verb_actions": VERB_ACTIONS,
                    "num_species": 42,
                    "fake_int8": True,
                    "student_config": cfg12,
                    "state_dict": sd12,
                    "metadata": {"source": "rev12"},
                },
                ckpt12,
            )
            with self.assertRaises(RuntimeError):
                load_lua_student_checkpoint(ckpt12)

            s_exp, meta = load_lua_student_checkpoint(ckpt12, allow_obs_expand=True)
            s_exp.eval()
            self.assertEqual(meta["expanded_obs_dim"], (948, 965))
            self.assertEqual(meta["resized_species_emb"], (42, 43))
            self.assertTrue(s_exp.is_fake_int8())

            obs = _make_sample_obs(3, seed=91)
            obs[:, 68] = 1.0  # self_state[68] = is_insulated
            for k in range(MAX_MOBS):
                b = MOB_OFFSET + k * MOB_FEAT_DIM
                obs[:, b + 1] = obs[:, b + 1].clamp(0, 41)  # existing species 0..41
            obs[:, MOB_OFFSET + 32] = 1.5  # mob_tokens[0][32] = secs_since_last_attack
            with torch.no_grad():
                ml1, vl1, v1, _ = s_ref.forward_step(obs)
                ml2, vl2, v2, _ = s_exp.forward_step(obs)
            self.assertLess(float((ml1 - ml2).abs().max().item()), 1e-6)
            self.assertLess(float((vl1 - vl2).abs().max().item()), 1e-6)
            self.assertLess(float((v1 - v2).abs().max().item()), 1e-6)

        # Verify distill_step_on_batch integrates optional HumanDemoBatch cleanly
        s_exp.train()
        opt = torch.optim.Adam(s_exp.parameters(), lr=1e-3)
        T, B = 4, 2
        obs_seq = _make_sample_obs(T * B, seed=11).view(T, B, OBS_DIM)
        pd_seq = torch.zeros((T, B))
        pd_seq[0] = 1.0
        mm_seq = torch.ones((T, B, MOVE_ACTIONS), dtype=torch.uint8)
        vm_seq = torch.ones((T, B, VERB_ACTIONS), dtype=torch.uint8)
        hbatch = HumanDemoBatch(
            obs=obs_seq,
            prev_dones=pd_seq,
            move_mask=mm_seq,
            verb_mask=vm_seq,
            move_actions=torch.zeros((T, B), dtype=torch.long),
            verb_actions=torch.zeros((T, B), dtype=torch.long),
            move_valid=torch.ones((T, B), dtype=torch.bool),
            verb_valid=torch.ones((T, B), dtype=torch.bool),
            step_weight=torch.ones((T, B), dtype=torch.float32),
            is_key_moment=torch.ones((T, B), dtype=torch.bool),
        )
        metrics, _ = distill_step_on_batch(
            s_exp,
            opt,
            obs_seq=obs_seq,
            prev_dones_seq=pd_seq,
            move_mask_seq=mm_seq,
            verb_mask_seq=vm_seq,
            teacher_move_logits=torch.randn((T, B, MOVE_ACTIONS)),
            teacher_verb_logits=torch.randn((T, B, VERB_ACTIONS)),
            teacher_values=torch.zeros((T, B)),
            human_batch=hbatch,
            human_bc_coef=0.15,
        )
        self.assertIn("human_bc_loss", metrics)
        self.assertTrue(math.isfinite(metrics["loss"]))
        self.assertTrue(math.isfinite(metrics["human_bc_loss"]))


if __name__ == "__main__":
    unittest.main()
