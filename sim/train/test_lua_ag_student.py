"""Unit, QAT, encoder/engine parity, and DST Build 768999 Lua 5.1.4 VM tests for
`AGLuaStudent`, `export_ag_lua`, and `ag_lua_runtime.lua`."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from . import (
    EXPECTED_ENGINE_FINGERPRINT,
    EXPECTED_OBS_SCHEMA_HASH,
    MOVE_ACTIONS,
    OBS_DIM,
    VERB_ACTIONS,
    VERB_NAMES,
)
from .dataset import ARENA_CENTER_X, ARENA_CENTER_Z, FrameObsTracker
from .export_ag_lua import export_ag_student_to_lua
from .live_policy import LivePolicyEngine, move_dir_to_vec
from .lua_ag_student import (
    AGDistillConfig,
    AGLuaStudent,
    OBS_SCHEMA_VERSION,
    distill_ag_lua_student,
    load_ag_lua_student_checkpoint,
    save_ag_lua_student_checkpoint,
    train_ag_lua_ppo,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
LUA_RUNTIME_PATH = REPO_ROOT / "sim" / "train" / "ag_lua_runtime.lua"


def _make_sample_ag_obs(batch_size: int = 2, seed: int = 42) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    obs = torch.randn((batch_size, OBS_DIM), generator=g) * 0.35
    obs[:, 0] = 0.85
    obs[:, 8] = 1.0
    obs[:, 11] = 1.0
    obs[:, 14] = 1.0
    obs[:, 20] = 2.0
    obs[:, 36] = 1.0
    return obs


def _find_installed_dst_server_bin() -> Optional[Path]:
    """Locate the locally installed DST dedicated server binary (no hardcoded user paths)."""
    env_dir = os.environ.get("DST_GAME_DIR")
    candidates: list[Path] = []
    if env_dir:
        candidates.append(Path(env_dir))
    if sys.platform == "win32":
        pf86 = os.environ.get("ProgramFiles(x86)") or r"C:\Program Files (x86)"
        candidates.append(Path(pf86) / "Steam" / "steamapps" / "common" / "Don't Starve Together")
    elif sys.platform == "darwin":
        candidates.append(
            Path.home() / "Library" / "Application Support" / "Steam" / "steamapps" / "common" / "Don't Starve Together"
        )
    else:
        candidates.append(
            Path.home() / ".local" / "share" / "Steam" / "steamapps" / "common" / "Don't Starve Together"
        )

    for root in candidates:
        if sys.platform == "win32":
            exe = root / "bin64" / "dontstarve_dedicated_server_nullrenderer_x64.exe"
        elif sys.platform == "darwin":
            exe = root / "dontstarve_steam.app" / "Contents" / "MacOS" / "dontstarve_dedicated_server_nullrenderer"
        else:
            exe = root / "bin64" / "dontstarve_dedicated_server_nullrenderer_x64"
        if exe.is_file():
            return exe
    return None


def _lua_escape(s: str) -> str:
    return (
        s.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\r", "")
        .replace("\n", "\\n")
    )


def _py_to_lua_literal(v: Any) -> str:
    """Serialize a JSON-compatible Python structure into a valid Lua 5.1 literal."""
    if v is None:
        return "nil"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return f"{v:.9g}"
    if isinstance(v, str):
        return '"' + _lua_escape(v) + '"'
    if isinstance(v, (list, tuple)):
        return "{" + ",".join(_py_to_lua_literal(x) for x in v) + "}"
    if isinstance(v, dict):
        items = []
        for k, val in v.items():
            if val is None:
                continue
            items.append(f'["{_lua_escape(str(k))}"]={_py_to_lua_literal(val)}')
        return "{" + ",".join(items) + "}"
    raise TypeError(f"Unsupported type for Lua literal: {type(v)!r}")


def _build_synthetic_ag_arena_frames() -> list[dict[str, Any]]:
    """Build 100 realistic multi-entity `demo_rec`-schema AG arena frames (zero `.local/` deps).

    Exercises every branch of `FrameObsTracker` and `LivePolicyEngine`:
    - Episode 1 (0..49): World 7 fallback `clr8` + live `clr8`, full AG anim state machine
      (`idle` -> `taunt` -> `atk_pre`/`paw_loop` unified timer -> `atk` -> `bite` -> `stun_pre` ->
      `stun_loop`/`stun_hit` unified timer -> `stun_pst` -> `p2` `jump_atk_pre` >=1.0s `leap_locked`
      -> `jump_atk_loop` -> `burning` fire light -> `death`), 7 pillars (perm/falling/breaking/settled),
      shadows (`crawlinghorror`/`terrorbeak`/`ruinsnightmare` with `atk` timers, `can_see`/`can_hit`),
      spiders (`spider_dropper` `rot`/`fdot`/`atk`/`can_hit`), tentacles (`bigshadowtentacle`, fresh
      vs >1.2s stale vs overlapping `minotaur_blood_big`, `breach_pst`/`atk_pst`), multiple dropped
      lanterns (`vis=True/False`, explicit vs implicit `r`, `lantern_id` tie-breaking, fuel thresholds),
      `flower_cave*`, glowberry eat confirmation, torch toss + excluded-ID binding + landing + pickup
      + craft + invalid flinch toss rejection, `build_pre`/`build_loop`/`hit` Wilson states, chest
      blocked vs clear, AND out-of-order stale frames (<1s) with retroactive glowberry & torch-toss
      RPC confirmations!
    - Episode 2 (50..74): `lc="ghost"` lifecycle reset -> fresh `in_game` episode!
    - Episode 3 (75..99): `session` switch reset + `sim_t` rollback (>1.0s) reset!
    """
    frames: list[dict[str, Any]] = []
    cx, cz = ARENA_CENTER_X, ARENA_CENTER_Z

    ag_anim_seq = [
        "idle", "idle", "taunt", "taunt", "walk_loop",
        "atk_pre", "atk_pre", "paw_loop", "paw_loop", "atk",
        "atk", "bite", "gore", "stun_pre", "stun_loop",
        "stun_hit", "stun_loop", "stun_hit", "stun_pst", "walk_loop",
        "jump_atk_pre", "jump_atk_pre", "jump_atk_pre", "jump_atk_pre", "jump_atk_pre",
        "jump_atk_pre", "jump_atk_pre", "jump_atk_pre", "jump_atk_pre", "jump_atk_pre",
        "jump_atk_pre", "jump_atk_pre", "jump_atk_pre", "jump_atk_pre", "jump_atk_pre",
        "jump_atk_pre", "jump_atk_pre", "jump_atk_loop", "jump_atk_loop", "jump_atk_pst",
        "walk_loop", "walk_loop", "walk_loop", "death", "death",
        "death", "death", "death", "death", "death",
    ]

    for i in range(50):
        t = round(10.0 + i * 0.067, 4)
        px = round(cx + math.cos(i * 0.17) * 5.5, 2)
        pz = round(cz + math.sin(i * 0.13) * 4.5, 2)
        ag_anim = ag_anim_seq[i]
        ag_dead = ag_anim == "death"
        ag_p2 = i >= 19
        ag_burning = 38 <= i <= 41
        ag_x = round(cx + 4.5 - i * 0.12, 2)
        ag_z = round(cz - 2.5 + math.sin(i * 0.25) * 3.0, 2)

        # Player hands, inventory, animations, and RPC timeline
        hands = "hambat"
        if i in (3, 4):
            hands = "lantern"
        elif i in (14, 15, 24):
            hands = "torch"

        p_anim = "run_loop" if (i % 3 != 0) else "idle"
        raw_busy = False
        p_atk = (i % 7 == 2)
        if i == 10:
            p_anim = "hit"
            raw_busy = True
        elif i == 11:
            p_anim = "build_pre"
            raw_busy = False
        elif i == 12:
            p_anim = "build_loop"
            raw_busy = False
        elif i == 15:
            p_anim = "throw"
            raw_busy = True
        elif i == 25:
            # Invalid toss confirmation (flinch)
            p_anim = "hit"
            raw_busy = True

        # Inventory counts evolving across eat/toss/pickup/craft/refuel events
        glow_cnt = 2 if i < 6 else (1 if i < 31 else 0)
        torch_cnt = 2
        if 15 <= i <= 18:
            torch_cnt = 1  # Tossed torch on i=15
        elif 19 <= i <= 21:
            torch_cnt = 2  # Picked up tossed torch on i=19
        elif 22 <= i <= 24:
            torch_cnt = 3  # Crafted torch on i=22
        elif 25 <= i <= 33:
            torch_cnt = 2  # Invalid toss drop on i=25
        elif i >= 34:
            torch_cnt = 1  # Delayed out-of-order toss drop on i=34

        rpcs: list[dict[str, Any]] = []
        if i == 5:
            rpcs.append({"rpc": "UseItemFromInvTile", "action": "EAT", "item": {"id": "g1", "prefab": "wormlight_lesser"}})
        elif i == 6:
            rpcs.append({"rpc": "AttackButton", "target": {"id": "ag1", "prefab": "minotaur"}})
        elif i == 14:
            rpcs.append({"rpc": "RightClick", "action": "TOSS", "x": round(px + 2.0, 2), "z": round(pz + 1.0, 2)})
        elif i == 18:
            rpcs.append({
                "rpc": "LeftClick",
                "action": "PICKUP",
                "x": round(px + 1.5, 2),
                "z": round(pz + 0.8, 2),
                "target": {"id": "gt_new", "prefab": "torch"},
            })
        elif i == 21:
            rpcs.append({"rpc": "MakeRecipeFromMenu", "recipe": "torch"})
        elif i == 24:
            rpcs.append({"rpc": "RightClick", "action": "TOSS", "x": round(px - 1.5, 2), "z": round(pz, 2)})
        elif i == 27:
            rpcs.append({
                "rpc": "ControllerUseItemOnItemFromInvTile",
                "action": "ADDFUEL",
                "args": [12, {"id": "lan1", "prefab": "lantern"}, {"id": "b1", "prefab": "lightbulb"}],
            })
        elif i == 28:
            rpcs.append({
                "rpc": "ControllerUseItemOnSceneFromInvTile",
                "action": "ADDWETFUEL",
                "args": [13, {"id": "b2", "prefab": "lightbulb"}, {"id": "lan2", "prefab": "lantern"}],
            })
        elif i == 29:
            rpcs.append({"rpc": "MakeRecipeFromMenu", "recipe": "footballhat"})
        elif i == 46:
            rpcs.append({"rpc": "LeftClick", "action": "RUMMAGE", "target": {"id": "chest1", "prefab": "minotaurchest"}})

        # Out-of-order stale frame tests:
        # i=31 drops glow_cnt from 1->0 WITHOUT RPC; i=32 is stale (sim_t back 0.15s) carrying EAT wormlight_lesser!
        # i=34 drops torch_cnt from 2->1 while busy="throw" WITHOUT RPC; i=35 is stale (sim_t back 0.15s) carrying TOSS!
        if i == 32:
            t = round(10.0 + 31 * 0.067 - 0.15, 4)
            rpcs = [{"rpc": "UseItemFromInvTile", "action": "EAT", "item": {"id": "g2", "prefab": "wormlight_lesser"}}]
        elif i == 34:
            raw_busy = True
            p_anim = "throw"
        elif i == 35:
            t = round(10.0 + 34 * 0.067 - 0.15, 4)
            rpcs = [{"rpc": "RightClick", "action": "TOSS", "x": round(px + 1.2, 2), "z": round(pz - 0.9, 2)}]

        # Pillars: 7 total (>6 slots) mixing perm, falling (y>0.3 & anim="fall"), breaking (skipped), settled
        pillars = [
            {"id": "p1", "prefab": "pillar_ruins", "x": round(cx - 6.0, 2), "y": 0.0, "z": round(cz + 4.0, 2), "anim": "idle", "barrier": True},
            {"id": "p2", "prefab": "pillar_ruins", "x": round(cx + 8.0, 2), "y": 0.0, "z": round(cz - 5.0, 2), "anim": "idle"},
            {"id": "p3", "prefab": "ruins_cavein_obstacle", "x": round(cx + 2.0, 2), "y": 1.2, "z": round(cz + 3.0, 2), "anim": "idle", "barrier": False},
            {"id": "p4", "prefab": "ruins_cavein_obstacle", "x": round(cx - 2.0, 2), "y": 0.0, "z": round(cz - 3.0, 2), "anim": "fall_loop", "barrier": False},
            {"id": "p5", "prefab": "ruins_cavein_obstacle", "x": round(cx + 1.0, 2), "y": 0.0, "z": round(cz + 1.0, 2), "anim": "break_big", "barrier": False},
            {"id": "p6", "prefab": "ruins_cavein_obstacle", "x": round(cx - 4.0, 2), "y": 0.0, "z": round(cz - 6.0, 2), "anim": "idle", "barrier": True},
            {"id": "p7", "prefab": "ruins_cavein_obstacle", "x": round(cx + 5.0, 2), "y": 0.0, "z": round(cz + 7.0, 2), "anim": "idle", "barrier": False},
            {"id": "p8", "prefab": "pillar_ruins", "x": round(cx - 11.0, 2), "y": 0.0, "z": round(cz + 1.0, 2), "anim": "idle", "barrier": True},
        ]

        # Shadows + Spiders
        shadows: list[dict[str, Any]] = [
            {
                "id": "sh_b1", "prefab": "terrorbeak",
                "x": round(px + 4.0, 2), "z": round(pz + 1.5, 2),
                "atk": (4 <= i <= 12), "can_hit": True, "can_see": (i % 5 != 0),
            },
            {
                "id": "sh_c1", "prefab": "crawlinghorror",
                "x": round(px - 5.5, 2), "z": round(pz - 2.0, 2),
                "atk": (10 <= i <= 16), "can_hit": (i % 4 != 1), "can_see": True,
            },
            {
                "id": "sh_r1", "prefab": "ruinsnightmare",
                "x": round(px + 9.0, 2), "z": round(pz - 6.0, 2),
                "atk": False, "can_hit": True,
            },
            # Out of 30u range -> must be filtered out
            {
                "id": "sh_far", "prefab": "terrorbeak",
                "x": round(px + 35.0, 2), "z": round(pz, 2),
                "atk": True, "can_hit": True, "can_see": True,
            },
            {
                "id": "sp1", "prefab": "spider_dropper",
                "x": round(px + 3.2, 2), "z": round(pz - 2.8, 2),
                "rot": float((i * 27) % 360 - 180), "atk": (i % 6 == 0), "can_hit": True, "can_see": True,
            },
            {
                "id": "sp2", "prefab": "spider_dropper",
                "x": round(px - 7.0, 2), "z": round(pz + 5.0, 2),
                "rot": 45.0, "atk": False, "can_hit": False, "can_see": False,
            },
        ]

        # Tentacles (testing active, fresh blood, >1.2s stale blood, overlapping blood, despawning anims)
        chest_x, chest_z = round(px + 1.8, 2), round(pz + 0.4, 2)
        tentacles: list[dict[str, Any]] = []
        if ag_p2:
            if i < 45:
                tentacles.append({
                    "id": "tn_active", "prefab": "bigshadowtentacle",
                    "x": round(chest_x + 2.0, 2), "z": round(chest_z + 1.0, 2),
                    "anim": "atk_loop", "atk": False,
                })
            # Persistent blood decal started at i=19 -> fresh for <=1.2s (i=19..36), stale after >1.2s (i>=38)!
            tentacles.append({
                "id": "blood_old", "prefab": "minotaur_blood_big",
                "x": round(px - 4.0, 2), "z": round(pz + 3.0, 2),
                "anim": "idle", "atk": False,
            })
            # Blood overlapping active tentacle (<=1.5u) -> filtered out while tn_active is alive
            tentacles.append({
                "id": "blood_overlap", "prefab": "minotaur_blood_big",
                "x": round(chest_x + 2.4, 2), "z": round(chest_z + 1.2, 2),
                "anim": "idle", "atk": False,
            })
            # Despawning tentacle -> must always be filtered out
            tentacles.append({
                "id": "tn_pst", "prefab": "bigshadowtentacle",
                "x": round(px + 1.0, 2), "z": round(pz + 1.0, 2),
                "anim": "breach_pst", "atk": True,
            })

        # Lights: 2 ground lanterns (one visible, one hidden `vis=False`!), 2 flowers, recorded torches
        lights: list[dict[str, Any]] = [
            {"id": "102", "prefab": "lantern", "x": round(px + 2.0, 2), "z": round(pz, 2), "r": 3.8, "vis": False},
            {"id": "101", "prefab": "lantern", "x": round(px + 2.0, 2), "z": round(pz + 0.5, 2), "r": 4.2, "vis": True},
            {"id": "fl1", "prefab": "flower_cave_triple", "x": round(px - 6.0, 2), "z": round(pz + 2.0, 2), "r": 4.5},
            {"id": "fl2", "prefab": "flower_cave", "x": round(px + 11.0, 2), "z": round(pz - 4.0, 2), "r": 2.4},
            {"id": "gt_existing", "prefab": "torch", "x": round(cx - 8.0, 2), "z": round(cz + 6.0, 2), "r": 5.0, "landed": True},
        ]
        # Recorded entity for the newly tossed torch appearing on frames 17..18 (binds ID "gt_new"!)
        if i in (17, 18):
            lights.append({
                "id": "gt_new", "prefab": "torch",
                "x": round(px + 1.6, 2), "z": round(pz + 0.9, 2),
                "r": 5.0, "landed": True,
            })
        if i in (3, 4):
            # Carried lantern only
            lights = [lt for lt in lights if lt["prefab"] != "lantern"]

        loot = []
        if ag_dead:
            loot.append({"id": "chest1", "prefab": "minotaurchest", "x": chest_x, "z": chest_z})

        p_rec: dict[str, Any] = {
            "x": px, "z": pz, "rot": float((i * 19) % 360 - 180),
            "hp": round(max(15.0, 150.0 - i * 1.8), 2),
            "hun": round(140.0 - i * 0.4, 2),
            "san": round(max(10.0, 85.0 - i * 1.1), 2),
            "mv": (i % 3 != 0),
            "busy": raw_busy,
            "atk": p_atk,
            "lit": (i % 9 != 0),
            "lval": 0.85 if (i % 9 != 0) else 0.05,
            "anim": p_anim,
            "hands": hands,
            "lantern_pct": 0.65 if i < 20 else (0.998 if i < 30 else 0.01),
            "has_lantern": (i in (3, 4, 27)),
            "head_pct": round(max(0.0, 0.95 - i * 0.015), 3),
            "hats": 2 if i < 25 else 1,
            "torch_cnt": torch_cnt,
            "glow_cnt": glow_cnt,
            "blue_cnt": 8 - (i // 10),
            "bulb_cnt": 6 if i < 40 else 0,
            "grass_cnt": 5,
            "twigs_cnt": 4,
            "skin_cnt": 2 if i < 30 else 0,
            "rope_cnt": 1 if i % 2 == 0 else 0,
            "lantern_id": "101",
        }
        # Omit `hambat_pct` on i==0 to exercise 0.387 legacy default; set explicit fresh/stale values elsewhere
        if i > 0:
            p_rec["hambat_pct"] = 0.0 if i == 42 else round(max(0.2, 1.0 - i * 0.008), 3)
        # Omit `clr8` on i<5 to exercise World 7 `_clearance_8dir` raycast fallback; include live `clr8` on i>=5
        if i >= 5:
            p_rec["clr8"] = [round(0.25 + 0.08 * ((i + k) % 8), 3) for k in range(8)]

        frames.append({
            "session": "sess-A",
            "sim_t": t,
            "lc": "in_game",
            "p": p_rec,
            "ag": {
                "id": "ag1", "x": ag_x, "z": ag_z, "rot": float((i * 23) % 360 - 180),
                "anim": ag_anim, "p2": ag_p2, "dead": ag_dead, "burning": ag_burning,
                "can_see": True if i != 20 else False,
            },
            "pillars": pillars,
            "shadows": shadows,
            "tentacles": tentacles,
            "lights": lights,
            "loot": loot,
            "rpcs": rpcs,
        })

    # Episode 2 (50..74): lc="ghost" reset at 50..51, then fresh in_game episode at 52..74
    for j in range(25):
        t = round(20.0 + j * 0.067, 4)
        lc = "ghost" if j < 2 else "in_game"
        px = round(cx - 3.0 + j * 0.25, 2)
        pz = round(cz + 2.0 - j * 0.15, 2)
        frames.append({
            "session": "sess-A",
            "sim_t": t,
            "lc": lc,
            "p": {
                "x": px, "z": pz, "hp": 0.0 if lc == "ghost" else 145.0,
                "hun": 130.0, "san": 120.0, "mv": lc == "in_game", "busy": False,
                "atk": False, "lit": True, "hands": "hambat", "hambat_pct": 0.98,
                "lantern_pct": 0.90, "has_lantern": True, "head_pct": 1.0, "hats": 2,
                "torch_cnt": 1, "glow_cnt": 1, "blue_cnt": 10, "bulb_cnt": 5,
                "grass_cnt": 4, "twigs_cnt": 4, "skin_cnt": 1, "rope_cnt": 0,
                "clr8": [0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55],
            },
            "ag": {
                "id": "ag2", "x": round(cx + 9.0, 2), "z": round(cz - 1.0, 2),
                "rot": 180.0, "anim": "taunt" if j < 8 else "paw_loop",
                "p2": False, "dead": False, "burning": False, "can_see": True,
            },
            "pillars": [
                {"id": "ep2_p1", "prefab": "pillar_ruins", "x": round(cx, 2), "y": 0.0, "z": round(cz + 6.0, 2), "anim": "idle", "barrier": True},
            ],
            "shadows": [],
            "tentacles": [],
            "lights": [
                {"id": "ep2_fl", "prefab": "flower_cave_double", "x": round(cx + 3.0, 2), "z": round(cz + 2.0, 2), "r": 3.5},
            ],
            "loot": [],
            "rpcs": [],
        })

    # Episode 3 (75..99): Fresh Ruins world at (x=+320, z=-210) with Thulecite kit (`ruins_bat`,
    # `ruinshat`, `armorruins`), real `dropperwebs`, session switch ("sess-B") at 75, sim_t rollback
    # >1.0s at 88, Phase 2 `jump_atk_pre >= 1.00s` relative leap lock, and missing-melee guard!
    fx0, fz0 = 320.0, -210.0
    for j in range(25):
        t = round(30.0 + j * 0.067, 4) if j < 13 else round(5.0 + (j - 13) * 0.15, 4)
        px = round(fx0 + 2.0 - j * 0.2, 2)
        pz = round(fz0 - 3.0 + j * 0.18, 2)
        if j == 11:
            hands_ep3 = "lantern"
        elif j == 12:
            hands_ep3 = "lantern"
        else:
            hands_ep3 = "ruins_bat"
        p_ep3: dict[str, Any] = {
            "x": px, "z": pz, "hp": 120.0, "hun": 115.0, "san": 60.0,
            "mv": True, "busy": False, "atk": (j % 4 == 0), "lit": True,
            "hands": hands_ep3, "hands_pct": 0.88,
            "lantern_pct": 0.50, "has_lantern": (j in (11, 12)),
            "head": "molehat" if j == 15 else "ruinshat",
            "head_pct": 0.90 if j == 15 else 0.72,
            "body": "armorruins", "body_pct": 0.80 if j == 15 else 0.95,
            "hats": 0,
            "torch_cnt": 2, "glow_cnt": 2, "blue_cnt": 9, "bulb_cnt": 4,
            "grass_cnt": 6, "twigs_cnt": 6, "skin_cnt": 1, "rope_cnt": 1,
            "clr8": [0.5, 0.6, 0.7, 0.8, 0.9, 0.8, 0.7, 0.6],
        }
        if j == 11:
            p_ep3["has_melee"] = False
        elif j == 12:
            p_ep3["has_melee"] = True
            p_ep3["melee_pct"] = 0.91
        if j == 16:
            p_ep3["armor_cnt"] = 3

        if j < 13:
            ag_anim_ep3 = "stun_loop" if j % 2 == 0 else "stun_hit"
        elif j < 23:
            ag_anim_ep3 = "jump_atk_pre"  # t=5.00..6.35 -> locks at j=20 (ag_el=1.05s >= 1.00s)
        else:
            ag_anim_ep3 = "jump_atk_loop"

        fr_ep3: dict[str, Any] = {
            "session": "sess-B",
            "sim_t": t,
            "lc": "in_game",
            "p": p_ep3,
            "ag": {
                "id": "ag3", "x": round(px + 5.0, 2), "z": round(pz - 3.0, 2),
                "rot": -45.0, "anim": ag_anim_ep3,
                "p2": j >= 10, "dead": False, "burning": False, "can_see": True,
            },
            "pillars": [
                {"id": "ep3_p1", "prefab": "pillar_ruins", "x": round(fx0 - 5.0, 2), "y": 0.0, "z": round(fz0, 2), "anim": "idle", "barrier": True},
                {"id": "ep3_p2", "prefab": "ruins_cavein_obstacle", "x": round(fx0 + 4.0, 2), "y": 0.0, "z": round(fz0 - 4.0, 2), "anim": "idle", "barrier": False},
            ],
            "shadows": [
                {"id": "ep3_sh", "prefab": "crawlinghorror", "x": round(px - 3.5, 2), "z": round(pz + 1.0, 2), "atk": (j % 3 == 0), "can_hit": True, "can_see": True},
                {"id": "ep3_sp", "prefab": "spider_dropper", "x": round(px + 4.5, 2), "z": round(pz - 1.5, 2), "rot": 120.0, "atk": False, "can_hit": True, "can_see": True},
            ],
            "tentacles": [],
            "lights": [
                {"id": "ep3_l1", "prefab": "lantern", "x": round(px - 1.5, 2), "z": round(pz - 1.0, 2), "r": 4.0, "vis": True},
            ],
            "loot": [],
            "rpcs": [],
        }
        if j < 6:
            fr_ep3["dropperwebs"] = [{"id": "ep3_dw", "x": round(px + 10.0, 2), "z": pz}]
        frames.append(fr_ep3)

    assert len(frames) == 100
    return frames


def _pick_free_dst_lan_port(preferred: tuple[int, ...] = (11017, 11016, 11015, 11018)) -> int:
    """Pick a free loopback UDP port inside DST's LAN-only port range `[10998, 11018]`."""
    for p in preferred:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.bind(("127.0.0.1", p))
            return p
        except OSError:
            continue
        finally:
            sock.close()
    return preferred[0]


def _run_dst51_self_contained(
    dst_bin: Path,
    named_chunks: list[tuple[str, str]],
    *,
    port: Optional[int] = None,
    timeout_s: float = 240.0,
) -> list[str]:
    """Boot a 100% self-contained isolated offline LAN DST dedicated server inside a temp dir,
    execute Lua chunks inside the real PUC-Rio Lua 5.1.4 VM (with Klei's `strict.lua` active!),
    and shut down cleanly. Reuses an OS-temp worldgen cache when available to keep repeat runs fast."""
    chosen_port = _pick_free_dst_lan_port() if port is None else int(port)
    cache_save_dir = Path(tempfile.gettempdir()) / "dst_ag_lua_vm_save_cache_v1"

    with tempfile.TemporaryDirectory(prefix="dst_ag_lua_vm_") as td:
        vm_root = Path(td)
        cluster_dir = vm_root / "dst-test" / "AgVm"
        shard_dir = cluster_dir / "Master"
        shard_dir.mkdir(parents=True, exist_ok=True)
        (cluster_dir / "cluster.ini").write_text(
            "[GAMEPLAY]\ngame_mode = survival\nmax_players = 1\npvp = false\n"
            "[NETWORK]\ncluster_name = AgLuaTest\noffline_cluster = true\nlan_only_cluster = true\n"
            "[SHARD]\nshard_enabled = false\n[MISC]\nconsole_enabled = true\n",
            encoding="utf-8",
        )
        (cluster_dir / "cluster_token.txt").write_text("offline-ag-lua-test-token\n", encoding="utf-8")
        (shard_dir / "server.ini").write_text(
            f"[NETWORK]\nserver_port = {chosen_port}\n[SHARD]\nis_master = true\n"
            f"[STEAM]\nmaster_server_port = {27100 + (chosen_port % 4000)}\n"
            f"authentication_port = {31100 + (chosen_port % 4000)}\n",
            encoding="utf-8",
        )
        (shard_dir / "worldgenoverride.lua").write_text(
            'return { override_enabled = true, overrides = { world_size = "small" } }\n',
            encoding="utf-8",
        )
        used_cache = False
        if (cache_save_dir / "shardindex").is_file():
            try:
                shutil.copytree(cache_save_dir, shard_dir / "save")
                used_cache = True
            except OSError:
                used_cache = False

        proc = subprocess.Popen(
            [
                str(dst_bin),
                "-persistent_storage_root", str(vm_root),
                "-conf_dir", "dst-test",
                "-cluster", "AgVm",
                "-shard", "Master",
                "-bind_ip", "127.0.0.1",
                "-port", str(chosen_port),
                "-skip_update_server_mods",
                "-console",
            ],
            cwd=str(dst_bin.parent),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        t0 = time.monotonic()
        sent = False
        capturing = False
        out_lines: list[str] = []
        tail: list[str] = []
        try:
            while True:
                if time.monotonic() - t0 > timeout_s:
                    raise TimeoutError(f"DST Lua 5.1.4 VM timed out after {timeout_s}s; tail:\n" + "\n".join(tail[-25:]))
                assert proc.stdout is not None
                line = proc.stdout.readline()
                if not line:
                    if proc.poll() is not None:
                        break
                    time.sleep(0.01)
                    continue
                s = line.rstrip("\r\n")
                tail.append(s)
                if len(tail) > 40:
                    tail.pop(0)
                is_echo = "RemoteCommandInput:" in s
                if (not is_echo) and ("__AG_LUA_BEGIN__" in s):
                    capturing = True
                if capturing and (not is_echo):
                    out_lines.append(s)
                if (not sent) and ("Telling Client our new session identifier" in s or "Sim paused" in s):
                    sent = True
                    assert proc.stdin is not None
                    for name, src in named_chunks:
                        proc.stdin.write('rawset(_G, "_AG_B", {})\n')
                        for i in range(0, len(src), 3500):
                            proc.stdin.write(f'_AG_B[#_AG_B+1] = "{_lua_escape(src[i:i+3500])}"\n')
                        proc.stdin.write(
                            f'local _s = table.concat(_AG_B); rawset(_G, "_AG_B", nil); '
                            f'local _f, _e = loadstring(_s, "@{name}"); '
                            f'if not _f then print("LOAD_ERR {name}: " .. tostring(_e)) '
                            f'else local _ok, _r = pcall(_f); '
                            f'if not _ok then print("RUN_ERR {name}: " .. tostring(_r)) '
                            f'else rawset(_G, "{name}", _r) end end\n'
                        )
                        proc.stdin.flush()
                    proc.stdin.write('print("__AG_LUA_" .. "DONE__")\n')
                    proc.stdin.flush()
                if (not is_echo) and ("__AG_LUA_DONE__" in s):
                    assert proc.stdin is not None
                    proc.stdin.write("c_shutdown(false)\n")
                    proc.stdin.flush()
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        proc.terminate()
                        proc.wait(timeout=5)
                    break
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except OSError:
                    pass
        if not out_lines:
            raise RuntimeError("No output captured from DST VM! Tail:\n" + "\n".join(tail[-25:]))
        # Populate OS-temp save cache once after a clean cold boot so repeat runs skip worldgen
        if (not used_cache) and (shard_dir / "save" / "shardindex").is_file() and not cache_save_dir.exists():
            tmp_cache = cache_save_dir.with_name(f"{cache_save_dir.name}_{os.getpid()}")
            try:
                shutil.copytree(shard_dir / "save", tmp_cache)
                tmp_cache.replace(cache_save_dir)
            except OSError:
                shutil.rmtree(tmp_cache, ignore_errors=True)
        return out_lines


class TestAGLuaStudent(unittest.TestCase):
    def test_fake_int8_qat_sequence_parity_and_gradients(self) -> None:
        torch.manual_seed(7)
        for enc_dim, hidden_dim, gru_rank in ((128, 128, 0), (160, 128, 0), (128, 192, 48), (160, 256, 0)):
            model = AGLuaStudent(enc_dim=enc_dim, hidden_dim=hidden_dim, gru_rank=gru_rank).train()
            model.set_fake_int8(True)
            T, B = 6, 3
            obs_seq = torch.stack([_make_sample_ag_obs(B, seed=10 + t) for t in range(T)], dim=0)
            prev_dones = torch.zeros((T, B), dtype=torch.float32)
            prev_dones[2, 1] = 1.0
            prev_dones[4, 0] = 1.0

            m_seq, v_seq, h_end = model.actor.forward_sequence(obs_seq, prev_dones)
            h_cur = model.actor.init_hidden(B, torch.device("cpu"))
            for t in range(T):
                h_cur = h_cur * (1.0 - prev_dones[t]).view(1, B, 1)
                mt, vt, h_cur = model.actor.forward_step(obs_seq[t], h_cur)
                self.assertLess(float((m_seq[t] - mt).detach().abs().max()), 1e-5)
                self.assertLess(float((v_seq[t] - vt).detach().abs().max()), 1e-5)
            self.assertLess(float((h_end - h_cur).detach().abs().max()), 1e-5)

            loss = m_seq.pow(2).mean() + v_seq.pow(2).mean()
            loss.backward()
            for name, p in model.actor.named_parameters():
                self.assertIsNotNone(p.grad, f"missing grad on {name}")
                self.assertTrue(torch.isfinite(p.grad).all(), f"non-finite grad on {name}")

    def test_checkpoint_save_load_and_export_guards(self) -> None:
        torch.manual_seed(11)
        m = AGLuaStudent(enc_dim=128, hidden_dim=128, gru_rank=0)
        m.set_fake_int8(True)
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "ag_stu.pt"
            save_ag_lua_student_checkpoint(ckpt, m, metadata={"policy_hz": 15})
            loaded, meta = load_ag_lua_student_checkpoint(ckpt)
            self.assertTrue(loaded.is_fake_int8())
            self.assertEqual(meta["policy_hz"], 15)
            obs = _make_sample_ag_obs(1, seed=55)
            with torch.no_grad():
                m1, v1, _ = m.actor.forward_step(obs)
                m2, v2, _ = loaded.actor.forward_step(obs)
            self.assertLess(float((m1 - m2).abs().max()), 1e-6)
            self.assertLess(float((v1 - v2).abs().max()), 1e-6)

            with self.assertRaises(RuntimeError):
                load_ag_lua_student_checkpoint(ckpt, expected_obs_schema_hash=EXPECTED_OBS_SCHEMA_HASH ^ 1)
            with self.assertRaises(RuntimeError):
                load_ag_lua_student_checkpoint(ckpt, expected_engine_fingerprint=EXPECTED_ENGINE_FINGERPRINT ^ 1)

            lua_out = Path(td) / "ag_lua_weights.lua"
            info = export_ag_student_to_lua(m, lua_out, policy_hz=15)
            self.assertEqual(info["obs_schema_version"], OBS_SCHEMA_VERSION)
            self.assertEqual(info["obs_schema_hash"], f"0x{EXPECTED_OBS_SCHEMA_HASH:016x}")
            self.assertEqual(info["engine_fingerprint"], f"0x{EXPECTED_ENGINE_FINGERPRINT:016x}")
            self.assertLess(info["zip_bytes"], 180 * 1024)
            lua_text = lua_out.read_text(encoding="utf-8")
            self.assertIn("DST_MCP_AgLuaWeights = _M", lua_text)
            self.assertIn("return _M", lua_text)

            # NaN rejection
            with torch.no_grad():
                m.actor.move_head.weight[0, 0] = float("nan")
            with self.assertRaises(ValueError):
                export_ag_student_to_lua(m, Path(td) / "bad.lua", policy_hz=15)

    def test_lua_encoder_and_engine_1to1_parity_fengari(self) -> None:
        """Prove 1:1 parity of `ag_lua_runtime.lua` (`create_encoder` + `create_engine` + `load`)
        against Python `FrameObsTracker` + `LivePolicyEngine` across 100 synthetic multi-entity
        arena frames in BOTH restricted `modimport` sandbox AND `strict.lua`-guarded `_G`."""
        node_bin = shutil.which("node")
        if not node_bin or not (REPO_ROOT / "node_modules" / "fengari").is_dir():
            self.skipTest("Node + fengari not available")

        torch.manual_seed(314)
        frames = _build_synthetic_ag_arena_frames()

        # 1. Build dense-128, low-rank-192, AND dense HardGRU-256 (e160_h256_r0, K=256 multi-pass!)
        configs = [("dense128", 128, 128, 0), ("lr192", 128, 192, 48), ("dense256", 160, 256, 0)]
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            exported: dict[str, str] = {}
            py_refs: dict[str, list[dict[str, Any]]] = {}
            py_obs_refs: list[np.ndarray] = []
            py_mm_refs: list[np.ndarray] = []
            py_vm_refs: list[np.ndarray] = []

            # Also record standalone FrameObsTracker parity via a clean LivePolicyEngine
            for tag, ed, hd, gr in configs:
                m = AGLuaStudent(enc_dim=ed, hidden_dim=hd, gru_rank=gr).eval()
                with torch.no_grad():
                    for name, p in m.actor.named_parameters():
                        if "bias" in name:
                            p.normal_(0.0, 0.15)
                        elif "ln" in name and "weight" in name:
                            p.uniform_(0.85, 1.15)
                m.set_fake_int8(True)
                out_lua = td_p / f"{tag}.lua"
                export_ag_student_to_lua(m, out_lua, policy_hz=15)
                exported[tag] = str(out_lua)

                eng_py = LivePolicyEngine(m, deterministic=True)  # type: ignore[arg-type]
                tag_refs: list[dict[str, Any]] = []
                # Capture exact obs/masks/logits by tapping tracker & forward_step in lockstep
                # with LivePolicyEngine.step(frame)
                for idx, fr in enumerate(frames):
                    # Capture pre-step obs/mask directly via a parallel FrameObsTracker only once
                    res = eng_py.step(fr)
                    tag_refs.append(res)
                py_refs[tag] = tag_refs

            # Compute exact step-by-step obs/mm/vm from a clean engine run for all 100 active frames
            m0 = AGLuaStudent(enc_dim=128, hidden_dim=192, gru_rank=48).eval()
            m0.set_fake_int8(True)
            eng_obs = LivePolicyEngine(m0, deterministic=True)  # type: ignore[arg-type]
            orig_extract = eng_obs.tracker.extract_frame
            captured_by_idx: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
            cur_idx = [-1]

            def wrapped_extract(fr: dict[str, Any]):
                out = orig_extract(fr)
                captured_by_idx[cur_idx[0]] = (out.obs.copy(), out.move_mask.copy(), out.verb_mask.copy())
                return out

            eng_obs.tracker.extract_frame = wrapped_extract  # type: ignore[method-assign]
            for idx, fr in enumerate(frames):
                cur_idx[0] = idx
                eng_obs.step(fr)

            frames_json = td_p / "frames.json"
            frames_json.write_text(json.dumps(frames), encoding="utf-8")
            harness = td_p / "run_ag_full_parity.mjs"
            harness.write_text(
                f"""
import {{ readFileSync }} from 'node:fs';
import fengari from '{(REPO_ROOT / "node_modules" / "fengari" / "src" / "fengari.js").as_uri()}';
const {{ lua, lauxlib, lualib, to_luastring, to_jsstring }} = fengari;

function pushJs(L, v) {{
  if (v === null || v === undefined) {{ lua.lua_pushnil(L); return; }}
  if (typeof v === 'boolean') {{ lua.lua_pushboolean(L, v ? 1 : 0); return; }}
  if (typeof v === 'number') {{ lua.lua_pushnumber(L, v); return; }}
  if (typeof v === 'string') {{ lua.lua_pushstring(L, to_luastring(v)); return; }}
  if (Array.isArray(v)) {{
    lua.lua_createtable(L, v.length, 0);
    for (let i = 0; i < v.length; i++) {{ pushJs(L, v[i]); lua.lua_rawseti(L, -2, i + 1); }}
    return;
  }}
  lua.lua_createtable(L, 0, Object.keys(v).length);
  for (const [k, val] of Object.entries(v)) {{ lua.lua_pushstring(L, to_luastring(k)); pushJs(L, val); lua.lua_rawset(L, -3); }}
}}

const L = lauxlib.luaL_newstate();
lualib.luaL_openlibs(L);
lua.lua_pushstring(L, to_luastring(readFileSync({json.dumps(str(LUA_RUNTIME_PATH))}, 'utf8'))); lua.lua_setglobal(L, to_luastring('RT_SRC'));
lua.lua_pushstring(L, to_luastring(readFileSync({json.dumps(exported["dense128"])}, 'utf8'))); lua.lua_setglobal(L, to_luastring('W_DENSE'));
lua.lua_pushstring(L, to_luastring(readFileSync({json.dumps(exported["lr192"])}, 'utf8'))); lua.lua_setglobal(L, to_luastring('W_LR'));
lua.lua_pushstring(L, to_luastring(readFileSync({json.dumps(exported["dense256"])}, 'utf8'))); lua.lua_setglobal(L, to_luastring('W_D256'));
pushJs(L, JSON.parse(readFileSync({json.dumps(str(frames_json))}, 'utf8'))); lua.lua_setglobal(L, to_luastring('FRAMES'));

const driver = `
-- 1. Restricted DST modimport sandbox (zero stdlib globals in mod_env!)
local rg = {{
  load = load, math = math, string = string, table = table,
  error = error, pairs = pairs, ipairs = ipairs, type = type,
  tonumber = tonumber, tostring = tostring, rawget = rawget, pcall = pcall,
}}
local mod_env = {{ GLOBAL = rg }}
local rt = assert(load(RT_SRC, "@ag_lua_runtime.lua", "t", mod_env))()
assert(mod_env.DST_MCP_AgLua == rt, "DST_MCP_AgLua global missing in mod_env")

local d_env = {{}}; local d_spec = assert(load(W_DENSE, "@dense128.lua", "t", d_env))()
assert(d_env.DST_MCP_AgLuaWeights == d_spec, "DST_MCP_AgLuaWeights missing (dense)")
local l_env = {{}}; local l_spec = assert(load(W_LR, "@lr192.lua", "t", l_env))()
assert(l_env.DST_MCP_AgLuaWeights == l_spec, "DST_MCP_AgLuaWeights missing (lr)")
local d2_env = {{}}; local d2_spec = assert(load(W_D256, "@dense256.lua", "t", d2_env))()
assert(d2_env.DST_MCP_AgLuaWeights == d2_spec, "DST_MCP_AgLuaWeights missing (dense256)")

-- 2. Emulate Klei strict.lua on a fresh _G-like environment (tests G.require path!)
do
  local strict_G = {{
    load = load, math = math, string = string, table = table,
    error = error, pairs = pairs, ipairs = ipairs, type = type,
    tonumber = tonumber, tostring = tostring, rawget = rawget, rawset = rawset, pcall = pcall,
  }}
  strict_G._G = strict_G
  local declared = {{}}
  setmetatable(strict_G, {{
    __newindex = function(t, n, v)
      if not declared[n] then
        local w = debug.getinfo(2, "S").what
        if w ~= "main" and w ~= "C" then error("strict assign to undeclared '" .. tostring(n) .. "'", 2) end
        declared[n] = true
      end
      rawset(t, n, v)
    end,
    __index = function(t, n)
      if not declared[n] and debug.getinfo(2, "S").what ~= "C" then
        error("strict read of undeclared '" .. tostring(n) .. "'", 2)
      end
      return rawget(t, n)
    end,
  }})
  local rt_s = assert(load(RT_SRC, "@ag_lua_runtime_strict.lua", "t", strict_G))()
  local w_s = assert(load(W_LR, "@lr192_strict.lua", "t", strict_G))()
  assert(rawget(strict_G, "DST_MCP_AgLua") == rt_s)
  assert(rawget(strict_G, "DST_MCP_AgLuaWeights") == w_s)
  local eng_s = rt_s.create_engine(w_s) -- G omitted -> exercises G_DEFAULT under strict.lua!
  local rs = eng_s.step_frame(FRAMES[1])
  assert(rs.ok == true and rs.active == true, "strict.lua step_frame failed")
end

-- 3. Lock & Lua 5.1 reader-only load checks
do
  local bad_h = {{}}; for k,v in pairs(d_spec) do bad_h[k]=v end; bad_h.obs_schema_hash = "0x0"
  assert(not pcall(rt.load, bad_h, rg), "must reject bad obs_schema_hash")
  local bad_f = {{}}; for k,v in pairs(d_spec) do bad_f[k]=v end; bad_f.engine_fingerprint = "0x0"
  assert(not pcall(rt.load, bad_f, rg), "must reject bad engine_fingerprint")
  assert(pcall(rt.load, bad_f, rg, {{ allow_engine_fingerprint_mismatch = true }}))
  local g51 = {{}}; for k,v in pairs(rg) do g51[k]=v end
  g51.load = function(reader, chunkname)
    if type(reader) ~= "function" then error("Lua 5.1 load requires reader fn") end
    return load(reader, chunkname)
  end
  assert(rt.load(l_spec, g51).step)
end

-- 4. Instantiate engines & verify eng.info + closure upvalue caps (<= 15!)
local ed = rt.create_engine(d_spec, rg)
local el = rt.create_engine(l_spec, rg)
local ed2 = rt.create_engine(d2_spec, rg)
for _, inf in ipairs({{ed.info, el.info, ed2.info}}) do
  for _, k in ipairs({{"obs_schema_version","obs_schema_hash","engine_fingerprint","policy_hz","weights_sha256","arch_variant","actor_params","load_ms"}}) do
    assert(inf[k] ~= nil, "missing eng.info." .. k)
  end
end

local lines = {{}}
local function rec_nups(lbl, fn)
  lines[#lines+1] = string.format("NUPS %s %d", lbl, debug.getinfo(fn, "u").nups)
end
rec_nups("dense_policy_step", ed.policy.step)
rec_nups("dense_policy_reset", ed.policy.reset)
rec_nups("dense256_policy_step", ed2.policy.step)
rec_nups("lr_policy_step", el.policy.step)
rec_nups("lr_policy_reset", el.policy.reset)
rec_nups("enc_reset", el.encoder.reset)
rec_nups("enc_observe_rpcs", el.encoder.observe_rpcs)
rec_nups("enc_extract_frame", el.encoder.extract_frame)
rec_nups("eng_reset", el.reset)
rec_nups("eng_step_frame", el.step_frame)

local function csv(arr, n)
  local p = {{}}
  for i=1,n do p[i] = string.format("%.8g", arr[i]) end
  return table.concat(p, ",")
end
local function csv_int(arr)
  local p = {{}}
  for i=1,#arr do p[i] = tostring(arr[i]) end
  return table.concat(p, ",")
end

-- Wrap lr engine's extract_frame once to emit exact obs/mm/vm for all active frames
local orig_ex = el.encoder.extract_frame
local cap_obs, cap_mm, cap_vm = nil, nil, nil
el.encoder.extract_frame = function(fr)
  local res = orig_ex(fr)
  cap_obs, cap_mm, cap_vm = res.obs, res.move_mask, res.verb_mask
  return res
end

for i = 1, #FRAMES do
  local fr = FRAMES[i]
  local rd = ed.step_frame(fr)
  local rd2 = ed2.step_frame(fr)
  cap_obs = nil
  local rl = el.step_frame(fr)
  if cap_obs then
    lines[#lines+1] = "OBS " .. i .. " " .. csv(cap_obs, 196)
    lines[#lines+1] = "MM " .. i .. " " .. csv(cap_mm, 17)
    lines[#lines+1] = "VM " .. i .. " " .. csv(cap_vm, 18)
  end
  for _, pair in ipairs({{{{"dense128", rd}}, {{"lr192", rl}}, {{"dense256", rd2}}}}) do
    local tag, r = pair[1], pair[2]
    lines[#lines+1] = string.format(
      "ENG %s %d %s %s %s %d %d %d %.4f %.4f %d %s [%s]",
      tag, i, tostring(r.ok), tostring(r.active), tostring(r.stale == true),
      r.episode_id, r.step, r.move, r.move_dx, r.move_dz, r.verb, r.verb_name, csv_int(r.legal_verbs)
    )
  end
end
OUT = table.concat(lines, string.char(10))
`;
const st = lauxlib.luaL_dostring(L, to_luastring(driver));
if (st !== lua.LUA_OK) {{ console.error(to_jsstring(lua.lua_tolstring(L, -1))); process.exit(1); }}
lua.lua_getglobal(L, to_luastring('OUT'));
console.log(to_jsstring(lua.lua_tolstring(L, -1)));
lua.lua_close(L);
""",
                encoding="utf-8",
            )
            proc = subprocess.run([node_bin, str(harness)], capture_output=True, text=True, timeout=30, check=False)
            self.assertEqual(proc.returncode, 0, f"Fengari AG full parity failed:\n{proc.stderr}\n{proc.stdout}")

            seen_eng = 0
            seen_obs = 0
            max_obs_err = 0.0
            for ln in proc.stdout.splitlines():
                if ln.startswith("NUPS "):
                    _, name, nv = ln.split()
                    self.assertLessEqual(int(nv), 15, f"{name} exceeded <=15 upvalue cap: {nv}")
                elif ln.startswith("OBS "):
                    _, idx_s, vec_s = ln.split(" ", 2)
                    idx = int(idx_s) - 1
                    arr = np.array([float(x) for x in vec_s.split(",")], dtype=np.float64)
                    ref_obs = captured_by_idx[idx][0].astype(np.float64)
                    err = float(np.max(np.abs(arr - ref_obs)))
                    max_obs_err = max(max_obs_err, err)
                    if err > 1e-5:
                        bad = int(np.argmax(np.abs(arr - ref_obs)))
                        self.fail(f"Frame {idx} obs[{bad}] mismatch: lua={arr[bad]} py={ref_obs[bad]} (max_err={err})")
                    seen_obs += 1
                elif ln.startswith("MM "):
                    _, idx_s, vec_s = ln.split(" ", 2)
                    idx = int(idx_s) - 1
                    arr = np.array([int(float(x)) for x in vec_s.split(",")], dtype=np.uint8)
                    np.testing.assert_array_equal(arr, captured_by_idx[idx][1], err_msg=f"Frame {idx} move_mask mismatch")
                elif ln.startswith("VM "):
                    _, idx_s, vec_s = ln.split(" ", 2)
                    idx = int(idx_s) - 1
                    arr = np.array([int(float(x)) for x in vec_s.split(",")], dtype=np.uint8)
                    np.testing.assert_array_equal(arr, captured_by_idx[idx][2], err_msg=f"Frame {idx} verb_mask mismatch")
                elif ln.startswith("ENG "):
                    parts = ln.split()
                    tag = parts[1]
                    idx = int(parts[2]) - 1
                    ok_s, act_s, stale_s = parts[3], parts[4], parts[5]
                    ep_id, step_n = int(parts[6]), int(parts[7])
                    mv, mdx, mdz = int(parts[8]), float(parts[9]), float(parts[10])
                    vb, vname = int(parts[11]), parts[12]
                    lv_raw = parts[13].strip("[]")
                    lv = [int(x) for x in lv_raw.split(",") if x != ""]
                    ref = py_refs[tag][idx]
                    self.assertEqual(ok_s == "true", bool(ref["ok"]), f"{tag} frame {idx} ok mismatch")
                    self.assertEqual(act_s == "true", bool(ref["active"]), f"{tag} frame {idx} active mismatch")
                    self.assertEqual(stale_s == "true", bool(ref.get("stale", False)), f"{tag} frame {idx} stale mismatch")
                    self.assertEqual(ep_id, int(ref["episode_id"]), f"{tag} frame {idx} episode_id mismatch")
                    self.assertEqual(step_n, int(ref["step"]), f"{tag} frame {idx} step mismatch")
                    self.assertEqual(mv, int(ref["move"]), f"{tag} frame {idx} move mismatch")
                    self.assertAlmostEqual(mdx, float(ref["move_dx"]), places=4)
                    self.assertAlmostEqual(mdz, float(ref["move_dz"]), places=4)
                    self.assertEqual(vb, int(ref["verb"]), f"{tag} frame {idx} verb mismatch")
                    self.assertEqual(vname, str(ref["verb_name"]), f"{tag} frame {idx} verb_name mismatch")
                    self.assertEqual(lv, list(ref["legal_verbs"]), f"{tag} frame {idx} legal_verbs mismatch")
                    seen_eng += 1

            self.assertEqual(seen_obs, len(captured_by_idx))
            self.assertEqual(seen_eng, len(frames) * len(configs))
            self.assertLessEqual(max_obs_err, 1e-5)

            # Explicit fresh-world (x=+320, z=-210) + Thulecite kit assertions on Episode 3 frames
            ep3_obs_75 = captured_by_idx[75][0]
            self.assertEqual(float(ep3_obs_75[11]), 1.0, "ruins_bat must populate melee hands slot obs[11]")
            self.assertAlmostEqual(float(ep3_obs_75[14]), 0.88, places=5)
            self.assertAlmostEqual(float(ep3_obs_75[16]), 0.95, places=5)
            self.assertAlmostEqual(float(ep3_obs_75[17]), 0.5, places=5)
            self.assertAlmostEqual(float(ep3_obs_75[195]), 0.4, places=5, msg="real dropperwebs dist must encode 10/25=0.4")
            self.assertAlmostEqual(float(captured_by_idx[81][0][195]), 2.0, places=5, msg="absent dropperwebs must encode 2.0")
            self.assertEqual(int(captured_by_idx[86][2][4]), 0, "has_melee=False must mask EQUIP_HAMBAT")
            self.assertEqual(int(captured_by_idx[87][2][4]), 1, "has_melee=True with melee_pct>0 must unmask EQUIP_HAMBAT")
            self.assertAlmostEqual(float(captured_by_idx[90][0][16]), 0.80, places=5, msg="molehat fuel must not override armorruins")
            self.assertAlmostEqual(float(captured_by_idx[91][0][17]), 0.75, places=5, msg="explicit armor_cnt=3 -> 0.75")
            for fidx in range(95, 100):
                ob_leap = captured_by_idx[fidx][0]
                self.assertLessEqual(abs(float(ob_leap[57])), 1.0, f"fresh-world leap obs[57] exploded on frame {fidx}")
                self.assertLessEqual(abs(float(ob_leap[58])), 1.0, f"fresh-world leap obs[58] exploded on frame {fidx}")
                self.assertGreater(abs(float(ob_leap[57])) + abs(float(ob_leap[58])), 0.01)

        # Also exercise Greater Glowberry (`wormlight` 240s, 84s clear vision) & Pierogi (`perogies`) parity!
        gw_frames = [
            {
                "sim_t": 1.0,
                "lc": "in_game",
                "session": "gw1",
                "p": {
                    "x": 100.0, "z": -50.0, "hp": 95.0, "hun": 120.0, "san": 80.0,
                    "mv": False, "busy": False, "atk": False, "lit": True, "lval": 0.9,
                    "hands": "ruins_bat", "has_melee": True, "melee_pct": 0.95,
                    "head": "ruinshat", "head_pct": 0.9, "body": "armorruins", "body_pct": 0.85,
                    "armor_cnt": 2, "glow_cnt": 2, "blue_cnt": 5, "torch_cnt": 1,
                    "lantern_pct": 0.8, "has_lantern": True, "bulb_cnt": 10, "grass_cnt": 20, "twigs_cnt": 10, "skin_cnt": 3,
                },
                "ag": {"x": 114.0, "z": -50.0, "rot": 0.0, "anim": "walk_loop", "p2": False, "dead": False},
                "pillars": [], "shadows": [], "tentacles": [], "lights": [], "loot": [],
                "rpcs": [
                    {"rpc": "UseItemFromInvTile", "action": "EAT", "item": {"prefab": "wormlight"}},
                    {"rpc": "UseItemFromInvTile", "action": "EAT", "item": {"prefab": "perogies"}},
                ],
            },
            {
                "sim_t": 1.8,
                "lc": "in_game",
                "session": "gw1",
                "p": {
                    "x": 100.0, "z": -50.0, "hp": 146.0, "hun": 150.0, "san": 75.0,
                    "mv": False, "busy": False, "atk": False, "lit": True, "lval": 0.9,
                    "hands": "ruins_bat", "has_melee": True, "melee_pct": 0.95,
                    "head": "ruinshat", "head_pct": 0.9, "body": "armorruins", "body_pct": 0.85,
                    "armor_cnt": 2, "glow_cnt": 1, "blue_cnt": 4, "torch_cnt": 1,
                    "lantern_pct": 0.8, "has_lantern": True, "bulb_cnt": 10, "grass_cnt": 20, "twigs_cnt": 10, "skin_cnt": 3,
                },
                "ag": {"x": 114.0, "z": -50.0, "rot": 0.0, "anim": "walk_loop", "p2": False, "dead": False},
                "pillars": [], "shadows": [], "tentacles": [], "lights": [], "loot": [], "rpcs": [],
            },
            # 80s later (rem=160s -> r=2.0u >= 1.95u -> AG 14u away MUST STILL BE VISIBLE!)
            {
                "sim_t": 81.8,
                "lc": "in_game",
                "session": "gw1",
                "p": {
                    "x": 100.0, "z": -50.0, "hp": 146.0, "hun": 140.0, "san": 70.0,
                    "mv": False, "busy": False, "atk": False, "lit": True, "lval": 0.4,
                    "hands": "ruins_bat", "has_melee": True, "melee_pct": 0.95,
                    "head": "ruinshat", "head_pct": 0.9, "body": "armorruins", "body_pct": 0.85,
                    "armor_cnt": 2, "glow_cnt": 1, "blue_cnt": 4, "torch_cnt": 1,
                    "lantern_pct": 0.8, "has_lantern": True, "bulb_cnt": 10, "grass_cnt": 20, "twigs_cnt": 10, "skin_cnt": 3,
                },
                "ag": {"x": 114.0, "z": -50.0, "rot": 0.0, "anim": "walk_loop", "p2": False, "dead": False},
                "pillars": [], "shadows": [], "tentacles": [], "lights": [], "loot": [], "rpcs": [],
            },
            # 90s later (rem=150s -> r=1.875u < 1.95u -> pinhole-blinded without ambient light!)
            {
                "sim_t": 91.8,
                "lc": "in_game",
                "session": "gw1",
                "p": {
                    "x": 100.0, "z": -50.0, "hp": 146.0, "hun": 138.0, "san": 69.0,
                    "mv": False, "busy": False, "atk": False, "lit": True, "lval": 0.37,
                    "hands": "ruins_bat", "has_melee": True, "melee_pct": 0.95,
                    "head": "ruinshat", "head_pct": 0.9, "body": "armorruins", "body_pct": 0.85,
                    "armor_cnt": 2, "glow_cnt": 1, "blue_cnt": 4, "torch_cnt": 1,
                    "lantern_pct": 0.8, "has_lantern": True, "bulb_cnt": 10, "grass_cnt": 20, "twigs_cnt": 10, "skin_cnt": 3,
                },
                "ag": {"x": 114.0, "z": -50.0, "rot": 0.0, "anim": "walk_loop", "p2": False, "dead": False},
                "pillars": [], "shadows": [], "tentacles": [], "lights": [], "loot": [], "rpcs": [],
            },
        ]
        tr_gw = FrameObsTracker()
        gw_out = []
        for gf in gw_frames:
            tr_gw.observe_rpcs(gf["rpcs"], float(gf["sim_t"]), 100.0, -50.0, [])
            gw_out.append(tr_gw.extract_frame(gf))
        self.assertAlmostEqual(float(gw_out[1].obs[10]), 4.0, places=4)
        self.assertEqual(int(gw_out[2].verb_mask[1]), 1, "Greater wormlight at 80s elapsed must still see AG 14u away!")
        self.assertEqual(int(gw_out[3].verb_mask[1]), 0, "Greater wormlight at 90s elapsed must pinhole-blind AG 14u away!")

    def test_dst51_vm_end_to_end_parity_gc_latency_and_strict_lua(self) -> None:
        """Run `ag_lua_runtime.lua` + exported `AGLuaStudent(128, 192, 48)` AND Dense `HardGRU-256`
        (`e160_h256_r0`, `387,939` params, multi-pass `K=256 > 196`) LIVE inside the locally
        installed DST Build 768999 PUC-Rio Lua 5.1.4 VM (with real Klei `strict.lua`!).

        Proves:
        - `<= 1e-5` obs diff & `100/100` mask + `(move, verb, move_dx, move_dz, verb_name)` parity
          against Python `sim/train/live_policy.py` (`LivePolicyEngine`) on 100 multi-entity frames
          for BOTH `e128_h192_r48` AND `e160_h256_r0`.
        - `< 2.0 ms/step` (`e128_h192_r48`) and `< 4.5 ms/step` (`e160_h256_r0`) median `step_frame`.
        - `0.000000 KB/step` steady-state GC allocation (`collectgarbage("stop")` over 200 steps).
        - `<= 15` upvalues on every runtime/encoder/engine closure.
        - 100% compliance under BOTH DST `modimport` sandbox AND real DST `strict.lua` `_G`.
        """
        dst_bin = _find_installed_dst_server_bin()
        if dst_bin is None:
            self.skipTest("Installed DST dedicated server binary not found (set DST_GAME_DIR to enable)")

        torch.manual_seed(314)
        frames = _build_synthetic_ag_arena_frames()
        model = AGLuaStudent(enc_dim=128, hidden_dim=192, gru_rank=48).eval()
        model256 = AGLuaStudent(enc_dim=160, hidden_dim=256, gru_rank=0).eval()
        with torch.no_grad():
            for mdl in (model, model256):
                for name, p in mdl.actor.named_parameters():
                    if "bias" in name:
                        p.normal_(0.0, 0.15)
                    elif "ln" in name and "weight" in name:
                        p.uniform_(0.85, 1.15)
                mdl.set_fake_int8(True)

        # Python reference using real LivePolicyEngine + FrameObsTracker for BOTH architectures
        py_eng = LivePolicyEngine(model, deterministic=True)  # type: ignore[arg-type]
        py_eng256 = LivePolicyEngine(model256, deterministic=True)  # type: ignore[arg-type]
        orig_extract = py_eng.tracker.extract_frame
        py_obs_by_idx: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        cur_i = [-1]

        def tap_extract(fr: dict[str, Any]):
            res = orig_extract(fr)
            py_obs_by_idx[cur_i[0]] = (res.obs.copy(), res.move_mask.copy(), res.verb_mask.copy())
            return res

        py_eng.tracker.extract_frame = tap_extract  # type: ignore[method-assign]
        py_resps = []
        py_resps256 = []
        for idx, fr in enumerate(frames):
            cur_i[0] = idx
            py_resps.append(py_eng.step(fr))
            py_resps256.append(py_eng256.step(fr))

        with tempfile.TemporaryDirectory() as td:
            w_path = Path(td) / "ag_lua_weights.lua"
            w256_path = Path(td) / "ag_lua_weights_256.lua"
            export_ag_student_to_lua(model, w_path, policy_hz=15)
            info256 = export_ag_student_to_lua(model256, w256_path, policy_hz=15)
            self.assertLess(info256["zip_bytes"], 450 * 1024, f"e160_h256_r0 zip too large: {info256['zip_bytes']}")
            rt_src = LUA_RUNTIME_PATH.read_text(encoding="utf-8")
            w_src = w_path.read_text(encoding="utf-8")
            w256_src = w256_path.read_text(encoding="utf-8")

        frames_lua = "return " + _py_to_lua_literal(frames)

        # Chunk 1: Load via restricted DST CreateEnvironment (`modimport` style)
        rt_mod_chunk = (
            "local _rg = {loadstring=rawget(_G,'loadstring'), math=math, string=string, table=table, "
            "error=error, pairs=pairs, ipairs=ipairs, type=type, tonumber=tonumber, tostring=tostring, "
            "rawget=rawget, pcall=pcall, walltime=rawget(_G,'walltime')}\n"
            "local _env = {GLOBAL = _rg}\n"
            "local _fn = assert(loadstring([========[\n" + rt_src + "\n]========], '@ag_lua_runtime.lua'))\n"
            "setfenv(_fn, _env)\n"
            "local _ret = _fn()\n"
            "assert(_env.DST_MCP_AgLua == _ret, 'DST_MCP_AgLua missing in mod_env')\n"
            "return {_ret, _rg}\n"
        )
        w_mod_chunk = (
            "local _e = {}\n"
            "local _f = assert(loadstring([========[\n" + w_src + "\n]========], '@ag_lua_weights.lua'))\n"
            "setfenv(_f, _e)\n"
            "local _r = _f()\n"
            "assert(_e.DST_MCP_AgLuaWeights == _r, 'DST_MCP_AgLuaWeights missing in mod_env')\n"
            "return _r\n"
        )
        w256_mod_chunk = (
            "local _e = {}\n"
            "local _f = assert(loadstring([========[\n" + w256_src + "\n]========], '@ag_lua_weights_256.lua'))\n"
            "setfenv(_f, _e)\n"
            "local _r = _f()\n"
            "assert(_e.DST_MCP_AgLuaWeights == _r, 'DST_MCP_AgLuaWeights missing in mod_env')\n"
            "return _r\n"
        )
        # Chunk 2: Load BOTH directly under real DST `_G` where Klei's `strict.lua` IS active!
        strict_check_chunk = (
            "assert(rawget(_G, '__STRICT') == true, 'expected Klei strict.lua active in DST VM')\n"
            "local _frt = assert(loadstring([========[\n" + rt_src + "\n]========], '@ag_lua_runtime_strict.lua'))\n"
            "local _rt_s = _frt()\n"
            "assert(rawget(_G, 'DST_MCP_AgLua') == _rt_s, 'strict.lua DST_MCP_AgLua export failed')\n"
            "local _fw = assert(loadstring([========[\n" + w_src + "\n]========], '@ag_lua_weights_strict.lua'))\n"
            "local _w_s = _fw()\n"
            "assert(rawget(_G, 'DST_MCP_AgLuaWeights') == _w_s, 'strict.lua DST_MCP_AgLuaWeights export failed')\n"
            "local _eng_s = _rt_s.create_engine(_w_s)\n"
            "return _eng_s\n"
        )

        driver = """
print("__AG_LUA_BEGIN__")
local pack = rawget(_G, "AG_RT_MOD")
local rt, rg = pack[1], pack[2]
local spec = rawget(_G, "AG_W_MOD")
local spec256 = rawget(_G, "AG_W256_MOD")
local frames = rawget(_G, "AG_FRAMES")
local eng_strict = rawget(_G, "AG_STRICT_ENG")
local dbg = rawget(_G, "debug")
local wt = rg.walltime

-- Verify strict.lua engine executes cleanly on frame 1
local sr1 = eng_strict.step_frame(frames[1])
assert(sr1.ok == true and sr1.active == true, "strict.lua step_frame failed")

local eng = rt.create_engine(spec, rg)
for _, k in ipairs({"obs_schema_version","obs_schema_hash","engine_fingerprint","policy_hz","weights_sha256","arch_variant","actor_params","load_ms"}) do
  assert(eng.info[k] ~= nil, "missing eng.info." .. k)
end

local function emit_nups(lbl, fn)
  local n = dbg and dbg.getinfo(fn, "u").nups or -1
  print(string.format("NUPS %s %d", lbl, n))
end
emit_nups("policy_step", eng.policy.step)
emit_nups("policy_reset", eng.policy.reset)
emit_nups("enc_reset", eng.encoder.reset)
emit_nups("enc_observe_rpcs", eng.encoder.observe_rpcs)
emit_nups("enc_extract_frame", eng.encoder.extract_frame)
emit_nups("eng_reset", eng.reset)
emit_nups("eng_step_frame", eng.step_frame)

local function csv(arr, n)
  local p = {}
  for i = 1, n do p[i] = string.format("%.8g", arr[i]) end
  return table.concat(p, ",")
end
local function csv_int(arr)
  local p = {}
  for i = 1, #arr do p[i] = tostring(arr[i]) end
  return table.concat(p, ",")
end

local orig_ex = eng.encoder.extract_frame
local cap_obs, cap_mm, cap_vm = nil, nil, nil
eng.encoder.extract_frame = function(fr)
  local res = orig_ex(fr)
  cap_obs, cap_mm, cap_vm = res.obs, res.move_mask, res.verb_mask
  return res
end

for i = 1, #frames do
  cap_obs = nil
  local r = eng.step_frame(frames[i])
  if cap_obs then
    print("OBS " .. i .. " " .. csv(cap_obs, 196))
    print("MM " .. i .. " " .. csv(cap_mm, 17))
    print("VM " .. i .. " " .. csv(cap_vm, 18))
  end
  print(string.format(
    "ENG %d %s %s %s %d %d %d %.4f %.4f %d %s [%s]",
    i, tostring(r.ok), tostring(r.active), tostring(r.stale == true),
    r.episode_id, r.step, r.move, r.move_dx, r.move_dz, r.verb, r.verb_name, csv_int(r.legal_verbs)
  ))
end

-- Restore un-wrapped extract_frame for zero-GC & latency benchmark on rich multi-entity frame
eng.encoder.extract_frame = orig_ex
eng.reset()
local bench_fr = frames[20] -- rich frame: AG p2 + 8 pillars + 6 shadows/spiders + 4 tentacles + 5 lights + live clr8
local saved_bench_t = bench_fr.sim_t
local base_t = 100.0
bench_fr.sim_t = base_t
for w = 1, 20 do
  bench_fr.sim_t = base_t + w * 0.067
  eng.step_frame(bench_fr)
end
collectgarbage("collect"); collectgarbage("collect"); collectgarbage("stop")
local kb0 = collectgarbage("count")
for it = 1, 200 do
  bench_fr.sim_t = base_t + (20 + it) * 0.067
  eng.step_frame(bench_fr)
end
local kb1 = collectgarbage("count")
for it = 1, 200 do
  bench_fr.sim_t = base_t + (220 + it) * 0.067
  eng.step_frame(bench_fr)
end
local kb2 = collectgarbage("count")
collectgarbage("restart")
print(string.format("GC b1=%.6f b2=%.6f", (kb1 - kb0) / 200.0, (kb2 - kb1) / 200.0))

local ts = {}
for it = 1, 300 do
  bench_fr.sim_t = base_t + (420 + it) * 0.067
  local t0 = wt() * 1000.0
  eng.step_frame(bench_fr)
  ts[it] = wt() * 1000.0 - t0
end
table.sort(ts)
print(string.format("LAT load=%.2f med=%.3f p95=%.3f max=%.3f", eng.info.load_ms, ts[151], ts[286], ts[300]))
bench_fr.sim_t = saved_bench_t

-- Now verify & benchmark Dense HardGRU-256 (`e160_h256_r0`, multi-pass K=256 > 196)!
local eng256 = rt.create_engine(spec256, rg)
emit_nups("policy256_step", eng256.policy.step)
for i = 1, #frames do
  local r = eng256.step_frame(frames[i])
  print(string.format(
    "ENG256 %d %s %s %s %d %d %d %.4f %.4f %d %s",
    i, tostring(r.ok), tostring(r.active), tostring(r.stale == true),
    r.episode_id, r.step, r.move, r.move_dx, r.move_dz, r.verb, r.verb_name
  ))
end
eng256.reset()
bench_fr.sim_t = base_t
for w = 1, 20 do
  bench_fr.sim_t = base_t + w * 0.067
  eng256.step_frame(bench_fr)
end
collectgarbage("collect"); collectgarbage("collect"); collectgarbage("stop")
local k20 = collectgarbage("count")
for it = 1, 200 do
  bench_fr.sim_t = base_t + (20 + it) * 0.067
  eng256.step_frame(bench_fr)
end
local k21 = collectgarbage("count")
for it = 1, 200 do
  bench_fr.sim_t = base_t + (220 + it) * 0.067
  eng256.step_frame(bench_fr)
end
local k22 = collectgarbage("count")
collectgarbage("restart")
print(string.format("GC256 b1=%.6f b2=%.6f", (k21 - k20) / 200.0, (k22 - k21) / 200.0))

local ts2 = {}
for it = 1, 300 do
  bench_fr.sim_t = base_t + (420 + it) * 0.067
  local t0 = wt() * 1000.0
  eng256.step_frame(bench_fr)
  ts2[it] = wt() * 1000.0 - t0
end
table.sort(ts2)
print(string.format("LAT256 load=%.2f med=%.3f p95=%.3f max=%.3f", eng256.info.load_ms, ts2[151], ts2[286], ts2[300]))
return true
"""
        raw_lines = _run_dst51_self_contained(
            dst_bin,
            [
                ("AG_FRAMES", frames_lua),
                ("AG_RT_MOD", rt_mod_chunk),
                ("AG_W_MOD", w_mod_chunk),
                ("AG_W256_MOD", w256_mod_chunk),
                ("AG_STRICT_ENG", strict_check_chunk),
                ("AG_DRIVER", driver),
            ],
        )

        seen_eng = 0
        seen_eng256 = 0
        seen_obs = 0
        max_obs_err = 0.0
        gc_b2: Optional[float] = None
        lat_med: Optional[float] = None
        gc256_b2: Optional[float] = None
        lat256_med: Optional[float] = None
        lat256_str = ""

        for ln in raw_lines:
            c = re.sub(r"^\[[0-9:]+\]:\s*", "", ln).strip()
            if c.startswith(("LOAD_ERR", "RUN_ERR")):
                self.fail(f"DST Lua 5.1.4 VM error: {c}")
            elif c.startswith("NUPS "):
                _, name, nv = c.split()
                n_val = int(nv)
                self.assertGreaterEqual(n_val, 0)
                self.assertLessEqual(n_val, 15, f"DST 5.1.4 {name} exceeded <=15 upvalues: {n_val}")
            elif c.startswith("OBS "):
                _, idx_s, vec_s = c.split(" ", 2)
                idx = int(idx_s) - 1
                arr = np.array([float(x) for x in vec_s.split(",")], dtype=np.float64)
                ref_obs = py_obs_by_idx[idx][0].astype(np.float64)
                err = float(np.max(np.abs(arr - ref_obs)))
                max_obs_err = max(max_obs_err, err)
                self.assertLessEqual(err, 1e-5, f"DST 5.1.4 frame {idx} obs max err {err}")
                seen_obs += 1
            elif c.startswith("MM "):
                _, idx_s, vec_s = c.split(" ", 2)
                idx = int(idx_s) - 1
                arr = np.array([int(float(x)) for x in vec_s.split(",")], dtype=np.uint8)
                np.testing.assert_array_equal(arr, py_obs_by_idx[idx][1], err_msg=f"DST 5.1.4 frame {idx} mm mismatch")
            elif c.startswith("VM "):
                _, idx_s, vec_s = c.split(" ", 2)
                idx = int(idx_s) - 1
                arr = np.array([int(float(x)) for x in vec_s.split(",")], dtype=np.uint8)
                np.testing.assert_array_equal(arr, py_obs_by_idx[idx][2], err_msg=f"DST 5.1.4 frame {idx} vm mismatch")
            elif c.startswith("ENG "):
                parts = c.split()
                idx = int(parts[1]) - 1
                ok_s, act_s, stale_s = parts[2], parts[3], parts[4]
                ep_id, step_n = int(parts[5]), int(parts[6])
                mv, mdx, mdz = int(parts[7]), float(parts[8]), float(parts[9])
                vb, vname = int(parts[10]), parts[11]
                lv_raw = parts[12].strip("[]")
                lv = [int(x) for x in lv_raw.split(",") if x != ""]
                ref = py_resps[idx]
                self.assertEqual(ok_s == "true", bool(ref["ok"]))
                self.assertEqual(act_s == "true", bool(ref["active"]))
                self.assertEqual(stale_s == "true", bool(ref.get("stale", False)))
                self.assertEqual(ep_id, int(ref["episode_id"]))
                self.assertEqual(step_n, int(ref["step"]))
                self.assertEqual(mv, int(ref["move"]), f"DST 5.1.4 frame {idx} move mismatch")
                self.assertAlmostEqual(mdx, float(ref["move_dx"]), places=4)
                self.assertAlmostEqual(mdz, float(ref["move_dz"]), places=4)
                self.assertEqual(vb, int(ref["verb"]), f"DST 5.1.4 frame {idx} verb mismatch")
                self.assertEqual(vname, str(ref["verb_name"]))
                self.assertEqual(lv, list(ref["legal_verbs"]))
                seen_eng += 1
            elif c.startswith("ENG256 "):
                parts = c.split()
                idx = int(parts[1]) - 1
                ok_s, act_s, stale_s = parts[2], parts[3], parts[4]
                ep_id, step_n = int(parts[5]), int(parts[6])
                mv, mdx, mdz = int(parts[7]), float(parts[8]), float(parts[9])
                vb, vname = int(parts[10]), parts[11]
                ref = py_resps256[idx]
                self.assertEqual(ok_s == "true", bool(ref["ok"]))
                self.assertEqual(act_s == "true", bool(ref["active"]))
                self.assertEqual(stale_s == "true", bool(ref.get("stale", False)))
                self.assertEqual(ep_id, int(ref["episode_id"]))
                self.assertEqual(step_n, int(ref["step"]))
                self.assertEqual(mv, int(ref["move"]), f"DST 5.1.4 e160_h256_r0 frame {idx} move mismatch")
                self.assertAlmostEqual(mdx, float(ref["move_dx"]), places=4)
                self.assertAlmostEqual(mdz, float(ref["move_dz"]), places=4)
                self.assertEqual(vb, int(ref["verb"]), f"DST 5.1.4 e160_h256_r0 frame {idx} verb mismatch")
                self.assertEqual(vname, str(ref["verb_name"]))
                seen_eng256 += 1
            elif c.startswith("GC "):
                kv = dict(p.split("=") for p in c.split()[1:])
                gc_b2 = float(kv["b2"])
            elif c.startswith("LAT "):
                kv = dict(p.split("=") for p in c.split()[1:])
                lat_med = float(kv["med"])
            elif c.startswith("GC256 "):
                kv = dict(p.split("=") for p in c.split()[1:])
                gc256_b2 = float(kv["b2"])
            elif c.startswith("LAT256 "):
                lat256_str = c
                kv = dict(p.split("=") for p in c.split()[1:])
                lat256_med = float(kv["med"])

        self.assertEqual(seen_obs, len(py_obs_by_idx))
        self.assertEqual(seen_eng, len(frames))
        self.assertEqual(seen_eng256, len(frames))
        self.assertLessEqual(max_obs_err, 1e-5)
        self.assertIsNotNone(gc_b2, "Missing GC metric from DST 5.1.4 VM")
        self.assertEqual(gc_b2, 0.0, f"Expected 0.000000 KB/step steady-state GC, got {gc_b2:.6f} KB/step")
        self.assertIsNotNone(lat_med, "Missing LAT metric from DST 5.1.4 VM")
        self.assertLess(lat_med, 2.0, f"Expected < 2.0 ms/step end-to-end step_frame median, got {lat_med:.3f} ms")
        self.assertIsNotNone(gc256_b2, "Missing GC256 metric from DST 5.1.4 VM")
        self.assertEqual(gc256_b2, 0.0, f"Expected 0.000000 KB/step steady-state GC for e160_h256_r0, got {gc256_b2:.6f} KB/step")
        self.assertIsNotNone(lat256_med, "Missing LAT256 metric from DST 5.1.4 VM")
        self.assertLess(lat256_med, 4.5, f"Expected < 4.5 ms/step median for e160_h256_r0, got {lat256_str}")
        print(
            f"\n[DST-5.1.4-VM] e160_h256_r0 ({info256['actor_params']:,d} params, zip={info256['zip_bytes']/1024:.1f} KB): "
            f"{lat256_str} GC={gc256_b2:.6f} KB/step",
            flush=True,
        )

    def test_distill_and_ppo_cpu_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            tea = AGLuaStudent(enc_dim=64, hidden_dim=64)
            tea_ckpt = td_p / "teacher.pt"
            save_ag_lua_student_checkpoint(tea_ckpt, tea)
            dcfg = AGDistillConfig(
                enc_dim=64, hidden_dim=64, rounds=1, qat_start_round=1,
                num_envs=4, num_threads=2, rollout_len=8, train_epochs=1,
                num_minibatches=2, eval_every=0, seed=7,
            )
            d_ckpt = distill_ag_lua_student(tea_ckpt, dcfg, td_p / "distill", device_str="cpu")
            self.assertTrue(d_ckpt.is_file())

            p_ckpt = train_ag_lua_ppo(
                "smoke_ag_lua",
                init_ckpt=d_ckpt,
                out_dir=td_p / "ppo",
                total_steps=32,
                num_envs=4,
                num_threads=2,
                rollout_len=8,
                ppo_epochs=1,
                num_minibatches=2,
                critic_warmup_updates=0,
                eval_every=99,
                eval_seeds=2,
                stop_after_update=1,
                device_str="cpu",
                seed=7,
            )
            self.assertTrue(p_ckpt.is_file())
            reloaded, _ = load_ag_lua_student_checkpoint(p_ckpt)
            self.assertTrue(reloaded.is_fake_int8())

            # rev 14 direct from-scratch FP32 -> QAT PPO with diverse_loadouts + pillar-stun shaping
            r14_ckpt = train_ag_lua_ppo(
                "smoke_rev14_fp32_to_qat",
                init_ckpt=None,
                enc_dim=64,
                hidden_dim=64,
                gru_rank=0,
                qat_start_update=2,
                out_dir=td_p / "ppo_r14",
                total_steps=64,
                num_envs=4,
                num_threads=2,
                rollout_len=8,
                ppo_epochs=1,
                num_minibatches=2,
                critic_warmup_updates=0,
                diverse_loadouts=True,
                col_stun_bonus=0.8,
                ag_hit_pen=1.5,
                step_penalty=0.0015,
                rtt_mean_ms=85.0,
                rtt_jitter_ms=35.0,
                rtt_min_ms=35.0,
                rtt_max_ms=135.0,
                eval_every=99,
                eval_seeds=2,
                stop_after_update=2,
                device_str="cpu",
                seed=14,
            )
            self.assertTrue(r14_ckpt.is_file())
            rel14, _ = load_ag_lua_student_checkpoint(r14_ckpt)
            self.assertTrue(rel14.is_fake_int8())


if __name__ == "__main__":
    unittest.main()
