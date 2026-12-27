"""Parse `.local/human-demos/run-*.jsonl` into exact 196-float `obs.rs` tensors
and 10 Hz `(move_17, verb_18, verb_mask_18, weight)` Behavior Cloning sequences.

Key fidelity alignments verified against `sim/dst-ag-sim/src/{obs,config,arena}.rs`
and `.local/human-demos/run-01..10.jsonl`:
- Monotonic `sim_t` segment splitting (handles `run-03.jsonl`'s 2 games & short reload tails).
- DST `Transform:GetRotation()` sign flip: `rot_rad = -math.radians(rot_deg)`.
- Ambient `flower_cave*` visible radius conversion: `max(0, raw_r * 0.75 - 0.5)`.
- Ground tossed torches tracked from `RightClick(TOSS)` (150s Wilson torch skill) & cleared on `PICKUP torch`.
- Non-winning segments trim the final 8.0s fatal mistake tail & trailing AFK/give-up window.
- Winning segment (`run-06.jsonl`) trims cleanly after `minotaurchest` `RUMMAGE` (no post-win loot play).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from . import (
    EXPECTED_ENGINE_FINGERPRINT,
    EXPECTED_OBS_SCHEMA_HASH,
    MOVE_ACTIONS,
    OBS_DIM,
    VERB_ACTIONS,
    VERB_NAMES,
)

# Arena geometry constants matching sim/dst-ag-sim/src/config.rs
ARENA_CENTER_X = -632.6
ARENA_CENTER_Z = 562.7
ARENA_HALF_X = 24.0
ARENA_HALF_Z = 23.8
ARENA_MIN_X = ARENA_CENTER_X - ARENA_HALF_X
ARENA_MAX_X = ARENA_CENTER_X + ARENA_HALF_X
ARENA_MIN_Z = ARENA_CENTER_Z - ARENA_HALF_Z
ARENA_MAX_Z = ARENA_CENTER_Z + ARENA_HALF_Z
PILLAR_PERM_PLAYER_CLEAR = 2.85
PILLAR_FALLEN_PLAYER_CLEAR = 1.50
ENTITY_OBS_RANGE = 30.0
FLOWER_OBS_RANGE = 18.0
AG_OBS_RANGE = 48.0
DROPPERWEB_X = -619.5
DROPPERWEB_Z = 541.5
CHEST_INTERACT_RANGE = 2.8
CHEST_TENTACLE_CLEAR_RADIUS = 4.0
LANTERN_MIN_RADIUS = 3.0
LANTERN_MAX_RADIUS = 5.0
TORCH_SKILL_LIGHT_RADIUS = 5.0
GLOWBERRY_DURATION_SECS = 60.0
WORMLIGHT_GREATER_DURATION_SECS = 240.0
GLOWBERRY_MAX_RADIUS = 3.0
AG_BURN_LIGHT_RADIUS = 4.0

# AG animation -> exact `AgState::anim_onehot_index()` (11 slots)
AG_ANIM_MAP = {
    "idle": 0,
    "walk_loop": 1,
    "hit": 1,
    "paw_loop": 2,
    "atk_pre": 2,
    "atk": 3,
    "bite": 4,
    "gore": 4,
    "stun_pre": 5,
    "stun_jump_pre": 5,
    "stun_loop": 6,
    "stun_hit": 6,
    "stun_pst": 7,
    "jump_atk_pst": 7,
    "taunt": 7,
    "jump_atk_pre": 8,
    "jump_atk_loop": 9,
    "death": 10,
}

# Generalized melee weapon & armor prefab sets (supports fresh Ruins-rush / Thulecite kits
# alongside legacy World 7 hambat + footballhat while preserving exact `ag_v2` 196-float schema).
MELEE_WEAPON_PREFABS = frozenset({
    "hambat",
    "ruins_bat",
    "nightsword",
    "glasscutter",
    "tentaclespike",
    "spear",
    "spear_wathgrithr",
    "spear_wathgrithr_lightning",
    "spear_wathgrithr_lightning_charged",
    "sword_lunarplant",
    "batbat",
    "trident",
    "whip",
    "shieldofterror",
    "pocketwatch_weapon",
    "axe",
    "goldenaxe",
    "moonglassaxe",
    "pickaxe",
    "goldenpickaxe",
    "multitool_axe_pickaxe",
})

ARMOR_HEAD_PREFABS = frozenset({
    "footballhat",
    "ruinshat",
    "dreadstonehat",
    "voidclothhat",
    "lunarplanthat",
    "slurtlehat",
    "wathgrithrhat",
    "wathgrithr_improvedhat",
    "hivehat",
    "eyemaskhat",
    "cookiecutterhat",
    "skeletonhat",
})

ARMOR_BODY_PREFABS = frozenset({
    "armorruins",
    "armorwood",
    "armordreadstone",
    "armor_voidcloth",
    "armor_lunarplant",
    "armorgrass",
    "armormarble",
    "armorsnurtleshell",
    "armordragonfly",
    "armor_bramble",
    "armorskeleton",
    "armor_sanity",
})

# Verb indices matching VerbAction enum
V_NONE = 0
V_ATTACK_AG = 1
V_ATTACK_BEAK = 2
V_ATTACK_CRAWLER = 3
V_EQUIP_HAMBAT = 4
V_EQUIP_LANTERN = 5
V_EQUIP_TORCH = 6
V_DROP_LANTERN = 7
V_PICKUP_LANTERN = 8
V_EAT_GLOWBERRY = 9
V_EAT_BLUECAP = 10
V_CRAFT_HAT = 11
V_CRAFT_TORCH = 12
V_REFUEL_LANTERN = 13
V_TOSS_TORCH = 14
V_PICKUP_TORCH = 15
V_ATTACK_SPIDER = 16
V_OPEN_CHEST = 17

# Priority when multiple RPCs fall inside one 100ms policy bin (higher wins)
VERB_PRIORITY = {
    V_NONE: 0,
    V_EQUIP_HAMBAT: 2,
    V_EQUIP_LANTERN: 3,
    V_EQUIP_TORCH: 3,
    V_ATTACK_AG: 4,
    V_ATTACK_CRAWLER: 5,
    V_ATTACK_BEAK: 6,
    V_ATTACK_SPIDER: 5,
    V_DROP_LANTERN: 7,
    V_PICKUP_LANTERN: 7,
    V_PICKUP_TORCH: 7,
    V_REFUEL_LANTERN: 8,
    V_TOSS_TORCH: 8,
    V_CRAFT_TORCH: 8,
    V_CRAFT_HAT: 9,
    V_EAT_GLOWBERRY: 9,
    V_EAT_BLUECAP: 9,
    V_OPEN_CHEST: 10,
}


def quantize_dir(dx: float, dz: float) -> int:
    if dx * dx + dz * dz < 1e-4:
        return 0
    ang = math.atan2(dz, dx)
    if ang < 0.0:
        ang += math.tau
    b = int(round(ang / (math.tau / 16.0))) % 16
    return b + 1


def _world7_passable(x: float, z: float) -> bool:
    """Empirical Day 9.74 World 7 tapered Labyrinth island footprint (285k real frames).
    Used ONLY as fallback for legacy recorded demos lacking live `p.clr8` rays.
    """
    if z < 538.5 or z > 595.5:
        return False
    if z < 541.5:
        return -638.5 <= x <= -621.2
    if z < 552.0:
        return -654.5 <= x <= -613.5
    if z < 556.0:
        return -658.0 <= x <= -609.5
    if z < 580.0:
        return -662.5 <= x <= -607.6
    if z < 586.0:
        return -654.5 <= x <= -609.5
    if z < 591.0:
        return -653.5 <= x <= -614.5
    return -644.5 <= x <= -621.2


def _clearance_8dir(px: float, pz: float, solid_pillars: list[tuple[float, float, float]]) -> list[float]:
    out = []
    for i in range(8):
        ang = i * (math.pi * 0.25)
        ux = math.cos(ang)
        uz = math.sin(ang)
        best = 20.0
        for step in range(1, 41):
            d = step * 0.5
            if not _world7_passable(px + ux * d, pz + uz * d):
                lo, hi = d - 0.5, d
                for _ in range(2):
                    mid = 0.5 * (lo + hi)
                    if _world7_passable(px + ux * mid, pz + uz * mid):
                        lo = mid
                    else:
                        hi = mid
                best = lo
                break
        for plx, plz, r in solid_pillars:
            rx = plx - px
            rz = plz - pz
            proj = rx * ux + rz * uz
            if proj > 0.0 and proj - r < best:
                perp2 = (rx * rx + rz * rz) - proj * proj
                if perp2 < r * r:
                    half = math.sqrt(r * r - perp2)
                    hit = max(0.0, proj - half)
                    if hit < best:
                        best = hit
        out.append(max(0.0, min(20.0, best)) / 20.0)
    return out


def _extract_live_clr8(p: dict) -> Optional[list[float]]:
    raw = p.get("clr8")
    if not isinstance(raw, (list, tuple)) or len(raw) != 8:
        return None
    out: list[float] = []
    for v in raw:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None
        fv = float(v)
        if not math.isfinite(fv):
            return None
        out.append(max(0.0, min(1.0, fv)))
    return out


def _can_see_point(
    px: float,
    pz: float,
    hands: Optional[str],
    lantern_pct: float,
    torch_cnt: int,
    glow_rem: float,
    ground_lantern_lights: list[tuple[float, float, float]],
    ag_fire_pos: Optional[tuple[float, float]],
    ambient_lights: list[tuple[float, float, float]],
    tx: float,
    tz: float,
    glow_max_secs: float = GLOWBERRY_DURATION_SECS,
) -> bool:
    """Mirror `Player::can_see_point` (`player.rs:420-458`) + `Arena::max_ambient_light_at`."""
    lantern_r = (
        LANTERN_MIN_RADIUS + (LANTERN_MAX_RADIUS - LANTERN_MIN_RADIUS) * lantern_pct
        if lantern_pct > 0.0
        else 0.0
    )
    if hands == "lantern" and lantern_pct > 0.0 and math.hypot(tx - px, tz - pz) <= lantern_r + 10.0:
        return True
    if hands == "torch" and torch_cnt > 0 and math.hypot(tx - px, tz - pz) <= TORCH_SKILL_LIGHT_RADIUS + 8.0:
        return True
    glow_r = (
        GLOWBERRY_MAX_RADIUS * min(1.0, max(0.0, glow_rem / max(1.0, glow_max_secs)))
        if glow_rem > 0.0
        else 0.0
    )
    if glow_r >= 1.95:
        return True
    if ag_fire_pos is not None and math.hypot(tx - ag_fire_pos[0], tz - ag_fire_pos[1]) <= AG_BURN_LIGHT_RADIUS + 0.5:
        return True
    for glx, glz, glr in ground_lantern_lights:
        if glr > 0.0 and math.hypot(tx - glx, tz - glz) <= glr + 0.5:
            return True
    best_amb = 0.0
    for lx, lz, lr in ambient_lights:
        if lr <= 0.0:
            continue
        d = math.hypot(tx - lx, tz - lz)
        if d <= lr:
            cov = lr - d
            if cov > best_amb:
                best_amb = cov
    if best_amb > 0.25:
        return True
    return glow_r > 0.2 and math.hypot(tx - px, tz - pz) <= glow_r


def _map_rpc_to_verb(rpc: dict, px: float, pz: float) -> tuple[int, Optional[int]]:
    """Map one DST demo RPC dict to `(verb_id, optional_override_move_dir)`."""
    name = rpc.get("rpc")
    act = rpc.get("action")
    tgt = rpc.get("target") or {}
    tgt_prefab = tgt.get("prefab") if isinstance(tgt, dict) else None
    item = rpc.get("item") or {}
    item_prefab = item.get("prefab") if isinstance(item, dict) else None
    recipe = rpc.get("recipe")

    if name == "AttackButton":
        if rpc.get("released"):
            return V_NONE, None
        if tgt_prefab == "minotaur":
            return V_ATTACK_AG, None
        if tgt_prefab in ("terrorbeak", "ruinsnightmare"):
            return V_ATTACK_BEAK, None
        if tgt_prefab == "crawlinghorror":
            return V_ATTACK_CRAWLER, None
        if tgt_prefab == "spider_dropper":
            return V_ATTACK_SPIDER, None
        return V_NONE, None

    if name == "UseItemFromInvTile":
        if act == "EQUIP":
            if item_prefab in MELEE_WEAPON_PREFABS:
                return V_EQUIP_HAMBAT, None
            if item_prefab == "lantern":
                return V_EQUIP_LANTERN, None
            if item_prefab == "torch":
                return V_EQUIP_TORCH, None
        elif act == "EAT":
            if item_prefab in ("wormlight_lesser", "wormlight"):
                return V_EAT_GLOWBERRY, None
            if item_prefab in ("blue_cap", "perogies", "pierogi"):
                return V_EAT_BLUECAP, None
        elif act in ("ADDFUEL", "ADDWETFUEL") and item_prefab == "lantern":
            return V_REFUEL_LANTERN, None
        return V_NONE, None

    if name == "ControllerUseItemOnItemFromInvTile" and act in ("ADDFUEL", "ADDWETFUEL"):
        args = rpc.get("args")
        c_tgt = args[1] if (isinstance(args, list) and len(args) > 1 and isinstance(args[1], dict)) else None
        if (c_tgt and c_tgt.get("prefab") == "lantern") or tgt_prefab == "lantern" or item_prefab == "lantern":
            return V_REFUEL_LANTERN, None
        return V_NONE, None

    if name == "ControllerUseItemOnSceneFromInvTile" and act in ("ADDFUEL", "ADDWETFUEL"):
        args = rpc.get("args")
        c_tgt = args[2] if (isinstance(args, list) and len(args) > 2 and isinstance(args[2], dict)) else None
        if (c_tgt and c_tgt.get("prefab") == "lantern") or tgt_prefab == "lantern":
            return V_REFUEL_LANTERN, None
        return V_NONE, None

    if name == "LeftClick" and act in ("ADDFUEL", "ADDWETFUEL") and tgt_prefab == "lantern":
        return V_REFUEL_LANTERN, None

    if name == "DropItemFromInvTile":
        if item_prefab == "lantern":
            return V_DROP_LANTERN, None
        return V_NONE, None

    if name == "MakeRecipeFromMenu":
        if recipe == "footballhat":
            return V_CRAFT_HAT, None
        if recipe == "torch":
            return V_CRAFT_TORCH, None
        return V_NONE, None

    if name == "RightClick" and act == "TOSS":
        tx = rpc.get("x")
        tz = rpc.get("z")
        mv = quantize_dir(float(tx) - px, float(tz) - pz) if (tx is not None and tz is not None) else None
        return V_TOSS_TORCH, mv

    if name in ("ActionButton", "LeftClick") and act == "PICKUP":
        if tgt_prefab == "lantern":
            return V_PICKUP_LANTERN, None
        if tgt_prefab == "torch":
            return V_PICKUP_TORCH, None
        return V_NONE, None

    if name == "LeftClick" and act == "RUMMAGE" and tgt_prefab == "minotaurchest":
        return V_OPEN_CHEST, None

    return V_NONE, None


def _split_monotonic_segments(frames: list[dict]) -> list[list[dict]]:
    segs: list[list[dict]] = []
    cur: list[dict] = []
    prev_st: Optional[float] = None
    prev_sess = None
    prev_run = None
    for fr in frames:
        st = fr.get("sim_t")
        if st is None:
            continue
        st_f = float(st)
        sess = fr.get("session")
        run_id = fr.get("run_id")
        boundary = (
            prev_st is not None
            and (
                st_f < prev_st
                or (sess is not None and prev_sess is not None and sess != prev_sess)
                or (run_id is not None and prev_run is not None and run_id != prev_run)
            )
        )
        if boundary and cur:
            segs.append(cur)
            cur = []
        cur.append(fr)
        prev_st = st_f
        prev_sess = sess
        prev_run = run_id
    if cur:
        segs.append(cur)
    return [s for s in segs if len(s) >= 21]


@dataclass
class FrameObsResult:
    """Single-frame 196-float observation and legality mask emitted by `FrameObsTracker`."""

    obs: np.ndarray                 # float32 [OBS_DIM]
    move_mask: np.ndarray           # uint8   [MOVE_ACTIONS]
    verb_mask: np.ndarray           # uint8   [VERB_ACTIONS]
    px: float
    pz: float
    ag_p2: bool
    unrecorded_light_present: bool
    recorded_torches: list[dict]


def is_valid_torch_toss_confirm(raw_busy: bool, p_anim: str) -> bool:
    """Shared torch-toss confirmation predicate for in-order `FrameObsTracker` and out-of-order
    `LivePolicyEngine` RPC arrival: requires native `busy` and excludes flinch/craft/eat anims."""
    return bool(raw_busy) and p_anim not in ("hit", "build_pre", "build_loop", "quick_eat")


class FrameObsTracker:
    """Stateful single-source-of-truth 20 Hz / 10 Hz frame -> `(obs_196, move_mask_17, verb_mask_18)` converter.

    Shared by BOTH offline Behavior Cloning (`dataset.py`) and live DST RL inference
    (`live_policy.py`) so train, eval, and live deployment obey the exact same `obs.rs` schema.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.glow_rem: float = 0.0
        self.glow_max_secs: float = GLOWBERRY_DURATION_SECS
        self.pending_glow_eat_until_t: float = -99.0
        self.pending_glow_dur: float = GLOWBERRY_DURATION_SECS
        self.pending_toss: Optional[tuple[float, float, float, frozenset[str]]] = None
        self.pending_pickup_torch: Optional[tuple[Optional[float], Optional[float], Optional[str], float]] = None
        self.pending_craft_torch_until_t: float = -99.0
        self.prev_glow_cnt: Optional[int] = None
        self.prev_torch_cnt: Optional[int] = None
        self.ground_torches: list[dict] = []
        self.prev_px: Optional[float] = None
        self.prev_pz: Optional[float] = None
        self.prev_t: Optional[float] = None
        self.prev_ag_x: Optional[float] = None
        self.prev_ag_z: Optional[float] = None
        self.prev_ag_anim: str = ""
        self.ag_anim_start_t: Optional[float] = None
        self.leap_locked: bool = False
        self.leap_tx: float = 0.0
        self.leap_tz: float = 0.0
        self.shadow_atk_start: dict[str, float] = {}
        self.blood_first_seen: dict[str, float] = {}

    def extract_frame(self, fr: dict) -> FrameObsResult:
        """Convert one `demo_rec` arena frame into `(obs_196, move_mask_17, verb_mask_18)`.
        Call `observe_rpcs()` after `extract_frame()` with the RPCs emitted on this frame so
        pending glowberry/torch-toss/pickup/craft timers track cleanly."""
        t = float(fr.get("sim_t", 0.0))
        if self.ag_anim_start_t is None:
            self.ag_anim_start_t = t
        dt = max(0.0, t - self.prev_t) if self.prev_t is not None else 0.05
        p = fr.get("p") or {}
        px = float(p.get("x", ARENA_CENTER_X))
        pz = float(p.get("z", ARENA_CENTER_Z))
        ag = fr.get("ag") or {}

        # Advance tracked glowberry & tossed torch timers
        if self.glow_rem > 0.0:
            self.glow_rem = max(0.0, self.glow_rem - dt)
        for gt in self.ground_torches:
            gt["rem"] -= dt
        self.ground_torches = [gt for gt in self.ground_torches if gt["rem"] > 0.0]

        # Track velocities
        if self.prev_px is not None and self.prev_pz is not None and dt > 1e-3:
            pvx = max(-6.0, min(6.0, (px - self.prev_px) / dt))
            pvz = max(-6.0, min(6.0, (pz - self.prev_pz) / dt))
        else:
            pvx, pvz = 0.0, 0.0

        ag_x = float(ag["x"]) if ag.get("x") is not None else None
        ag_z = float(ag["z"]) if ag.get("z") is not None else None
        if ag_x is not None and ag_z is not None and self.prev_ag_x is not None and self.prev_ag_z is not None and dt > 1e-3:
            ag_vx = max(-18.0, min(18.0, (ag_x - self.prev_ag_x) / dt))
            ag_vz = max(-18.0, min(18.0, (ag_z - self.prev_ag_z) / dt))
        else:
            ag_vx, ag_vz = 0.0, 0.0

        # Track AG anim elapsed & Phase 2 leap lock at 1.00s.
        # In DST, hitting a stunned AG flips `stun_loop` <-> `stun_hit` on every melee hit,
        # and ram windup splits `atk_pre` (0.20s) -> `paw_loop`. Keep `ag_anim_start_t`
        # continuous within those unified SIM states so `obs[56]` (`state_timer / 10`) climbs
        # monotonically instead of resetting to 0 every 0.43s swing during a stun!
        ag_anim = str(ag.get("anim") or "")
        same_unified_state = (
            (ag_anim in ("stun_loop", "stun_hit") and self.prev_ag_anim in ("stun_loop", "stun_hit"))
            or (ag_anim in ("atk_pre", "paw_loop") and self.prev_ag_anim in ("atk_pre", "paw_loop"))
        )
        if ag_anim != self.prev_ag_anim:
            if not same_unified_state:
                self.ag_anim_start_t = t
            if ag_anim != "jump_atk_loop":
                self.leap_locked = False
            self.prev_ag_anim = ag_anim
        ag_el = max(0.0, t - self.ag_anim_start_t)
        if ag_anim == "jump_atk_pre" and ag_el >= 1.00 and not self.leap_locked and ag_x is not None and ag_z is not None:
            self.leap_locked = True
            dx_l = px - ag_x
            dz_l = pz - ag_z
            dl = max(0.1, math.hypot(dx_l, dz_l))
            # Pure relative 2.0u overshoot matching Klei `SGminotaur.lua` (world-coordinate agnostic;
            # never clamp to World 7 ARENA_MIN/MAX so fresh Ruins worlds never suffer OOD explosions).
            self.leap_tx = px + (dx_l / dl) * 2.0
            self.leap_tz = pz + (dz_l / dl) * 2.0
        elif ag_anim not in ("jump_atk_pre", "jump_atk_loop"):
            self.leap_locked = False

        # Build exact 196-float obs vector matching sim/dst-ag-sim/src/obs.rs
        obs = np.zeros((OBS_DIM,), dtype=np.float32)

        hp = float(p.get("hp", 150.0) if p.get("hp") is not None else 150.0)
        hun = float(p.get("hun", 148.0) if p.get("hun") is not None else 148.0)
        san = float(p.get("san", 36.0) if p.get("san") is not None else 36.0)
        hands = p.get("hands")
        p_anim = str(p.get("anim") or "")
        raw_busy = bool(p.get("busy", False))
        # Klei `SGwilson.lua` clears the `"busy"` tag after Frame 6 of `dolongaction`
        # (`build_pre` -> `build_loop`), whereas `player.rs:is_busy()` remains true across
        # the full craft duration. Keep `p_busy` true across live-emitted `build_pre` and
        # `build_loop` so `obs[6]`, `obs[27]`, and `verb_mask` prevent mid-craft verb
        # interruptions (Live Trial #9), without masking post-consumption `quick_eat`
        # recovery frames. `move_mask` intentionally remains all-1 (matching `obs.rs` and
        # `lib.rs:753-757`) so deliberate `DirectWalking` dodges can still abort a craft.
        p_busy = raw_busy or (p_anim in ("build_pre", "build_loop"))
        p_atk = bool(p.get("atk", False))
        p_mv = bool(p.get("mv", False))
        p_lit = bool(p.get("lit", True))
        raw_lval = p.get("lval", 1.0 if p_lit else 0.0)
        p_lval = min(1.0, max(0.0, float(0.0 if raw_lval is None else raw_lval)))
        is_holding_melee = isinstance(hands, str) and (hands in MELEE_WEAPON_PREFABS)
        raw_has_melee = p.get("has_melee")
        raw_mp = p.get("melee_pct")
        raw_hb = p.get("hambat_pct")
        raw_hands_pct = p.get("hands_pct")
        if raw_has_melee is not None:
            has_melee_flag = bool(raw_has_melee)
            if not has_melee_flag:
                melee_pct = 0.0
            elif raw_mp is not None:
                melee_pct = float(raw_mp)
            elif raw_hb is not None:
                melee_pct = float(raw_hb)
            elif is_holding_melee and raw_hands_pct is not None:
                melee_pct = float(raw_hands_pct)
            else:
                melee_pct = 1.0
        elif raw_mp is not None:
            melee_pct = float(raw_mp)
            has_melee_flag = melee_pct > 0.0 or is_holding_melee
        elif raw_hb is not None:
            melee_pct = float(raw_hb)
            has_melee_flag = melee_pct > 0.0
        elif is_holding_melee:
            melee_pct = float(raw_hands_pct) if raw_hands_pct is not None else 1.0
            has_melee_flag = True
        else:
            melee_pct = 0.0
            has_melee_flag = False
        melee_pct = min(1.0, max(0.0, melee_pct))

        raw_lp = p.get("lantern_pct")
        lantern_pct = 0.0 if raw_lp is None else float(raw_lp)

        head_pref = p.get("head")
        body_pref = p.get("body")
        head_is_armor = (head_pref is None) or (isinstance(head_pref, str) and head_pref in ARMOR_HEAD_PREFABS)
        head_armor_pct = float(p.get("head_pct", 0.0) or 0.0) if head_is_armor else 0.0
        body_is_armor = isinstance(body_pref, str) and (body_pref in ARMOR_BODY_PREFABS)
        raw_bp = p.get("body_pct")
        if body_is_armor:
            body_armor_pct = float(raw_bp) if raw_bp is not None else 1.0
        else:
            body_armor_pct = 0.0
        armor_pct = min(1.0, max(0.0, max(head_armor_pct, body_armor_pct)))

        raw_armor_cnt = p.get("armor_cnt")
        if raw_armor_cnt is not None:
            hats = int(raw_armor_cnt or 0)
        else:
            hats = int(p.get("hats", 0) or 0)
            if isinstance(head_pref, str) and head_pref in ARMOR_HEAD_PREFABS and head_pref != "footballhat":
                hats += 1
            if body_is_armor:
                hats += 1
        torch_cnt = int(p.get("torch_cnt", 0) or 0)
        glow_cnt = int(p.get("glow_cnt", 0) or 0)
        blue_cnt = int(p.get("blue_cnt", 0) or 0)
        bulb_cnt = int(p.get("bulb_cnt", 0) or 0)
        grass_cnt = int(p.get("grass_cnt", 0) or 0)
        twigs_cnt = int(p.get("twigs_cnt", 0) or 0)
        skin_cnt = int(p.get("skin_cnt", 0) or 0)
        rope_cnt = int(p.get("rope_cnt", 0) or 0)

        # Confirm glowberry consumption, torch toss, and torch pickup from recorded inventory deltas
        if self.prev_glow_cnt is not None and glow_cnt < self.prev_glow_cnt and t <= self.pending_glow_eat_until_t:
            self.glow_max_secs = self.pending_glow_dur
            self.glow_rem = self.pending_glow_dur
            self.pending_glow_eat_until_t = -99.0
        elif t > self.pending_glow_eat_until_t:
            self.pending_glow_eat_until_t = -99.0
        if p.get("glow_rem") is not None:
            raw_gr = float(p.get("glow_rem") or 0.0)
            self.glow_rem = max(0.0, min(WORMLIGHT_GREATER_DURATION_SECS, raw_gr))
            if p.get("glow_max") is not None:
                self.glow_max_secs = max(1.0, float(p.get("glow_max") or GLOWBERRY_DURATION_SECS))
            elif self.glow_rem > GLOWBERRY_DURATION_SECS + 0.5:
                self.glow_max_secs = WORMLIGHT_GREATER_DURATION_SECS

        if self.prev_torch_cnt is not None and torch_cnt < self.prev_torch_cnt:
            if self.pending_toss is not None and t <= self.pending_toss[2]:
                if is_valid_torch_toss_confirm(raw_busy, p_anim):
                    tx_p, tz_p, _, excl_ids = self.pending_toss
                    self.ground_torches.append(
                        {
                            "x": tx_p,
                            "z": tz_p,
                            "rem": 150.0,
                            "land_t": t + 0.35,
                            "excluded_ids": excl_ids,
                        }
                    )
                self.pending_toss = None
        elif self.pending_toss is not None and t > self.pending_toss[2]:
            self.pending_toss = None

        if self.prev_torch_cnt is not None and torch_cnt > self.prev_torch_cnt:
            if t <= self.pending_craft_torch_until_t:
                self.pending_craft_torch_until_t = -99.0
            elif self.pending_pickup_torch is not None and t <= self.pending_pickup_torch[3] and self.ground_torches:
                ptx, ptz, ptgt_id, _ = self.pending_pickup_torch
                search_x = ptx if ptx is not None else px
                search_z = ptz if ptz is not None else pz
                matched_i: Optional[int] = None
                if ptgt_id is not None:
                    for gi, gt in enumerate(self.ground_torches):
                        if gt.get("id") == ptgt_id:
                            matched_i = gi
                            break
                if matched_i is None:
                    candidates = [
                        gi
                        for gi, gt in enumerate(self.ground_torches)
                        if ptgt_id is None
                        or (gt.get("id") is None and ptgt_id not in gt.get("excluded_ids", ()))
                    ]
                    if candidates:
                        best_i = min(
                            candidates,
                            key=lambda gi: math.hypot(
                                self.ground_torches[gi]["x"] - search_x,
                                self.ground_torches[gi]["z"] - search_z,
                            ),
                        )
                        if (
                            math.hypot(
                                self.ground_torches[best_i]["x"] - search_x,
                                self.ground_torches[best_i]["z"] - search_z,
                            )
                            <= 4.5
                        ):
                            matched_i = best_i
                if matched_i is not None:
                    self.ground_torches.pop(matched_i)
                self.pending_pickup_torch = None
        if self.pending_pickup_torch is not None and t > self.pending_pickup_torch[3]:
            self.pending_pickup_torch = None
        if t > self.pending_craft_torch_until_t:
            self.pending_craft_torch_until_t = -99.0

        # Solid pillars for clearance_8dir + obs
        pillars_raw = fr.get("pillars") or []
        solid_pillars: list[tuple[float, float, float]] = []
        p_entries: list[tuple[int, float, dict]] = []
        for pl in pillars_raw:
            plx = float(pl.get("x", 0.0))
            plz = float(pl.get("z", 0.0))
            ply = float(pl.get("y", 0.0) or 0.0)
            pref = str(pl.get("prefab") or "")
            perm = pref == "pillar_ruins"
            falling = ply > 0.3 or str(pl.get("anim") or "").startswith("fall")
            breaking = str(pl.get("anim") or "").startswith("break")
            if breaking:
                continue
            if not falling:
                solid_pillars.append((plx, plz, PILLAR_PERM_PLAYER_CLEAR if perm else PILLAR_FALLEN_PLAYER_CLEAR))
            d_pl = math.hypot(plx - px, plz - pz)
            p_entries.append((0 if falling else 1, d_pl, pl))

        obs[0] = hp / 150.0
        obs[1] = hun / 150.0
        obs[2] = san / 200.0
        obs[3] = pvx / 6.0
        obs[4] = pvz / 6.0
        obs[5] = 1.0 if p_mv else 0.0
        obs[6] = 1.0 if p_busy else 0.0
        obs[7] = 1.0 if p_atk else 0.0
        obs[8] = 1.0 if p_lit else 0.0
        obs[9] = p_lval
        obs[10] = min(4.0, max(0.0, self.glow_rem / 60.0))
        obs[11] = 1.0 if is_holding_melee else 0.0
        obs[12] = 1.0 if hands == "lantern" else 0.0
        obs[13] = 1.0 if hands == "torch" else 0.0
        obs[14] = melee_pct
        obs[15] = lantern_pct
        obs[16] = armor_pct
        obs[17] = hats / 4.0
        obs[18] = torch_cnt / 3.0
        obs[19] = glow_cnt / 3.0
        obs[20] = blue_cnt / 5.0
        obs[21] = bulb_cnt / 20.0
        obs[22] = grass_cnt / 40.0
        obs[23] = twigs_cnt / 40.0
        obs[24] = skin_cnt / 10.0
        obs[25] = 0.0
        obs[26] = 0.5 if p_anim == "hit" else 0.0
        obs[27] = 0.5 if p_anim in ("build_pre", "build_loop") else 0.0
        live_clr8 = _extract_live_clr8(p)
        obs[28:36] = live_clr8 if live_clr8 is not None else _clearance_8dir(px, pz, solid_pillars)

        # 2. AG (36..59)
        ag_dead = bool(ag.get("dead", False))
        ag_p2 = bool(ag.get("p2", False))
        ag_visible = False
        ag_fire_pos = (ag_x, ag_z) if (ag.get("burning") and ag_x is not None and ag_z is not None) else None
        if ag_x is not None and ag_z is not None:
            gd = math.hypot(ag_x - px, ag_z - pz)
            if gd <= AG_OBS_RANGE:
                ag_visible = True
                ag_rot_rad = -math.radians(float(ag.get("rot", 0.0) or 0.0))
                obs[36] = 1.0
                obs[37] = (ag_x - px) / 25.0
                obs[38] = (ag_z - pz) / 25.0
                obs[39] = gd / 25.0
                obs[40] = math.cos(ag_rot_rad)
                obs[41] = math.sin(ag_rot_rad)
                obs[42] = ag_vx / 18.0
                obs[43] = ag_vz / 18.0
                obs[44] = 1.0 if ag_p2 else 0.0
                oh = 10 if ag_dead else AG_ANIM_MAP.get(ag_anim, 0)
                obs[45 + oh] = 1.0
                obs[56] = min(2.0, ag_el / 10.0)
                if self.leap_locked and not ag_dead:
                    obs[57] = (self.leap_tx - px) / 25.0
                    obs[58] = (self.leap_tz - pz) / 25.0

        # 3. Pillars K=6 * 6 (59..95)
        p_entries.sort(key=lambda item: (item[0], item[1]))
        for slot, (_, _, pl) in enumerate(p_entries[:6]):
            base = 59 + slot * 6
            plx = float(pl.get("x", 0.0))
            plz = float(pl.get("z", 0.0))
            ply = float(pl.get("y", 0.0) or 0.0)
            perm = str(pl.get("prefab") or "") == "pillar_ruins"
            falling = ply > 0.3 or str(pl.get("anim") or "").startswith("fall")
            obs[base] = 1.0
            obs[base + 1] = (plx - px) / 25.0
            obs[base + 2] = (plz - pz) / 25.0
            obs[base + 3] = 1.0 if perm else 0.0
            obs[base + 4] = 1.0 if falling else 0.0
            obs[base + 5] = 1.0 if (not falling and bool(pl.get("barrier", perm))) else 0.0

        # 4. Shadows (95..131) & 8. Spiders (172..190) from `shadows` list
        raw_shadows = fr.get("shadows") or []
        sh_entries: list[tuple[float, dict]] = []
        sp_entries: list[tuple[float, dict]] = []
        alive_sh_ids = set()
        for ent in raw_shadows:
            pref = str(ent.get("prefab") or "")
            ex = float(ent.get("x", 0.0))
            ez = float(ent.get("z", 0.0))
            d_e = math.hypot(ex - px, ez - pz)
            if d_e > ENTITY_OBS_RANGE:
                continue
            if pref == "spider_dropper":
                sp_entries.append((d_e, ent))
            elif pref in ("crawlinghorror", "terrorbeak", "ruinsnightmare"):
                eid = str(ent.get("id") or "")
                alive_sh_ids.add(eid)
                if ent.get("atk"):
                    if eid not in self.shadow_atk_start:
                        self.shadow_atk_start[eid] = t
                else:
                    self.shadow_atk_start.pop(eid, None)
                sh_entries.append((d_e, ent))
        for k in list(self.shadow_atk_start.keys()):
            if k not in alive_sh_ids:
                self.shadow_atk_start.pop(k, None)

        sh_entries.sort(key=lambda item: item[0])
        for slot, (sd, sh) in enumerate(sh_entries[:4]):
            base = 95 + slot * 9
            pref = str(sh.get("prefab") or "")
            sx = float(sh.get("x", 0.0))
            sz = float(sh.get("z", 0.0))
            is_beak = pref == "terrorbeak"
            is_ruins = pref == "ruinsnightmare"
            is_atk = bool(sh.get("atk", False))
            eid = str(sh.get("id") or "")
            atk_el = (t - self.shadow_atk_start[eid]) if (is_atk and eid in self.shadow_atk_start) else 0.0
            sh_can_see = sh.get("can_see")
            if isinstance(sh_can_see, bool):
                can_hit = sh_can_see and bool(sh.get("can_hit", True))
            else:
                can_hit = bool(sh.get("can_hit", True))
            obs[base] = 1.0
            obs[base + 1] = (sx - px) / 25.0
            obs[base + 2] = (sz - pz) / 25.0
            obs[base + 3] = 1.0 if is_beak else 0.0
            obs[base + 4] = 1.0 if is_ruins else 0.0
            obs[base + 5] = 1.0 if is_atk else 0.0
            obs[base + 6] = min(2.0, atk_el / 2.0)
            obs[base + 7] = 1.0 if can_hit else 0.0
            obs[base + 8] = sd / 25.0

        # 5. Tentacles K=4 * 4 (131..147)
        # Klei `minotaur_blood_big` spawns ONE `bigshadowtentacle` at 21t (0.70s) and can linger
        # on the ground for 400-500s afterward as a harmless visual decal (Live Trial #18).
        # Filter out despawning anims (`breach_pst`, `atk_pst`) and stale/already-emerged
        # `minotaur_blood_big` decals so they never flood `obs[131..147]` or lock `chest_clear`!
        raw_tents = fr.get("tentacles") or []
        active_tent_coords: list[tuple[float, float]] = []
        for tn in raw_tents:
            if str(tn.get("anim") or "") in ("breach_pst", "atk_pst"):
                continue
            if str(tn.get("prefab") or "") != "minotaur_blood_big":
                active_tent_coords.append((float(tn.get("x", 0.0)), float(tn.get("z", 0.0))))

        seen_blood_ids: set[str] = set()
        t_entries = []
        for tn in raw_tents:
            if str(tn.get("anim") or "") in ("breach_pst", "atk_pst"):
                continue
            tx = float(tn.get("x", 0.0))
            tz = float(tn.get("z", 0.0))
            pref = str(tn.get("prefab") or "")
            if pref == "minotaur_blood_big":
                tid = str(tn.get("id") or f"{tx:.1f},{tz:.1f}")
                seen_blood_ids.add(tid)
                first_t = self.blood_first_seen.setdefault(tid, t)
                if (t - first_t) > 1.2:
                    continue
                if any(math.hypot(tx - ax, tz - az) <= 1.5 for ax, az in active_tent_coords):
                    continue
            t_entries.append((math.hypot(tx - px, tz - pz), tn))
        for k in list(self.blood_first_seen.keys()):
            if k not in seen_blood_ids:
                self.blood_first_seen.pop(k, None)
        t_entries.sort(key=lambda item: item[0])
        for slot, (_, tn) in enumerate(t_entries[:4]):
            base = 131 + slot * 4
            tx = float(tn.get("x", 0.0))
            tz = float(tn.get("z", 0.0))
            t_atk = bool(tn.get("atk", False)) or str(tn.get("prefab") or "") == "bigshadowtentacle"
            obs[base] = 1.0
            obs[base + 1] = (tx - px) / 25.0
            obs[base + 2] = (tz - pz) / 25.0
            obs[base + 3] = 1.0 if t_atk else 0.0

        # 6. Lights (147..156): dropped lantern + nearest 2 lit flower_cave* + recorded ground torches
        raw_lights = fr.get("lights") or []
        lantern_entries: list[tuple[float, float, float, float, bool, Optional[bool], tuple[int, int, str]]] = []
        ground_lantern_lights: list[tuple[float, float, float]] = []
        fl_entries: list[tuple[float, float, float, float]] = []
        recorded_torches: list[dict] = []
        ambient_lights: list[tuple[float, float, float]] = []
        for lt in raw_lights:
            pref = str(lt.get("prefab") or "")
            lx = float(lt.get("x", 0.0))
            lz = float(lt.get("z", 0.0))
            raw_r = float(lt.get("r", 0.0) or 0.0)
            if pref == "lantern":
                r_explicit = lt.get("r") is not None
                raw_vis = lt.get("vis")
                vis_opt = bool(raw_vis) if raw_vis is not None else None
                raw_id = str(lt.get("id") or "")
                id_key = (0, int(raw_id), raw_id) if raw_id.isdigit() else (1, 0, raw_id)
                lantern_entries.append((math.hypot(lx - px, lz - pz), lx, lz, raw_r, r_explicit, vis_opt, id_key))
                eff_r = (
                    raw_r
                    if r_explicit
                    else (
                        LANTERN_MIN_RADIUS + (LANTERN_MAX_RADIUS - LANTERN_MIN_RADIUS) * lantern_pct
                        if lantern_pct > 0.0
                        else raw_r
                    )
                )
                if eff_r > 0.0:
                    ground_lantern_lights.append((lx, lz, eff_r))
            elif pref.startswith("flower_cave"):
                vis_r = max(0.0, raw_r * 0.75 - 0.5)
                d_fl = math.hypot(lx - px, lz - pz)
                if vis_r > 0.5 and d_fl <= FLOWER_OBS_RANGE:
                    fl_entries.append((d_fl, lx, lz, vis_r))
                if vis_r > 0.0:
                    ambient_lights.append((lx, lz, vis_r))
            elif pref == "torch":
                rad = raw_r if raw_r > 0.0 else TORCH_SKILL_LIGHT_RADIUS
                tid = str(lt["id"]) if lt.get("id") is not None else None
                landed = bool(lt.get("landed", True))
                recorded_torches.append({"id": tid, "x": lx, "z": lz, "r": rad, "landed": landed})
                ambient_lights.append((lx, lz, rad))
            elif raw_r > 0.0:
                ambient_lights.append((lx, lz, raw_r))
        lantern_entries.sort(key=lambda item: (round(item[0], 6), item[6]))

        recorded_by_id = {rt["id"]: rt for rt in recorded_torches if rt.get("id") is not None}
        bound_ids: set[str] = set()
        for gt in self.ground_torches:
            gt_id = gt.get("id")
            if gt_id is not None:
                bound_ids.add(gt_id)
                matched_rt = recorded_by_id.get(gt_id)
                if matched_rt is not None:
                    gt["x"] = matched_rt["x"]
                    gt["z"] = matched_rt["z"]
        bind_candidates: list[tuple[float, str, int, float, float]] = []
        for rt in recorded_torches:
            tid = rt.get("id")
            if tid is None or tid in bound_ids:
                continue
            lx, lz = rt["x"], rt["z"]
            for gi, gt in enumerate(self.ground_torches):
                if gt.get("id") is not None or tid in gt.get("excluded_ids", ()):
                    continue
                d_gt = math.hypot(gt["x"] - lx, gt["z"] - lz)
                if d_gt <= 2.5:
                    bind_candidates.append((d_gt, tid, gi, lx, lz))
        bind_candidates.sort(key=lambda item: (item[0], item[1], item[2]))
        used_tids: set[str] = set()
        used_gis: set[int] = set()
        for _, tid, gi, lx, lz in bind_candidates:
            if tid in used_tids or gi in used_gis:
                continue
            used_tids.add(tid)
            used_gis.add(gi)
            self.ground_torches[gi]["id"] = tid
            self.ground_torches[gi]["x"] = lx
            self.ground_torches[gi]["z"] = lz

        # Ground lantern slot obs[147..150] is populated below once visibility is computed so it matches
        # the nearest visible lantern targeted by the executor (falling back to nearest if none visible).
        fl_entries.sort(key=lambda item: item[0])
        for slot, (_, fx, fz, frad) in enumerate(fl_entries[:2]):
            base = 150 + slot * 3
            obs[base] = (fx - px) / 25.0
            obs[base + 1] = (fz - pz) / 25.0
            obs[base + 2] = frad / 10.0

        # 7. Ground torches K=4 * 4 (156..172)
        combined_torches: list[dict] = list(recorded_torches)
        for gt in self.ground_torches:
            if gt["rem"] <= 0.0:
                continue
            gt_id = gt.get("id")
            gt_excl = gt.get("excluded_ids", ())
            if any(
                (gt_id is not None and rt.get("id") == gt_id)
                or (
                    (gt_id is None or rt.get("id") is None)
                    and rt.get("id") not in gt_excl
                    and math.hypot(rt["x"] - gt["x"], rt["z"] - gt["z"]) <= 2.5
                )
                for rt in recorded_torches
            ):
                continue
            combined_torches.append(
                {
                    "x": gt["x"],
                    "z": gt["z"],
                    "r": TORCH_SKILL_LIGHT_RADIUS,
                    "landed": t >= gt["land_t"],
                }
            )
            ambient_lights.append((gt["x"], gt["z"], TORCH_SKILL_LIGHT_RADIUS))
        gt_sorted = sorted(combined_torches, key=lambda g: math.hypot(g["x"] - px, g["z"] - pz))
        has_near_torch = False
        for slot, gt in enumerate(gt_sorted[:4]):
            base = 156 + slot * 4
            landed = bool(gt["landed"])
            if landed and math.hypot(gt["x"] - px, gt["z"] - pz) <= 3.2:
                has_near_torch = True
            obs[base] = 1.0
            obs[base + 1] = (gt["x"] - px) / 25.0
            obs[base + 2] = (gt["z"] - pz) / 25.0
            obs[base + 3] = 1.0 if landed else 0.0

        # 8. Spiders K=3 * 6 (172..190)
        sp_entries.sort(key=lambda item: item[0])
        for slot, (sd, sp) in enumerate(sp_entries[:3]):
            base = 172 + slot * 6
            sx = float(sp.get("x", 0.0))
            sz = float(sp.get("z", 0.0))
            s_rot = -math.radians(float(sp.get("rot", 0.0) or 0.0))
            fdot = ((px - sx) * math.cos(s_rot) + (pz - sz) * math.sin(s_rot)) / sd if sd > 1e-4 else 0.0
            can_hit = bool(sp.get("can_hit", True))
            obs[base] = 1.0
            obs[base + 1] = (sx - px) / 25.0
            obs[base + 2] = (sz - pz) / 25.0
            obs[base + 3] = 1.0 if bool(sp.get("atk", False)) else 0.0
            obs[base + 4] = max(-1.0, min(1.0, fdot))
            obs[base + 5] = 1.0 if can_hit else 0.0

        # 9. Arena obj (190..196): minotaurchest + dropperweb
        chest_pos = None
        for lt in fr.get("loot") or []:
            if lt.get("prefab") == "minotaurchest":
                chest_pos = (float(lt.get("x", 0.0)), float(lt.get("z", 0.0)))
                break
        chest_clear = False
        if chest_pos is not None:
            cx, cz = chest_pos
            chest_clear = not any(
                math.hypot(float(tn.get("x", 0.0)) - cx, float(tn.get("z", 0.0)) - cz) <= CHEST_TENTACLE_CLEAR_RADIUS
                for _, tn in t_entries
            )
            obs[190] = 1.0
            obs[191] = (cx - px) / 25.0
            obs[192] = (cz - pz) / 25.0
            obs[193] = 1.0 if chest_clear else 0.0
        obs[194] = 1.0
        raw_dwebs = fr.get("dropperwebs") or []
        best_dw = 2.0
        for dw in raw_dwebs:
            if isinstance(dw, dict) and dw.get("x") is not None and dw.get("z") is not None:
                d_dw = math.hypot(float(dw["x"]) - px, float(dw["z"]) - pz) / 25.0
                if d_dw < best_dw:
                    best_dw = d_dw
        obs[195] = best_dw

        def can_see(tx: float, tz: float) -> bool:
            return _can_see_point(
                px=px,
                pz=pz,
                hands=hands,
                lantern_pct=lantern_pct,
                torch_cnt=torch_cnt,
                glow_rem=self.glow_rem,
                ground_lantern_lights=ground_lantern_lights,
                ag_fire_pos=ag_fire_pos,
                ambient_lights=ambient_lights,
                tx=tx,
                tz=tz,
                glow_max_secs=self.glow_max_secs,
            )

        visible_lanterns = [
            e for e in lantern_entries if (e[5] if e[5] is not None else can_see(e[1], e[2]))
        ]
        rec_lantern_id = str(p.get("lantern_id")) if p.get("lantern_id") is not None else None
        primary_lantern = None
        if rec_lantern_id is not None:
            for e in visible_lanterns:
                if e[6][2] == rec_lantern_id:
                    primary_lantern = e
                    break
            if primary_lantern is None and not visible_lanterns:
                for e in lantern_entries:
                    if e[6][2] == rec_lantern_id:
                        primary_lantern = e
                        break
        if primary_lantern is None:
            primary_lantern = visible_lanterns[0] if visible_lanterns else (lantern_entries[0] if lantern_entries else None)
        if primary_lantern is not None:
            obs[147] = 1.0
            obs[148] = (primary_lantern[1] - px) / 25.0
            obs[149] = (primary_lantern[2] - pz) / 25.0

        unrecorded_light_present = bool(p_lit and not can_see(px, pz))

        # Compute legal verb_mask (18) matching obs.rs::build_action_mask target-point visibility rules.
        # Prefer native client `CanEntitySeeTarget` booleans emitted by adapter >= 0.19.68 when present
        # so live attack legality matches mod/modmain.lua dispatch bit-for-bit at light boundaries.
        vmask = np.zeros((VERB_ACTIONS,), dtype=np.uint8)
        vmask[V_NONE] = 1
        can_attack = not p_busy
        ag_seen = (
            bool(ag["can_see"])
            if (isinstance(ag, dict) and ag.get("can_see") is not None)
            else (ag_x is not None and ag_z is not None and can_see(ag_x, ag_z))
        )
        vmask[V_ATTACK_AG] = (
            1
            if (can_attack and ag_visible and not ag_dead and ag_seen)
            else 0
        )
        def _ent_seen(ent: dict) -> bool:
            if ent.get("can_see") is not None:
                return bool(ent["can_see"])
            return can_see(float(ent.get("x", 0.0)), float(ent.get("z", 0.0)))

        has_vis_beak = any(
            str(sh.get("prefab") or "") in ("terrorbeak", "ruinsnightmare")
            and bool(sh.get("can_hit", True))
            and _ent_seen(sh)
            for _, sh in sh_entries
        )
        has_vis_crawler = any(
            str(sh.get("prefab") or "") == "crawlinghorror"
            and bool(sh.get("can_hit", True))
            and _ent_seen(sh)
            for _, sh in sh_entries
        )
        has_vis_spider = any(
            bool(sp.get("can_hit", True))
            and _ent_seen(sp)
            for _, sp in sp_entries
        )
        vmask[V_ATTACK_BEAK] = 1 if (can_attack and has_vis_beak) else 0
        vmask[V_ATTACK_CRAWLER] = 1 if (can_attack and has_vis_crawler) else 0
        can_inv = not p_busy
        vmask[V_EQUIP_HAMBAT] = 1 if (can_inv and (not is_holding_melee) and has_melee_flag and melee_pct > 0.0) else 0
        raw_has_lan = p.get("has_lantern")
        has_carried_lantern = (
            bool(raw_has_lan)
            if raw_has_lan is not None
            else ((not lantern_entries) and (raw_lp is not None or hands == "lantern"))
        )
        vmask[V_EQUIP_LANTERN] = 1 if (can_inv and has_carried_lantern and lantern_pct > 0.0 and hands != "lantern") else 0
        vmask[V_EQUIP_TORCH] = 1 if (can_inv and torch_cnt > 0 and hands != "torch") else 0
        vmask[V_DROP_LANTERN] = 1 if (can_inv and has_carried_lantern) else 0
        near_gl = any(d <= 3.2 for d, _, _, _, _, _, _ in visible_lanterns)
        near_lit_gl_needs_fuel = False
        if primary_lantern is not None and primary_lantern in visible_lanterns and primary_lantern[0] <= 3.2:
            if primary_lantern[4]:  # explicit child lanternlight radius from mod
                gl_r = primary_lantern[3]
                gl_pct = (gl_r - 3.0) / 2.0
                near_lit_gl_needs_fuel = gl_r > 0.5 and 0.015 <= gl_pct < 0.995
            else:
                near_lit_gl_needs_fuel = 0.015 <= lantern_pct < 0.995
        carried_needs_fuel = has_carried_lantern and lantern_pct < 0.995
        vmask[V_PICKUP_LANTERN] = 1 if (can_inv and near_gl) else 0
        can_item = (not p_busy) and (not p_atk)
        vmask[V_EAT_GLOWBERRY] = 1 if (can_item and glow_cnt > 0) else 0
        vmask[V_EAT_BLUECAP] = 1 if (can_item and blue_cnt > 0) else 0
        vmask[V_CRAFT_HAT] = 1 if (can_item and skin_cnt >= 1 and (rope_cnt >= 1 or grass_cnt >= 3)) else 0
        vmask[V_CRAFT_TORCH] = 1 if (can_item and grass_cnt >= 2 and twigs_cnt >= 2) else 0
        vmask[V_REFUEL_LANTERN] = (
            1
            if (can_item and bulb_cnt > 0 and (carried_needs_fuel or near_lit_gl_needs_fuel))
            else 0
        )
        vmask[V_TOSS_TORCH] = 1 if (can_item and torch_cnt > 0) else 0
        vmask[V_PICKUP_TORCH] = 1 if (can_item and has_near_torch) else 0
        vmask[V_ATTACK_SPIDER] = 1 if (can_attack and has_vis_spider) else 0
        vmask[V_OPEN_CHEST] = (
            1
            if (
                can_item
                and chest_clear
                and chest_pos is not None
                and math.hypot(chest_pos[0] - px, chest_pos[1] - pz) <= CHEST_INTERACT_RANGE
                and can_see(chest_pos[0], chest_pos[1])
            )
            else 0
        )

        self.prev_px, self.prev_pz, self.prev_t = px, pz, t
        self.prev_glow_cnt = glow_cnt
        self.prev_torch_cnt = torch_cnt
        if ag_x is not None and ag_z is not None:
            self.prev_ag_x, self.prev_ag_z = ag_x, ag_z

        mmask = np.ones((MOVE_ACTIONS,), dtype=np.uint8)
        return FrameObsResult(
            obs=obs,
            move_mask=mmask,
            verb_mask=vmask,
            px=px,
            pz=pz,
            ag_p2=ag_p2,
            unrecorded_light_present=unrecorded_light_present,
            recorded_torches=recorded_torches,
        )

    def observe_verb_intent(
        self,
        v_id: int,
        rpc: dict,
        t: float,
        px: float,
        pz: float,
        recorded_torches: list[dict],
    ) -> None:
        """Register pending inventory-delta confirmation timers from an observed RPC."""
        if v_id == V_EAT_GLOWBERRY:
            self.pending_glow_eat_until_t = t + 1.5
            item_obj = rpc.get("item") if isinstance(rpc, dict) else None
            item_pref = item_obj.get("prefab") if isinstance(item_obj, dict) else None
            self.pending_glow_dur = (
                WORMLIGHT_GREATER_DURATION_SECS if item_pref == "wormlight" else GLOWBERRY_DURATION_SECS
            )
        elif v_id == V_TOSS_TORCH:
            tx = float(rpc.get("x", px))
            tz = float(rpc.get("z", pz))
            excl_ids = frozenset(rt["id"] for rt in recorded_torches if rt.get("id") is not None)
            self.pending_toss = (tx, tz, t + 1.2, excl_ids)
        elif v_id == V_PICKUP_TORCH:
            tx = float(rpc["x"]) if rpc.get("x") is not None else None
            tz = float(rpc["z"]) if rpc.get("z") is not None else None
            tgt_obj = rpc.get("target")
            tgt_id = str(tgt_obj["id"]) if (isinstance(tgt_obj, dict) and tgt_obj.get("id") is not None) else None
            self.pending_pickup_torch = (tx, tz, tgt_id, t + 2.5)
            self.pending_craft_torch_until_t = -99.0
        elif v_id == V_CRAFT_TORCH:
            self.pending_craft_torch_until_t = t + 2.0
            self.pending_pickup_torch = None

    def observe_rpcs(self, rpcs: list[dict], t: float, px: float, pz: float, recorded_torches: list[dict]) -> None:
        """Scan an observed RPC list (e.g. from live `demo_rec` passthrough) to track pending timers."""
        for rpc in rpcs or []:
            v_id, _ = _map_rpc_to_verb(rpc, px, pz)
            if v_id != V_NONE:
                self.observe_verb_intent(v_id, rpc, t, px, pz, recorded_torches)


@dataclass
class HumanBCDataset:
    obs: np.ndarray          # float32 [N, 196]
    move_targets: np.ndarray # int64   [N]
    verb_targets: np.ndarray # int64   [N]  (-100 when target violates legal mask)
    verb_masks: np.ndarray   # uint8   [N, 18]
    weights: np.ndarray      # float32 [N]
    seg_ids: np.ndarray      # int32   [N]
    seg_is_win: np.ndarray   # uint8   [N]
    meta: dict


def _build_segment_transitions(
    seg: list[dict],
    seg_id: int,
    file_name: str,
    death_trim_secs: float = 8.0,
) -> tuple[list[np.ndarray], list[int], list[int], list[np.ndarray], list[float], bool, int]:
    # Detect win (AG dead + chest opened or AG dead) and end cutoff
    win_cutoff_idx = None
    death_idx = None
    ag_died = False
    for idx, fr in enumerate(seg):
        ag = fr.get("ag") or {}
        if ag.get("dead"):
            ag_died = True
        p = fr.get("p") or {}
        if p.get("hp", 1.0) <= 0.0 or fr.get("lc") == "ghost":
            if death_idx is None:
                death_idx = idx
        for r in fr.get("rpcs") or []:
            tgt = r.get("target") or {}
            if r.get("rpc") == "LeftClick" and r.get("action") == "RUMMAGE" and tgt.get("prefab") == "minotaurchest":
                win_cutoff_idx = min(len(seg) - 1, idx + 4)
                break
        if win_cutoff_idx is not None:
            break

    is_win = ag_died and (death_idx is None or (win_cutoff_idx is not None and win_cutoff_idx < death_idx))
    if is_win and win_cutoff_idx is not None:
        end_idx = win_cutoff_idx + 1
    elif death_idx is not None:
        death_t = float(seg[death_idx]["sim_t"])
        end_idx = death_idx
        while end_idx > 0 and (death_t - float(seg[end_idx - 1]["sim_t"])) < death_trim_secs:
            end_idx -= 1
    else:
        # Also trim trailing idle give-up (e.g., standing still > 4s with no movement/attack before segment end)
        end_idx = len(seg)
        last_active = end_idx - 1
        while last_active > 0:
            p = seg[last_active].get("p") or {}
            if p.get("mv") or p.get("atk") or (seg[last_active].get("rpcs") or []):
                break
            last_active -= 1
        if (float(seg[-1]["sim_t"]) - float(seg[last_active]["sim_t"])) > 4.0:
            end_idx = last_active + 1

    if end_idx < 10:
        return [], [], [], [], [], is_win, 0

    # Trim leading AFK startup frames before the human's first movement or RPC
    start_idx = 0
    while start_idx + 10 < end_idx:
        p0 = seg[start_idx].get("p") or {}
        if p0.get("mv") or p0.get("atk") or (seg[start_idx].get("rpcs") or []):
            break
        start_idx += 1
    seg = seg[start_idx:end_idx]
    end_idx = len(seg)
    if end_idx < 10:
        return [], [], [], [], [], is_win, 0

    # Running state reconstructed along the full segment (at 20 Hz) before binning at 10 Hz
    tracker = FrameObsTracker()
    cur_move_dir = 0
    walk_dest: Optional[tuple[float, float]] = None
    walk_dest_set_t = -99.0

    # First pass: bin into 10 Hz (0.10s) decision windows
    obs_list: list[np.ndarray] = []
    move_list: list[int] = []
    verb_list: list[int] = []
    mask_list: list[np.ndarray] = []
    weight_list: list[float] = []
    uncertain_vis_steps = 0

    bin_start_t = float(seg[0]["sim_t"])
    bin_obs: Optional[np.ndarray] = None
    bin_mask: Optional[np.ndarray] = None
    bin_move: int = 0
    bin_direct_walk: bool = False
    bin_verb: int = V_NONE
    bin_verb_prio: int = -1
    bin_verb_synthetic: bool = False
    bin_uncertain_vis: bool = False
    bin_p2: bool = False
    held_atk_verb: int = V_NONE
    held_atk_until_t: float = -99.0

    def flush_bin() -> None:
        nonlocal uncertain_vis_steps
        if bin_obs is None or bin_mask is None:
            return
        v_tgt = bin_verb
        if v_tgt != V_NONE and bin_mask[v_tgt] == 0:
            # Target wasn't legal under sim's strict mask (e.g. RTT lag, misclick, or unrecorded
            # light source like burning AG fire) -> ignore verb loss cleanly.
            if bin_uncertain_vis and v_tgt in (
                V_ATTACK_AG,
                V_ATTACK_BEAK,
                V_ATTACK_CRAWLER,
                V_ATTACK_SPIDER,
                V_OPEN_CHEST,
            ):
                uncertain_vis_steps += 1
            v_tgt = -100
        obs_list.append(bin_obs)
        move_list.append(bin_move)
        verb_list.append(v_tgt)
        mask_list.append(bin_mask)
        w = 3.0 if is_win else 1.0
        if bin_p2:
            w *= 1.35
        weight_list.append(w)

    for idx in range(end_idx):
        fr = seg[idx]
        t = float(fr["sim_t"])
        p = fr.get("p") or {}
        p_atk = bool(p.get("atk", False))
        p_mv = bool(p.get("mv", False))
        res = tracker.extract_frame(fr)
        obs = res.obs
        vmask = res.verb_mask
        px, pz = res.px, res.pz
        ag_p2 = res.ag_p2
        unrecorded_light_present = res.unrecorded_light_present
        recorded_torches = res.recorded_torches

        # Maintain or clear active world-space destination movement (DragWalking / LeftClick WALKTO).
        if walk_dest is not None:
            dx_w = walk_dest[0] - px
            dz_w = walk_dest[1] - pz
            if math.hypot(dx_w, dz_w) <= 0.6 or (not p_mv and t > walk_dest_set_t + 0.12):
                walk_dest = None
                cur_move_dir = 0
            else:
                cur_move_dir = quantize_dir(dx_w, dz_w)

        # Start new 10 Hz bin if elapsed >= 0.095s
        if bin_obs is not None and (t - bin_start_t) >= 0.095:
            flush_bin()
            bin_obs = None
            bin_mask = None
            bin_direct_walk = False
            bin_verb = V_NONE
            bin_verb_prio = -1
            bin_verb_synthetic = False
            bin_uncertain_vis = False
            bin_start_t = t

        if bin_obs is None:
            bin_obs = obs
            bin_mask = vmask
            bin_move = cur_move_dir
            bin_direct_walk = False
            bin_p2 = ag_p2
            bin_verb = V_NONE
            bin_verb_prio = -1
            bin_verb_synthetic = False
            bin_uncertain_vis = unrecorded_light_present
            # Mirror holding F (`chainattack_cb`): while player keeps attacking continuously after an
            # AttackButton press, carry that attack verb across the held swing burst (cancelled on
            # release, movement, or STOP).
            if (
                held_atk_verb != V_NONE
                and (p_atk or t <= held_atk_until_t)
                and cur_move_dir == 0
                and vmask[held_atk_verb] == 1
            ):
                bin_verb = held_atk_verb
                bin_verb_prio = VERB_PRIORITY.get(held_atk_verb, 1)
                bin_verb_synthetic = True
            elif not p_atk and t > held_atk_until_t:
                held_atk_verb = V_NONE
        elif unrecorded_light_present:
            bin_uncertain_vis = True

        def cancel_held_attack() -> None:
            nonlocal held_atk_verb, held_atk_until_t, bin_verb, bin_verb_prio, bin_verb_synthetic
            held_atk_verb = V_NONE
            held_atk_until_t = -99.0
            if bin_verb_synthetic:
                bin_verb = V_NONE
                bin_verb_prio = -1
                bin_verb_synthetic = False

        # Process RPCs on this frame (updating movement state, verb label, and pending confirmations)
        for rpc in fr.get("rpcs") or []:
            rname = rpc.get("rpc")
            if rname == "AttackButton" and rpc.get("released"):
                cancel_held_attack()
                continue
            if rname == "DirectWalking":
                rx, rz = rpc.get("x"), rpc.get("z")
                if rx is not None and rz is not None:
                    walk_dest = None
                    cur_move_dir = quantize_dir(float(rx), float(rz))
                    bin_move = cur_move_dir
                    bin_direct_walk = True
                    cancel_held_attack()
            elif rname == "DragWalking" or (rname == "LeftClick" and rpc.get("action") == "WALKTO"):
                rx, rz = rpc.get("x"), rpc.get("z")
                if rx is not None and rz is not None:
                    dest_x, dest_z = float(rx), float(rz)
                    walk_dest = (dest_x, dest_z)
                    walk_dest_set_t = t
                    cur_move_dir = quantize_dir(dest_x - px, dest_z - pz)
                    bin_move = cur_move_dir
                    bin_direct_walk = False
                    cancel_held_attack()
            elif rname in ("StopWalking", "StopAllControls"):
                walk_dest = None
                cur_move_dir = 0
                bin_move = 0
                bin_direct_walk = False
                cancel_held_attack()

            v_id, mv_override = _map_rpc_to_verb(rpc, px, pz)
            if v_id != V_NONE:
                had_walk_dest = walk_dest is not None
                if had_walk_dest:
                    # A non-WALKTO verb cancels any active mouse walk destination and its derived direction.
                    walk_dest = None
                    cur_move_dir = 0
                    if not bin_direct_walk:
                        bin_move = 0
                pr = VERB_PRIORITY.get(v_id, 1)
                if bin_verb_synthetic or pr >= bin_verb_prio:
                    bin_verb = v_id
                    bin_verb_prio = pr
                    bin_verb_synthetic = False
                    if mv_override is not None:
                        bin_move = mv_override
                if v_id in (V_ATTACK_AG, V_ATTACK_BEAK, V_ATTACK_CRAWLER, V_ATTACK_SPIDER):
                    held_atk_verb = v_id
                    held_atk_until_t = t + 0.65
                else:
                    held_atk_verb = V_NONE
                    held_atk_until_t = -99.0
                tracker.observe_verb_intent(v_id, rpc, t, px, pz, recorded_torches)

    flush_bin()
    return obs_list, move_list, verb_list, mask_list, weight_list, is_win, uncertain_vis_steps


def _demos_fingerprint(files: list[Path]) -> str:
    h = hashlib.sha256()
    h.update(f"{EXPECTED_OBS_SCHEMA_HASH:016x}:{EXPECTED_ENGINE_FINGERPRINT:016x}:v13".encode())
    for p in files:
        st = p.stat()
        h.update(f"|{p.name}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()[:16]


def load_human_bc_dataset(
    demos_dir: Path | str = Path(".local/human-demos"),
    cache_path: Optional[Path | str] = Path(".local/train/human_demos_v2.npz"),
    force_rebuild: bool = False,
) -> HumanBCDataset:
    demos_dir = Path(demos_dir)
    files = sorted(p for p in demos_dir.glob("*.jsonl") if p.is_file() and not p.name.startswith("."))
    if not files:
        raise FileNotFoundError(f"No *.jsonl demo files found in {demos_dir}")
    fp = _demos_fingerprint(files)

    if cache_path is not None and not force_rebuild:
        cp = Path(cache_path)
        if cp.is_file():
            data = np.load(cp, allow_pickle=False)
            meta = json.loads(str(data["meta_json"]))
            if (
                meta.get("fingerprint") == fp
                and meta.get("obs_schema_hash") == EXPECTED_OBS_SCHEMA_HASH
                and meta.get("engine_fingerprint") == EXPECTED_ENGINE_FINGERPRINT
            ):
                return HumanBCDataset(
                    obs=data["obs"],
                    move_targets=data["move_targets"],
                    verb_targets=data["verb_targets"],
                    verb_masks=data["verb_masks"],
                    weights=data["weights"],
                    seg_ids=data["seg_ids"],
                    seg_is_win=data["seg_is_win"],
                    meta=meta,
                )

    all_obs: list[np.ndarray] = []
    all_moves: list[int] = []
    all_verbs: list[int] = []
    all_masks: list[np.ndarray] = []
    all_weights: list[float] = []
    all_seg_ids: list[int] = []
    all_seg_wins: list[int] = []
    seg_summary: list[dict] = []
    seg_counter = 0
    used_files = 0
    skipped_non_human_frames = 0
    total_uncertain_vis_steps = 0

    for path in files:
        # Break contiguous human-control intervals whenever any non-human frame is encountered
        # so intervening bot control can never glue separate human segments together.
        human_chunks: list[list[dict]] = []
        cur_chunk: list[dict] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                fr = json.loads(s)
                src = fr.get("source")
                if src is not None and src != "human":
                    skipped_non_human_frames += 1
                    if cur_chunk:
                        human_chunks.append(cur_chunk)
                        cur_chunk = []
                    continue
                cur_chunk.append(fr)
        if cur_chunk:
            human_chunks.append(cur_chunk)
        if not human_chunks:
            continue

        file_had_seg = False
        sub_seg_idx = 0
        for chunk in human_chunks:
            segs = _split_monotonic_segments(chunk)
            for seg in segs:
                o_l, m_l, v_l, mk_l, w_l, is_win, unc_v = _build_segment_transitions(seg, seg_counter, path.name)
                if not o_l:
                    continue
                file_had_seg = True
                n_s = len(o_l)
                all_obs.extend(o_l)
                all_moves.extend(m_l)
                all_verbs.extend(v_l)
                all_masks.extend(mk_l)
                all_weights.extend(w_l)
                all_seg_ids.extend([seg_counter] * n_s)
                all_seg_wins.extend([1 if is_win else 0] * n_s)
                total_uncertain_vis_steps += unc_v
                seg_summary.append(
                    {
                        "seg_id": seg_counter,
                        "file": path.name,
                        "sub_seg": sub_seg_idx,
                        "steps": n_s,
                        "is_win": is_win,
                        "non_none_verbs": sum(1 for v in v_l if v > 0),
                        "masked_ignored": sum(1 for v in v_l if v < 0),
                        "uncertain_vis_steps": unc_v,
                    }
                )
                seg_counter += 1
                sub_seg_idx += 1
        if file_had_seg:
            used_files += 1

    if not all_obs:
        raise ValueError(
            f"No usable human transitions found in {demos_dir} "
            f"(inspected {len(files)} .jsonl files, skipped {skipped_non_human_frames} non-human frames)"
        )

    obs_arr = np.asarray(all_obs, dtype=np.float32)
    move_arr = np.asarray(all_moves, dtype=np.int64)
    verb_arr = np.asarray(all_verbs, dtype=np.int64)
    mask_arr = np.asarray(all_masks, dtype=np.uint8)
    weight_arr = np.asarray(all_weights, dtype=np.float32)
    seg_id_arr = np.asarray(all_seg_ids, dtype=np.int32)
    seg_win_arr = np.asarray(all_seg_wins, dtype=np.uint8)

    if not np.all(np.isfinite(obs_arr)):
        raise RuntimeError("Non-finite value produced while parsing human demos!")

    verb_counts = {
        VERB_NAMES[v]: int(np.sum(verb_arr == v)) for v in range(VERB_ACTIONS)
    }
    meta = {
        "fingerprint": fp,
        "obs_schema_hash": EXPECTED_OBS_SCHEMA_HASH,
        "engine_fingerprint": EXPECTED_ENGINE_FINGERPRINT,
        "num_files": used_files,
        "num_files_inspected": len(files),
        "skipped_non_human_frames": skipped_non_human_frames,
        "uncertain_visibility_steps": total_uncertain_vis_steps,
        "num_segments": seg_counter,
        "num_steps": int(obs_arr.shape[0]),
        "ignored_verb_steps": int(np.sum(verb_arr < 0)),
        "verb_counts": verb_counts,
        "segments": seg_summary,
    }

    if cache_path is not None:
        cp = Path(cache_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cp,
            obs=obs_arr,
            move_targets=move_arr,
            verb_targets=verb_arr,
            verb_masks=mask_arr,
            weights=weight_arr,
            seg_ids=seg_id_arr,
            seg_is_win=seg_win_arr,
            meta_json=np.array(json.dumps(meta)),
        )

    return HumanBCDataset(
        obs=obs_arr,
        move_targets=move_arr,
        verb_targets=verb_arr,
        verb_masks=mask_arr,
        weights=weight_arr,
        seg_ids=seg_id_arr,
        seg_is_win=seg_win_arr,
        meta=meta,
    )


if __name__ == "__main__":
    ds = load_human_bc_dataset(force_rebuild=True)
    print(f"Parsed {ds.meta['num_steps']} 10Hz steps across {ds.meta['num_segments']} segments ({ds.meta['num_files']} files)")
    print(f"Ignored out-of-mask verb labels: {ds.meta['ignored_verb_steps']}")
    print("Verb counts:")
    for k, v in ds.meta["verb_counts"].items():
        if v > 0:
            print(f"  {k:24s}: {v}")
    print("Segments:")
    for s in ds.meta["segments"]:
        print(f"  seg {s['seg_id']:2d} | {s['file']:12s}#{s['sub_seg']} | steps={s['steps']:4d} | win={str(s['is_win']):5s} | verbs={s['non_none_verbs']:3d} | ignored={s['masked_ignored']:2d}")
