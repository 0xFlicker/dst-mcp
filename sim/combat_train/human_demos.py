"""Human Combat Demo Loader, Lossless 15 Hz `combat_v2` Action Projector & Auxiliary BC/KL Helper.

Reads local human gameplay traces from `.local/human-demos/trial_log.jsonl` + per-run `.jsonl`
files (strictly gitignored / local-only) and projects them into recurrent `[T, B, ...]` batches
compatible with both `CombatActorCritic` (`model.py`) and `CombatLuaStudent` (`lua_student.py`).

Key design properties (`#507`, `#510`, `#515`):
- **Pluggable obs tracker (`tracker_factory`)**: dynamically infers `obs_dim` from whatever
  `CombatFrameObsTracker` produces so `SIM_SEMANTICS_REV = 13` (`secs_since_last_attack`,
  `is_insulated`, etc.) works with zero rewrite here.
- **Mandatory normalizations**:
  1. Rewrites offensive trial `goal.mode == "defend_only"` -> `"clear_hostiles"`.
  2. Trims pre-spawn `frankenpig_house` frames while `hands == "hammer"` before weapon equip.
  3. Optionally trims empty post-combat waiting tail while preserving post-kill loot & light
     recovery (`PICKUP_LOOT_*`, `PICKUP_LANTERN`, `PICKUP_TORCH`).
- **Lossless 15 Hz action projection**:
  - `MOVE_ACTIONS = 17` (`0=STOP`, `1..=16` exact 22.5-deg compass rays) from `DirectWalking` /
    `StopWalking` RPCs with velocity fallback and causal-move masking.
  - `VERB_ACTIONS = 44` (`0..=19` utility, `20..=35` `ATTACK_SLOT_k`, `36..=43` `PICKUP_LOOT_k`)
    from `AttackButton` (explicit `target.id` + nearest/facing fallback), `StopControl[2]` hold
    releases, `DropItemFromInvTile`, `RightClick TOSS`, `UseItemFromInvTile`, and `ActionButton` /
    `LeftClick` pickups, strictly gated by `tracker.extract_frame(...)` legality masks.
- **Key-moment weighting (`is_key_moment`, `key_flags`, `step_weight`)**:
  Boosts tangential sidesteps (`45..135 deg`), active dodges, multi-mob sync-hold patience
  windows, rare light/utility verbs (`DROP_LANTERN`, `TOSS_TORCH`, etc.), and fresh attack starts.
- **Auxiliary BC/KL regularization (`HumanDemoBatcher`, `compute_human_bc_loss`)**:
  Episode-balanced recurrent BPTT batching + weighted masked cross-entropy (with optional legal-
  action label smoothing) designed for `10-15%` auxiliary regularization during PPO / distillation.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from . import (
    ANIM_ATTACK_ACTIVE,
    ANIM_WINDUP,
    ATTACK_SLOT_OFFSET,
    LOOT_SLOT_OFFSET,
    MAX_LOOT,
    MAX_MOBS,
    MOVE_ACTIONS,
    V_DROP_LANTERN,
    V_EAT_GLOWBERRY,
    V_EAT_HEAL_MEAT,
    V_EAT_HEAL_QUICK,
    V_EQUIP_BEST_BODY_ARMOR,
    V_EQUIP_BEST_HEAD_ARMOR,
    V_EQUIP_BEST_WEAPON,
    V_EQUIP_LANTERN,
    V_EQUIP_SPEED_ITEM,
    V_EQUIP_TORCH,
    V_NONE,
    V_PICKUP_LANTERN,
    V_PICKUP_TORCH,
    V_PLAY_PANFLUTE,
    V_REFUEL_LANTERN,
    V_TOSS_TORCH,
    VERB_ACTIONS,
    VERB_NAMES,
)
from .dataset import (
    BODY_ARMOR_STATS,
    GLOWBERRY_PREFABS,
    HEAD_ARMOR_STATS,
    QUICK_HEAL_PREFABS,
    SLOW_HEAL_PREFABS,
    WEAPON_STATS,
    CombatFrameObsTracker,
    detect_species_id,
    map_unified_anim,
)
from .model import compute_move_causal_mask, forward_kl_masked, make_autocast, masked_logits

# Default local human demo directory (strictly ignored in `.local/`)
DEFAULT_HUMAN_DEMOS_DIR = Path(".local/human-demos")

# Key-moment bitmask flags
KEY_NONE = 0
KEY_SIDESTEP = 1 << 0       # 45..135 deg tangential dodge while mob attacks within 6.5u
KEY_DODGE = 1 << 1          # Active movement dodge while mob attacks within 6.5u
KEY_SYNC_HOLD = 1 << 2      # Deliberately holding fire (V_NONE + moving) vs >=2 nearby mobs
KEY_UTILITY_LIGHT = 1 << 3  # Rare critical utility / light / equip / heal / panflute verb
KEY_ATTACK_START = 1 << 4   # Fresh attack onset or deliberate target switch

# Step-weight multipliers per key flag (max active flag wins; stays bounded in [1.0, 4.0]).
# `#534`/`#536`: Do NOT boost passive `V_NONE` `KEY_SYNC_HOLD` frames (`1.0x`), avoiding timeout traps!
DEFAULT_KEY_WEIGHTS: dict[int, float] = {
    KEY_DODGE: 1.5,
    KEY_SIDESTEP: 2.5,
    KEY_SYNC_HOLD: 1.0,
    KEY_ATTACK_START: 2.5,
    KEY_UTILITY_LIGHT: 4.0,
}

# Canonical shard scenario groupings for human demo filtering (`#536`)
SURFACE_HUMAN_DEMO_SCENARIOS: frozenset[str] = frozenset(
    {
        "werepig",
        "frankenpig_house",
        "tallbird",
        "tallbird_night",
        "lightninggoat_charged_night",
        "beefalo_pair",
        "hound_wave",
        "spider_warrior",
        "clockwork_pair",
    }
)
CAVE_HUMAN_DEMO_SCENARIOS: frozenset[str] = frozenset(
    {
        "worm_wave",
        "spider_warrior",
    }
)

# Prefabs that map to `V_EQUIP_SPEED_ITEM` (Walking Cane + Lazy Explorer)
SPEED_ITEM_PREFABS: frozenset[str] = frozenset({"cane", "orangestaff"})

# Utility verbs boosted as critical rare actions
CRITICAL_UTILITY_VERBS: frozenset[int] = frozenset(
    {
        V_EQUIP_BEST_WEAPON,
        V_EQUIP_SPEED_ITEM,
        V_EQUIP_BEST_HEAD_ARMOR,
        V_EQUIP_BEST_BODY_ARMOR,
        V_EQUIP_LANTERN,
        V_EQUIP_TORCH,
        V_DROP_LANTERN,
        V_PICKUP_LANTERN,
        V_TOSS_TORCH,
        V_PICKUP_TORCH,
        V_REFUEL_LANTERN,
        V_EAT_GLOWBERRY,
        V_EAT_HEAL_QUICK,
        V_EAT_HEAL_MEAT,
        V_PLAY_PANFLUTE,
    }
)

# DST Control ID for attack (`CONTROL_ATTACK = 2`)
DST_CONTROL_ATTACK = 2

# Offensive scenarios where recorded `defend_only` should normalize to `clear_hostiles`
ESCAPE_SCENARIO_KEYWORDS: tuple[str, ...] = ("escape", "evade", "flee")


# ---------------------------------------------------------------------------
# Pure Geometry & Action-Space Helpers
# ---------------------------------------------------------------------------


def vec_to_move_dir(dx: float, dz: float, min_norm: float = 0.25) -> int:
    """Project world `(dx, dz)` vector onto discrete `move_17` (`0=STOP`, `1..=16` compass)."""
    norm = math.hypot(float(dx), float(dz))
    if norm < min_norm:
        return 0
    ang = math.atan2(float(dz), float(dx)) % math.tau
    idx = int(round(ang / (math.tau / 16.0))) % 16
    return 1 + idx


def move_dir_to_vec(move_dir: int) -> tuple[float, float]:
    """Exact inverse of `vec_to_move_dir` matching `serve.py` and Rust `combat_v2`."""
    if move_dir <= 0 or move_dir >= MOVE_ACTIONS:
        return 0.0, 0.0
    ang = (move_dir - 1) * (math.tau / 16.0)
    return math.cos(ang), math.sin(ang)


def escape_angle_deg(vx: float, vz: float, mob_dx: float, mob_dz: float) -> float:
    """Angle in `[0, 180]` between player move `(vx, vz)` and away-from-mob `(-mob_dx, -mob_dz)`.

    - `0 deg` = straight radially away from mob
    - `90 deg` = pure perpendicular shoulder-sidestep
    - `180 deg` = straight toward mob
    """
    vn = math.hypot(vx, vz)
    rn = math.hypot(mob_dx, mob_dz)
    if vn < 0.1 or rn < 1e-4:
        return float("nan")
    dot = (vx * (-mob_dx) + vz * (-mob_dz)) / (vn * rn)
    dot = max(-1.0, min(1.0, dot))
    return math.degrees(math.acos(dot))


def is_move_causal_verb(verb_id: int) -> bool:
    """True when `move_17` causally drives locomotion alongside `verb_id` (`model.py` parity)."""
    return verb_id == V_NONE or (1 <= verb_id <= 7) or verb_id == V_TOSS_TORCH


def _is_escape_scenario(scenario: str) -> bool:
    sc = str(scenario or "").strip().lower()
    return any(kw in sc for kw in ESCAPE_SCENARIO_KEYWORDS)


def normalize_human_frame(
    frame: dict[str, Any],
    *,
    scenario: str = "",
    normalize_goal_mode: bool = True,
) -> dict[str, Any]:
    """Return a shallow-normalized copy of a raw human demo frame without mutating input."""
    if not normalize_goal_mode or _is_escape_scenario(scenario):
        return frame
    goal = frame.get("goal")
    if isinstance(goal, dict) and str(goal.get("mode", "")).strip().lower() == "defend_only":
        out = dict(frame)
        g2 = dict(goal)
        g2["mode"] = "clear_hostiles"
        out["goal"] = g2
        return out
    return frame


def _find_pre_combat_hammer_end(frames: Sequence[dict[str, Any]], scenario: str = "") -> int:
    """Find index of first post-hammer combat frame on `frankenpig_house` (or hammer-opening runs)."""
    if not frames:
        return 0
    first_hands = str((frames[0].get("p") or {}).get("hands") or "").strip().lower()
    if first_hands != "hammer" and "house" not in str(scenario or "").lower():
        return 0

    saw_hammer = first_hands == "hammer"
    for i, f in enumerate(frames):
        p = f.get("p") or {}
        hands = str(p.get("hands") or "").strip().lower()
        if hands == "hammer":
            saw_hammer = True
            continue
        if saw_hammer and hands in WEAPON_STATS and hands != "hammer":
            return i
        # If player switched to torch/lantern/unarmed after hammering, wait until a real weapon equips
        if not saw_hammer and i > 0:
            return 0
    return 0


def _resolve_attack_target_slot(
    frame: dict[str, Any],
    slot_guids: Sequence[Optional[str]],
    verb_mask: np.ndarray,
    explicit_target_id: Optional[str] = None,
) -> tuple[Optional[int], Optional[str]]:
    """Resolve an `AttackButton` RPC to `(slot_idx, guid)` prioritizing explicit `target.id`."""
    if explicit_target_id is not None:
        tid = str(explicit_target_id)
        for k, g in enumerate(slot_guids):
            if g is not None and str(g) == tid:
                return k, tid

    p = frame.get("p") or {}
    px = float(p.get("x", 0.0))
    pz = float(p.get("z", 0.0))
    rot_rad = -math.radians(float(p.get("rot", 0.0)))
    fx, fz = math.cos(rot_rad), math.sin(rot_rad)

    mobs_by_id = {str(m.get("id")): m for m in (frame.get("mobs") or []) if m.get("id") is not None}

    best_legal: Optional[tuple[float, int, str]] = None
    best_any: Optional[tuple[float, int, str]] = None
    for k, g in enumerate(slot_guids):
        if g is None:
            continue
        gid = str(g)
        m = mobs_by_id.get(gid)
        if m is None or bool(m.get("dead")):
            continue
        dx = float(m.get("x", px)) - px
        dz = float(m.get("z", pz)) - pz
        dist = math.hypot(dx, dz)
        # Gentle facing tie-break when two mobs are at nearly equal distance
        facing_bonus = 0.0
        if dist > 1e-4:
            cos_f = (dx * fx + dz * fz) / dist
            facing_bonus = -0.35 * max(0.0, cos_f)
        score = dist + facing_bonus
        if best_any is None or score < best_any[0]:
            best_any = (score, k, gid)
        if int(verb_mask[ATTACK_SLOT_OFFSET + k]) > 0:
            if best_legal is None or score < best_legal[0]:
                best_legal = (score, k, gid)

    chosen = best_legal if best_legal is not None else best_any
    if chosen is None:
        return None, None
    return chosen[1], chosen[2]


def _resolve_loot_slot(
    loot_guids: Sequence[Optional[str]],
    loot_prefabs: Sequence[Optional[str]],
    verb_mask: np.ndarray,
    *,
    target_id: Optional[str] = None,
    target_prefab: Optional[str] = None,
) -> Optional[int]:
    """Match a `PICKUP` RPC target to `PICKUP_LOOT_0..7` slot index."""
    if target_id is not None:
        tid = str(target_id)
        for k, g in enumerate(loot_guids):
            if g is not None and str(g) == tid:
                return k
    if target_prefab:
        tp = str(target_prefab).strip().lower()
        for k, pref in enumerate(loot_prefabs):
            if pref is not None and str(pref).strip().lower() == tp and int(verb_mask[LOOT_SLOT_OFFSET + k]) > 0:
                return k
        for k, pref in enumerate(loot_prefabs):
            if pref is not None and str(pref).strip().lower() == tp:
                return k
    return None


def _map_use_item_rpc(rpc: dict[str, Any]) -> tuple[Optional[int], bool]:
    """Map `UseItemFromInvTile` -> `(verb_id_or_None, is_unmapped_noncombat)`."""
    action = str(rpc.get("action") or "").strip().upper()
    item = rpc.get("item") or {}
    prefab = str(item.get("prefab") or "").strip().lower()

    if action == "EQUIP" or (action == "" and prefab in WEAPON_STATS):
        if prefab == "lantern":
            return V_EQUIP_LANTERN, False
        if prefab == "torch":
            return V_EQUIP_TORCH, False
        if prefab in SPEED_ITEM_PREFABS:
            return V_EQUIP_SPEED_ITEM, False
        if prefab in WEAPON_STATS and prefab != "hammer":
            return V_EQUIP_BEST_WEAPON, False
        if prefab in HEAD_ARMOR_STATS:
            return V_EQUIP_BEST_HEAD_ARMOR, False
        if prefab in BODY_ARMOR_STATS:
            return V_EQUIP_BEST_BODY_ARMOR, False
        return None, True

    if action == "EAT":
        if prefab in GLOWBERRY_PREFABS:
            return V_EAT_GLOWBERRY, False
        if prefab in QUICK_HEAL_PREFABS:
            return V_EAT_HEAL_QUICK, False
        if prefab in SLOW_HEAL_PREFABS:
            return V_EAT_HEAL_MEAT, False
        # Non-combat snacks (e.g., tallbirdegg, winter_food3 after kill) -> unmapped
        return None, True

    if action == "PLAY" or prefab == "panflute":
        return V_PLAY_PANFLUTE, False

    if action in ("ADDFUEL", "ADD_FUEL"):
        return V_REFUEL_LANTERN, False

    return None, True


# ---------------------------------------------------------------------------
# Projected Episode & Dataset Structures
# ---------------------------------------------------------------------------


@dataclass
class HumanDemoMeta:
    """Metadata for one human combat demo entry in `trial_log.jsonl`."""

    run_id: str
    scenario: str
    weapon: str
    verdict: str
    demo_path: Path
    hits: int = 0
    kills: int = 0
    elapsed_s: float = 0.0
    notes: str = ""


@dataclass
class HumanDemoEpisode:
    """Projected 15 Hz `combat_v2` sequence for one human demo run."""

    meta: HumanDemoMeta
    obs: np.ndarray            # [T, obs_dim] float32 (dynamic obs_dim for rev 12/13+ compatibility)
    move_mask: np.ndarray      # [T, 17] uint8
    verb_mask: np.ndarray      # [T, 44] uint8
    move_actions: np.ndarray   # [T] int64
    verb_actions: np.ndarray   # [T] int64
    move_valid: np.ndarray     # [T] bool
    verb_valid: np.ndarray     # [T] bool
    is_key_moment: np.ndarray  # [T] bool
    key_flags: np.ndarray      # [T] uint8
    step_weight: np.ndarray    # [T] float32
    prev_dones: np.ndarray     # [T] float32 (`1.0` at t=0, `0.0` thereafter)
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def num_steps(self) -> int:
        return int(self.obs.shape[0])

    @property
    def obs_dim(self) -> int:
        return int(self.obs.shape[1]) if self.obs.ndim == 2 else 0


def discover_human_demos(
    root_dir: Path | str = DEFAULT_HUMAN_DEMOS_DIR,
    *,
    trial_log_name: str = "trial_log.jsonl",
    verdicts: Optional[Sequence[str]] = ("keep",),
    modes: Optional[Sequence[str]] = ("human",),
    include_run_ids: Sequence[str] = (),
    scenarios: Optional[Sequence[str]] = None,
    weapons: Optional[Sequence[str]] = None,
    shard: str = "all",
    require_exists: bool = True,
) -> list[HumanDemoMeta]:
    """Discover human demos from `trial_log.jsonl` without touching or modifying any files."""
    root = Path(root_dir)
    log_path = root / trial_log_name
    if not log_path.exists():
        return []

    verdict_set = {str(v).strip().lower() for v in verdicts} if verdicts is not None else None
    mode_set = {str(m).strip().lower() for m in modes} if modes is not None else None
    include_set = {str(r).strip() for r in include_run_ids}
    scenario_set = {str(s).strip().lower() for s in scenarios} if scenarios is not None else None
    sh = str(shard or "all").strip().lower()
    if sh in ("surface", "combat_surface", "shard_surface"):
        shard_scenarios: Optional[frozenset[str]] = SURFACE_HUMAN_DEMO_SCENARIOS
    elif sh in ("caves", "combat_caves", "shard_caves"):
        shard_scenarios = CAVE_HUMAN_DEMO_SCENARIOS
    elif sh in ("all", ""):
        shard_scenarios = None
    else:
        raise ValueError(f"Unknown shard={shard!r}; expected 'all', 'surface', or 'caves'")
    weapon_set = {str(w).strip().lower() for w in weapons} if weapons is not None else None

    out: list[HumanDemoMeta] = []
    seen_ids: set[str] = set()
    with log_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            run_id = str(row.get("demo_run_id") or "")
            if not run_id or run_id in seen_ids:
                continue
            verdict = str(row.get("verdict") or "").strip().lower()
            mode = str(row.get("mode") or ("ai" if run_id.lower().startswith("ai-") else "human")).strip().lower()
            if run_id not in include_set:
                if verdict_set is not None and verdict not in verdict_set:
                    continue
                if mode_set is not None and mode not in mode_set:
                    continue
            scenario = str(row.get("scenario") or "").strip()
            weapon = str(row.get("weapon") or "").strip()
            if scenario_set is not None and scenario.lower() not in scenario_set:
                continue
            if shard_scenarios is not None and scenario.lower() not in shard_scenarios:
                continue
            if weapon_set is not None and weapon.lower() not in weapon_set:
                continue

            raw_path = Path(str(row.get("demo_path") or ""))
            if raw_path.exists():
                demo_path = raw_path
            elif (root / raw_path.name).exists():
                demo_path = root / raw_path.name
            else:
                demo_path = raw_path
            if require_exists and not demo_path.exists():
                continue

            seen_ids.add(run_id)
            out.append(
                HumanDemoMeta(
                    run_id=run_id,
                    scenario=scenario,
                    weapon=weapon,
                    verdict=verdict,
                    demo_path=demo_path,
                    hits=int(row.get("hits") or 0),
                    kills=int(row.get("kills") or 0),
                    elapsed_s=float(row.get("elapsed_s") or 0.0),
                    notes=str(row.get("notes") or ""),
                )
            )
    return out


def project_human_frames(
    frames: Sequence[dict[str, Any]],
    meta: HumanDemoMeta,
    *,
    tracker_factory: Callable[[], Any] = CombatFrameObsTracker,
    normalize_goal_mode: bool = True,
    trim_pre_combat_hammer: bool = True,
    trim_post_combat_idle: bool = True,
    post_combat_grace_frames: int = 15,
    key_weights: Optional[dict[int, float]] = None,
    max_attack_hold_frames: int = 60,
) -> HumanDemoEpisode:
    """Project a sequence of raw 15 Hz client frames into a `HumanDemoEpisode`."""
    kw = dict(DEFAULT_KEY_WEIGHTS)
    if key_weights is not None:
        kw.update(key_weights)

    raw_len = len(frames)
    start_idx = _find_pre_combat_hammer_end(frames, meta.scenario) if trim_pre_combat_hammer else 0
    work_frames = list(frames[start_idx:])
    if not work_frames:
        raise ValueError(f"Demo {meta.run_id} has 0 frames after trimming (raw={raw_len}, start_idx={start_idx})")

    tracker = tracker_factory()
    if hasattr(tracker, "reset"):
        tracker.reset()

    obs_list: list[np.ndarray] = []
    mm_list: list[np.ndarray] = []
    vm_list: list[np.ndarray] = []
    m_act_list: list[int] = []
    v_act_list: list[int] = []
    m_val_list: list[bool] = []
    v_val_list: list[bool] = []
    key_flags_list: list[int] = []
    weight_list: list[float] = []

    # Stateful RPC trackers across 15 Hz frames
    held_move_dir: int = 0
    still_frames: int = 0
    held_attack_guid: Optional[str] = None
    held_attack_start_i: int = -999
    prev_verb_act: int = V_NONE
    prev_attack_guid: Optional[str] = None
    last_mob_atk_sim_t: dict[str, float] = {}

    # Diagnostics & tail-trimming markers
    last_active_idx: int = 0
    goal_modes_normalized: int = 0
    atk_rpc_total: int = 0
    atk_rpc_explicit_target: int = 0
    atk_rpc_legal: int = 0
    dw_rpc_total: int = 0
    unmapped_rpc_frames: int = 0
    obs_nan_count: int = 0

    for i, raw_f in enumerate(work_frames):
        raw_goal_mode = str((raw_f.get("goal") or {}).get("mode", "")).strip().lower()
        f = normalize_human_frame(
            raw_f,
            scenario=meta.scenario,
            normalize_goal_mode=normalize_goal_mode,
        )
        if raw_goal_mode == "defend_only" and str((f.get("goal") or {}).get("mode", "")).lower() == "clear_hostiles":
            goal_modes_normalized += 1

        res = tracker.extract_frame(f)
        obs = np.asarray(res.obs, dtype=np.float32)
        mmask = np.asarray(res.move_mask, dtype=np.uint8)
        vmask = np.asarray(res.verb_mask, dtype=np.uint8)
        slot_guids = list(getattr(res, "slot_guids", [None] * MAX_MOBS))
        loot_guids = list(getattr(res, "loot_guids", [None] * MAX_LOOT))
        loot_prefabs = list(getattr(res, "loot_prefabs", [None] * MAX_LOOT))

        if not np.all(np.isfinite(obs)):
            obs_nan_count += 1

        p = f.get("p") or {}
        px = float(p.get("x", 0.0))
        pz = float(p.get("z", 0.0))
        vx = float(p.get("vx", 0.0))
        vz = float(p.get("vz", 0.0))
        spd = math.hypot(vx, vz)
        sim_t = float(f.get("sim_t", i / 15.0))
        p_anim = str(p.get("anim") or "").strip().lower()
        p_hands = str(p.get("hands") or "").strip().lower()
        p_in_atk = bool(p.get("atk")) or p_anim in ("atk", "atk_pre")
        p_busy = bool(p.get("busy")) or bool(p.get("flinching")) or bool(p.get("frozen"))

        # Parse RPCs in exact arrival order on this frame
        rpcs = f.get("rpcs") or []
        explicit_verb: Optional[int] = None
        explicit_atk_guid: Optional[str] = None
        fresh_atk_rpc = False
        fresh_dw_rpc = False
        unmapped_rpc = False

        for r in rpcs:
            rname = str(r.get("rpc") or "")
            if rname == "DirectWalking":
                dw_rpc_total += 1
                held_move_dir = vec_to_move_dir(float(r.get("x", 0.0)), float(r.get("z", 0.0)), min_norm=0.1)
                still_frames = 0
                fresh_dw_rpc = True
                # Manual WASD breaks attack auto-hold unless AttackButton re-arms later on same frame
                held_attack_guid = None
            elif rname == "StopWalking":
                held_move_dir = 0
                still_frames = 0
            elif rname == "StopControl":
                args = r.get("args") or []
                if (not args) or (DST_CONTROL_ATTACK in args):
                    held_attack_guid = None
            elif rname == "ClearActionHold":
                held_attack_guid = None
            elif rname in ("AttackButton", "ControllerAttackButton"):
                atk_rpc_total += 1
                fresh_atk_rpc = True
                raw_tid = (r.get("target") or {}).get("id")
                if raw_tid is not None:
                    atk_rpc_explicit_target += 1
                slot_idx, resolved_guid = _resolve_attack_target_slot(
                    f, slot_guids, vmask, explicit_target_id=str(raw_tid) if raw_tid is not None else None
                )
                if slot_idx is not None:
                    explicit_verb = ATTACK_SLOT_OFFSET + slot_idx
                    explicit_atk_guid = resolved_guid
                    held_attack_guid = resolved_guid
                    held_attack_start_i = i
                    if int(vmask[explicit_verb]) > 0:
                        atk_rpc_legal += 1
                else:
                    unmapped_rpc = True
            elif rname == "DropItemFromInvTile":
                held_attack_guid = None
                prefab = str((r.get("item") or {}).get("prefab") or "").strip().lower()
                if prefab == "lantern":
                    explicit_verb = V_DROP_LANTERN
                else:
                    unmapped_rpc = True
            elif rname == "RightClick":
                held_attack_guid = None
                act = str(r.get("action") or "").strip().upper()
                if act == "TOSS" or p_hands == "torch":
                    explicit_verb = V_TOSS_TORCH
                else:
                    unmapped_rpc = True
            elif rname == "UseItemFromInvTile":
                held_attack_guid = None
                v_mapped, is_unm = _map_use_item_rpc(r)
                if v_mapped is not None:
                    explicit_verb = v_mapped
                elif is_unm:
                    unmapped_rpc = True
            elif rname in ("ActionButton", "LeftClick"):
                held_attack_guid = None
                act = str(r.get("action") or "").strip().upper()
                tgt = r.get("target") or {}
                tpref = str(tgt.get("prefab") or "").strip().lower()
                tid = tgt.get("id")
                if act == "PICKUP":
                    if tpref == "lantern":
                        explicit_verb = V_PICKUP_LANTERN
                    elif tpref == "torch":
                        explicit_verb = V_PICKUP_TORCH
                    else:
                        lslot = _resolve_loot_slot(
                            loot_guids,
                            loot_prefabs,
                            vmask,
                            target_id=str(tid) if tid is not None else None,
                            target_prefab=tpref or None,
                        )
                        if lslot is not None:
                            explicit_verb = LOOT_SLOT_OFFSET + lslot
                        else:
                            unmapped_rpc = True
                elif act in ("HAMMER", "PICK", "CHOP", "MINE", "DIG"):
                    unmapped_rpc = True
                elif act == "":
                    # Bare ActionButton release/no-op
                    unmapped_rpc = True
                else:
                    unmapped_rpc = True
            elif rname in ("TakeActiveItemFromEquipSlot", "PutAllOfActiveItemInSlot", "ReturnActiveItem"):
                held_attack_guid = None
                unmapped_rpc = True

        # Resolve final verb for frame `i`
        if explicit_verb is not None:
            verb_act = explicit_verb
            active_atk_guid = explicit_atk_guid
        elif unmapped_rpc:
            verb_act = V_NONE
            active_atk_guid = None
        else:
            verb_act = V_NONE
            active_atk_guid = None
            if held_attack_guid is not None:
                age = i - held_attack_start_i
                if held_attack_guid in slot_guids and age <= max_attack_hold_frames and (p_in_atk or age <= 15 or spd >= 0.5):
                    sidx = slot_guids.index(held_attack_guid)
                    verb_act = ATTACK_SLOT_OFFSET + sidx
                    active_atk_guid = held_attack_guid
                else:
                    held_attack_guid = None

        # Resolve final movement for frame `i`
        if (not fresh_dw_rpc) and held_move_dir != 0:
            if spd < 0.25:
                still_frames += 1
                if still_frames >= 3:
                    held_move_dir = 0
                    still_frames = 0
            else:
                still_frames = 0

        if held_move_dir != 0:
            move_act = held_move_dir
        elif is_move_causal_verb(verb_act) and spd >= 0.75:
            move_act = vec_to_move_dir(vx, vz, min_norm=0.75)
        else:
            move_act = 0

        # Legality & causal validity masks (guarantee 100% mask[target] == 1 on valid steps!)
        if unmapped_rpc:
            unmapped_rpc_frames += 1
        verb_valid = (not unmapped_rpc) and (int(vmask[verb_act]) > 0)
        move_causal = is_move_causal_verb(verb_act)
        move_valid = (int(mmask[move_act]) > 0) and move_causal and (not p_busy) and (not p_in_atk)

        # Compute key-moment flags from client-visible mob/player kinematics
        key_flag = KEY_NONE
        living_mobs = [m for m in (f.get("mobs") or []) if not m.get("dead")]
        near_mobs = []
        any_attacking_near = False
        any_sidestep = False
        any_recent_atk_other = False
        mvx, mvz = move_dir_to_vec(move_act) if move_act > 0 else (vx, vz)

        for m in living_mobs:
            mid = str(m.get("id") or "")
            mdx = float(m.get("x", px)) - px
            mdz = float(m.get("z", pz)) - pz
            md = math.hypot(mdx, mdz)
            sp = detect_species_id(str(m.get("prefab") or ""), m, float(p.get("san", 200.0)))
            uanim = map_unified_anim(str(m.get("anim") or ""), sp, m)
            in_mob_atk = uanim in (ANIM_WINDUP, ANIM_ATTACK_ACTIVE)
            if in_mob_atk:
                last_mob_atk_sim_t[mid] = sim_t
            if md <= 10.5:
                near_mobs.append((mid, md, in_mob_atk))
            if md <= 6.5 and in_mob_atk:
                any_attacking_near = True
                if move_act != 0:
                    ang = escape_angle_deg(mvx, mvz, mdx, mdz)
                    if not math.isnan(ang) and 45.0 <= ang <= 135.0:
                        any_sidestep = True
            if md <= 10.5 and (sim_t - last_mob_atk_sim_t.get(mid, -999.0)) <= 1.6:
                any_recent_atk_other = True

        if any_sidestep and move_valid:
            key_flag |= KEY_SIDESTEP
        elif any_attacking_near and move_act != 0 and move_valid:
            key_flag |= KEY_DODGE

        if len(near_mobs) >= 2 and (any_attacking_near or any_recent_atk_other) and verb_act == V_NONE and move_act != 0 and move_valid:
            key_flag |= KEY_SYNC_HOLD

        if verb_valid and verb_act in CRITICAL_UTILITY_VERBS:
            key_flag |= KEY_UTILITY_LIGHT

        is_atk_verb = ATTACK_SLOT_OFFSET <= verb_act < LOOT_SLOT_OFFSET
        if verb_valid and is_atk_verb and (
            fresh_atk_rpc
            or prev_verb_act < ATTACK_SLOT_OFFSET
            or prev_verb_act >= LOOT_SLOT_OFFSET
            or (active_atk_guid is not None and active_atk_guid != prev_attack_guid)
        ):
            key_flag |= KEY_ATTACK_START

        # Step weight = max multiplier across active key flags (default 1.0).
        # `#534`/`#536`: Strictly cap `V_NONE` passive steps at `<= 1.0` (only active sidesteps/dodges,
        # attack starts, and rare utility verbs get boosted!) so `V_NONE` never outweighs combat actions.
        w = 1.0
        for bit, mult in kw.items():
            if key_flag & bit:
                w = max(w, float(mult))
        if verb_act == V_NONE and not (key_flag & (KEY_SIDESTEP | KEY_DODGE)):
            w = min(w, 1.0)

        # Track last active frame (living mobs, valid non-NONE verb, or active ground light/loot recovery)
        has_ground_light = any(
            any(tok in str(hz.get("prefab") or "").lower() for tok in ("lantern", "torch"))
            for hz in (f.get("hazards") or [])
        )
        if living_mobs or (verb_valid and verb_act != V_NONE) or has_ground_light:
            last_active_idx = i

        obs_list.append(obs)
        mm_list.append(mmask)
        vm_list.append(vmask)
        m_act_list.append(int(move_act))
        v_act_list.append(int(verb_act))
        m_val_list.append(bool(move_valid))
        v_val_list.append(bool(verb_valid))
        key_flags_list.append(int(key_flag))
        weight_list.append(float(w))

        prev_verb_act = verb_act
        if is_atk_verb:
            prev_attack_guid = active_atk_guid
        elif verb_act == V_NONE:
            prev_attack_guid = None

    # Optional trim of empty post-combat idle tail (keep `post_combat_grace_frames` buffer)
    if trim_post_combat_idle:
        end_idx = min(len(obs_list), last_active_idx + 1 + max(0, int(post_combat_grace_frames)))
    else:
        end_idx = len(obs_list)
    trimmed_tail = len(obs_list) - end_idx

    obs_arr = np.stack(obs_list[:end_idx], axis=0).astype(np.float32, copy=False)
    mm_arr = np.stack(mm_list[:end_idx], axis=0).astype(np.uint8, copy=False)
    vm_arr = np.stack(vm_list[:end_idx], axis=0).astype(np.uint8, copy=False)
    m_act_arr = np.asarray(m_act_list[:end_idx], dtype=np.int64)
    v_act_arr = np.asarray(v_act_list[:end_idx], dtype=np.int64)
    m_val_arr = np.asarray(m_val_list[:end_idx], dtype=bool)
    v_val_arr = np.asarray(v_val_list[:end_idx], dtype=bool)
    kflags_arr = np.asarray(key_flags_list[:end_idx], dtype=np.uint8)
    is_key_arr = kflags_arr > 0
    w_arr = np.asarray(weight_list[:end_idx], dtype=np.float32)
    prev_dones = np.zeros((end_idx,), dtype=np.float32)
    if end_idx > 0:
        prev_dones[0] = 1.0

    # Strict post-condition: every valid action MUST be legal under its mask!
    move_legal_ok = bool(np.all(mm_arr[np.arange(end_idx)[m_val_arr], m_act_arr[m_val_arr]] > 0)) if m_val_arr.any() else True
    verb_legal_ok = bool(np.all(vm_arr[np.arange(end_idx)[v_val_arr], v_act_arr[v_val_arr]] > 0)) if v_val_arr.any() else True
    assert move_legal_ok and verb_legal_ok, f"Illegal projected action leaked into valid mask on {meta.run_id}"

    verb_hist = Counter(VERB_NAMES[int(v)] for v, ok in zip(v_act_arr, v_val_arr) if ok)
    stats = {
        "run_id": meta.run_id,
        "scenario": meta.scenario,
        "weapon": meta.weapon,
        "raw_frames": raw_len,
        "trimmed_pre_hammer": start_idx,
        "trimmed_post_idle": trimmed_tail,
        "kept_frames": end_idx,
        "obs_dim": int(obs_arr.shape[1]),
        "obs_nans": obs_nan_count,
        "goal_modes_normalized": goal_modes_normalized,
        "move_valid_steps": int(m_val_arr.sum()),
        "verb_valid_steps": int(v_val_arr.sum()),
        "key_moment_steps": int(is_key_arr.sum()),
        "key_sidestep_steps": int(((kflags_arr & KEY_SIDESTEP) > 0).sum()),
        "key_dodge_steps": int(((kflags_arr & KEY_DODGE) > 0).sum()),
        "key_sync_hold_steps": int(((kflags_arr & KEY_SYNC_HOLD) > 0).sum()),
        "key_utility_light_steps": int(((kflags_arr & KEY_UTILITY_LIGHT) > 0).sum()),
        "key_attack_start_steps": int(((kflags_arr & KEY_ATTACK_START) > 0).sum()),
        "dw_rpcs": dw_rpc_total,
        "atk_rpcs": atk_rpc_total,
        "atk_rpcs_explicit_target": atk_rpc_explicit_target,
        "atk_rpcs_legal": atk_rpc_legal,
        "unmapped_rpc_frames": unmapped_rpc_frames,
        "verb_counts": dict(verb_hist),
    }

    return HumanDemoEpisode(
        meta=meta,
        obs=obs_arr,
        move_mask=mm_arr,
        verb_mask=vm_arr,
        move_actions=m_act_arr,
        verb_actions=v_act_arr,
        move_valid=m_val_arr,
        verb_valid=v_val_arr,
        is_key_moment=is_key_arr,
        key_flags=kflags_arr,
        step_weight=w_arr,
        prev_dones=prev_dones,
        stats=stats,
    )


def load_human_demo_episode(
    meta: HumanDemoMeta,
    *,
    tracker_factory: Callable[[], Any] = CombatFrameObsTracker,
    normalize_goal_mode: bool = True,
    trim_pre_combat_hammer: bool = True,
    trim_post_combat_idle: bool = True,
    post_combat_grace_frames: int = 15,
    key_weights: Optional[dict[int, float]] = None,
) -> HumanDemoEpisode:
    """Read one `.jsonl` trace from disk and project it into a `HumanDemoEpisode`."""
    frames: list[dict[str, Any]] = []
    with meta.demo_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                frames.append(json.loads(line))
    return project_human_frames(
        frames,
        meta,
        tracker_factory=tracker_factory,
        normalize_goal_mode=normalize_goal_mode,
        trim_pre_combat_hammer=trim_pre_combat_hammer,
        trim_post_combat_idle=trim_post_combat_idle,
        post_combat_grace_frames=post_combat_grace_frames,
        key_weights=key_weights,
    )


def load_human_demo_dataset(
    root_dir: Path | str = DEFAULT_HUMAN_DEMOS_DIR,
    *,
    verdicts: Optional[Sequence[str]] = ("keep",),
    include_run_ids: Sequence[str] = (),
    scenarios: Optional[Sequence[str]] = None,
    weapons: Optional[Sequence[str]] = None,
    shard: str = "all",
    tracker_factory: Callable[[], Any] = CombatFrameObsTracker,
    normalize_goal_mode: bool = True,
    trim_pre_combat_hammer: bool = True,
    trim_post_combat_idle: bool = True,
    post_combat_grace_frames: int = 15,
    key_weights: Optional[dict[int, float]] = None,
) -> list[HumanDemoEpisode]:
    """Discover and load all selected human combat demos from `root_dir`."""
    metas = discover_human_demos(
        root_dir,
        verdicts=verdicts,
        include_run_ids=include_run_ids,
        scenarios=scenarios,
        weapons=weapons,
        shard=shard,
    )
    return [
        load_human_demo_episode(
            m,
            tracker_factory=tracker_factory,
            normalize_goal_mode=normalize_goal_mode,
            trim_pre_combat_hammer=trim_pre_combat_hammer,
            trim_post_combat_idle=trim_post_combat_idle,
            post_combat_grace_frames=post_combat_grace_frames,
            key_weights=key_weights,
        )
        for m in metas
    ]


def summarize_human_dataset(episodes: Sequence[HumanDemoEpisode]) -> dict[str, Any]:
    """Compute aggregate dataset metrics for logging and readiness verification."""
    verb_totals: Counter[str] = Counter()
    move_totals: Counter[int] = Counter()
    scenarios: Counter[str] = Counter()
    weapons: Counter[str] = Counter()
    for ep in episodes:
        scenarios[ep.meta.scenario] += 1
        weapons[ep.meta.weapon] += 1
        verb_totals.update(ep.stats.get("verb_counts", {}))
        for m, ok in zip(ep.move_actions, ep.move_valid):
            if ok:
                move_totals[int(m)] += 1

    raw_frames = sum(int(ep.stats.get("raw_frames", ep.num_steps)) for ep in episodes)
    kept_frames = sum(ep.num_steps for ep in episodes)
    move_valid = sum(int(ep.move_valid.sum()) for ep in episodes)
    verb_valid = sum(int(ep.verb_valid.sum()) for ep in episodes)
    key_steps = sum(int(ep.is_key_moment.sum()) for ep in episodes)
    atk_rpcs = sum(int(ep.stats.get("atk_rpcs", 0)) for ep in episodes)
    atk_legal = sum(int(ep.stats.get("atk_rpcs_legal", 0)) for ep in episodes)
    atk_explicit = sum(int(ep.stats.get("atk_rpcs_explicit_target", 0)) for ep in episodes)

    return {
        "num_episodes": len(episodes),
        "obs_dim": episodes[0].obs_dim if episodes else 0,
        "raw_frames": raw_frames,
        "kept_frames": kept_frames,
        "trimmed_pre_hammer": sum(int(ep.stats.get("trimmed_pre_hammer", 0)) for ep in episodes),
        "trimmed_post_idle": sum(int(ep.stats.get("trimmed_post_idle", 0)) for ep in episodes),
        "obs_nans": sum(int(ep.stats.get("obs_nans", 0)) for ep in episodes),
        "goal_modes_normalized": sum(int(ep.stats.get("goal_modes_normalized", 0)) for ep in episodes),
        "move_valid_steps": move_valid,
        "verb_valid_steps": verb_valid,
        "move_valid_frac": move_valid / max(1, kept_frames),
        "verb_valid_frac": verb_valid / max(1, kept_frames),
        "key_moment_steps": key_steps,
        "key_moment_frac": key_steps / max(1, kept_frames),
        "key_breakdown": {
            "sidestep": sum(int(ep.stats.get("key_sidestep_steps", 0)) for ep in episodes),
            "dodge": sum(int(ep.stats.get("key_dodge_steps", 0)) for ep in episodes),
            "sync_hold": sum(int(ep.stats.get("key_sync_hold_steps", 0)) for ep in episodes),
            "utility_light": sum(int(ep.stats.get("key_utility_light_steps", 0)) for ep in episodes),
            "attack_start": sum(int(ep.stats.get("key_attack_start_steps", 0)) for ep in episodes),
        },
        "atk_rpcs": atk_rpcs,
        "atk_rpcs_explicit_target": atk_explicit,
        "atk_rpcs_legal": atk_legal,
        "unmapped_rpc_frames": sum(int(ep.stats.get("unmapped_rpc_frames", 0)) for ep in episodes),
        "distinct_move_actions": len(move_totals),
        "distinct_verbs": len(verb_totals),
        "move_counts": dict(sorted(move_totals.items())),
        "verb_counts": dict(verb_totals.most_common()),
        "scenarios": dict(scenarios),
        "weapons": dict(weapons),
    }


# ---------------------------------------------------------------------------
# Lightweight Recurrent Batcher & Auxiliary BC/KL Loss Helper
# ---------------------------------------------------------------------------


@dataclass
class HumanDemoBatch:
    """Recurrent `[T, B, ...]` minibatch ready for `model.forward_sequence`."""

    obs: torch.Tensor            # [T, B, obs_dim] float32
    prev_dones: torch.Tensor     # [T, B] float32
    move_mask: torch.Tensor      # [T, B, 17] uint8
    verb_mask: torch.Tensor      # [T, B, 44] uint8
    move_actions: torch.Tensor   # [T, B] int64
    verb_actions: torch.Tensor   # [T, B] int64
    move_valid: torch.Tensor     # [T, B] bool
    verb_valid: torch.Tensor     # [T, B] bool
    step_weight: torch.Tensor    # [T, B] float32
    is_key_moment: torch.Tensor  # [T, B] bool


class HumanDemoBatcher:
    """Lightweight episode-balanced recurrent BPTT chunk sampler for `10-15%` auxiliary BC/KL.

    Supports both uniform-across-episodes sampling (preventing 3-minute Worm/Clockwork runs from
    drowning out 15-second Werepig/Spider/Tallbird fights) and key-moment-anchored windows.
    """

    def __init__(
        self,
        episodes: Sequence[HumanDemoEpisode],
        *,
        seq_len: int = 32,
        batch_size: int = 16,
        device: torch.device | str = "cpu",
        balance_episodes: bool = True,
        key_window_prob: float = 0.50,
        seed: int = 0,
    ) -> None:
        if not episodes:
            raise ValueError("HumanDemoBatcher requires at least 1 HumanDemoEpisode")
        self.episodes: list[HumanDemoEpisode] = list(episodes)
        obs_dims = {ep.obs_dim for ep in self.episodes}
        if len(obs_dims) != 1:
            raise ValueError(f"Mismatched obs_dim across human demos: {sorted(obs_dims)}")
        self.obs_dim: int = next(iter(obs_dims))
        self.seq_len = int(seq_len)
        self.batch_size = int(batch_size)
        self.device = torch.device(device)
        self.key_window_prob = float(max(0.0, min(1.0, key_window_prob)))
        self.rng = np.random.default_rng(int(seed))

        if balance_episodes:
            self._ep_probs = np.full((len(self.episodes),), 1.0 / len(self.episodes), dtype=np.float64)
        else:
            lens = np.asarray([max(1, ep.num_steps) for ep in self.episodes], dtype=np.float64)
            self._ep_probs = lens / lens.sum()

        # Precompute key-moment indices per episode for O(1) anchored sampling
        self._key_indices: list[np.ndarray] = [
            np.flatnonzero(ep.is_key_moment) for ep in self.episodes
        ]

    @property
    def total_steps(self) -> int:
        return sum(ep.num_steps for ep in self.episodes)

    def sample(
        self,
        batch_size: Optional[int] = None,
        seq_len: Optional[int] = None,
        device: Optional[torch.device | str] = None,
    ) -> HumanDemoBatch:
        """Sample a `[T, B, ...]` BPTT batch on the target device."""
        B = int(batch_size) if batch_size is not None else self.batch_size
        T = int(seq_len) if seq_len is not None else self.seq_len
        dev = torch.device(device) if device is not None else self.device

        obs_np = np.zeros((T, B, self.obs_dim), dtype=np.float32)
        dones_np = np.zeros((T, B), dtype=np.float32)
        mm_np = np.ones((T, B, MOVE_ACTIONS), dtype=np.uint8)
        vm_np = np.zeros((T, B, VERB_ACTIONS), dtype=np.uint8)
        vm_np[:, :, V_NONE] = 1
        m_act_np = np.zeros((T, B), dtype=np.int64)
        v_act_np = np.zeros((T, B), dtype=np.int64)
        m_val_np = np.zeros((T, B), dtype=bool)
        v_val_np = np.zeros((T, B), dtype=bool)
        w_np = np.ones((T, B), dtype=np.float32)
        key_np = np.zeros((T, B), dtype=bool)

        ep_choices = self.rng.choice(len(self.episodes), size=B, replace=True, p=self._ep_probs)
        for b, ep_idx in enumerate(ep_choices):
            ep = self.episodes[int(ep_idx)]
            n = ep.num_steps
            if n <= T:
                start = 0
                take = n
            else:
                max_start = n - T
                k_idxs = self._key_indices[int(ep_idx)]
                if len(k_idxs) > 0 and float(self.rng.random()) < self.key_window_prob:
                    anchor = int(k_idxs[int(self.rng.integers(0, len(k_idxs)))])
                    # Place key moment randomly inside the second half of the GRU warm-up window
                    lo = max(0, anchor - T + 1)
                    hi = min(max_start, anchor)
                    start = int(self.rng.integers(lo, hi + 1)) if hi >= lo else min(max_start, max(0, anchor))
                else:
                    start = int(self.rng.integers(0, max_start + 1))
                take = T

            sl = slice(start, start + take)
            obs_np[:take, b] = ep.obs[sl]
            dones_np[:take, b] = ep.prev_dones[sl]
            # Treat every sampled chunk start as fresh hidden state reset (`init_h = 0`)
            dones_np[0, b] = 1.0
            mm_np[:take, b] = ep.move_mask[sl]
            vm_np[:take, b] = ep.verb_mask[sl]
            m_act_np[:take, b] = ep.move_actions[sl]
            v_act_np[:take, b] = ep.verb_actions[sl]
            m_val_np[:take, b] = ep.move_valid[sl]
            v_val_np[:take, b] = ep.verb_valid[sl]
            w_np[:take, b] = ep.step_weight[sl]
            key_np[:take, b] = ep.is_key_moment[sl]
            if take < T:
                dones_np[take:, b] = 1.0

        non_blocking = dev.type == "cuda"
        return HumanDemoBatch(
            obs=torch.from_numpy(obs_np).to(dev, non_blocking=non_blocking),
            prev_dones=torch.from_numpy(dones_np).to(dev, non_blocking=non_blocking),
            move_mask=torch.from_numpy(mm_np).to(dev, non_blocking=non_blocking),
            verb_mask=torch.from_numpy(vm_np).to(dev, non_blocking=non_blocking),
            move_actions=torch.from_numpy(m_act_np).to(dev, non_blocking=non_blocking),
            verb_actions=torch.from_numpy(v_act_np).to(dev, non_blocking=non_blocking),
            move_valid=torch.from_numpy(m_val_np).to(dev, non_blocking=non_blocking),
            verb_valid=torch.from_numpy(v_val_np).to(dev, non_blocking=non_blocking),
            step_weight=torch.from_numpy(w_np).to(dev, non_blocking=non_blocking),
            is_key_moment=torch.from_numpy(key_np).to(dev, non_blocking=non_blocking),
        )


def _masked_ce_per_step(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    *,
    label_smoothing: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Masked cross-entropy `[T, B]` + exact argmax match `[T, B]` over legal actions only."""
    m_logits = masked_logits(logits, mask)
    log_probs = F.log_softmax(m_logits, dim=-1)
    nll = -log_probs.gather(-1, targets.long().unsqueeze(-1)).squeeze(-1)

    if label_smoothing > 0.0:
        eps = float(max(0.0, min(0.25, label_smoothing)))
        legal = (mask > 0.5).to(dtype=log_probs.dtype) if mask.dtype != torch.bool else mask.to(dtype=log_probs.dtype)
        legal_cnt = legal.sum(dim=-1).clamp_min(1.0)
        # Smooth ONLY over legal actions so illegal `-1e9` logits never leak into loss!
        smooth_loss = -(log_probs.clamp(min=-30.0) * legal).sum(dim=-1) / legal_cnt
        ce = (1.0 - eps) * nll + eps * smooth_loss
    else:
        ce = nll

    pred = m_logits.argmax(dim=-1)
    correct = (pred == targets.long()).to(dtype=torch.float32)
    return ce, correct


def compute_human_bc_loss(
    model: torch.nn.Module,
    batch: HumanDemoBatch,
    *,
    move_coef: float = 1.0,
    verb_coef: float = 1.0,
    label_smoothing: float = 0.02,
    use_step_weights: bool = True,
    use_move_causal_mask: bool = True,
    ref_model: Optional[torch.nn.Module] = None,
    kl_coef: float = 0.0,
    use_bf16: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute masked auxiliary human BC (+ optional reference-KL) loss for PPO / distillation.

    Designed to be blended at `bc_coef ~ 0.10..0.15` into PPO or teacher-distillation updates:
    `loss = ppo_loss + bc_coef * human_bc_loss`. Works identically with `CombatActorCritic` and
    `CombatLuaStudent` (`forward_sequence(obs, prev_dones)`).
    """
    dev = batch.obs.device
    with make_autocast(dev, use_bf16):
        m_logits, v_logits, _, _ = model.forward_sequence(batch.obs, batch.prev_dones)

    m_ce, m_corr = _masked_ce_per_step(
        m_logits, batch.move_actions, batch.move_mask, label_smoothing=label_smoothing
    )
    v_ce, v_corr = _masked_ce_per_step(
        v_logits, batch.verb_actions, batch.verb_mask, label_smoothing=label_smoothing
    )

    base_w = batch.step_weight.float() if use_step_weights else torch.ones_like(batch.step_weight, dtype=torch.float32)
    m_valid = batch.move_valid.to(dtype=torch.float32)
    if use_move_causal_mask:
        m_valid = m_valid * compute_move_causal_mask(batch.obs, batch.verb_actions)
    v_valid = batch.verb_valid.to(dtype=torch.float32)

    m_w = base_w * m_valid
    v_w = base_w * v_valid
    m_denom = m_w.sum().clamp_min(1.0)
    v_denom = v_w.sum().clamp_min(1.0)

    move_loss = (m_ce * m_w).sum() / m_denom if float(m_valid.sum().item()) > 0.0 else m_logits.sum() * 0.0
    verb_loss = (v_ce * v_w).sum() / v_denom if float(v_valid.sum().item()) > 0.0 else v_logits.sum() * 0.0
    total_loss = float(move_coef) * move_loss + float(verb_coef) * verb_loss

    kl_val = 0.0
    if ref_model is not None and kl_coef > 0.0:
        with torch.no_grad(), make_autocast(dev, use_bf16):
            ref_m_logits, ref_v_logits, _, _ = ref_model.forward_sequence(batch.obs, batch.prev_dones)
        m_kl = forward_kl_masked(ref_m_logits, m_logits, batch.move_mask)
        v_kl = forward_kl_masked(ref_v_logits, v_logits, batch.verb_mask)
        m_kl_mean = (m_kl * m_w).sum() / m_denom if float(m_valid.sum().item()) > 0.0 else m_logits.sum() * 0.0
        v_kl_mean = (v_kl * v_w).sum() / v_denom if float(v_valid.sum().item()) > 0.0 else v_logits.sum() * 0.0
        kl_loss = float(move_coef) * m_kl_mean + float(verb_coef) * v_kl_mean
        total_loss = total_loss + float(kl_coef) * kl_loss
        kl_val = float(kl_loss.detach().item())

    with torch.no_grad():
        m_cnt = float(m_valid.sum().item())
        v_cnt = float(v_valid.sum().item())
        key_f = batch.is_key_moment.to(dtype=torch.float32)
        km_valid = m_valid * key_f
        kv_valid = v_valid * key_f
        km_cnt = float(km_valid.sum().item())
        kv_cnt = float(kv_valid.sum().item())
        total_n = float(batch.obs.shape[0] * batch.obs.shape[1])

        metrics = {
            "bc_loss": float(total_loss.detach().item()),
            "bc_move_loss": float(move_loss.detach().item()),
            "bc_verb_loss": float(verb_loss.detach().item()),
            "bc_kl_loss": kl_val,
            "bc_move_acc": float((m_corr * m_valid).sum().item() / max(1.0, m_cnt)),
            "bc_verb_acc": float((v_corr * v_valid).sum().item() / max(1.0, v_cnt)),
            "bc_key_move_acc": float((m_corr * km_valid).sum().item() / max(1.0, km_cnt)),
            "bc_key_verb_acc": float((v_corr * kv_valid).sum().item() / max(1.0, kv_cnt)),
            "move_valid_frac": m_cnt / max(1.0, total_n),
            "verb_valid_frac": v_cnt / max(1.0, total_n),
            "key_frac": float(key_f.sum().item()) / max(1.0, total_n),
        }

    return total_loss, metrics
