"""Loopback-only HTTP live RL policy server (`combat_v2`, `http://127.0.0.1:8769`).

Reuses the exact client-visible `CombatFrameObsTracker` (`sim/combat_train/dataset.py`)
and `CombatActorCritic` (`sim/combat_train/model.py`), strictly enforcing:
- Loopback-only bind (`127.0.0.1`)
- Host header validation (`127.0.0.1:<port>` or `localhost:<port>`)
- Browser `Origin` rejection (`403`)
- `obs_schema_hash` & `engine_fingerprint` lock on checkpoint load
- Monotonic `sim_t` / `< 1 s` out-of-order pipelined frame tolerance (without resetting GRU)
- Dual-pointer target resolution:
  - `20 <= verb < 36` -> exact `target_id = slot_guids[verb - 20]`
  - `36 <= verb < 44` -> exact `loot_target_id = loot_guids[verb - 36]`
- Structured encounter completion / handoff signaling (`handoff_ready`, `handoff_reason`)

Endpoints:
- `GET  /health` -> schema metadata, loaded checkpoint SHA-256, latency & verb stats
- `POST /reset`  -> clear `CombatFrameObsTracker` and GRU hidden state
- `POST /act`    -> consume live `combat_rl` JSON frame and return action + handoff decision
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from . import (
    ATTACK_SLOT_OFFSET,
    DEFAULT_SERVE_HOST,
    DEFAULT_SERVE_PORT,
    EXPECTED_ENGINE_FINGERPRINT,
    EXPECTED_OBS_SCHEMA_HASH,
    GOAL_CLEAR_HOSTILES,
    GOAL_DEFEND_ONLY,
    GOAL_ENGAGE_TARGET,
    GOAL_EVADE_AND_ESCAPE,
    GOAL_MODE_NAMES,
    LOOT_DROPPED_GEAR,
    LOOT_FEAT_DIM,
    LOOT_OFFSET,
    LOOT_SLOT_OFFSET,
    MOVE_ACTIONS,
    NUM_HAZARD_KINDS,
    NUM_LOOT_KINDS,
    NUM_SPECIES,
    NUM_UNIFIED_ANIMS,
    OBS_DIM,
    OBS_SCHEMA_VERSION,
    SELF_OFFSET,
    VERB_ACTIONS,
    VERB_NAMES,
)
from .dataset import CombatFrameObsResult, CombatFrameObsTracker
from .model import (
    CUDAGraphInferenceRunner,
    CombatActorCritic,
    configure_torch_fast,
    load_checkpoint,
    make_autocast,
)

MAX_BODY_BYTES = 512 * 1024


def move_dir_to_vec(move_dir: int) -> tuple[float, float]:
    """Convert discrete `move_17` (`0=STOP`, `1..=16=compass`) to full-precision `(dx, dz)` unit vector."""
    if move_dir <= 0 or move_dir >= MOVE_ACTIONS:
        return 0.0, 0.0
    ang = (move_dir - 1) * (math.tau / 16.0)
    return math.cos(ang), math.sin(ang)


class CombatLivePolicyEngine:
    """Thread-safe stateful `combat_v2` policy engine for 10 Hz live DST client frames."""

    def __init__(
        self,
        model: CombatActorCritic,
        *,
        ckpt_path: Optional[Path | str] = None,
        metadata: Optional[dict[str, Any]] = None,
        device: torch.device | str = "cpu",
        deterministic: bool = True,
        handoff_clear_frames: Optional[int] = None,
        handoff_clear_secs: Optional[float] = None,
    ) -> None:
        self.device = self._resolve_device(str(device))
        self.use_bf16 = configure_torch_fast(self.device)
        self.model = model.to(self.device)
        self.model.eval()
        self.ckpt_path = str(ckpt_path) if ckpt_path is not None else "<in-memory>"
        self.ckpt_resolved = str(Path(ckpt_path).resolve()) if ckpt_path is not None else None
        self.ckpt_sha256: Optional[str] = None
        if ckpt_path is not None and Path(ckpt_path).is_file():
            self.ckpt_sha256 = hashlib.sha256(Path(ckpt_path).read_bytes()).hexdigest()
        self.metadata = dict(metadata or {})
        self.deterministic = bool(deterministic)
        if handoff_clear_secs is not None:
            self.handoff_clear_secs = max(0.0, float(handoff_clear_secs))
            self.handoff_clear_frames = (
                max(1, int(handoff_clear_frames))
                if handoff_clear_frames is not None
                else max(2, int(round(self.handoff_clear_secs * 10.0)) + 1)
            )
        elif handoff_clear_frames is not None:
            self.handoff_clear_frames = max(1, int(handoff_clear_frames))
            self.handoff_clear_secs = max(0.0, (self.handoff_clear_frames - 1) * 0.1)
        else:
            # P1-B: True >= 0.4s continuous clearance matching Lua `(t - clear_since) >= 0.4`
            self.handoff_clear_secs = 0.4
            self.handoff_clear_frames = 5
        self._cuda_runner: Optional[CUDAGraphInferenceRunner] = (
            CUDAGraphInferenceRunner(
                self.model,
                batch_size=1,
                deterministic=self.deterministic,
                use_bf16=False,  # FP32+TF32 graph has zero extra cast ops on B=1 (~0.4ms on RTX 3070)
            )
            if self.device.type == "cuda"
            else None
        )

        self._lock = threading.Lock()
        self.tracker = CombatFrameObsTracker()
        self.hidden: Optional[torch.Tensor] = None
        self.episode_id: int = 0
        self.episode_steps: int = 0
        self.total_steps: int = 0
        self.last_session: Optional[str] = None
        self.last_combat_gen: Optional[str] = None
        self.last_combat_gen_num: Optional[int] = None
        self.last_seq: Optional[int] = None
        self.last_sim_t: Optional[float] = None
        self.start_sim_t: Optional[float] = None
        self.start_px: Optional[float] = None
        self.start_pz: Optional[float] = None
        self.last_px: float = 0.0
        self.last_pz: float = 0.0
        self.last_move: int = 0
        self.last_verb: int = 0
        self.last_target_id: Optional[str] = None
        self.last_loot_target_id: Optional[str] = None
        self.last_mode_id: int = GOAL_ENGAGE_TARGET
        self.last_latency_ms: float = 0.0
        self.clear_streak: int = 0
        self.clear_since_t: Optional[float] = None
        self.loot_hold_since_t: Optional[float] = None
        self.loot_hold_first_t: Optional[float] = None
        self.loot_hold_prev_inv_counts: Optional[dict[str, int]] = None
        self.loot_hold_prev_eq: tuple[Optional[str], Optional[str], Optional[str]] = (None, None, None)
        self.loot_hold_seen_dead_ids: set[str] = set()
        self.loot_hold_prev_kills: int = 0
        self.verb_counts: list[int] = [0] * VERB_ACTIONS

        self._reset_locked(bump_episode=False)

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: Path | str,
        *,
        device: str = "auto",
        deterministic: bool = True,
    ) -> "CombatLivePolicyEngine":
        dev = cls._resolve_device(device)
        model, meta = load_checkpoint(ckpt_path, device=dev)
        return cls(
            model,
            ckpt_path=ckpt_path,
            metadata=meta,
            device=dev,
            deterministic=deterministic,
        )

    @staticmethod
    def _resolve_device(device_str: str) -> torch.device:
        s = str(device_str).strip()
        if s == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            return torch.device("cpu")
        return torch.device(s)

    def _reset_locked(self, *, bump_episode: bool) -> None:
        self.tracker.reset()
        self.hidden = self.model.init_hidden(1, self.device)
        if bump_episode:
            self.episode_id += 1
        self.episode_steps = 0
        self.last_session = None
        self.last_combat_gen = None
        self.last_combat_gen_num = None
        self.last_seq = None
        self.last_sim_t = None
        self.start_sim_t = None
        self.start_px = None
        self.start_pz = None
        self.last_px = 0.0
        self.last_pz = 0.0
        self.last_move = 0
        self.last_verb = 0
        self.last_target_id = None
        self.last_loot_target_id = None
        self.last_mode_id = GOAL_ENGAGE_TARGET
        self.clear_streak = 0
        self.clear_since_t = None
        self.loot_hold_since_t = None
        self.loot_hold_first_t = None
        self.loot_hold_prev_inv_counts = None
        self.loot_hold_prev_eq = (None, None, None)
        self.loot_hold_seen_dead_ids = set()
        self.loot_hold_prev_kills = 0

    def reset(self) -> dict[str, Any]:
        with self._lock:
            self._reset_locked(bump_episode=True)
            return {"ok": True, "episode_id": self.episode_id}

    def health(self) -> dict[str, Any]:
        with self._lock:
            return {
                "ok": True,
                "obs_schema_version": OBS_SCHEMA_VERSION,
                "ckpt": self.ckpt_path,
                "ckpt_resolved": self.ckpt_resolved,
                "ckpt_sha256": self.ckpt_sha256,
                "arch": self.model.arch,
                "hidden_dim": self.model.hidden_dim,
                "device": str(self.device),
                "deterministic": self.deterministic,
                "obs_dim": OBS_DIM,
                "move_actions": MOVE_ACTIONS,
                "verb_actions": VERB_ACTIONS,
                "num_species": NUM_SPECIES,
                "num_hazard_kinds": NUM_HAZARD_KINDS,
                "num_loot_kinds": NUM_LOOT_KINDS,
                "num_unified_anims": NUM_UNIFIED_ANIMS,
                "obs_schema_hash": f"0x{EXPECTED_OBS_SCHEMA_HASH:016x}",
                "engine_fingerprint": f"0x{EXPECTED_ENGINE_FINGERPRINT:016x}",
                "episode_id": self.episode_id,
                "episode_steps": self.episode_steps,
                "total_steps": self.total_steps,
                "last_move": self.last_move,
                "last_verb": self.last_verb,
                "last_verb_name": VERB_NAMES[self.last_verb],
                "last_target_id": self.last_target_id,
                "last_loot_target_id": self.last_loot_target_id,
                "last_mode": GOAL_MODE_NAMES[self.last_mode_id].lower(),
                "last_latency_ms": round(self.last_latency_ms, 3),
                "verb_counts": {VERB_NAMES[i]: c for i, c in enumerate(self.verb_counts) if c > 0},
            }

    @staticmethod
    def _is_normal_monkey(m: dict[str, Any]) -> bool:
        return str(m.get("prefab") or "").lower() == "monkey" and not bool(m.get("nightmare", False))

    @staticmethod
    def _has_imminent_hazard(frame: dict[str, Any]) -> bool:
        """P0-1 / SIM_SEMANTICS_REV=6: Block premature cleared/escaped handoff while an imminent
        damaging fire, bishop blast/telegraph, projectile, ruinsnightmare horn, or falling debris threatens Wilson."""
        p = frame.get("p") or {}
        if bool(p.get("fire_dmg", False)):
            return True
        px = float(p.get("x", 0.0) or 0.0)
        pz = float(p.get("z", 0.0) or 0.0)
        for h in frame.get("hazards") or []:
            if not isinstance(h, dict):
                continue
            pr = str(h.get("prefab") or "").lower()
            if not pr:
                continue
            hx = float(h.get("x", 0.0) or 0.0)
            hz = float(h.get("z", 0.0) or 0.0)
            d = math.hypot(hx - px, hz - pz)
            raw_r = h.get("r")
            r = float(raw_r) if raw_r is not None else None
            if pr in (
                "spitter_spit",
                "spider_web_spit",
                "spider_web_spit_acidinfused",
                "spider_spitter_projectile",
                "monkeyprojectile",
            ):
                if d <= 8.0:
                    return True
            elif pr == "ruinsnightmare_horn_attack":
                if d <= 12.0:
                    return True
            elif pr in ("bishop_charge2_fx", "bishop_targeting_fx"):
                if d <= (r if r is not None else 2.5) + 1.0:
                    return True
            elif pr in ("warningshadow", "cavein_debris") or (
                pr == "cavein_boulder" and h.get("is_active_or_landed") is not False
            ):
                if d <= (r if r is not None else 2.0) + 1.0:
                    return True
            elif pr in ("houndfire", "fire"):
                if d < (r if r is not None else 3.0):
                    return True
        return False

    def _evaluate_handoff(
        self,
        frame: dict[str, Any],
        mode_id: int,
        obs: np.ndarray,
        sim_t: Optional[float] = None,
        res: Optional[CombatFrameObsResult] = None,
    ) -> tuple[bool, Optional[str], Optional[str]]:
        """Evaluate client-visible encounter completion / handoff state with flicker hysteresis.
        Returns `(handoff_ready, handoff_reason, handoff_outcome)` where `handoff_outcome` is one of
        `"death"`, `"timeout"`, `"escaped"`, `"cleared"`, `"cancelled"`, or `None`."""
        goal = frame.get("goal") or {}
        p = frame.get("p") or {}
        hp = float(p.get("hp", 150.0) if p.get("hp") is not None else 150.0)
        if hp <= 0.0:
            self.clear_streak = 0
            self.clear_since_t = None
            self.loot_hold_since_t = None
            self.loot_hold_first_t = None
            self.loot_hold_prev_inv_counts = None
            return True, "player_dead", "death"

        raw_budget = goal.get("time_budget_rem")
        if raw_budget is not None and float(raw_budget) <= 0.0:
            self.clear_streak = 0
            self.clear_since_t = None
            self.loot_hold_since_t = None
            self.loot_hold_first_t = None
            self.loot_hold_prev_inv_counts = None
            return True, "time_budget_expired", "timeout"

        # Never hand off while a slurper is latched (`self_state[51]` in combat_v2!) or an imminent damaging hazard threatens Wilson!
        slurper_on_head = obs[SELF_OFFSET + 51] > 0.5
        if slurper_on_head or self._has_imminent_hazard(frame):
            self.clear_streak = 0
            self.clear_since_t = None
            return False, None, None

        px = float(p.get("x", 0.0) or 0.0)
        pz = float(p.get("z", 0.0) or 0.0)
        raw_mobs = [
            m
            for m in (frame.get("mobs") or [])
            if isinstance(m, dict) and not bool(m.get("dead", False)) and str(m.get("prefab") or "").lower() != "minotaur"
        ]
        target_ids = {str(tid) for tid in (goal.get("target_ids") or []) if tid is not None}

        condition_clear = False
        reason = None
        outcome = None
        if mode_id == GOAL_ENGAGE_TARGET:
            if target_ids:
                targets_alive = any(str(m.get("id")) in target_ids for m in raw_mobs)
                immediate_threat = any(
                    (not self._is_normal_monkey(m))
                    and (bool(m.get("targeting", m.get("targeting_player", False))) or bool(m.get("hostile", False)))
                    and math.hypot(float(m.get("x", 0.0)) - px, float(m.get("z", 0.0)) - pz) <= 12.0
                    for m in raw_mobs
                )
                if (not targets_alive) and (not immediate_threat):
                    condition_clear = True
                    reason = "targets_cleared"
                    outcome = "cleared"
        elif mode_id == GOAL_CLEAR_HOSTILES:
            any_hostile = any(
                (not self._is_normal_monkey(m))
                and (bool(m.get("targeting", m.get("targeting_player", False))) or bool(m.get("hostile", False)))
                and math.hypot(float(m.get("x", 0.0)) - px, float(m.get("z", 0.0)) - pz) <= 28.0
                for m in raw_mobs
            )
            if not any_hostile:
                condition_clear = True
                reason = "hostiles_cleared"
                outcome = "cleared"
        elif mode_id == GOAL_DEFEND_ONLY:
            # P1-11: Unified 3-way DefendOnly clear predicate (lib.rs = serve.py = modmain.lua):
            # no awake non-ordinary-monkey targeting <= 22.0u and no awake hostile <= 14.0u.
            any_threat = any(
                (not bool(m.get("sleeping", False)))
                and (not self._is_normal_monkey(m))
                and (
                    (
                        bool(m.get("targeting", m.get("targeting_player", False)))
                        and math.hypot(float(m.get("x", 0.0)) - px, float(m.get("z", 0.0)) - pz) <= 22.0
                    )
                    or (
                        bool(m.get("hostile", False))
                        and math.hypot(float(m.get("x", 0.0)) - px, float(m.get("z", 0.0)) - pz) <= 14.0
                    )
                )
                for m in raw_mobs
            )
            if not any_threat:
                condition_clear = True
                reason = "threat_cleared"
                outcome = "cleared"
        elif mode_id == GOAL_EVADE_AND_ESCAPE:
            # SIM_SEMANTICS_REV=7 unified escape (matches lib.rs & modmain.lua 1:1):
            # !electrocuted && !frozen && !slurper && !imminent_hazard,
            # active >= 1.0s BEFORE accumulating continuous clearance,
            # escaped_proj >= 6.0 along (flee_dx, flee_dz) when has_flee_bearing,
            # no awake non-ordinary-monkey targeting <= 22.0u and no awake hostile <= 14.0u.
            elec_or_frozen = bool(p.get("electrocuted", False)) or bool(p.get("frozen", False))
            if sim_t is not None and self.start_sim_t is not None:
                elapsed_ok = (sim_t - self.start_sim_t) >= 1.0
            else:
                elapsed_ok = self.episode_steps >= 10
            has_bearing = bool(goal.get("has_flee_bearing", False))
            flee_dx = float(goal.get("flee_dx", 0.0) or 0.0)
            flee_dz = float(goal.get("flee_dz", 0.0) or 0.0)
            flee_mag = math.hypot(flee_dx, flee_dz)
            if not has_bearing and flee_mag > 1e-3:
                has_bearing = True
            if has_bearing and flee_mag > 1e-6:
                sx = self.start_px if self.start_px is not None else px
                sz = self.start_pz if self.start_pz is not None else pz
                escaped_proj = (px - sx) * (flee_dx / flee_mag) + (pz - sz) * (flee_dz / flee_mag)
                bearing_ok = escaped_proj >= 6.0
            else:
                bearing_ok = True
            if (not elec_or_frozen) and elapsed_ok and bearing_ok:
                any_pursuer = any(
                    (not bool(m.get("sleeping", False)))
                    and (not self._is_normal_monkey(m))
                    and (
                        (
                            bool(m.get("targeting", m.get("targeting_player", False)))
                            and math.hypot(float(m.get("x", 0.0)) - px, float(m.get("z", 0.0)) - pz) <= 22.0
                        )
                        or (
                            bool(m.get("hostile", False))
                            and math.hypot(float(m.get("x", 0.0)) - px, float(m.get("z", 0.0)) - pz) <= 14.0
                        )
                    )
                    for m in raw_mobs
                )
                if not any_pursuer:
                    condition_clear = True
                    reason = "escaped_pursuit"
                    outcome = "escaped"

        # combat_v2 (P1-4): hold handoff while reachable, visible urgent/wanted loot or dropped gear remains.
        # Non-restartable 6.0s latch (hard-capped at 15.0s total); only resets on confirmed inventory/equip
        # pickup or kill progress (NEVER on visibility/range flicker!), and handles sim_t == 0.0 cleanly.
        inv_raw = p.get("inv") if isinstance(p.get("inv"), dict) else {}
        cur_inv_counts: dict[str, int] = {}
        for item_r in inv_raw.get("items") or []:
            if isinstance(item_r, dict) and item_r.get("prefab"):
                pr_k = str(item_r["prefab"]).lower()
                cur_inv_counts[pr_k] = cur_inv_counts.get(pr_k, 0) + int(item_r.get("count", 1) or 1)
        cur_eq = (
            str(p.get("hands")).lower() if p.get("hands") else None,
            str(p.get("head")).lower() if p.get("head") else None,
            str(p.get("body")).lower() if p.get("body") else None,
        )
        # P1-1 (#289): Add equipped prefabs (+1) to inv.items BEFORE merging ownership-inclusive
        # summary counters (spear_cnt/axe_cnt/footballhat_cnt/etc.) so cane<->spear swaps stay
        # strictly count-invariant without double-counting equipped gear!
        for eq_pr in cur_eq:
            if eq_pr:
                cur_inv_counts[eq_pr] = cur_inv_counts.get(eq_pr, 0) + 1
        for ck, pref_k in (
            ("meat_cnt", "meat"), ("skin_cnt", "pigskin"), ("grass_cnt", "cutgrass"),
            ("twigs_cnt", "twigs"), ("log_cnt", "log"), ("flint_cnt", "flint"),
            ("rope_cnt", "rope"), ("bulb_cnt", "lightbulb"), ("torch_cnt", "torch"),
            ("footballhat_cnt", "footballhat"), ("armorwood_cnt", "armorwood"),
            ("hambat_cnt", "hambat"), ("spear_cnt", "spear"), ("axe_cnt", "axe"),
            ("pickaxe_cnt", "pickaxe"), ("hammer_cnt", "hammer"),
        ):
            if inv_raw.get(ck) is not None:
                cur_inv_counts[pref_k] = max(cur_inv_counts.get(pref_k, 0), int(inv_raw.get(ck) or 0))
        dead_ids_now = {
            str(m.get("id"))
            for m in (frame.get("mobs") or [])
            if isinstance(m, dict) and bool(m.get("dead", False)) and m.get("id") is not None
        }
        new_dead = dead_ids_now - self.loot_hold_seen_dead_ids
        self.loot_hold_seen_dead_ids |= dead_ids_now
        cur_kills = max(
            len(self.loot_hold_seen_dead_ids),
            int(frame.get("kills_count", 0) or 0),
        )
        confirmed_progress = False
        if self.loot_hold_prev_inv_counts is not None:
            if any(v > self.loot_hold_prev_inv_counts.get(k, 0) for k, v in cur_inv_counts.items()):
                confirmed_progress = True
            elif bool(new_dead) or cur_kills > self.loot_hold_prev_kills:
                confirmed_progress = True
        self.loot_hold_prev_inv_counts = cur_inv_counts
        self.loot_hold_prev_eq = cur_eq
        self.loot_hold_prev_kills = cur_kills

        can_see_by_id: dict[str, bool] = {}
        for lt in frame.get("loot") or []:
            if isinstance(lt, dict) and lt.get("id") is not None:
                can_see_by_id[str(lt["id"])] = bool(lt.get("can_see", lt.get("vis", True)))

        if condition_clear and mode_id != GOAL_EVADE_AND_ESCAPE and res is not None:
            lmode = str(goal.get("loot_mode") or "urgent_only").strip().lower()
            has_pending_loot = False
            for k, gid in enumerate(res.loot_guids):
                if gid is None:
                    continue
                if not can_see_by_id.get(gid, True):
                    continue
                lkind = res.loot_kinds[k]
                high_prio = (
                    (lkind == LOOT_DROPPED_GEAR)
                    or (lmode != "none" and res.loot_urgent[k])
                    or (lmode in ("wanted", "all_drops") and res.loot_wanted[k])
                )
                if not high_prio:
                    continue
                b = LOOT_OFFSET + k * LOOT_FEAT_DIM
                dist_u = float(obs[b + 4]) * 25.0
                can_pickup_now = obs[b + 7] > 0.5
                in_fire = obs[b + 10] > 0.5
                inv_free = obs[SELF_OFFSET + 66] > 0.0
                if (not in_fire) and (can_pickup_now or (dist_u <= 12.0 and inv_free)):
                    has_pending_loot = True
                    break
            if has_pending_loot:
                now_t = sim_t if sim_t is not None else float(self.episode_steps) * 0.1
                if self.loot_hold_first_t is None:
                    self.loot_hold_first_t = now_t
                first_t = self.loot_hold_first_t
                if self.loot_hold_since_t is None:
                    self.loot_hold_since_t = now_t
                elif confirmed_progress and (now_t - first_t) < 15.0:
                    self.loot_hold_since_t = now_t
                total_ok = (now_t - first_t) < 15.0
                if (now_t - self.loot_hold_since_t) < 6.0 and total_ok:
                    self.clear_streak = 0
                    self.clear_since_t = None
                    return False, None, None

        if condition_clear:
            self.clear_streak += 1
            if sim_t is not None:
                if self.clear_since_t is None:
                    self.clear_since_t = sim_t
                elapsed_clear = sim_t - self.clear_since_t
                ready = (elapsed_clear >= self.handoff_clear_secs - 1e-6) and (
                    self.clear_streak >= 2 or self.handoff_clear_secs <= 0.0
                )
            else:
                ready = self.clear_streak >= self.handoff_clear_frames
            if ready:
                return True, reason, outcome
        else:
            self.clear_streak = 0
            self.clear_since_t = None
        return False, None, None

    @torch.no_grad()
    def step(self, frame: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(frame, dict):
            raise ValueError("frame payload must be a JSON object")

        t0 = time.perf_counter()
        with self._lock:
            lc = str(frame.get("lc") or "in_game")
            if lc != "in_game":
                if self.episode_steps > 0 or self.last_session is not None:
                    self._reset_locked(bump_episode=True)
                lc_outcome = "death" if lc == "ghost" else "cancelled"
                return {
                    "ok": True,
                    "active": False,
                    "episode_id": self.episode_id,
                    "step": 0,
                    "move": 0,
                    "move_dx": 0.0,
                    "move_dz": 0.0,
                    "verb": 0,
                    "verb_name": VERB_NAMES[0],
                    "target_id": None,
                    "loot_target_id": None,
                    "mode": GOAL_MODE_NAMES[self.last_mode_id].lower(),
                    "handoff_ready": True,
                    "handoff_reason": f"lifecycle={lc}",
                    "handoff_outcome": lc_outcome,
                    "legal_verbs": [0],
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                }

            raw_sv = frame.get("schema_version")
            if raw_sv is None:
                raw_sv = frame.get("obs_schema_version")
            if raw_sv is not None and str(raw_sv) != OBS_SCHEMA_VERSION:
                raise ValueError(
                    f"Unsupported schema_version {raw_sv!r}; expected {OBS_SCHEMA_VERSION!r}"
                )

            sess = frame.get("session")
            sess_s = str(sess) if sess is not None else None
            raw_gen = frame.get("combat_gen")
            if raw_gen is None:
                raw_gen = frame.get("encounter_id")
            gen_s: Optional[str] = None
            gen_num: Optional[int] = None
            if raw_gen is not None and not isinstance(raw_gen, bool):
                if isinstance(raw_gen, int):
                    gen_num = raw_gen
                    gen_s = str(raw_gen)
                else:
                    s_cand = str(raw_gen).strip()
                    gen_s = s_cand
                    if s_cand.lstrip("-").isdigit():
                        gen_num = int(s_cand)
            raw_seq = frame.get("seq")
            seq_i = int(raw_seq) if raw_seq is not None and not isinstance(raw_seq, bool) else None
            sim_t_raw = frame.get("sim_t")
            sim_t = float(sim_t_raw) if sim_t_raw is not None else None

            def _stale_response() -> dict[str, Any]:
                # CX-P2 (#103): stale / out-of-order frames MUST NEVER mutate GRU hidden state or self.tracker!
                mdx, mdz = move_dir_to_vec(self.last_move)
                return {
                    "ok": True,
                    "active": False,
                    "stale": True,
                    "episode_id": self.episode_id,
                    "step": self.episode_steps,
                    "move": self.last_move,
                    "move_dx": mdx,
                    "move_dz": mdz,
                    "verb": 0,
                    "verb_name": VERB_NAMES[0],
                    "target_id": None,
                    "loot_target_id": None,
                    "mode": GOAL_MODE_NAMES[self.last_mode_id].lower(),
                    "handoff_ready": False,
                    "handoff_reason": None,
                    "handoff_outcome": None,
                    "legal_verbs": [0],
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                }

            need_reset = False
            if sess_s is not None and self.last_session is not None and sess_s != self.last_session:
                need_reset = True
            elif gen_num is not None and self.last_combat_gen_num is not None:
                if gen_num < self.last_combat_gen_num:
                    # Monotonic combat_gen guard: drop delayed lower generation without resetting GRU!
                    return _stale_response()
                if gen_num > self.last_combat_gen_num:
                    need_reset = True
            elif gen_s is not None and (
                (self.last_combat_gen is not None and gen_s != self.last_combat_gen)
                or (self.last_combat_gen is None and self.episode_steps > 0)
            ):
                need_reset = True
            elif sim_t is not None and self.last_sim_t is not None and sim_t < self.last_sim_t - 1.0:
                need_reset = True

            if not need_reset:
                if seq_i is not None and self.last_seq is not None and seq_i <= self.last_seq:
                    # Reject duplicate (`==`) or out-of-order (`<`) seq without mutating GRU or tracker
                    return _stale_response()
                if sim_t is not None and self.last_sim_t is not None and sim_t < self.last_sim_t - 1e-4:
                    # Drop minor (< 1 s) out-of-order pipelined frame without mutating GRU or tracker
                    return _stale_response()
            else:
                self._reset_locked(bump_episode=True)

            # Register RPCs emitted before this snapshot so inventory deltas confirm immediately
            t_cur = sim_t if sim_t is not None else 0.0
            p_raw = frame.get("p") or {}
            inv_raw = p_raw.get("inv") if isinstance(p_raw.get("inv"), dict) else {}
            torch_skill = bool(inv_raw.get("torch_skill", p_raw.get("has_torch_toss", True)))
            self.tracker.observe_rpcs(
                frame.get("rpcs") or [],
                t_cur,
                self.last_px,
                self.last_pz,
                torch_skill=torch_skill,
            )

            res = self.tracker.extract_frame(frame)
            if not np.all(np.isfinite(res.obs)):
                raise ValueError("Non-finite observation produced from live combat frame")

            if self.start_sim_t is None and sim_t is not None:
                self.start_sim_t = sim_t
            if self.start_px is None:
                self.start_px = res.px
                self.start_pz = res.pz
            handoff_ready, handoff_reason, handoff_outcome = self._evaluate_handoff(
                frame, res.mode_id, res.obs, sim_t, res=res
            )

            obs_t = torch.from_numpy(res.obs).unsqueeze(0).to(self.device)
            mm_t = torch.from_numpy(res.move_mask).unsqueeze(0).to(self.device)
            vm_t = torch.from_numpy(res.verb_mask).unsqueeze(0).to(self.device)

            if self._cuda_runner is not None:
                m_act, v_act, next_h, _, _ = self._cuda_runner.step(obs_t, mm_t, vm_t, self.hidden)
            else:
                with make_autocast(self.device, self.use_bf16):
                    m_act, v_act, next_h, _, _ = self.model.act_inference(
                        obs_t, mm_t, vm_t, self.hidden, deterministic=self.deterministic
                    )
            self.hidden = next_h

            move = int(m_act.item())
            verb = int(v_act.item())
            if handoff_reason == "player_dead":
                move, verb = 0, 0
            move_dx, move_dz = move_dir_to_vec(move)
            target_id: Optional[str] = None
            loot_target_id: Optional[str] = None
            if ATTACK_SLOT_OFFSET <= verb < LOOT_SLOT_OFFSET:
                slot_k = verb - ATTACK_SLOT_OFFSET
                if 0 <= slot_k < len(res.slot_guids):
                    target_id = res.slot_guids[slot_k]
            elif verb >= LOOT_SLOT_OFFSET:
                loot_k = verb - LOOT_SLOT_OFFSET
                if 0 <= loot_k < len(res.loot_guids):
                    loot_target_id = res.loot_guids[loot_k]

            self.last_session = sess_s
            self.last_combat_gen = gen_s
            self.last_combat_gen_num = gen_num
            self.last_seq = seq_i
            self.last_sim_t = sim_t
            self.last_px = res.px
            self.last_pz = res.pz
            self.last_move = move
            self.last_verb = verb
            self.last_target_id = target_id
            self.last_loot_target_id = loot_target_id
            self.last_mode_id = res.mode_id
            self.episode_steps += 1
            self.total_steps += 1
            self.verb_counts[verb] += 1
            lat_ms = (time.perf_counter() - t0) * 1000.0
            self.last_latency_ms = lat_ms

            legal_verbs = [int(i) for i in range(VERB_ACTIONS) if res.verb_mask[i] != 0]
            return {
                "ok": True,
                "active": handoff_reason != "player_dead",
                "episode_id": self.episode_id,
                "step": self.episode_steps,
                "move": move,
                "move_dx": move_dx,
                "move_dz": move_dz,
                "verb": verb,
                "verb_name": VERB_NAMES[verb],
                "target_id": target_id,
                "loot_target_id": loot_target_id,
                "mode": GOAL_MODE_NAMES[res.mode_id].lower(),
                "handoff_ready": handoff_ready,
                "handoff_reason": handoff_reason,
                "handoff_outcome": handoff_outcome,
                "legal_verbs": legal_verbs,
                "latency_ms": round(lat_ms, 3),
            }


def create_combat_http_server(
    engine: CombatLivePolicyEngine,
    *,
    host: str = DEFAULT_SERVE_HOST,
    port: int = DEFAULT_SERVE_PORT,
) -> ThreadingHTTPServer:
    if host != "127.0.0.1":
        raise ValueError(f"Combat policy server must bind strictly to 127.0.0.1, got {host!r}")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 30.0

        def setup(self) -> None:
            super().setup()
            try:
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _allowed_host(self) -> bool:
            if self.headers.get("Origin"):
                return False
            actual_port = self.server.server_address[1]
            hdr = (self.headers.get("Host") or "").strip().lower()
            return hdr in (f"127.0.0.1:{actual_port}", f"localhost:{actual_port}")

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            req_conn = (self.headers.get("Connection") or "").strip().lower()
            want_close = (
                code >= 400
                or req_conn == "close"
                or (self.request_version == "HTTP/1.0" and req_conn != "keep-alive")
            )
            self.close_connection = want_close
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close" if want_close else "keep-alive")
            if not want_close:
                self.send_header("Keep-Alive", "timeout=30, max=1000")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if not self._allowed_host():
                self._send_json(403, {"error": "Only local, non-browser clients are allowed."})
                return
            if self.path == "/health":
                self._send_json(200, engine.health())
                return
            self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            if not self._allowed_host():
                self._send_json(403, {"error": "Only local, non-browser clients are allowed."})
                return
            try:
                length = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                self._send_json(400, {"error": "Invalid Content-Length"})
                return
            if length < 0 or length > MAX_BODY_BYTES:
                self._send_json(413, {"error": f"Payload exceeds {MAX_BODY_BYTES} bytes"})
                return
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8")) if raw.strip() else {}
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                return

            if self.path == "/reset":
                self._send_json(200, engine.reset())
                return
            if self.path == "/act":
                try:
                    resp = engine.step(body)
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                self._send_json(200, resp)
                return
            self._send_json(404, {"error": "Not found"})

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="Loopback live RL combat policy server (`combat_v2`, 127.0.0.1:8769)")
    parser.add_argument("--ckpt", type=Path, default=None, help="Path to trained CombatActorCritic checkpoint (.pt)")
    parser.add_argument("--random-init", action="store_true", help="Serve an untrained random-init model (smoke test only)")
    parser.add_argument("--port", type=int, default=DEFAULT_SERVE_PORT, help="Loopback TCP port (default 8769)")
    parser.add_argument("--device", type=str, default="auto", help="Inference device: auto, cpu, cuda (default auto)")
    parser.add_argument("--stochastic", action="store_true", help="Sample from masked policy distribution instead of argmax")
    args = parser.parse_args()

    if args.ckpt is not None:
        engine = CombatLivePolicyEngine.from_checkpoint(
            args.ckpt,
            device=args.device,
            deterministic=not args.stochastic,
        )
    elif args.random_init:
        dev = CombatLivePolicyEngine._resolve_device(args.device)
        engine = CombatLivePolicyEngine(
            CombatActorCritic().to(dev),
            ckpt_path=None,
            device=dev,
            deterministic=not args.stochastic,
        )
    else:
        raise SystemExit("Provide --ckpt <path.pt> (or --random-init for smoke tests)")

    server = create_combat_http_server(engine, host=DEFAULT_SERVE_HOST, port=args.port)
    info = engine.health()
    print(
        f"[combat:serve] Ready at http://{DEFAULT_SERVE_HOST}:{args.port}/act | "
        f"schema={info['obs_schema_version']} ckpt={info['ckpt']} arch={info['arch']} "
        f"hidden={info['hidden_dim']} device={info['device']} det={info['deterministic']}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        print("[combat:serve] Stopped cleanly.", flush=True)


if __name__ == "__main__":
    main()
