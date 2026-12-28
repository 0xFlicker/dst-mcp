"""FastStack Vectorized Recurrent PPO Trainer with 3-Stage Curriculum & PFSP (`combat_v2`).

Optimized for local RTX 3070 8GB (TF32 + BF16 autocast + fused Adam + GPU-resident GAE +
BPTT chunks + CUDA-Graph-safe Gumbel-Max sampling):
- 3-stage curriculum scheduler (`--stage 1|2|3|auto`):
  - Stage 1: Full-roster singles mastery (`>= 92%` val singles unlocks Stage 2)
  - Stage 2: Tactical groups, herds, special kit & escape (`>= 95%` singles & `<= 1.0` hits & `>= 88%` groups unlocks Stage 3)
  - Stage 3: Multi-wave hounds/worms, clockwork endurance & Ruins clutter + PFSP hard-slice weighting
- Anti-reward-hacking outcome-dominant reward + bounded non-farmable low-hit, selective-target,
  and clean-escape shaping (`hp_heal_coef <= 0.9 * hp_loss_coef` strictly enforced!).
- Periodic Val evaluation via 4-Table Behavior Runner & atomic `best.pt` / `latest.pt` checkpointing
  into `.local/combat_train/<run_name>/`.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F

from . import (
    ATTACK_SLOT_OFFSET,
    EVAL_TIER_NAMES,
    GOAL_CLEAR_HOSTILES,
    GOAL_DEFEND_ONLY,
    GOAL_ENGAGE_TARGET,
    GOAL_EVADE_AND_ESCAPE,
    GOAL_OFFSET,
    HANDS_ROLE_LIGHT,
    HANDS_ROLE_MELEE,
    HANDS_ROLE_SPEED_TOOL,
    HANDS_ROLE_UNARMED,
    HAZ_BISHOP_BLAST_FX,
    HAZ_BISHOP_TARGET_FX,
    HAZ_HOUNDFIRE_OR_FIRE,
    HAZ_ROOK_CHARGE_LANE,
    HAZARD_FEAT_DIM,
    HAZARD_OFFSET,
    LOOT_SLOT_OFFSET,
    MAX_HAZARDS,
    MAX_MOBS,
    MOB_FEAT_DIM,
    MOB_OFFSET,
    MOVE_ACTIONS,
    NUM_RAYS,
    OBS_DIM,
    RAY_FEAT_DIM,
    RAY_OFFSET,
    SCENARIO_COUNT,
    SELF_OFFSET,
    TRAIN_SEED_MIN,
    UTILITY_VERBS,
    V_CRAFT_ARMOR,
    V_CRAFT_TORCH,
    V_CRAFT_WEAPON,
    V_DETACH_HEAD,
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
    WILSON_MAX_HP,
)
from .behavior_runner import run_behavior_runner
from .env import CombatSimConfig, CombatVecEnv, get_shard_scenario_ids
from .model import (
    CUDAGraphRolloutRunner,
    CombatActorCritic,
    compute_move_causal_mask,
    configure_torch_fast,
    forward_kl_masked,
    load_checkpoint,
    load_checkpoint_with_training_state,
    make_adam_fast,
    make_autocast,
    masked_logits,
    save_checkpoint,
)


# ---------------------------------------------------------------------------
# GPU-Resident GAE (FastStack Primitive)
# ---------------------------------------------------------------------------


@torch.no_grad()
def compute_gae_gpu(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    values: torch.Tensor,
    next_value: torch.Tensor,
    gamma: float = 0.995,
    gae_lambda: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """100% GPU-resident Generalized Advantage Estimation over `[T, N]` rollout tensors."""
    T = rewards.shape[0]
    adv = torch.empty_like(rewards)
    gae = torch.zeros_like(next_value)
    gl = gamma * gae_lambda
    for t in range(T - 1, -1, -1):
        nonterm = 1.0 - dones[t]
        nval = next_value if t == T - 1 else values[t + 1]
        delta = rewards[t] + gamma * nval * nonterm - values[t]
        gae = delta + gl * nonterm * gae
        adv[t] = gae
    return adv, adv + values


# ---------------------------------------------------------------------------
# Anti-Reward-Hacking Outcome-Dominant Shaping
# ---------------------------------------------------------------------------


@dataclass
class CombatRewardConfig:
    win_bonus: float = 12.0
    escape_bonus: float = 10.0
    death_pen: float = -4.0              # Discourages passive flight/face-tank deaths while -35.0 timeout still strictly dominates!
    timeout_pen: float = -35.0           # Combined with Rust -5.0 = -40.0 (stalling NEVER beats fighting!)
    low_hit_win_bonus: float = 18.0      # Sharp exponential: 18.0 * 0.55^hits (0h=+18.0, 1h=+9.9, 2h=+5.4, 3h=+3.0, ...)
    step_penalty: float = 0.005          # Breaks 140s Tallbird flight-paralysis without hurting patient 100s beefalo splits
    hp_loss_coef: float = 0.045          # Per HP lost (non-farmable; -0.45 per 10-HP armored hit)
    hp_heal_coef: float = 0.0            # MUST satisfy <= 0.9 * hp_loss_coef
    armor_loss_coef: float = 0.01        # Per armor durability lost on hit (-0.40 per 40-dur hit)
    hit_taken_pen: float = 0.90          # Per combat hit detected (strong low-hit kiting discipline)
    wall_push_pen: float = 0.04          # Client-visible penalty for walking into blocked ray (clr < 0.12 = 2.4u)
    stall_pen: float = 0.02              # Client-visible anti-stall penalty on pillar/cliff dead-stops & wall-pinning
    unengaged_stall_pen: float = 0.025   # Non-farmable penalty ONLY when zero mobs aggroed & refusing to engage/approach
    light_weapon_atk_pen: float = 0.08   # Client-visible penalty for attacking with lantern/torch/fists when lit & melee weapon in inv
    unequip_melee_pen: float = 0.03      # Client-visible penalty for UNEQUIP_HANDS while holding a real melee weapon & lit
    redundant_swap_pen: float = 0.01     # Client-visible penalty for redundant/downgrading melee weapon swaps
    unprovoked_attack_pen: float = 0.05  # Attacking non-hostile bystander in DEFEND_ONLY
    bystander_attack_pen: float = 0.15   # Attacking non-goal non-hostile bystander in ENGAGE_TARGET (#147/#149)
    hazard_stay_pen: float = 0.06        # Standing inside Bishop reticle/blast FX or Rook charge lane (#147/#149)
    torch_slurtle_pen: float = 0.20      # Igniting slurtle/snurtle (300 dmg explosion!)
    dark_unequip_pen: float = 0.08       # Unequipping only light source in dark cave/night
    dark_step_pen: float = 0.05          # Staying in Charlie darkness (needs_light==1 & post in_light==0)
    overcraft_pen: float = 0.05          # Hoarding >= 3 hats / >= 2 torches, or crafting/tossing torch in daylight
    craft_cancel_pen: float = 0.05       # Aborting an in-progress craft voluntarily with zero item gain
    lantern_toggle_pen: float = 0.015    # Tiny friction against rapid DROP_LANTERN <-> PICKUP_LANTERN oscillation
    torch_toggle_pen: float = 0.025      # Friction against rapid TOSS_TORCH <-> PICKUP_TORCH thrashing (#147/#149)
    weapon_torch_toggle_pen: float = 0.0 # Anti-thrash penalty for daytime EQUIP_TORCH & rapid torch<->weapon loops (#443/#444)
    escape_progress_coef: float = 0.02   # Bounded escape bearing progress in EVADE_AND_ESCAPE
    beefalo_split_m1_bonus: float = 3.0  # One-shot HWM: 1 beefalo targeting + >=1 non-targeting (#186)
    beefalo_split_m2_bonus: float = 5.0  # One-shot HWM: 1 targeting & partner >=28u away or out of 32u obs (#186)
    beefalo_split_m3_bonus: float = 6.0  # One-shot HWM: clean melee hit on isolated chasing beefalo (#186)
    clean_first_kill_bonus: float = 5.0  # One-shot HWM: first kill in multi-mob fight with <=2 hits taken (#186)
    multi_mob_kill_bonus: float = 0.0    # Bounded per-kill focus-fire bonus in multi-mob fights (capped <=6 kills/ep, #444)
    lantern_loop_pen: float = 0.0        # Penalize DROP<->PICKUP_LANTERN within 2.0s or DROP_LANTERN with 0 visible hostiles (#576)
    focus_fire_bonus: float = 0.0        # Bounded per-hit bonus (<=32/ep) for staying on same target when >=2 hostiles alive (#576)
    rust_reward_weight: float = 0.75     # Balanced with kiting/low-hit shaping (prevents face-tank dominance)

    def validate(self) -> None:
        if self.hp_loss_coef < 0.0 or self.hp_heal_coef < 0.0:
            raise ValueError("hp_loss_coef and hp_heal_coef must be >= 0")
        if self.armor_loss_coef < 0.0 or self.hit_taken_pen < 0.0:
            raise ValueError("armor_loss_coef and hit_taken_pen must be >= 0")
        if self.wall_push_pen < 0.0 or self.stall_pen < 0.0 or self.unengaged_stall_pen < 0.0 or self.light_weapon_atk_pen < 0.0:
            raise ValueError("wall_push_pen, stall_pen, unengaged_stall_pen, and light_weapon_atk_pen must be >= 0")
        if self.unequip_melee_pen < 0.0 or self.redundant_swap_pen < 0.0 or self.dark_step_pen < 0.0:
            raise ValueError("unequip_melee_pen, redundant_swap_pen, and dark_step_pen must be >= 0")
        if (
            self.bystander_attack_pen < 0.0
            or self.hazard_stay_pen < 0.0
            or self.torch_toggle_pen < 0.0
            or self.weapon_torch_toggle_pen < 0.0
        ):
            raise ValueError("bystander_attack_pen, hazard_stay_pen, torch_toggle_pen, and weapon_torch_toggle_pen must be >= 0")
        if (
            self.beefalo_split_m1_bonus < 0.0
            or self.beefalo_split_m2_bonus < 0.0
            or self.beefalo_split_m3_bonus < 0.0
            or self.clean_first_kill_bonus < 0.0
            or self.multi_mob_kill_bonus < 0.0
        ):
            raise ValueError("HWM milestone bonuses must be >= 0")
        if (
            self.craft_cancel_pen < 0.0
            or self.lantern_toggle_pen < 0.0
            or self.lantern_loop_pen < 0.0
            or self.focus_fire_bonus < 0.0
        ):
            raise ValueError("craft_cancel_pen, lantern_toggle_pen, lantern_loop_pen, and focus_fire_bonus must be >= 0")
        if self.hp_heal_coef > 0.0 and self.hp_heal_coef > 0.9 * self.hp_loss_coef + 1e-12:
            raise ValueError(
                f"Anti-reward-hacking guard violated: hp_heal_coef ({self.hp_heal_coef}) "
                f"must be <= 0.9 * hp_loss_coef ({0.9 * self.hp_loss_coef:.6f})"
            )


def _low_hit_tier_bonus(hits: int, max_bonus: float) -> float:
    """Sharp exponential low-hit bonus: `max_bonus * 0.55^hits` (0h=+18, 1h=+9.9, 2h=+5.4, 3h=+3.0, ...)."""
    return float(max_bonus) * (0.55 ** max(0, int(hits)))


def compute_scheduled_kl(
    frac: float,
    *,
    kl_init_coef: float,
    kl_decay_frac: float = 0.20,
    kl_floor_coef: float = 0.0,
    kl_floor_end_frac: float = 0.75,
    kl_zero_frac: float = 1.0,
) -> float:
    """1-phase (`kl_floor_coef == 0`) or 2-phase KL schedule:
    - `[0, kl_decay_frac]`: linear `kl_init_coef -> kl_floor_coef`
    - `(kl_decay_frac, kl_floor_end_frac]`: hold `kl_floor_coef`
    - `(kl_floor_end_frac, kl_zero_frac]`: linear `kl_floor_coef -> 0.0`
    - `(kl_zero_frac, 1.0]`: strictly `0.0` (100% untethered Outcome RL).
    """
    if kl_init_coef <= 0.0:
        return 0.0
    f = max(0.0, min(1.0, float(frac)))
    floor = max(0.0, min(float(kl_init_coef), float(kl_floor_coef)))
    d_end = max(1e-6, float(kl_decay_frac))
    if floor <= 0.0:
        return float(kl_init_coef) * max(0.0, 1.0 - f / d_end)
    if f <= d_end:
        return float(kl_init_coef) + (floor - float(kl_init_coef)) * (f / d_end)
    f_end = max(d_end, float(kl_floor_end_frac))
    if f <= f_end:
        return floor
    z_end = max(f_end + 1e-6, float(kl_zero_frac))
    if f <= z_end:
        return floor * max(0.0, 1.0 - (f - f_end) / (z_end - f_end))
    return 0.0


class HwmMilestoneTracker:
    """100% client-visible once-per-episode High-Water-Mark milestone shaping (#186).

    Computed strictly from `obs[948]` + step damage/kill receipts (zero hidden server state!).
    Every milestone is latched by a per-env boolean reset ONLY on episode termination (`done != 0`),
    making reward farming mathematically impossible:
    - Beefalo Herd-Split HWM (`seen_multi_beefalo`):
      - `M1 (+3.0 once)`: exactly 1 beefalo visibly targeting Wilson while >=1 other visible alive beefalo is NOT targeting.
      - `M2 (+5.0 once)`: exactly 1 beefalo targeting Wilson AND partner is >=28u away (or dropped out of 32u obs after M1).
      - `M3 (+6.0 once)`: after M1/M2, clean melee hit landed on the isolated chasing beefalo.
    - Clean First-Kill HWM (`init_mob_cnt >= 2`, non-escape):
      - `M_first_kill (+5.0 once)`: first mob dies (`post_cnt < pre_cnt` with kill receipt) while `hits_taken <= 2`.
    """

    def __init__(self, num_envs: int) -> None:
        self.num_envs = int(num_envs)
        self.step_in_ep = np.zeros((self.num_envs,), dtype=np.int32)
        self.init_mob_cnt = np.zeros((self.num_envs,), dtype=np.int32)
        self.hits_taken_ep = np.zeros((self.num_envs,), dtype=np.int32)
        self.kills_paid_ep = np.zeros((self.num_envs,), dtype=np.int32)
        self.seen_multi_beefalo = np.zeros((self.num_envs,), dtype=bool)
        self.paid_m1 = np.zeros((self.num_envs,), dtype=bool)
        self.paid_m2 = np.zeros((self.num_envs,), dtype=bool)
        self.paid_m3 = np.zeros((self.num_envs,), dtype=bool)
        self.paid_first_kill = np.zeros((self.num_envs,), dtype=bool)
        # Rapid torch<->weapon toggle thrash tracker (0=none, 1=EQUIP_TORCH, 2=TOSS_TORCH, 3=PICKUP_TORCH, 4=EQUIP_BEST_WEAPON)
        self.last_toggle_kind = np.zeros((self.num_envs,), dtype=np.int8)
        self.last_toggle_step = np.full((self.num_envs,), -1000, dtype=np.int32)
        # Lantern drop<->pickup loop tracker (0=none, 1=DROP_LANTERN, 2=PICKUP_LANTERN) (#576)
        self.last_lantern_kind = np.zeros((self.num_envs,), dtype=np.int8)
        self.last_lantern_step = np.full((self.num_envs,), -1000, dtype=np.int32)
        # Multi-mob focus-fire target lock tracker (client-visible obs only, capped <=32 hits/ep) (#576)
        self.last_focus_slot = np.full((self.num_envs,), -1, dtype=np.int8)
        self.last_focus_sp = np.full((self.num_envs,), -1, dtype=np.int16)
        self.last_focus_x = np.zeros((self.num_envs,), dtype=np.float32)
        self.last_focus_z = np.zeros((self.num_envs,), dtype=np.float32)
        self.last_focus_step = np.full((self.num_envs,), -1000, dtype=np.int32)
        self.focus_paid_ep = np.zeros((self.num_envs,), dtype=np.int32)

    def reset_env(self, idx: int) -> None:
        self.step_in_ep[idx] = 0
        self.init_mob_cnt[idx] = 0
        self.hits_taken_ep[idx] = 0
        self.kills_paid_ep[idx] = 0
        self.seen_multi_beefalo[idx] = False
        self.paid_m1[idx] = False
        self.paid_m2[idx] = False
        self.paid_m3[idx] = False
        self.paid_first_kill[idx] = False
        self.last_toggle_kind[idx] = 0
        self.last_toggle_step[idx] = -1000
        self.last_lantern_kind[idx] = 0
        self.last_lantern_step[idx] = -1000
        self.last_focus_slot[idx] = -1
        self.last_focus_sp[idx] = -1
        self.last_focus_x[idx] = 0.0
        self.last_focus_z[idx] = 0.0
        self.last_focus_step[idx] = -1000
        self.focus_paid_ep[idx] = 0

    def _apply_lantern_loop_pen(
        self,
        out_row: np.ndarray,
        verbs_t: Optional[np.ndarray],
        mobs_pre_t: np.ndarray,
        is_done_t: np.ndarray,
        cfg: CombatRewardConfig,
        ticks_per_step: int,
    ) -> None:
        """Penalize DROP<->PICKUP_LANTERN toggles within 2.0s or DROP_LANTERN with 0 visible hostile/target mobs (#576)."""
        if cfg.lantern_loop_pen <= 0.0 or verbs_t is None:
            return
        is_lan = (~is_done_t) & ((verbs_t == V_DROP_LANTERN) | (verbs_t == V_PICKUP_LANTERN))
        idxs = np.flatnonzero(is_lan)
        if idxs.size == 0:
            return
        pen = float(cfg.lantern_loop_pen)
        window_steps = max(1, int(round(2.0 * 30.0 / max(1, int(ticks_per_step)))))
        for i in idxs:
            cur_k = 1 if int(verbs_t[i]) == V_DROP_LANTERN else 2
            prev_k = int(self.last_lantern_kind[i])
            dt = int(self.step_in_ep[i] - self.last_lantern_step[i])
            is_rapid_toggle = (prev_k != 0) and (prev_k != cur_k) and (dt <= window_steps)
            is_zero_hostile_drop = False
            if cur_k == 1:
                sp_i = np.rint(mobs_pre_t[i, :, 1]).astype(np.int32)
                vis_h = (
                    (mobs_pre_t[i, :, 0] > 0.5)
                    & (sp_i != 17)
                    & (sp_i != 18)
                    & (mobs_pre_t[i, :, 15] > 0.5)
                    & (
                        (mobs_pre_t[i, :, 11] > 0.5)
                        | (mobs_pre_t[i, :, 12] > 0.5)
                        | (mobs_pre_t[i, :, 13] > 0.5)
                    )
                )
                is_zero_hostile_drop = not bool(np.any(vis_h))
            if is_rapid_toggle or is_zero_hostile_drop:
                out_row[i] -= pen
            self.last_lantern_kind[i] = cur_k
            self.last_lantern_step[i] = self.step_in_ep[i]

    def _apply_focus_fire_bonus(
        self,
        out_row: np.ndarray,
        verbs_t: Optional[np.ndarray],
        mobs_pre_t: np.ndarray,
        mobs_post_t: np.ndarray,
        rust_rew_t: np.ndarray,
        is_done_t: np.ndarray,
        not_escape_t: np.ndarray,
        kill_occurred_t: np.ndarray,
        cfg: CombatRewardConfig,
        ticks_per_step: int,
    ) -> None:
        """Bounded per-hit bonus (<=32/ep) for landing damage on the same engaged target when >=2 hostiles alive (#576)."""
        if cfg.focus_fire_bonus <= 0.0 or verbs_t is None:
            return
        is_atk = (~is_done_t) & not_escape_t & (verbs_t >= ATTACK_SLOT_OFFSET) & (verbs_t < LOOT_SLOT_OFFSET)
        idxs = np.flatnonzero(is_atk)
        if idxs.size > 0:
            bonus_val = float(cfg.focus_fire_bonus)
            min_dt = max(1, int(round(0.35 * 30.0 / max(1, int(ticks_per_step)))))
            max_dt = max(min_dt + 1, int(round(8.0 * 30.0 / max(1, int(ticks_per_step)))))
            for i in idxs:
                sp_all = np.rint(mobs_pre_t[i, :, 1]).astype(np.int32)
                hostile_alive = (
                    (mobs_pre_t[i, :, 0] > 0.5)
                    & (sp_all != 17)
                    & (sp_all != 18)
                    & (
                        (mobs_pre_t[i, :, 11] > 0.5)
                        | (mobs_pre_t[i, :, 12] > 0.5)
                        | (mobs_pre_t[i, :, 13] > 0.5)
                    )
                )
                if int(hostile_alive.sum()) < 2:
                    continue
                slot_k = int(verbs_t[i]) - ATTACK_SLOT_OFFSET
                if not (bool(hostile_alive[slot_k]) and float(mobs_pre_t[i, slot_k, 15]) > 0.5):
                    continue
                in_melee = (float(mobs_pre_t[i, slot_k, 31]) > 0.5) or (float(mobs_pre_t[i, slot_k, 4]) * 25.0 <= 4.2)
                tgt_flinch = float(mobs_post_t[i, slot_k, 16 + 5]) > 0.5
                dmg_receipt = float(rust_rew_t[i]) > 0.015
                if not (in_melee and (tgt_flinch or dmg_receipt)):
                    continue
                prev_slot = int(self.last_focus_slot[i])
                dt = int(self.step_in_ep[i] - self.last_focus_step[i])
                if prev_slot >= 0 and dt < min_dt:
                    continue
                sp_k = int(sp_all[slot_k])
                dx = float(mobs_pre_t[i, slot_k, 2]) * 25.0
                dz = float(mobs_pre_t[i, slot_k, 3]) * 25.0
                same_target = False
                if prev_slot >= 0 and dt <= max_dt and sp_k == int(self.last_focus_sp[i]):
                    if slot_k == prev_slot:
                        same_target = True
                    else:
                        same_target = math.hypot(dx - float(self.last_focus_x[i]), dz - float(self.last_focus_z[i])) <= 2.5
                if same_target and int(self.focus_paid_ep[i]) < 32:
                    out_row[i] += bonus_val
                    self.focus_paid_ep[i] += 1
                self.last_focus_slot[i] = slot_k
                self.last_focus_sp[i] = sp_k
                self.last_focus_x[i] = dx
                self.last_focus_z[i] = dz
                self.last_focus_step[i] = self.step_in_ep[i]
        if np.any(kill_occurred_t):
            self.last_focus_slot[kill_occurred_t] = -1

    def _apply_toggle_pen(
        self,
        out_row: np.ndarray,
        verbs_t: Optional[np.ndarray],
        pre_obs_t: np.ndarray,
        is_done_t: np.ndarray,
        cfg: CombatRewardConfig,
    ) -> None:
        """Penalize rapid torch<->weapon & toss<->pickup reversals while keeping legitimate night toss->weapon free."""
        if cfg.weapon_torch_toggle_pen <= 0.0 or verbs_t is None:
            return
        is_toggle = (~is_done_t) & (
            (verbs_t == V_EQUIP_TORCH)
            | (verbs_t == V_TOSS_TORCH)
            | (verbs_t == V_PICKUP_TORCH)
            | (verbs_t == V_EQUIP_BEST_WEAPON)
        )
        idxs = np.flatnonzero(is_toggle)
        if idxs.size == 0:
            return
        pen = float(cfg.weapon_torch_toggle_pen)
        for i in idxs:
            v = int(verbs_t[i])
            if v == V_EQUIP_TORCH:
                cur_k = 1
            elif v == V_TOSS_TORCH:
                cur_k = 2
            elif v == V_PICKUP_TORCH:
                cur_k = 3
            else:
                cur_k = 4
            prev_k = int(self.last_toggle_kind[i])
            dt = int(self.step_in_ep[i] - self.last_toggle_step[i])
            in_light = float(pre_obs_t[i, SELF_OFFSET + 16]) > 0.5
            is_thrash = (
                (prev_k == 1 and cur_k == 4 and dt <= 25)
                or (prev_k == 4 and cur_k == 1 and dt <= 25 and in_light)
                or (prev_k == 2 and cur_k == 3 and dt <= 38)
                or (prev_k == 3 and cur_k == 2 and dt <= 38)
                or (prev_k == 3 and cur_k == 4 and dt <= 25)
            )
            if is_thrash:
                out_row[i] -= pen
            self.last_toggle_kind[i] = cur_k
            self.last_toggle_step[i] = self.step_in_ep[i]

    def step(
        self,
        pre_obs: np.ndarray,
        post_obs: np.ndarray,
        rust_rewards: np.ndarray,
        dones: np.ndarray,
        hit_detected: np.ndarray,
        cfg: CombatRewardConfig,
        verbs: Optional[np.ndarray] = None,
        step_hits_delta: Optional[np.ndarray] = None,
        step_kills_delta: Optional[np.ndarray] = None,
        ticks_per_step: int = 3,
    ) -> np.ndarray:
        N = pre_obs.shape[0]
        if N != self.num_envs:
            raise ValueError(f"HwmMilestoneTracker expected {self.num_envs} envs, got {N}")
        bonus = np.zeros((N,), dtype=np.float32)

        mobs_pre = pre_obs[:, MOB_OFFSET : MOB_OFFSET + MAX_MOBS * MOB_FEAT_DIM].reshape(
            N, MAX_MOBS, MOB_FEAT_DIM
        )
        mobs_post = post_obs[:, MOB_OFFSET : MOB_OFFSET + MAX_MOBS * MOB_FEAT_DIM].reshape(
            N, MAX_MOBS, MOB_FEAT_DIM
        )
        is_done = dones != 0

        pre_valid = mobs_pre[:, :, 0] > 0.5
        post_valid = mobs_post[:, :, 0] > 0.5
        pre_sp = np.rint(mobs_pre[:, :, 1]).astype(np.int32)
        post_sp = np.rint(mobs_post[:, :, 1]).astype(np.int32)

        # Exclude butterfly (17) and mole (18) from combat mob count
        pre_combat = pre_valid & (pre_sp != 17) & (pre_sp != 18)
        post_combat = post_valid & (post_sp != 17) & (post_sp != 18)
        pre_cnt = pre_combat.sum(axis=1)
        post_cnt = post_combat.sum(axis=1)

        pre_beef = pre_valid & (pre_sp == 6)
        post_beef = post_valid & (post_sp == 6)
        pre_beef_cnt = pre_beef.sum(axis=1)
        post_beef_cnt = post_beef.sum(axis=1)

        # Initialize episode mob counts on step 0 of each episode
        first_step = self.step_in_ep == 0
        if np.any(first_step):
            self.init_mob_cnt[first_step] = pre_cnt[first_step]
        self.seen_multi_beefalo |= (pre_beef_cnt >= 2) | (post_beef_cnt >= 2)
        if step_hits_delta is not None:
            self.hits_taken_ep += np.maximum(0, step_hits_delta.astype(np.int32))
        else:
            self.hits_taken_ep += hit_detected.astype(np.int32)

        # 1. Beefalo Herd-Split HWM milestones (only when >=2 beefalo have been observed this episode)
        beef_envs = np.flatnonzero(self.seen_multi_beefalo & (~is_done))
        for i in beef_envs:
            b_mask = post_beef[i]
            n_beef = int(b_mask.sum())
            if n_beef == 0:
                continue
            tgt_mask = b_mask & (mobs_post[i, :, 12] > 0.5)
            non_tgt_mask = b_mask & (mobs_post[i, :, 12] < 0.5) & (mobs_post[i, :, 29] < 0.5)
            n_tgt = int(tgt_mask.sum())
            n_non_tgt = int(non_tgt_mask.sum())

            if (not self.paid_m1[i]) and n_tgt == 1 and n_non_tgt >= 1:
                bonus[i] += float(cfg.beefalo_split_m1_bonus)
                self.paid_m1[i] = True

            if (not self.paid_m2[i]) and n_tgt == 1:
                t_idx = int(np.argmax(tgt_mask))
                if n_non_tgt >= 1:
                    tx = float(mobs_post[i, t_idx, 2]) * 25.0
                    tz = float(mobs_post[i, t_idx, 3]) * 25.0
                    nt_idxs = np.flatnonzero(non_tgt_mask)
                    dists = np.hypot(
                        mobs_post[i, nt_idxs, 2] * 25.0 - tx,
                        mobs_post[i, nt_idxs, 3] * 25.0 - tz,
                    )
                    if bool(np.all(dists >= 28.0)):
                        bonus[i] += float(cfg.beefalo_split_m2_bonus)
                        self.paid_m2[i] = True
                elif self.paid_m1[i] and n_beef == 1:
                    # Non-targeting herdmate dropped completely outside 32u obs while 1 beefalo stayed chasing
                    bonus[i] += float(cfg.beefalo_split_m2_bonus)
                    self.paid_m2[i] = True

            if (
                (not self.paid_m3[i])
                and (self.paid_m1[i] or self.paid_m2[i])
                and n_tgt == 1
                and (not bool(hit_detected[i]))
            ):
                t_idx = int(np.argmax(tgt_mask))
                t_dist = float(mobs_post[i, t_idx, 4]) * 25.0
                t_in_melee = (float(mobs_post[i, t_idx, 31]) > 0.5) or (t_dist <= 3.8)
                t_flinch = float(mobs_post[i, t_idx, 16 + 5]) > 0.5
                dmg_receipt = float(rust_rewards[i]) > 0.015
                did_swing = (
                    (float(pre_obs[i, SELF_OFFSET + 10]) > 0.5)
                    or (float(post_obs[i, SELF_OFFSET + 10]) > 0.5)
                    or (verbs is not None and ATTACK_SLOT_OFFSET <= int(verbs[i]) < LOOT_SLOT_OFFSET)
                )
                if t_in_melee and did_swing and (t_flinch or dmg_receipt):
                    bonus[i] += float(cfg.beefalo_split_m3_bonus)
                    self.paid_m3[i] = True

        # 2. Clean First-Kill & Bounded Multi-Mob Focus-Fire Kill milestones on non-escape episodes
        not_escape = pre_obs[:, GOAL_OFFSET + GOAL_EVADE_AND_ESCAPE] < 0.5
        need_kills = (
            cfg.clean_first_kill_bonus > 0.0
            or cfg.multi_mob_kill_bonus > 0.0
            or cfg.focus_fire_bonus > 0.0
        )
        if need_kills:
            if step_kills_delta is not None:
                kills_n = np.maximum(0, step_kills_delta.astype(np.int32))
                kill_occurred = kills_n > 0
            else:
                kill_occurred = (post_cnt < pre_cnt) & (rust_rewards >= 0.45)
                kills_n = kill_occurred.astype(np.int32)
            if cfg.clean_first_kill_bonus > 0.0:
                fk_cand = (
                    (~is_done)
                    & not_escape
                    & (~self.paid_first_kill)
                    & (self.init_mob_cnt >= 2)
                    & kill_occurred
                    & (self.hits_taken_ep <= 2)
                )
                if np.any(fk_cand):
                    bonus[fk_cand] += float(cfg.clean_first_kill_bonus)
                    self.paid_first_kill[fk_cand] = True
            if cfg.multi_mob_kill_bonus > 0.0:
                mm_cand = (~is_done) & not_escape & (self.init_mob_cnt >= 2) & kill_occurred & (self.kills_paid_ep < 6)
                if np.any(mm_cand):
                    pay_k = np.minimum(kills_n[mm_cand], 6 - self.kills_paid_ep[mm_cand])
                    bonus[mm_cand] += float(cfg.multi_mob_kill_bonus) * pay_k.astype(np.float32)
                    self.kills_paid_ep[mm_cand] += pay_k
        else:
            kill_occurred = np.zeros((N,), dtype=bool)

        # 3. Anti-thrash rapid torch<->weapon, lantern-loop, and multi-mob focus-fire shaping
        self._apply_toggle_pen(bonus, verbs, pre_obs, is_done, cfg)
        self._apply_lantern_loop_pen(bonus, verbs, mobs_pre, is_done, cfg, ticks_per_step)
        self._apply_focus_fire_bonus(
            bonus, verbs, mobs_pre, mobs_post, rust_rewards, is_done, not_escape, kill_occurred, cfg, ticks_per_step
        )

        self.step_in_ep += 1
        done_idxs = np.flatnonzero(is_done)
        for i in done_idxs:
            self.reset_env(int(i))
        return bonus

    def step_batch(
        self,
        obs_seq: np.ndarray,
        rust_rewards: np.ndarray,
        dones: np.ndarray,
        hit_detected: np.ndarray,
        cfg: CombatRewardConfig,
        verbs: Optional[np.ndarray] = None,
        step_hits_delta: Optional[np.ndarray] = None,
        step_kills_delta: Optional[np.ndarray] = None,
        ticks_per_step: int = 3,
    ) -> np.ndarray:
        """Vectorized `[T, N]` HWM milestone rollout pass, bit-identical to `T` calls to `step()`.

        `obs_seq` has shape `[T + 1, N, OBS_DIM]` where `obs_seq[t]` is `pre_obs[t]` and `obs_seq[t + 1]` is `post_obs[t]`.
        """
        T, N = rust_rewards.shape
        if N != self.num_envs:
            raise ValueError(f"HwmMilestoneTracker expected {self.num_envs} envs, got {N}")
        out = np.zeros((T, N), dtype=np.float32)

        # Pre-slice mob features ONCE across all `T + 1` steps (`[T+1, N, 16, 32]`)
        mobs_all = obs_seq[:, :, MOB_OFFSET : MOB_OFFSET + MAX_MOBS * MOB_FEAT_DIM].reshape(
            T + 1, N, MAX_MOBS, MOB_FEAT_DIM
        )
        valid_all = mobs_all[:, :, :, 0] > 0.5
        sp_all = np.rint(mobs_all[:, :, :, 1]).astype(np.int32)
        combat_cnt_all = (valid_all & (sp_all != 17) & (sp_all != 18)).sum(axis=2)
        beef_all = valid_all & (sp_all == 6)
        beef_cnt_all = beef_all.sum(axis=2)
        not_escape_all = obs_seq[:T, :, GOAL_OFFSET + GOAL_EVADE_AND_ESCAPE] < 0.5
        is_done_all = dones != 0
        swing_pre_all = obs_seq[:T, :, SELF_OFFSET + 10] > 0.5
        swing_post_all = obs_seq[1:, :, SELF_OFFSET + 10] > 0.5
        fk_enabled = cfg.clean_first_kill_bonus > 0.0
        mmk_enabled = cfg.multi_mob_kill_bonus > 0.0
        ff_enabled = cfg.focus_fire_bonus > 0.0
        ll_enabled = cfg.lantern_loop_pen > 0.0

        for t in range(T):
            pre_cnt = combat_cnt_all[t]
            post_cnt = combat_cnt_all[t + 1]
            is_done = is_done_all[t]

            first_step = self.step_in_ep == 0
            if np.any(first_step):
                self.init_mob_cnt[first_step] = pre_cnt[first_step]
            self.seen_multi_beefalo |= (beef_cnt_all[t] >= 2) | (beef_cnt_all[t + 1] >= 2)
            if step_hits_delta is not None:
                self.hits_taken_ep += np.maximum(0, step_hits_delta[t].astype(np.int32))
            else:
                self.hits_taken_ep += hit_detected[t].astype(np.int32)

            if np.any(self.seen_multi_beefalo):
                beef_envs = np.flatnonzero(self.seen_multi_beefalo & (~is_done))
                if beef_envs.size > 0:
                    mobs_post_t = mobs_all[t + 1]
                    post_beef_t = beef_all[t + 1]
                    for i in beef_envs:
                        b_mask = post_beef_t[i]
                        n_beef = int(b_mask.sum())
                        if n_beef == 0:
                            continue
                        tgt_mask = b_mask & (mobs_post_t[i, :, 12] > 0.5)
                        non_tgt_mask = b_mask & (mobs_post_t[i, :, 12] < 0.5) & (mobs_post_t[i, :, 29] < 0.5)
                        n_tgt = int(tgt_mask.sum())
                        n_non_tgt = int(non_tgt_mask.sum())

                        if (not self.paid_m1[i]) and n_tgt == 1 and n_non_tgt >= 1:
                            out[t, i] += float(cfg.beefalo_split_m1_bonus)
                            self.paid_m1[i] = True

                        if (not self.paid_m2[i]) and n_tgt == 1:
                            t_idx = int(np.argmax(tgt_mask))
                            if n_non_tgt >= 1:
                                tx = float(mobs_post_t[i, t_idx, 2]) * 25.0
                                tz = float(mobs_post_t[i, t_idx, 3]) * 25.0
                                nt_idxs = np.flatnonzero(non_tgt_mask)
                                dists = np.hypot(
                                    mobs_post_t[i, nt_idxs, 2] * 25.0 - tx,
                                    mobs_post_t[i, nt_idxs, 3] * 25.0 - tz,
                                )
                                if bool(np.all(dists >= 28.0)):
                                    out[t, i] += float(cfg.beefalo_split_m2_bonus)
                                    self.paid_m2[i] = True
                            elif self.paid_m1[i] and n_beef == 1:
                                out[t, i] += float(cfg.beefalo_split_m2_bonus)
                                self.paid_m2[i] = True

                        if (
                            (not self.paid_m3[i])
                            and (self.paid_m1[i] or self.paid_m2[i])
                            and n_tgt == 1
                            and (not bool(hit_detected[t, i]))
                        ):
                            t_idx = int(np.argmax(tgt_mask))
                            t_dist = float(mobs_post_t[i, t_idx, 4]) * 25.0
                            t_in_melee = (float(mobs_post_t[i, t_idx, 31]) > 0.5) or (t_dist <= 3.8)
                            t_flinch = float(mobs_post_t[i, t_idx, 16 + 5]) > 0.5
                            dmg_receipt = float(rust_rewards[t, i]) > 0.015
                            did_swing = (
                                bool(swing_pre_all[t, i])
                                or bool(swing_post_all[t, i])
                                or (verbs is not None and ATTACK_SLOT_OFFSET <= int(verbs[t, i]) < LOOT_SLOT_OFFSET)
                            )
                            if t_in_melee and did_swing and (t_flinch or dmg_receipt):
                                out[t, i] += float(cfg.beefalo_split_m3_bonus)
                                self.paid_m3[i] = True

            if fk_enabled or mmk_enabled or ff_enabled:
                if step_kills_delta is not None:
                    kills_n = np.maximum(0, step_kills_delta[t].astype(np.int32))
                    kill_occurred = kills_n > 0
                else:
                    kill_occurred = (post_cnt < pre_cnt) & (rust_rewards[t] >= 0.45)
                    kills_n = kill_occurred.astype(np.int32)
                if fk_enabled:
                    fk_cand = (
                        (~is_done)
                        & not_escape_all[t]
                        & (~self.paid_first_kill)
                        & (self.init_mob_cnt >= 2)
                        & kill_occurred
                        & (self.hits_taken_ep <= 2)
                    )
                    if np.any(fk_cand):
                        out[t, fk_cand] += float(cfg.clean_first_kill_bonus)
                        self.paid_first_kill[fk_cand] = True
                if mmk_enabled:
                    mm_cand = (
                        (~is_done)
                        & not_escape_all[t]
                        & (self.init_mob_cnt >= 2)
                        & kill_occurred
                        & (self.kills_paid_ep < 6)
                    )
                    if np.any(mm_cand):
                        pay_k = np.minimum(kills_n[mm_cand], 6 - self.kills_paid_ep[mm_cand])
                        out[t, mm_cand] += float(cfg.multi_mob_kill_bonus) * pay_k.astype(np.float32)
                        self.kills_paid_ep[mm_cand] += pay_k
            else:
                kill_occurred = np.zeros((N,), dtype=bool)

            verbs_t = verbs[t] if verbs is not None else None
            self._apply_toggle_pen(
                out[t],
                verbs_t,
                obs_seq[t],
                is_done,
                cfg,
            )
            if ll_enabled:
                self._apply_lantern_loop_pen(
                    out[t],
                    verbs_t,
                    mobs_all[t],
                    is_done,
                    cfg,
                    ticks_per_step,
                )
            if ff_enabled:
                self._apply_focus_fire_bonus(
                    out[t],
                    verbs_t,
                    mobs_all[t],
                    mobs_all[t + 1],
                    rust_rewards[t],
                    is_done,
                    not_escape_all[t],
                    kill_occurred,
                    cfg,
                    ticks_per_step,
                )

            self.step_in_ep += 1
            if np.any(is_done):
                for i in np.flatnonzero(is_done):
                    self.reset_env(int(i))
        return out


CAVE_LIGHT_CYCLE_VERBS: tuple[int, ...] = (
    V_EQUIP_BEST_WEAPON,
    V_EQUIP_LANTERN,
    V_EQUIP_TORCH,
    V_DROP_LANTERN,
    V_PICKUP_LANTERN,
    V_PICKUP_TORCH,
    V_REFUEL_LANTERN,
    V_CRAFT_TORCH,
)

STAGE2_UNBURY_VERBS: tuple[int, ...] = (
    V_EQUIP_BEST_WEAPON,
    V_EQUIP_SPEED_ITEM,
    V_EQUIP_BEST_HEAD_ARMOR,
    V_EQUIP_BEST_BODY_ARMOR,
    V_DETACH_HEAD,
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
    V_CRAFT_TORCH,
    V_CRAFT_ARMOR,
    V_CRAFT_WEAPON,
)


@torch.no_grad()
def enforce_survival_verb_bias_floor(
    model: CombatActorCritic,
    floor: float = -6.0,
) -> list[str]:
    """Prevent rare survival utility verbs & loot pointer bias from collapsing to mathematical death."""
    bias = model.utility_verb_head.bias
    clamped: list[str] = []
    for v in STAGE2_UNBURY_VERBS:
        if float(bias[v].item()) < floor:
            bias[v].fill_(float(floor))
            clamped.append(VERB_NAMES[v])
    if float(model.loot_ptr_bias.item()) < floor:
        model.loot_ptr_bias.fill_(float(floor))
        clamped.append("PICKUP_LOOT_BIAS")
    return clamped


@torch.no_grad()
def enforce_survival_verb_bias_floor_fast(
    model: CombatActorCritic,
    floor: float = -6.0,
    idx_tensor: Optional[torch.Tensor] = None,
) -> None:
    """Zero-sync vectorized GPU clamp bit-identical to `enforce_survival_verb_bias_floor()`."""
    bias = model.utility_verb_head.bias
    f_val = float(floor)
    if idx_tensor is None and STAGE2_UNBURY_VERBS == tuple(range(1, UTILITY_VERBS)):
        bias[1:UTILITY_VERBS].clamp_(min=f_val)
    else:
        idx = (
            idx_tensor
            if idx_tensor is not None
            else torch.tensor(STAGE2_UNBURY_VERBS, dtype=torch.long, device=bias.device)
        )
        bias.index_copy_(0, idx, bias.index_select(0, idx).clamp_(min=f_val))
    model.loot_ptr_bias.clamp_(min=f_val)


def forward_kl_from_ref_logp(
    ref_log_p: torch.Tensor,
    cur_logits: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Mode-covering Forward KL `KL(pi_ref || pi_cur)` using pre-cached masked `ref_log_p`."""
    c = masked_logits(cur_logits, mask)
    log_p_cur = F.log_softmax(c, dim=-1)
    p_ref = ref_log_p.exp()
    kl = (p_ref * (ref_log_p.clamp(min=-30.0) - log_p_cur.clamp(min=-30.0))).sum(dim=-1)
    return kl.clamp(min=0.0)


@torch.no_grad()
def compute_cached_ref_log_probs(
    ref_model: CombatActorCritic,
    b_obs: torch.Tensor,
    b_prev_done: torch.Tensor,
    b_mm: torch.Tensor,
    b_vm: torch.Tensor,
    ref_hidden: Optional[torch.Tensor],
    *,
    use_bf16: bool = True,
    max_tokens_per_slice: int = 16_384,
    out_m: Optional[torch.Tensor] = None,
    out_v: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Compute frozen `ref_model` masked log-probs ONCE per rollout (`5x -> 1x` GPU work).

    Preserves exact `ref_model` GRU hidden state across episode resets and rollout boundaries
    (math-equivalent to step-by-step `ref_model.forward_step()` + `forward_kl_masked()`).
    """
    T, N, _ = b_obs.shape
    device = b_obs.device
    if out_m is None:
        out_m = torch.empty((T, N, MOVE_ACTIONS), dtype=torch.float32, device=device)
    if out_v is None:
        out_v = torch.empty((T, N, VERB_ACTIONS), dtype=torch.float32, device=device)
    next_h = torch.empty_like(ref_hidden) if ref_hidden is not None else None

    env_step = min(N, max(16, max_tokens_per_slice // max(1, T)))
    ref_model.eval()
    for s0 in range(0, N, env_step):
        s1 = min(N, s0 + env_step)
        h_s = ref_hidden[:, s0:s1, :] if ref_hidden is not None else None
        with make_autocast(device, use_bf16):
            ref_m_s, ref_v_s, _, h_next_s = ref_model.forward_sequence(
                b_obs[:, s0:s1], b_prev_done[:, s0:s1], h_s
            )
        out_m[:, s0:s1].copy_(F.log_softmax(masked_logits(ref_m_s, b_mm[:, s0:s1]), dim=-1))
        out_v[:, s0:s1].copy_(F.log_softmax(masked_logits(ref_v_s, b_vm[:, s0:s1]), dim=-1))
        if next_h is not None and h_next_s is not None:
            next_h[:, s0:s1, :].copy_(h_next_s.to(dtype=next_h.dtype))
    return out_m, out_v, next_h


@torch.no_grad()
def unbury_utility_verbs(
    model: CombatActorCritic,
    *,
    bias_floor: float = -4.0,
    bias_target: float = -1.5,
    weight_damp: float = 0.5,
    light_cycle_bias_floor: float = 0.5,
    stage2_bias_floor: float = 0.0,
    preserve_weights: bool = False,
) -> dict[str, Any]:
    """Surgical logit unburying on warm-start (Stage 1 -> Stage 2/3 or post-BC safe).

    When `preserve_weights=True` (recommended after Kickstart BC), lifts deeply negative survival
    verb biases (`< -3.0` -> `-0.5`) WITHOUT damping BC's learned feature weights.
    """
    bias = model.utility_verb_head.bias
    weight = model.utility_verb_head.weight
    clamped_biases: list[str] = []
    unburied_stage2: list[str] = []

    for v in range(UTILITY_VERBS):
        if float(bias[v].item()) < bias_floor:
            bias[v].fill_(bias_target)
            clamped_biases.append(VERB_NAMES[v])

    light_set = set(CAVE_LIGHT_CYCLE_VERBS)
    for v in STAGE2_UNBURY_VERBS:
        if preserve_weights:
            if float(bias[v].item()) < -3.0:
                bias[v].fill_(-0.5)
                unburied_stage2.append(VERB_NAMES[v])
        else:
            weight[v].mul_(float(weight_damp))
            floor_v = float(light_cycle_bias_floor if v in light_set else stage2_bias_floor)
            if float(bias[v].item()) < floor_v:
                bias[v].fill_(floor_v)
            unburied_stage2.append(VERB_NAMES[v])

    ptr_clamped = False
    if float(model.ptr_bias.item()) < bias_target:
        model.ptr_bias.fill_(float(bias_target))
        ptr_clamped = True
    loot_ptr_clamped = False
    if float(model.loot_ptr_bias.item()) < bias_target:
        model.loot_ptr_bias.fill_(float(bias_target))
        loot_ptr_clamped = True

    return {
        "clamped_biases": clamped_biases,
        "unburied_stage2": unburied_stage2,
        "ptr_bias_clamped": ptr_clamped,
        "loot_ptr_bias_clamped": loot_ptr_clamped,
    }


def _infer_head_armor_max_dur(head_abs: np.ndarray) -> np.ndarray:
    """Infer Build 768999 head armor max durability from observed absorption (`ruinshat` 840, `slurtlehat` 525, `footballhat` 315)."""
    return np.where(head_abs >= 0.89, 840.0, np.where(head_abs >= 0.85, 525.0, 315.0)).astype(np.float32)


def _infer_body_armor_max_dur(body_abs: np.ndarray) -> np.ndarray:
    """Infer Build 768999 body armor max durability from observed absorption (`armormarble` 735, `armorruins` 1260, `armorgrass` 157.5, `armorwood` 315)."""
    return np.where(
        body_abs >= 0.94,
        735.0,
        np.where(body_abs >= 0.89, 1260.0, np.where((body_abs > 0.01) & (body_abs <= 0.65), 157.5, 315.0)),
    ).astype(np.float32)


def _compute_combat_shaping_stateless(
    pre_obs: np.ndarray,
    post_obs: np.ndarray,
    moves: np.ndarray,
    verbs: np.ndarray,
    rust_rew: np.ndarray,
    dones: np.ndarray,
    cfg: CombatRewardConfig,
    step_hits_delta: Optional[np.ndarray] = None,
    step_armor_loss: Optional[np.ndarray] = None,
    craft_steps_pre: Optional[np.ndarray] = None,
    ticks_per_step: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Stateless vectorized shaping core returning `(rew[M], hit_detected[M])` for `[N]` or flattened `[T*N]`."""
    N = pre_obs.shape[0]
    is_done = dones != 0
    rew = cfg.rust_reward_weight * rust_rew.astype(np.float32) - float(cfg.step_penalty)

    # 1. Non-farmable HP, armor durability, & per-hit discipline (never fires on terminal auto-reset)
    pre_hp = pre_obs[:, SELF_OFFSET + 0] * WILSON_MAX_HP
    post_hp = post_obs[:, SELF_OFFSET + 0] * WILSON_MAX_HP
    hp_lost = np.where(is_done, 0.0, np.maximum(0.0, pre_hp - post_hp))
    hp_gained = np.where(is_done, 0.0, np.maximum(0.0, post_hp - pre_hp))
    rew += (cfg.hp_heal_coef * hp_gained - cfg.hp_loss_coef * hp_lost).astype(np.float32)

    # Actual combat hits: prefer exact per-step `info.hits_taken` delta when provided; otherwise detect
    # HP drop >= 0.8 (catches 20-dmg 95% marble armor = 1.0 HP hits while excluding 0.125 HP starvation)
    # OR armor durability percentage drop while keeping same armor tier.
    pre_head_abs = pre_obs[:, SELF_OFFSET + 42]
    post_head_abs = post_obs[:, SELF_OFFSET + 42]
    pre_head_pct = pre_obs[:, SELF_OFFSET + 43]
    post_head_pct = post_obs[:, SELF_OFFSET + 43]
    pre_body_abs = pre_obs[:, SELF_OFFSET + 44]
    post_body_abs = post_obs[:, SELF_OFFSET + 44]
    pre_body_pct = pre_obs[:, SELF_OFFSET + 45]
    post_body_pct = post_obs[:, SELF_OFFSET + 45]

    same_head = ((pre_head_abs > 0.01) | (pre_head_pct > 0.01)) & ((np.abs(post_head_abs - pre_head_abs) < 0.02) | (post_head_pct <= 1e-4))
    same_body = ((pre_body_abs > 0.01) | (pre_body_pct > 0.01)) & ((np.abs(post_body_abs - pre_body_abs) < 0.02) | (post_body_pct <= 1e-4))
    head_pct_drop = np.where((~is_done) & same_head, np.maximum(0.0, pre_head_pct - post_head_pct), 0.0)
    body_pct_drop = np.where((~is_done) & same_body, np.maximum(0.0, pre_body_pct - post_body_pct), 0.0)

    if step_hits_delta is not None:
        hits_n = np.maximum(0, step_hits_delta.astype(np.int32))
        hit_detected = hits_n > 0
        if cfg.hit_taken_pen > 0.0:
            rew -= (cfg.hit_taken_pen * hits_n).astype(np.float32)
    else:
        hit_detected = (~is_done) & ((hp_lost >= 0.8) | (head_pct_drop > 0.005) | (body_pct_drop > 0.005))
        if cfg.hit_taken_pen > 0.0:
            rew -= np.where(hit_detected, cfg.hit_taken_pen, 0.0).astype(np.float32)

    if cfg.armor_loss_coef > 0.0:
        if step_armor_loss is not None:
            armor_drop = np.maximum(0.0, step_armor_loss.astype(np.float32))
        else:
            head_max_dur = _infer_head_armor_max_dur(pre_head_abs)
            body_max_dur = _infer_body_armor_max_dur(pre_body_abs)
            armor_drop = np.where(
                hit_detected,
                head_pct_drop * head_max_dur + body_pct_drop * body_max_dur,
                0.0,
            )
        rew -= (cfg.armor_loss_coef * armor_drop).astype(np.float32)

    # 2. Fire-weapon-on-slurtle / snurtle safety, light-weapon discipline & selective-target guard (`combat_v2`)
    mobs_pre = pre_obs[:, MOB_OFFSET : MOB_OFFSET + MAX_MOBS * MOB_FEAT_DIM].reshape(N, MAX_MOBS, MOB_FEAT_DIM)
    is_atk = (verbs >= ATTACK_SLOT_OFFSET) & (verbs < LOOT_SLOT_OFFSET)
    if np.any(is_atk):
        slot_k = np.clip(verbs - ATTACK_SLOT_OFFSET, 0, MAX_MOBS - 1)
        env_arange = np.arange(N)
        tgt_exists = mobs_pre[env_arange, slot_k, 0] > 0.5
        tgt_sp = np.rint(mobs_pre[env_arange, slot_k, 1]).astype(np.int32)
        tgt_is_goal = mobs_pre[env_arange, slot_k, 11] > 0.5
        tgt_targeting = mobs_pre[env_arange, slot_k, 12] > 0.5
        tgt_hostile = mobs_pre[env_arange, slot_k, 13] > 0.5

        holding_igniter = pre_obs[:, SELF_OFFSET + 34] > 0.5
        if cfg.torch_slurtle_pen > 0.0:
            bad_ignite = is_atk & tgt_exists & holding_igniter & ((tgt_sp == 21) | (tgt_sp == 22))
            rew -= np.where(bad_ignite, cfg.torch_slurtle_pen, 0.0).astype(np.float32)

        if cfg.light_weapon_atk_pen > 0.0:
            holding_weak_or_light = (
                (pre_obs[:, SELF_OFFSET + 26 + HANDS_ROLE_UNARMED] > 0.5)
                | (pre_obs[:, SELF_OFFSET + 26 + HANDS_ROLE_LIGHT] > 0.5)
                | (pre_obs[:, SELF_OFFSET + 26 + HANDS_ROLE_SPEED_TOOL] > 0.5)
            )
            eq_dmg = pre_obs[:, SELF_OFFSET + 30] * 60.0
            best_inv_dmg = pre_obs[:, SELF_OFFSET + 36] * 60.0
            has_better_melee = best_inv_dmg > eq_dmg + 5.0
            is_lit = pre_obs[:, SELF_OFFSET + 16] > 0.5
            bad_light_atk = is_atk & holding_weak_or_light & has_better_melee & is_lit
            rew -= np.where(bad_light_atk, cfg.light_weapon_atk_pen, 0.0).astype(np.float32)

        in_defend = pre_obs[:, GOAL_OFFSET + GOAL_DEFEND_ONLY] > 0.5
        if cfg.unprovoked_attack_pen > 0.0:
            unprovoked = is_atk & tgt_exists & in_defend & (~tgt_is_goal) & (~tgt_targeting) & (~tgt_hostile)
            rew -= np.where(unprovoked, cfg.unprovoked_attack_pen, 0.0).astype(np.float32)

        in_engage = pre_obs[:, GOAL_OFFSET + GOAL_ENGAGE_TARGET] > 0.5
        if cfg.bystander_attack_pen > 0.0:
            byst_atk = is_atk & tgt_exists & in_engage & (~tgt_is_goal) & (~tgt_targeting) & (~tgt_hostile)
            rew -= np.where(byst_atk, cfg.bystander_attack_pen, 0.0).astype(np.float32)

    # 2a-ii. Client-visible Bishop reticle/blast & Rook charge-lane hazard-stay penalty (#147/#149)
    if cfg.hazard_stay_pen > 0.0:
        haz_post = post_obs[:, HAZARD_OFFSET : HAZARD_OFFSET + MAX_HAZARDS * HAZARD_FEAT_DIM].reshape(
            N, MAX_HAZARDS, HAZARD_FEAT_DIM
        )
        haz_valid = haz_post[:, :, 0] > 0.5
        if np.any(haz_valid):
            haz_kind = np.rint(haz_post[:, :, 1]).astype(np.int32)
            haz_dx = haz_post[:, :, 2] * 25.0
            haz_dz = haz_post[:, :, 3] * 25.0
            haz_dist = haz_post[:, :, 4] * 25.0
            haz_vx = haz_post[:, :, 5] * 16.0
            haz_vz = haz_post[:, :, 6] * 16.0
            haz_r = haz_post[:, :, 7] * 10.0
            haz_dmg = haz_post[:, :, 8] > 0.5

            in_bishop_fx = (
                haz_valid
                & (
                    (haz_kind == HAZ_BISHOP_TARGET_FX)
                    | ((haz_kind == HAZ_BISHOP_BLAST_FX) & haz_dmg)
                )
                & (haz_dist < haz_r + 0.5)
            )
            # Rook charge lane: center sits 6u ahead of Rook along (vx, vz); Wilson offset is (-dx, -dz)
            vnorm = np.hypot(haz_vx, haz_vz)
            has_vel = vnorm > 1e-3
            ux = np.where(has_vel, haz_vx / np.maximum(vnorm, 1e-3), 1.0)
            uz = np.where(has_vel, haz_vz / np.maximum(vnorm, 1e-3), 0.0)
            along = (-haz_dx) * ux + (-haz_dz) * uz
            perp = np.abs((-haz_dx) * (-uz) + (-haz_dz) * ux)
            in_rook_lane = (
                haz_valid
                & (haz_kind == HAZ_ROOK_CHARGE_LANE)
                & has_vel
                & (along >= -6.0)
                & (along <= 8.0)
                & (perp < haz_r + 0.5)
            )
            in_houndfire = (
                haz_valid
                & (haz_kind == HAZ_HOUNDFIRE_OR_FIRE)
                & (haz_dist < haz_r + 1.5)
            )
            in_danger_zone = (~is_done) & np.any(in_bishop_fx | in_rook_lane | in_houndfire, axis=1)
            rew -= np.where(in_danger_zone, cfg.hazard_stay_pen, 0.0).astype(np.float32)

    # 2b-i. Client-visible directional wall-push guard (`combat_v2`: causal walk verbs 0..7)
    if cfg.wall_push_pen > 0.0:
        is_walk_verb = (verbs == V_NONE) | ((verbs >= 1) & (verbs <= 7))
        walk_causal = (
            (~is_done)
            & is_walk_verb
            & (moves >= 1)
            & (moves <= NUM_RAYS)
            & ((pre_obs[:, SELF_OFFSET + 9] < 0.5) | (pre_obs[:, SELF_OFFSET + 13] > 0.5))
            & (pre_obs[:, SELF_OFFSET + 10] < 0.5)
            & (pre_obs[:, SELF_OFFSET + 12] < 0.5)
            & (pre_obs[:, SELF_OFFSET + 23] < 0.5)
        )
        if np.any(walk_causal):
            rays_pre = pre_obs[:, RAY_OFFSET : RAY_OFFSET + NUM_RAYS * RAY_FEAT_DIM].reshape(
                N, NUM_RAYS, RAY_FEAT_DIM
            )
            ray_idx = np.clip(moves.astype(np.int32) - 1, 0, NUM_RAYS - 1)
            dir_clr = rays_pre[np.arange(N), ray_idx, 0]
            push_frac = np.clip((0.12 - dir_clr) / 0.12, 0.0, 1.0)
            rew -= np.where(walk_causal & (dir_clr < 0.12), cfg.wall_push_pen * push_frac, 0.0).astype(
                np.float32
            )

    # 2b. Client-visible anti-stall penalty
    if cfg.stall_pen > 0.0:
        can_move_now = (
            (~is_done)
            & (pre_obs[:, SELF_OFFSET + 9] < 0.5)
            & (pre_obs[:, SELF_OFFSET + 10] < 0.5)
            & (pre_obs[:, SELF_OFFSET + 12] < 0.5)
            & (pre_obs[:, SELF_OFFSET + 23] < 0.5)
            & (post_obs[:, SELF_OFFSET + 9] < 0.5)
            & (post_obs[:, SELF_OFFSET + 10] < 0.5)
        )
        if np.any(can_move_now):
            active_vis = (
                (mobs_pre[:, :, 0] > 0.5)
                & (mobs_pre[:, :, 15] > 0.5)
                & (
                    (mobs_pre[:, :, 11] > 0.5)
                    | (mobs_pre[:, :, 12] > 0.5)
                    | (mobs_pre[:, :, 13] > 0.5)
                )
            )
            has_vis_mob = np.any(active_vis, axis=1)
            vis_dists = np.where(active_vis, mobs_pre[:, :, 4] * 25.0, np.inf)
            nearest_vis_dist = np.min(vis_dists, axis=1)
            post_speed = np.hypot(post_obs[:, SELF_OFFSET + 3], post_obs[:, SELF_OFFSET + 4]) * 8.0
            stalled_far = can_move_now & has_vis_mob & (nearest_vis_dist > 3.0) & (post_speed < 0.6)
            stalled_pin = (
                can_move_now
                & has_vis_mob
                & (verbs == V_NONE)
                & (moves >= 1)
                & (post_speed < 0.8)
            )
            rew -= np.where(stalled_far | stalled_pin, cfg.stall_pen, 0.0).astype(np.float32)

    # 2b-ii. Client-visible unengaged-stall guard
    if cfg.unengaged_stall_pen > 0.0:
        in_engage_or_clear = (
            (pre_obs[:, GOAL_OFFSET + GOAL_ENGAGE_TARGET] > 0.5)
            | (pre_obs[:, GOAL_OFFSET + GOAL_CLEAR_HOSTILES] > 0.5)
        )
        can_approach = (
            (~is_done)
            & in_engage_or_clear
            & (pre_obs[:, SELF_OFFSET + 16] > 0.5)  # lit
            & (pre_obs[:, SELF_OFFSET + 9] < 0.5)   # !busy
            & (pre_obs[:, SELF_OFFSET + 10] < 0.5)  # !attacking
            & (pre_obs[:, SELF_OFFSET + 12] < 0.5)  # !flinching
            & (pre_obs[:, SELF_OFFSET + 23] < 0.5)  # !electrocuted/frozen
        )
        if np.any(can_approach):
            mob_valid = mobs_pre[:, :, 0] > 0.5
            any_aggroed = np.any(mob_valid & (mobs_pre[:, :, 12] > 0.5), axis=1)
            unengaged_cand = (
                mob_valid
                & (mobs_pre[:, :, 15] > 0.5)
                & ((mobs_pre[:, :, 11] > 0.5) | (mobs_pre[:, :, 13] > 0.5))
            )
            has_unengaged = np.any(unengaged_cand, axis=1)
            cand_dists = np.where(unengaged_cand, mobs_pre[:, :, 4] * 25.0, np.inf)
            nearest_idx = np.argmin(cand_dists, axis=1)
            env_idx = np.arange(N)
            nearest_dist = cand_dists[env_idx, nearest_idx]
            rel_dx = mobs_pre[env_idx, nearest_idx, 2] * 25.0
            rel_dz = mobs_pre[env_idx, nearest_idx, 3] * 25.0
            safe_d = np.maximum(nearest_dist, 1e-4)
            ux = rel_dx / safe_d
            uz = rel_dz / safe_d
            pvx = post_obs[:, SELF_OFFSET + 3] * 8.0
            pvz = post_obs[:, SELF_OFFSET + 4] * 8.0
            closing_speed = pvx * ux + pvz * uz
            refuse_far = (
                has_unengaged
                & (nearest_dist > 4.0)
                & ((verbs == V_NONE) | is_atk)
                & (closing_speed < 1.5)
            )
            refuse_close = has_unengaged & (nearest_dist <= 4.0) & (~is_atk)
            refuse_offscreen = (~has_unengaged) & (~is_atk)
            refusing_engage = can_approach & (~any_aggroed) & (refuse_far | refuse_close | refuse_offscreen)
            rew -= np.where(refusing_engage, cfg.unengaged_stall_pen, 0.0).astype(np.float32)

    # 2c. Client-visible redundant-swap chatter guard (abstract `combat_v2`)
    holding_real_melee = pre_obs[:, SELF_OFFSET + 26 + HANDS_ROLE_MELEE] > 0.5
    if cfg.redundant_swap_pen > 0.0:
        equip_melee = verbs == V_EQUIP_BEST_WEAPON
        if np.any(holding_real_melee & equip_melee):
            eq_dmg = pre_obs[:, SELF_OFFSET + 30] * 60.0
            eq_hits_rem = pre_obs[:, SELF_OFFSET + 32] * 50.0
            best_inv_dmg = pre_obs[:, SELF_OFFSET + 36] * 60.0
            redundant_swap = holding_real_melee & equip_melee & (best_inv_dmg <= eq_dmg + 0.5) & (eq_hits_rem > 5.0)
            rew -= np.where(redundant_swap, cfg.redundant_swap_pen, 0.0).astype(np.float32)

    # 3. Dark unequip discipline (switching from light to weapon/speed when dark & needs_light)
    if cfg.dark_unequip_pen > 0.0:
        holding_light = pre_obs[:, SELF_OFFSET + 26 + HANDS_ROLE_LIGHT] > 0.5
        needs_light = pre_obs[:, SELF_OFFSET + 19] > 0.5
        glow_low = pre_obs[:, SELF_OFFSET + 18] < 0.05
        switching_wpn = (verbs == V_EQUIP_BEST_WEAPON) | (verbs == V_EQUIP_SPEED_ITEM)
        went_dark = (~is_done) & (post_obs[:, SELF_OFFSET + 16] < 0.5)
        rew -= np.where(holding_light & needs_light & glow_low & switching_wpn & went_dark, cfg.dark_unequip_pen, 0.0).astype(np.float32)

    # 3b. Darkness survival discipline
    if cfg.dark_step_pen > 0.0:
        in_dark = (~is_done) & (post_obs[:, SELF_OFFSET + 19] > 0.5) & (post_obs[:, SELF_OFFSET + 16] < 0.5)
        rew -= np.where(in_dark, cfg.dark_step_pen, 0.0).astype(np.float32)

    # 4. Overcraft & daylight torch-spam discipline (`combat_v2` abstract crafts)
    if cfg.overcraft_pen > 0.0:
        in_daylight = (pre_obs[:, SELF_OFFSET + 19] < 0.5) & (pre_obs[:, SELF_OFFSET + 16] > 0.5)
        over_torch = (verbs == V_CRAFT_TORCH) & ((pre_obs[:, SELF_OFFSET + 55] * 4.0 >= 1.5) | in_daylight)
        day_toss_torch = (verbs == V_TOSS_TORCH) & in_daylight
        over_armor = (verbs == V_CRAFT_ARMOR) & (
            (pre_obs[:, SELF_OFFSET + 47] * 4.0 >= 2.5) | (pre_obs[:, SELF_OFFSET + 49] * 4.0 >= 2.5)
        )
        over_wpn = (verbs == V_CRAFT_WEAPON) & (pre_obs[:, SELF_OFFSET + 39] * 4.0 >= 2.5) & (pre_obs[:, SELF_OFFSET + 32] * 50.0 > 10.0)
        rew -= np.where(over_torch | day_toss_torch | over_armor | over_wpn, cfg.overcraft_pen, 0.0).astype(np.float32)

    # 4b. Anti-craft-cancel-loop guard (voluntary early walk-cancel of in-progress craft; exempts completed
    # intermediate `rope` crafts in `sid=68` which run to full 30t / >=9 policy steps or unlock gear recipes!)
    if cfg.craft_cancel_pen > 0.0:
        pre_crafting = pre_obs[:, SELF_OFFSET + 13] > 0.5
        post_crafting = post_obs[:, SELF_OFFSET + 13] > 0.5
        post_flinch = (post_obs[:, SELF_OFFSET + 12] > 0.5) | (post_obs[:, SELF_OFFSET + 23] > 0.5)
        item_gained = (
            (post_obs[:, SELF_OFFSET + 55] > pre_obs[:, SELF_OFFSET + 55] + 0.05)
            | (post_obs[:, SELF_OFFSET + 47] > pre_obs[:, SELF_OFFSET + 47] + 0.05)
            | (post_obs[:, SELF_OFFSET + 49] > pre_obs[:, SELF_OFFSET + 49] + 0.05)
            | (post_obs[:, SELF_OFFSET + 39] > pre_obs[:, SELF_OFFSET + 39] + 0.05)
            | (post_obs[:, SELF_OFFSET + 43] > pre_obs[:, SELF_OFFSET + 43] + 0.1)
            | (post_obs[:, SELF_OFFSET + 45] > pre_obs[:, SELF_OFFSET + 45] + 0.1)
            | (post_obs[:, SELF_OFFSET + 31] > pre_obs[:, SELF_OFFSET + 31] + 0.1)
            | (post_obs[:, SELF_OFFSET + 63] > pre_obs[:, SELF_OFFSET + 63] + 0.5)
            | (post_obs[:, SELF_OFFSET + 64] > pre_obs[:, SELF_OFFSET + 64] + 0.5)
            | (post_obs[:, SELF_OFFSET + 65] > pre_obs[:, SELF_OFFSET + 65] + 0.5)
        )
        post_speed_cc = np.hypot(post_obs[:, SELF_OFFSET + 3], post_obs[:, SELF_OFFSET + 4]) * 8.0
        craft_full_steps = max(1, math.ceil(30 / max(1, int(ticks_per_step))))
        completed_full_craft = (
            (
                (craft_steps_pre >= craft_full_steps)
                | ((craft_steps_pre == craft_full_steps - 1) & (post_speed_cc <= 0.5))
            )
            if craft_steps_pre is not None
            else np.zeros((N,), dtype=bool)
        )
        craft_aborted = (
            (~is_done)
            & pre_crafting
            & (~post_crafting)
            & (~hit_detected)
            & (~post_flinch)
            & (~item_gained)
            & (~completed_full_craft)
        )
        rew -= np.where(craft_aborted, cfg.craft_cancel_pen, 0.0).astype(np.float32)

    # 4c. Anti-lantern & anti-torch toggle friction
    if cfg.lantern_toggle_pen > 0.0:
        is_drop_lan = verbs == V_DROP_LANTERN
        is_pick_lan = verbs == V_PICKUP_LANTERN
        needs_light = pre_obs[:, SELF_OFFSET + 19] > 0.5
        lan_pen = np.where(
            is_drop_lan & (~needs_light),
            2.0 * cfg.lantern_toggle_pen,
            np.where(is_drop_lan | is_pick_lan, cfg.lantern_toggle_pen, 0.0),
        )
        rew -= lan_pen.astype(np.float32)

    if cfg.torch_toggle_pen > 0.0:
        is_toss_torch = verbs == V_TOSS_TORCH
        is_pick_torch = verbs == V_PICKUP_TORCH
        needs_light = pre_obs[:, SELF_OFFSET + 19] > 0.5
        torch_pen = np.where(
            (is_toss_torch | is_pick_torch) & (~needs_light),
            2.0 * cfg.torch_toggle_pen,
            np.where(is_toss_torch | is_pick_torch, cfg.torch_toggle_pen, 0.0),
        )
        rew -= torch_pen.astype(np.float32)

    if cfg.weapon_torch_toggle_pen > 0.0:
        in_daylight_wt = (pre_obs[:, SELF_OFFSET + 19] < 0.5) & (pre_obs[:, SELF_OFFSET + 16] > 0.5)
        day_equip_torch = (~is_done) & (verbs == V_EQUIP_TORCH) & in_daylight_wt
        rew -= np.where(day_equip_torch, cfg.weapon_torch_toggle_pen, 0.0).astype(np.float32)

    # 5. Clean escape progress along explicit flee bearing in EVADE_AND_ESCAPE
    if cfg.escape_progress_coef > 0.0:
        in_escape = (~is_done) & (pre_obs[:, GOAL_OFFSET + GOAL_EVADE_AND_ESCAPE] > 0.5) & (pre_obs[:, GOAL_OFFSET + 6] > 0.5)
        if np.any(in_escape):
            fdx = pre_obs[:, GOAL_OFFSET + 4]
            fdz = pre_obs[:, GOAL_OFFSET + 5]
            vx = post_obs[:, SELF_OFFSET + 3]
            vz = post_obs[:, SELF_OFFSET + 4]
            align = np.clip(vx * fdx + vz * fdz, -1.0, 1.0)
            rew += np.where(in_escape, cfg.escape_progress_coef * align, 0.0).astype(np.float32)

    return rew.astype(np.float32), hit_detected


def compute_combat_shaping(
    pre_obs: np.ndarray,
    post_obs: np.ndarray,
    moves: np.ndarray,
    verbs: np.ndarray,
    rust_rew: np.ndarray,
    dones: np.ndarray,
    done_infos: list[dict[str, Any]],
    cfg: CombatRewardConfig,
    hwm_tracker: Optional[HwmMilestoneTracker] = None,
    step_hits_delta: Optional[np.ndarray] = None,
    step_kills_delta: Optional[np.ndarray] = None,
    step_armor_loss: Optional[np.ndarray] = None,
    craft_steps_pre: Optional[np.ndarray] = None,
    ticks_per_step: int = 3,
) -> np.ndarray:
    """Compute anti-reward-hacking outcome-dominant shaped rewards `[N]` from client-visible obs & infos."""
    N = pre_obs.shape[0]
    rew, hit_detected = _compute_combat_shaping_stateless(
        pre_obs,
        post_obs,
        moves,
        verbs,
        rust_rew,
        dones,
        cfg,
        step_hits_delta=step_hits_delta,
        step_armor_loss=step_armor_loss,
        craft_steps_pre=craft_steps_pre,
        ticks_per_step=ticks_per_step,
    )

    # 5b. 100% client-visible once-per-episode HWM milestones
    if hwm_tracker is not None:
        rew += hwm_tracker.step(
            pre_obs,
            post_obs,
            rust_rew,
            dones,
            hit_detected,
            cfg,
            verbs=verbs,
            step_hits_delta=step_hits_delta,
            step_kills_delta=step_kills_delta,
            ticks_per_step=ticks_per_step,
        )

    # 6. Outcome-dominant terminal reward & sharp low-hit quality bonus
    for info in done_infos:
        ei = int(info.get("env_idx", 0))
        if not (0 <= ei < N):
            continue
        if info.get("won"):
            hits = int(info.get("hits_taken", 0))
            rew[ei] += float(cfg.win_bonus + _low_hit_tier_bonus(hits, cfg.low_hit_win_bonus))
        elif info.get("escaped"):
            hits = int(info.get("hits_taken", 0))
            rew[ei] += float(cfg.escape_bonus + 0.5 * _low_hit_tier_bonus(hits, cfg.low_hit_win_bonus))
        elif info.get("died"):
            rew[ei] += float(cfg.death_pen)
        elif info.get("timed_out"):
            rew[ei] += float(cfg.timeout_pen)

    return rew.astype(np.float32)


def compute_combat_shaping_batch(
    obs_seq: np.ndarray,
    moves: np.ndarray,
    verbs: np.ndarray,
    rust_rew: np.ndarray,
    dones: np.ndarray,
    step_done_infos: list[list[dict[str, Any]]],
    cfg: CombatRewardConfig,
    hwm_tracker: Optional[HwmMilestoneTracker] = None,
    step_hits_delta: Optional[np.ndarray] = None,
    step_kills_delta: Optional[np.ndarray] = None,
    step_armor_loss: Optional[np.ndarray] = None,
    craft_steps_pre: Optional[np.ndarray] = None,
    ticks_per_step: int = 3,
) -> np.ndarray:
    """Vectorized `[T, N]` batch shaping pass over a completed rollout (`obs_seq` shape `[T + 1, N, OBS_DIM]`).

    Runs the exact same `_compute_combat_shaping_stateless()` core ONCE over flattened `[T * N]` views,
    then applies terminal bonuses and `hwm_tracker.step_batch()` — bit-identical to `T` step calls.
    """
    T, N = rust_rew.shape
    M = T * N
    pre_flat = obs_seq[:T].reshape(M, OBS_DIM)
    post_flat = obs_seq[1:].reshape(M, OBS_DIM)
    rew_flat, hit_flat = _compute_combat_shaping_stateless(
        pre_flat,
        post_flat,
        moves.reshape(M),
        verbs.reshape(M),
        rust_rew.reshape(M),
        dones.reshape(M),
        cfg,
        step_hits_delta=step_hits_delta.reshape(M) if step_hits_delta is not None else None,
        step_armor_loss=step_armor_loss.reshape(M) if step_armor_loss is not None else None,
        craft_steps_pre=craft_steps_pre.reshape(M) if craft_steps_pre is not None else None,
        ticks_per_step=ticks_per_step,
    )
    rew_tn = rew_flat.reshape(T, N)
    hit_tn = hit_flat.reshape(T, N)

    if hwm_tracker is not None:
        rew_tn += hwm_tracker.step_batch(
            obs_seq,
            rust_rew,
            dones,
            hit_tn,
            cfg,
            verbs=verbs,
            step_hits_delta=step_hits_delta,
            step_kills_delta=step_kills_delta,
            ticks_per_step=ticks_per_step,
        )

    for t in range(T):
        infos_t = step_done_infos[t]
        if not infos_t:
            continue
        for info in infos_t:
            ei = int(info.get("env_idx", 0))
            if not (0 <= ei < N):
                continue
            if info.get("won"):
                hits = int(info.get("hits_taken", 0))
                rew_tn[t, ei] += float(cfg.win_bonus + _low_hit_tier_bonus(hits, cfg.low_hit_win_bonus))
            elif info.get("escaped"):
                hits = int(info.get("hits_taken", 0))
                rew_tn[t, ei] += float(cfg.escape_bonus + 0.5 * _low_hit_tier_bonus(hits, cfg.low_hit_win_bonus))
            elif info.get("died"):
                rew_tn[t, ei] += float(cfg.death_pen)
            elif info.get("timed_out"):
                rew_tn[t, ei] += float(cfg.timeout_pen)

    return rew_tn.astype(np.float32)


# ---------------------------------------------------------------------------
# 3-Stage Curriculum & PFSP Hard-Slice Scheduler
# ---------------------------------------------------------------------------


EXCLUDED_SCENARIO_IDS: frozenset[int] = frozenset({24})  # `s1_monkey_normal`: ordinary splumonkeys are never hunted

STAGE_SCENARIO_RANGES: dict[int, tuple[int, int]] = {
    1: (0, 40),
    2: (0, 60),
    3: (0, SCENARIO_COUNT),
}
STAGE1_EXTRA_SCENARIO_IDS: tuple[int, ...] = (76, 77, 84)
STAGE2_EXTRA_SCENARIO_IDS: tuple[int, ...] = (68, 69, 70, 71, 72, 73, 74, 78, 79, 80, 81, 82, 83, 85, 86)
STAGE3_EXTRA_SCENARIO_IDS: tuple[int, ...] = (75,)


@dataclass
class CurriculumScheduler:
    """Manages `--stage 1|2|3|auto` progression + smooth rolling-train PFSP across ALL stage scenarios.

    Tracks per-scenario rolling EMAs of win rate and clean low-hit rate (`hits <= 1`) across EVERY
    scenario ID in the active stage, never zeroing unseen scenarios and capping weights strictly to
    `[min_weight, max_weight]` (`[0.5, 2.5]`) to prevent distribution shocks or species forgetting.
    """

    mode: str = "auto"  # "1", "2", "3", or "auto"
    shard: str = "all"  # "all", "surface", or "caves"
    current_stage: int = 1
    ema_alpha: float = 0.05
    min_weight: float = 0.5
    max_weight: float = 2.5
    ticks_per_step: int = 3
    rtt_mean_ms: float = 210.0
    rtt_jitter_ms: float = 70.0
    scenario_weight_mults: Optional[dict[int, float]] = None
    # Optional `rev 13` training-only Rust shaping hooks (strictly None/OFF by default for Val & Locked Test!)
    glass_cannon_mode: Optional[bool] = None
    glass_cannon_hit_penalty: Optional[float] = None
    glass_cannon_zero_hit_bonus: Optional[float] = None
    glass_cannon_max_hits: Optional[int] = None
    swap_thrash_penalty: Optional[float] = None
    craft_waste_penalty: Optional[float] = None
    ema_win: dict[int, float] = field(default_factory=dict)
    ema_clean: dict[int, float] = field(default_factory=dict)
    scenario_weights: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mode in ("1", "2", "3"):
            self.current_stage = int(self.mode)
        elif self.mode != "auto":
            raise ValueError(f"stage mode must be '1', '2', '3', or 'auto', got {self.mode!r}")
        self._ensure_stage_scenarios()
        self._recompute_weights()

    def _active_scenario_ids(self) -> list[int]:
        if self.current_stage == 1:
            ids = list(range(0, 40)) + list(STAGE1_EXTRA_SCENARIO_IDS)
        elif self.current_stage == 2:
            ids = list(range(0, 60)) + list(STAGE1_EXTRA_SCENARIO_IDS) + list(STAGE2_EXTRA_SCENARIO_IDS)
        else:
            lo, hi = STAGE_SCENARIO_RANGES.get(self.current_stage, (0, 40))
            ids = list(range(lo, hi))
        if str(self.shard or "all").strip().lower() not in ("all", ""):
            allowed = set(get_shard_scenario_ids(self.shard))
            ids = [sid for sid in ids if sid in allowed]
        return [sid for sid in ids if sid not in EXCLUDED_SCENARIO_IDS]

    def _ensure_stage_scenarios(self) -> None:
        for sid in self._active_scenario_ids():
            self.ema_win.setdefault(sid, 0.5)
            self.ema_clean.setdefault(sid, 0.25)

    def _recompute_weights(self) -> None:
        self._ensure_stage_scenarios()
        active_ids = self._active_scenario_ids()
        raw: dict[int, float] = {}
        span = self.max_weight - self.min_weight
        for sid in active_ids:
            w_rate = max(0.0, min(1.0, float(self.ema_win.get(sid, 0.5))))
            c_rate = max(0.0, min(1.0, float(self.ema_clean.get(sid, 0.25))))
            # Combine win deficit (65%) and low-hit deficit (35%) smoothly in [min_weight, max_weight]
            difficulty = 0.65 * (1.0 - w_rate) + 0.35 * (1.0 - c_rate)
            raw[sid] = self.min_weight + span * (difficulty ** 2)

        # Preserve stage-mix proportions in Stage 2 (30/70) and Stage 3 (30/35/35) while keeping all weights positive
        s1_set = set(range(0, 40)) | set(STAGE1_EXTRA_SCENARIO_IDS)
        s2_set = set(range(40, 60)) | set(STAGE2_EXTRA_SCENARIO_IDS)
        if self.current_stage == 2:
            s1_sum = sum(raw[i] for i in active_ids if i in s1_set)
            s2_sum = sum(raw[i] for i in active_ids if i in s2_set)
            if s1_sum > 0 and s2_sum > 0:
                scale1 = 0.30 / s1_sum
                scale2 = 0.70 / s2_sum
                raw = {i: (raw[i] * (scale1 if i in s1_set else scale2)) for i in active_ids}
        elif self.current_stage == 3:
            s1_sum = sum(raw[i] for i in active_ids if i in s1_set)
            s2_sum = sum(raw[i] for i in active_ids if i in s2_set)
            s3_sum = sum(raw[i] for i in active_ids if (i not in s1_set) and (i not in s2_set))
            if s1_sum > 0 and s2_sum > 0 and s3_sum > 0:
                raw = {
                    i: raw[i] * (
                        (0.30 / s1_sum)
                        if i in s1_set
                        else ((0.35 / s2_sum) if i in s2_set else (0.35 / s3_sum))
                    )
                    for i in active_ids
                }

        # Optional explicit per-scenario priority multipliers (e.g. focused surgical polish / downweighting excluded slices)
        if self.scenario_weight_mults:
            raw = {
                i: max(1e-5, raw[i] * max(0.0, float(self.scenario_weight_mults.get(i, 1.0))))
                for i in active_ids
            }

        # Re-normalize average weight to ~1.0 (in Stage 1 strictly within [min_weight, max_weight] when unmultiplied)
        if self.current_stage == 1 and not self.scenario_weight_mults:
            self.scenario_weights = {
                str(sid): round(max(self.min_weight, min(self.max_weight, raw[sid])), 4)
                for sid in active_ids
            }
        else:
            mean_w = sum(raw.values()) / max(1, len(raw))
            self.scenario_weights = {
                str(sid): round(max(1e-4, raw[sid] / max(1e-9, mean_w)), 4)
                for sid in active_ids
            }

    def observe_train_episodes(self, done_infos: list[dict[str, Any]]) -> None:
        """Update per-scenario rolling EMAs from completed training episodes (zero starvation)."""
        if not done_infos:
            return
        a = float(self.ema_alpha)
        active_set = set(self._active_scenario_ids())
        changed = False
        for info in done_infos:
            sid = int(info.get("scenario_id", -1))
            if sid not in active_set:
                continue
            won = 1.0 if (info.get("won") or info.get("escaped")) else 0.0
            clean = 1.0 if (won > 0.5 and int(info.get("hits_taken", 99)) <= 1) else 0.0
            self.ema_win[sid] = (1.0 - a) * self.ema_win.get(sid, 0.5) + a * won
            self.ema_clean[sid] = (1.0 - a) * self.ema_clean.get(sid, 0.25) + a * clean
            changed = True
        if changed:
            self._recompute_weights()

    def update_from_val_report(self, val_report: dict[str, Any]) -> tuple[bool, int]:
        """Advance stage (when mode=='auto') from Val eval; PFSP weights stay smoothly driven by rolling EMAs.
        Returns `(stage_changed, current_stage)`."""
        tiers = val_report.get("tiers") or {}
        buried = val_report.get("buried_verbs") or []
        old_stage = self.current_stage

        if self.mode == "auto":
            s1 = tiers.get("singles")
            g2 = tiers.get("groups")
            if self.current_stage == 1 and s1 is not None:
                if float(s1["win_rate"]) >= 0.92 and len(buried) == 0:
                    self.current_stage = 2
            elif self.current_stage == 2 and s1 is not None and g2 is not None:
                if (
                    float(s1["win_rate"]) >= 0.95
                    and float(s1["avg_hits_taken"]) <= 1.0
                    and float(g2["win_rate"]) >= 0.88
                ):
                    self.current_stage = 3

        if self.current_stage != old_stage:
            self._recompute_weights()
        return self.current_stage != old_stage, self.current_stage

    def make_sim_config(self) -> CombatSimConfig:
        self._recompute_weights()
        jit = max(0.0, float(self.rtt_jitter_ms))
        mean = max(0.0, float(self.rtt_mean_ms))
        return CombatSimConfig(
            stage=self.current_stage,
            split="train",
            auto_reset=True,
            randomize=True,
            rtt_mean_ms=mean,
            rtt_jitter_ms=jit,
            rtt_min_ms=max(0.0, mean - jit),
            rtt_max_ms=mean + jit,
            ticks_per_step=int(self.ticks_per_step),
            max_steps=None,
            scenario_weights=self.scenario_weights or None,
            glass_cannon_mode=self.glass_cannon_mode,
            glass_cannon_hit_penalty=self.glass_cannon_hit_penalty,
            glass_cannon_zero_hit_bonus=self.glass_cannon_zero_hit_bonus,
            glass_cannon_max_hits=self.glass_cannon_max_hits,
            swap_thrash_penalty=self.swap_thrash_penalty,
            craft_waste_penalty=self.craft_waste_penalty,
        )


# ---------------------------------------------------------------------------
# Vectorized Recurrent PPO Training Loop
# ---------------------------------------------------------------------------


def train_ppo(
    run_name: str,
    *,
    stage: str = "auto",
    shard: str = "all",
    hidden_dim: int = 256,
    d_model: int = 128,
    num_attn_layers: int = 2,
    use_gru: bool = True,
    total_steps: int = 10_000_000,
    num_envs: int = 128,
    num_threads: int = 8,
    rollout_len: int = 128,
    bptt_len: int = 64,
    ppo_epochs: int = 4,
    num_minibatches: int = 4,
    lr: float = 2.5e-4,
    lr_end: float = 3e-5,
    gamma: float = 0.999,
    gae_lambda: float = 0.95,
    clip_coef: float = 0.2,
    vf_coef: float = 0.25,
    ent_move_coef: float = 0.004,
    ent_move_end: Optional[float] = None,
    ent_move_decay_start: float = 0.0,
    ent_verb_coef: float = 0.005,
    ent_verb_end: Optional[float] = None,
    ent_end_mult: float = 0.20,
    kl_init_coef: float = 0.0,
    kl_decay_frac: float = 0.20,
    kl_floor_coef: float = 0.0,
    kl_floor_end_frac: float = 0.75,
    kl_zero_frac: float = 1.0,
    cosine_lr: bool = False,
    max_grad_norm: float = 0.5,
    target_kl: float = 0.015,
    pfsp_sync_every: int = 10,
    pfsp_max_weight: float = 2.5,
    scenario_weight_mults: Optional[dict[int, float]] = None,
    eval_every: int = 50,
    eval_seeds_per_tier: int = 80,
    ticks_per_step: int = 3,
    rtt_mean_ms: Optional[float] = None,
    rtt_jitter_ms: Optional[float] = None,
    eval_rtt_ms: Optional[float] = None,
    eval_rtt_jitter_ms: Optional[float] = None,
    seed: int = 42,
    out_dir: Path | str = Path(".local/combat_train"),
    init_ckpt: Optional[Path | str] = None,
    resume_ckpt: Optional[Path | str] = None,
    ref_ckpt: Optional[Path | str] = None,
    allow_obs_expand: bool = False,
    model_override: Optional[Any] = None,
    unbury_verbs: bool = False,
    verb_bias_floor: Optional[float] = -6.0,
    # Optional Auxiliary Human Demo BC/KL regularization (`r6`, gracefully disabled if unset/missing)
    human_demos_dir: Optional[Path | str] = None,
    human_bc_coef: float = 0.0,
    human_bc_batch: int = 16,
    human_bc_seq_len: int = 32,
    human_bc_include_runs: tuple[str, ...] = ("human-beefalo_pair-axe-try2",),
    human_bc_label_smoothing: float = 0.02,
    # Optional `rev 13` Glass-Cannon & hygiene Rust shaping pass-through (strictly OFF by default!)
    glass_cannon_mode: Optional[bool] = None,
    glass_cannon_hit_penalty: Optional[float] = None,
    glass_cannon_zero_hit_bonus: Optional[float] = None,
    glass_cannon_max_hits: Optional[int] = None,
    swap_thrash_penalty: Optional[float] = None,
    craft_waste_penalty: Optional[float] = None,
    lantern_loop_pen: Optional[float] = None,
    focus_fire_bonus: Optional[float] = None,
    device_str: str = "auto",
    reward_cfg: Optional[CombatRewardConfig] = None,
    lib_path: Optional[Path | str] = None,
    env_factory: Optional[Callable[[CombatSimConfig, int], Any]] = None,
    stop_after_update: Optional[int] = None,
) -> Path:
    """Run FastStack vectorized recurrent PPO and return path to `best.pt` (or `latest.pt`)."""
    if init_ckpt and resume_ckpt:
        raise ValueError("Specify at most one of init_ckpt or resume_ckpt")
    if num_envs < 1 or num_minibatches < 1 or num_envs % num_minibatches != 0:
        raise ValueError(f"num_envs ({num_envs}) must be divisible by num_minibatches ({num_minibatches})")
    if rollout_len < 1 or bptt_len < 1 or rollout_len % bptt_len != 0:
        raise ValueError(f"rollout_len ({rollout_len}) must be divisible by bptt_len ({bptt_len})")

    rcfg = copy.deepcopy(reward_cfg) if reward_cfg is not None else CombatRewardConfig()
    if lantern_loop_pen is not None:
        rcfg.lantern_loop_pen = float(lantern_loop_pen)
    if focus_fire_bonus is not None:
        rcfg.focus_fire_bonus = float(focus_fire_bonus)
    rcfg.validate()

    torch.manual_seed(seed)
    np.random.seed(seed)
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    use_bf16 = configure_torch_fast(device)

    run_dir = Path(out_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = run_dir / "best.pt"
    latest_ckpt = run_dir / "latest.pt"
    metrics_path = run_dir / "metrics.jsonl"

    eff_train_rtt = float(rtt_mean_ms) if rtt_mean_ms is not None else (55.0 if int(ticks_per_step) == 2 else 210.0)
    eff_train_jit = float(rtt_jitter_ms) if rtt_jitter_ms is not None else (30.0 if int(ticks_per_step) == 2 else 70.0)
    eff_eval_rtt = float(eval_rtt_ms) if eval_rtt_ms is not None else (50.0 if int(ticks_per_step) == 2 else 200.0)
    eff_eval_jit = float(eval_rtt_jitter_ms) if eval_rtt_jitter_ms is not None else (20.0 if int(ticks_per_step) == 2 else 40.0)

    curriculum = CurriculumScheduler(
        mode=str(stage),
        shard=str(shard),
        max_weight=float(pfsp_max_weight),
        ticks_per_step=int(ticks_per_step),
        rtt_mean_ms=eff_train_rtt,
        rtt_jitter_ms=eff_train_jit,
        scenario_weight_mults=dict(scenario_weight_mults) if scenario_weight_mults is not None else None,
        glass_cannon_mode=glass_cannon_mode,
        glass_cannon_hit_penalty=glass_cannon_hit_penalty,
        glass_cannon_zero_hit_bonus=glass_cannon_zero_hit_bonus,
        glass_cannon_max_hits=glass_cannon_max_hits,
        swap_thrash_penalty=swap_thrash_penalty,
        craft_waste_penalty=craft_waste_penalty,
    )
    ref_model: Optional[CombatActorCritic] = None
    start_update = 0
    global_steps = 0
    best_stage = curriculum.current_stage
    best_score_by_stage: dict[int, tuple[float, float]] = {}
    best_score = (-1.0, -1e9)  # (val_win_rate, -val_avg_hits) for `best_stage`

    def _save_policy_ckpt(
        path: Path | str,
        mdl: Any,
        metadata: Optional[dict[str, Any]] = None,
        training_state: Optional[dict[str, Any]] = None,
    ) -> None:
        if hasattr(mdl, "arch_variant"):
            from .lua_student import save_lua_student_checkpoint

            save_lua_student_checkpoint(path, mdl, metadata=metadata, training_state=training_state)
        else:
            save_checkpoint(path, mdl, metadata=metadata, training_state=training_state)

    if model_override is not None:
        model = model_override.to(device)
        if unbury_verbs:
            ub_info = unbury_utility_verbs(model)
            print(f"[PPO:{run_name}] Surgical logit unburying applied: {ub_info}", flush=True)
        if kl_init_coef > 0.0:
            ref_model = copy.deepcopy(model).to(device)
            ref_model.eval()
            for p in ref_model.parameters():
                p.requires_grad_(False)
    elif resume_ckpt is not None:
        raw_peek = torch.load(Path(resume_ckpt), map_location="cpu", weights_only=True)
        if raw_peek.get("kind") == "combat_lua_student":
            from .lua_student import load_lua_student_checkpoint_with_training_state

            model, _, ts = load_lua_student_checkpoint_with_training_state(
                resume_ckpt, device=device, require_full=True
            )
        else:
            model, _, ts = load_checkpoint_with_training_state(resume_ckpt, device=device, require_full=True)
        del raw_peek
        assert ts is not None
        start_update = int(ts.get("update", 0))
        global_steps = int(ts.get("global_steps", 0))
        curriculum.current_stage = int(ts.get("stage", curriculum.current_stage))
        if isinstance(ts.get("ema_win"), dict):
            curriculum.ema_win = {int(k): float(v) for k, v in ts["ema_win"].items()}
        if isinstance(ts.get("ema_clean"), dict):
            curriculum.ema_clean = {int(k): float(v) for k, v in ts["ema_clean"].items()}
        curriculum._recompute_weights()
        best_stage = int(ts.get("best_stage", curriculum.current_stage))
        if isinstance(ts.get("best_score_by_stage"), dict):
            for sk, sv in ts["best_score_by_stage"].items():
                if isinstance(sv, (list, tuple)) and len(sv) == 2:
                    best_score_by_stage[int(sk)] = (float(sv[0]), float(sv[1]))
        saved_best = ts.get("best_score")
        if isinstance(saved_best, (list, tuple)) and len(saved_best) == 2:
            best_score = (float(saved_best[0]), float(saved_best[1]))
            best_score_by_stage.setdefault(best_stage, best_score)
        # #219 P1-3 fix: restore frozen KL reference policy across --resume!
        if kl_init_coef > 0.0:
            ref_model = copy.deepcopy(model).to(device)
            if isinstance(ts.get("ref_state_dict"), dict):
                ref_model.load_state_dict(ts["ref_state_dict"])
            ref_model.eval()
            for p in ref_model.parameters():
                p.requires_grad_(False)
    elif init_ckpt is not None:
        raw_peek = torch.load(Path(init_ckpt), map_location="cpu", weights_only=True)
        is_lua_student_ckpt = raw_peek.get("kind") == "combat_lua_student"
        del raw_peek
        if is_lua_student_ckpt:
            from .lua_student import load_lua_student_checkpoint

            model, init_meta = load_lua_student_checkpoint(
                init_ckpt,
                device=device,
                allow_engine_fingerprint_mismatch=True,
                allow_obs_expand=bool(allow_obs_expand),
            )
        else:
            model, init_meta = load_checkpoint(
                init_ckpt,
                device=device,
                allow_engine_fingerprint_mismatch=True,
                allow_obs_expand=bool(allow_obs_expand),
            )
        loaded_fp = init_meta.get("loaded_engine_fingerprint") or init_meta.get("engine_fingerprint")
        from . import EXPECTED_ENGINE_FINGERPRINT

        if init_meta.get("expanded_obs_dim") is not None:
            print(
                f"[PPO:{run_name}] Zero-column warm-start expanded obs_dim: "
                f"{init_meta['expanded_obs_dim'][0]} -> {init_meta['expanded_obs_dim'][1]}",
                flush=True,
            )
        if loaded_fp is not None and int(loaded_fp) != int(EXPECTED_ENGINE_FINGERPRINT):
            print(
                f"[PPO:{run_name}] Warm-starting weights across engine revision: "
                f"0x{int(loaded_fp):016x} -> 0x{int(EXPECTED_ENGINE_FINGERPRINT):016x} "
                f"(saved checkpoints will stamp new rev 13 fingerprint)",
                flush=True,
            )
        if unbury_verbs:
            ub_info = unbury_utility_verbs(model)
            print(f"[PPO:{run_name}] Surgical logit unburying applied: {ub_info}", flush=True)
        if kl_init_coef > 0.0 and ref_ckpt is None:
            ref_model = copy.deepcopy(model).to(device)
            ref_model.eval()
            for p in ref_model.parameters():
                p.requires_grad_(False)
    else:
        model = CombatActorCritic(
            d_model=d_model,
            hidden_dim=hidden_dim,
            num_attn_layers=num_attn_layers,
            use_gru=use_gru,
        ).to(device)

    # Optional explicit frozen `--ref-ckpt` (supports `--allow-obs-expand` `rev 12 -> rev 14`!)
    if ref_ckpt is not None and kl_init_coef > 0.0:
        ref_peek = torch.load(Path(ref_ckpt), map_location="cpu", weights_only=True)
        ref_is_lua = ref_peek.get("kind") == "combat_lua_student"
        del ref_peek
        if ref_is_lua:
            from .lua_student import load_lua_student_checkpoint

            ref_model, ref_meta = load_lua_student_checkpoint(
                ref_ckpt,
                device=device,
                allow_engine_fingerprint_mismatch=True,
                allow_obs_expand=bool(allow_obs_expand),
            )
        else:
            ref_model, ref_meta = load_checkpoint(
                ref_ckpt,
                device=device,
                allow_engine_fingerprint_mismatch=True,
                allow_obs_expand=bool(allow_obs_expand),
            )
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)
        print(
            f"[PPO:{run_name}] Loaded explicit KL ref_model from {ref_ckpt} "
            f"(expanded={ref_meta.get('expanded_obs_dim')}, sp={ref_meta.get('resized_species_emb')})",
            flush=True,
        )

    optimizer = make_adam_fast(model.parameters(), lr=lr, eps=1e-5, device=device)
    if resume_ckpt is not None and ts is not None and "optimizer" in ts:
        optimizer.load_state_dict(ts["optimizer"])

    # Optional Auxiliary Human Demo BC/KL batcher (strictly disabled when unset or local demos absent)
    human_batcher = None
    if human_demos_dir is not None and str(human_demos_dir).strip() and float(human_bc_coef) > 0.0:
        from .human_demos import HumanDemoBatcher, compute_human_bc_loss, load_human_demo_dataset

        h_eps = load_human_demo_dataset(
            Path(human_demos_dir),
            verdicts=("keep",),
            include_run_ids=human_bc_include_runs,
            shard=str(shard),
        )
        if h_eps:
            human_batcher = HumanDemoBatcher(
                h_eps,
                seq_len=int(human_bc_seq_len),
                batch_size=int(human_bc_batch),
                device=device,
                seed=int(seed) + 777,
            )
            print(
                f"[PPO:{run_name}] Auxiliary Human BC enabled: {len(h_eps)} demos "
                f"({human_batcher.total_steps:,} steps), coef={human_bc_coef}, "
                f"batch={human_bc_batch}x{human_bc_seq_len}",
                flush=True,
            )
        else:
            print(
                f"[PPO:{run_name}] --human-demos-dir={human_demos_dir!r} has 0 demos; skipping auxiliary Human BC.",
                flush=True,
            )

    batch_steps = num_envs * rollout_len
    num_updates = max(1, (total_steps + batch_steps - 1) // batch_steps)
    envs_per_mb = num_envs // num_minibatches

    # Pre-allocate GPU rollout tensors (100% GPU-resident GAE & minibatches)
    b_obs = torch.zeros((rollout_len, num_envs, OBS_DIM), dtype=torch.float32, device=device)
    b_mm = torch.zeros((rollout_len, num_envs, MOVE_ACTIONS), dtype=torch.uint8, device=device)
    b_vm = torch.zeros((rollout_len, num_envs, VERB_ACTIONS), dtype=torch.uint8, device=device)
    b_mact = torch.zeros((rollout_len, num_envs), dtype=torch.int64, device=device)
    b_vact = torch.zeros((rollout_len, num_envs), dtype=torch.int64, device=device)
    b_logp = torch.zeros((rollout_len, num_envs), dtype=torch.float32, device=device)
    b_val = torch.zeros((rollout_len, num_envs), dtype=torch.float32, device=device)
    b_rew = torch.zeros((rollout_len, num_envs), dtype=torch.float32, device=device)
    b_done = torch.zeros((rollout_len, num_envs), dtype=torch.float32, device=device)
    b_prev_done = torch.zeros((rollout_len, num_envs), dtype=torch.float32, device=device)
    b_h_init = (
        torch.zeros((rollout_len // bptt_len, 1, num_envs, model.hidden_dim), dtype=torch.float32, device=device)
        if model.use_gru
        else None
    )
    use_ref_cache = ref_model is not None and kl_init_coef > 0.0
    b_ref_m_logp = (
        torch.empty((rollout_len, num_envs, MOVE_ACTIONS), dtype=torch.float32, device=device)
        if use_ref_cache
        else None
    )
    b_ref_v_logp = (
        torch.empty((rollout_len, num_envs, VERB_ACTIONS), dtype=torch.float32, device=device)
        if use_ref_cache
        else None
    )
    unbury_idx_t = torch.tensor(STAGE2_UNBURY_VERBS, dtype=torch.long, device=device)

    # Pre-allocate pinned CPU staging buffers (eliminates per-step `obs_np.copy()` & `.cpu()` allocs!)
    pin_mem = device.type == "cuda"
    cpu_obs_t = torch.empty((rollout_len + 1, num_envs, OBS_DIM), dtype=torch.float32, pin_memory=pin_mem)
    cpu_obs_np = cpu_obs_t.numpy()
    mm_pin_t = torch.empty((num_envs, MOVE_ACTIONS), dtype=torch.uint8, pin_memory=pin_mem)
    mm_pin_np = mm_pin_t.numpy()
    vm_pin_t = torch.empty((num_envs, VERB_ACTIONS), dtype=torch.uint8, pin_memory=pin_mem)
    vm_pin_np = vm_pin_t.numpy()
    pd_pin_t = torch.empty((num_envs,), dtype=torch.float32, pin_memory=pin_mem)
    pd_pin_np = pd_pin_t.numpy()
    acts_pin_t = torch.empty((2, num_envs), dtype=torch.uint8, pin_memory=pin_mem)
    acts_pin_np = acts_pin_t.numpy()
    cpu_m_buf = np.empty((rollout_len, num_envs), dtype=np.uint8)
    cpu_v_buf = np.empty((rollout_len, num_envs), dtype=np.uint8)
    cpu_rust_rew = np.empty((rollout_len, num_envs), dtype=np.float32)
    cpu_dones = np.empty((rollout_len, num_envs), dtype=np.uint8)
    cpu_craft_steps = np.empty((rollout_len, num_envs), dtype=np.int32)
    cpu_hits_delta = np.empty((rollout_len, num_envs), dtype=np.int32)
    cpu_kills_delta = np.empty((rollout_len, num_envs), dtype=np.int32)
    cpu_armor_loss = np.empty((rollout_len, num_envs), dtype=np.float32)

    if env_factory is None:
        def _make_env(cfg: CombatSimConfig, n: int) -> CombatVecEnv:
            return CombatVecEnv(num_envs=n, num_threads=num_threads, config=cfg, lib_path=lib_path)
        factory = _make_env
    else:
        factory = env_factory

    sim_cfg = curriculum.make_sim_config()
    rollout_graph: Optional[CUDAGraphRolloutRunner] = (
        CUDAGraphRolloutRunner(model, num_envs=num_envs, use_bf16=use_bf16)
        if device.type == "cuda"
        else None
    )
    t_train0 = time.perf_counter()

    with factory(sim_cfg, num_envs) as env:
        init_seeds = np.arange(
            TRAIN_SEED_MIN + seed * 1000,
            TRAIN_SEED_MIN + seed * 1000 + num_envs,
            dtype=np.uint64,
        )
        obs_np, mm_np, vm_np = env.reset(init_seeds)
        hidden = model.init_hidden(num_envs, device)
        ref_hidden = ref_model.init_hidden(num_envs, device) if ref_model is not None else None
        prev_done_np = np.zeros((num_envs,), dtype=np.float32)
        hwm_tracker = HwmMilestoneTracker(num_envs)
        prev_hits_ep = np.zeros((num_envs,), dtype=np.int32)
        prev_kills_ep = np.zeros((num_envs,), dtype=np.int32)
        prev_armor_lost_ep = np.zeros((num_envs,), dtype=np.float32)
        craft_steps_ep = np.zeros((num_envs,), dtype=np.int32)
        has_step_counters = hasattr(env, "step_info_arrays")

        for upd in range(start_update + 1, num_updates + 1):
            frac = (upd - 1) / max(1, num_updates - 1)
            if cosine_lr:
                cur_lr = lr_end + 0.5 * (lr - lr_end) * (1.0 + math.cos(math.pi * frac))
            else:
                cur_lr = lr + (lr_end - lr) * frac
            ent_mult = 1.0 + (ent_end_mult - 1.0) * frac
            if ent_move_end is not None:
                ds = min(max(float(ent_move_decay_start), 0.0), 0.999)
                m_prog = 0.0 if frac <= ds else (frac - ds) / (1.0 - ds)
                cur_ent_m = ent_move_coef + (float(ent_move_end) - ent_move_coef) * m_prog
            else:
                cur_ent_m = ent_move_coef * ent_mult
            if ent_verb_end is not None:
                cur_ent_v = ent_verb_coef + (float(ent_verb_end) - ent_verb_coef) * frac
            else:
                cur_ent_v = ent_verb_coef * ent_mult
            cur_kl = (
                compute_scheduled_kl(
                    frac,
                    kl_init_coef=kl_init_coef,
                    kl_decay_frac=kl_decay_frac,
                    kl_floor_coef=kl_floor_coef,
                    kl_floor_end_frac=kl_floor_end_frac,
                    kl_zero_frac=kl_zero_frac,
                )
                if (ref_model is not None and kl_init_coef > 0.0)
                else 0.0
            )
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            # --- 1. Fast Rollout Collection (zero per-step shaping / ref_model / copies) ---
            t_roll0 = time.perf_counter()
            model.eval()
            if rollout_graph is not None:
                rollout_graph.ensure_valid()
            ep_wins = 0
            ep_done_cnt = 0
            ep_hits_sum = 0.0
            step_done_infos: list[list[dict[str, Any]]] = []

            for t in range(rollout_len):
                np.copyto(cpu_obs_np[t], obs_np)
                np.copyto(mm_pin_np, mm_np)
                np.copyto(vm_pin_np, vm_np)
                np.copyto(pd_pin_np, prev_done_np)

                b_obs[t].copy_(cpu_obs_t[t], non_blocking=True)
                b_mm[t].copy_(mm_pin_t, non_blocking=True)
                b_vm[t].copy_(vm_pin_t, non_blocking=True)
                b_prev_done[t].copy_(pd_pin_t, non_blocking=True)

                if hidden is not None and np.any(prev_done_np > 0.5):
                    hidden = hidden * (1.0 - b_prev_done[t]).view(1, num_envs, 1)
                if b_h_init is not None and (t % bptt_len == 0):
                    assert hidden is not None
                    b_h_init[t // bptt_len].copy_(hidden)

                if rollout_graph is not None:
                    m_act, v_act, logp, val, hidden = rollout_graph.step(b_obs[t], b_mm[t], b_vm[t], hidden)
                else:
                    with make_autocast(device, use_bf16):
                        m_act, v_act, logp, val, hidden = model.rollout_step(b_obs[t], b_mm[t], b_vm[t], hidden)

                b_mact[t] = m_act
                b_vact[t] = v_act
                b_logp[t] = logp
                b_val[t] = val

                acts_pin_t.copy_(torch.stack((m_act, v_act), dim=0).to(dtype=torch.uint8))
                m_np, v_np = acts_pin_np[0], acts_pin_np[1]
                np.copyto(cpu_m_buf[t], m_np)
                np.copyto(cpu_v_buf[t], v_np)

                obs_np, mm_np, vm_np, rust_rew_np, done_np, done_infos = env.step(
                    m_np, v_np, collect_infos=True
                )
                np.copyto(cpu_rust_rew[t], rust_rew_np)
                np.copyto(cpu_dones[t], done_np)
                step_done_infos.append(done_infos)

                if has_step_counters:
                    cur_hits, cur_kills, cur_armor = env.step_info_arrays()
                    np.maximum(0, cur_hits - prev_hits_ep, out=cpu_hits_delta[t])
                    np.maximum(0, cur_kills - prev_kills_ep, out=cpu_kills_delta[t])
                    np.maximum(0.0, cur_armor - prev_armor_lost_ep, out=cpu_armor_loss[t])
                    done_mask_b = done_np != 0
                    prev_hits_ep = np.where(done_mask_b, 0, cur_hits)
                    prev_kills_ep = np.where(done_mask_b, 0, cur_kills)
                    prev_armor_lost_ep = np.where(done_mask_b, 0.0, cur_armor)

                done_f = (done_np != 0).astype(np.float32)
                prev_done_np = done_f
                if done_infos:
                    for info in done_infos:
                        ep_done_cnt += 1
                        if info.get("won") or info.get("escaped"):
                            ep_wins += 1
                        ep_hits_sum += float(info.get("hits_taken", 0))
                    curriculum.observe_train_episodes(done_infos)

            np.copyto(cpu_obs_np[rollout_len], obs_np)
            t_roll = time.perf_counter() - t_roll0

            # --- 1b. Single Vectorized `[T, N]` Shaping Pass + GPU GAE ---
            t_shape0 = time.perf_counter()
            for t in range(rollout_len):
                craft_steps_ep = np.where(cpu_obs_np[t, :, SELF_OFFSET + 13] > 0.5, craft_steps_ep + 1, 0)
                np.copyto(cpu_craft_steps[t], craft_steps_ep)
                if np.any(cpu_dones[t]):
                    craft_steps_ep = np.where(cpu_dones[t] != 0, 0, craft_steps_ep)

            shaped_rew_tn = compute_combat_shaping_batch(
                cpu_obs_np,
                cpu_m_buf,
                cpu_v_buf,
                cpu_rust_rew,
                cpu_dones,
                step_done_infos,
                rcfg,
                hwm_tracker=hwm_tracker,
                step_hits_delta=cpu_hits_delta if has_step_counters else None,
                step_kills_delta=cpu_kills_delta if has_step_counters else None,
                step_armor_loss=cpu_armor_loss if has_step_counters else None,
                craft_steps_pre=cpu_craft_steps,
                ticks_per_step=int(ticks_per_step),
            )
            b_rew.copy_(torch.from_numpy(shaped_rew_tn), non_blocking=True)
            b_done.copy_(torch.from_numpy((cpu_dones != 0).astype(np.float32)), non_blocking=True)

            with torch.no_grad():
                last_obs_t = cpu_obs_t[rollout_len].to(device, non_blocking=True)
                h_boot = hidden
                if h_boot is not None and np.any(prev_done_np > 0.5):
                    np.copyto(pd_pin_np, prev_done_np)
                    h_boot = h_boot * (1.0 - pd_pin_t.to(device, non_blocking=True)).view(1, num_envs, 1)
                with make_autocast(device, use_bf16):
                    _, _, next_val, _ = model.forward_step(last_obs_t, h_boot)
                adv, ret = compute_gae_gpu(b_rew, b_done, b_val, next_val, gamma=gamma, gae_lambda=gae_lambda)
            t_shape = time.perf_counter() - t_shape0

            # --- 1c. Single-Pass Batched Frozen `ref_model` Log-Prob Cache (`5x -> 1x`) ---
            t_ref0 = time.perf_counter()
            if cur_kl > 0.0 and ref_model is not None:
                assert b_ref_m_logp is not None and b_ref_v_logp is not None
                _, _, ref_hidden = compute_cached_ref_log_probs(
                    ref_model,
                    b_obs,
                    b_prev_done,
                    b_mm,
                    b_vm,
                    ref_hidden,
                    use_bf16=use_bf16,
                    out_m=b_ref_m_logp,
                    out_v=b_ref_v_logp,
                )
            t_ref = time.perf_counter() - t_ref0

            # --- 2. Zero-Sync BPTT PPO Optimization (1 sync/epoch for target_kl, 1 sync/update for logs) ---
            t_upd0 = time.perf_counter()
            model.train()
            num_chunks = rollout_len // bptt_len
            pg_sum = torch.zeros((), dtype=torch.float32, device=device)
            vf_sum = torch.zeros((), dtype=torch.float32, device=device)
            ent_m_sum = torch.zeros((), dtype=torch.float32, device=device)
            ent_v_sum = torch.zeros((), dtype=torch.float32, device=device)
            kl_sum = torch.zeros((), dtype=torch.float32, device=device)
            hbc_loss_sum = 0.0
            hbc_m_acc_sum = 0.0
            hbc_v_acc_sum = 0.0
            hbc_steps = 0
            step_cnt = 0
            early_stop = False

            for _ in range(ppo_epochs):
                env_perm = torch.randperm(num_envs, device=device)
                ep_kl_sum = torch.zeros((), dtype=torch.float32, device=device)
                ep_steps = 0
                for mb in range(num_minibatches):
                    e_idx = env_perm[mb * envs_per_mb : (mb + 1) * envs_per_mb]
                    for ch in range(num_chunks):
                        t0 = ch * bptt_len
                        t1 = t0 + bptt_len
                        o_ch = b_obs[t0:t1, e_idx]
                        pd_ch = b_prev_done[t0:t1, e_idx]
                        mm_ch = b_mm[t0:t1, e_idx]
                        vm_ch = b_vm[t0:t1, e_idx]
                        ma_ch = b_mact[t0:t1, e_idx]
                        va_ch = b_vact[t0:t1, e_idx]
                        old_lp_ch = b_logp[t0:t1, e_idx]
                        adv_ch = adv[t0:t1, e_idx]
                        ret_ch = ret[t0:t1, e_idx]
                        old_val_ch = b_val[t0:t1, e_idx]
                        h0_ch = b_h_init[ch, :, e_idx, :] if b_h_init is not None else None

                        adv_norm = (adv_ch - adv_ch.mean()) / (adv_ch.std().clamp(min=1e-6))
                        m_causal = compute_move_causal_mask(o_ch, va_ch)
                        causal_denom = m_causal.sum().clamp(min=1.0)

                        with make_autocast(device, use_bf16):
                            new_lp, ent_m_masked, ent_v, new_val, m_log, v_log = model.evaluate_sequences(
                                o_ch, pd_ch, mm_ch, vm_ch, ma_ch, va_ch, h0_ch
                            )
                            log_ratio = (new_lp - old_lp_ch).clamp(-20.0, 20.0)
                            ratio = log_ratio.exp()
                            approx_kl = ((ratio - 1.0) - log_ratio).mean()

                            pg1 = -adv_norm * ratio
                            pg2 = -adv_norm * ratio.clamp(1.0 - clip_coef, 1.0 + clip_coef)
                            pg_loss = torch.max(pg1, pg2).mean()

                            v_clipped = old_val_ch + (new_val - old_val_ch).clamp(-clip_coef, clip_coef)
                            vf_loss = 0.5 * torch.max((new_val - ret_ch) ** 2, (v_clipped - ret_ch) ** 2).mean()

                            # Causal mean entropy for move_head (averaged strictly over move-dispatch steps!)
                            ent_m_mean = ent_m_masked.sum() / causal_denom
                            ent_v_mean = ent_v.mean()
                            ent_loss = -(cur_ent_m * ent_m_mean + cur_ent_v * ent_v_mean)
                            loss = pg_loss + vf_coef * vf_loss + ent_loss

                            if cur_kl > 0.0 and b_ref_m_logp is not None and b_ref_v_logp is not None:
                                kl_m = (
                                    forward_kl_from_ref_logp(b_ref_m_logp[t0:t1, e_idx], m_log, mm_ch) * m_causal
                                ).sum() / causal_denom
                                kl_v = forward_kl_from_ref_logp(b_ref_v_logp[t0:t1, e_idx], v_log, vm_ch).mean()
                                loss = loss + cur_kl * (kl_m + kl_v)

                        if human_batcher is not None and float(human_bc_coef) > 0.0:
                            from .human_demos import compute_human_bc_loss

                            hbatch = human_batcher.sample()
                            hbc_loss, hbc_m = compute_human_bc_loss(
                                model,
                                hbatch,
                                label_smoothing=float(human_bc_label_smoothing),
                                use_bf16=use_bf16,
                            )
                            loss = loss + float(human_bc_coef) * hbc_loss
                            hbc_loss_sum += hbc_m["bc_loss"]
                            hbc_m_acc_sum += hbc_m["bc_move_acc"]
                            hbc_v_acc_sum += hbc_m["bc_verb_acc"]
                            hbc_steps += 1

                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                        optimizer.step()
                        if verb_bias_floor is not None:
                            enforce_survival_verb_bias_floor_fast(
                                model, floor=float(verb_bias_floor), idx_tensor=unbury_idx_t
                            )

                        pg_sum.add_(pg_loss.detach())
                        vf_sum.add_(vf_loss.detach())
                        ent_m_sum.add_(ent_m_mean.detach())
                        ent_v_sum.add_(ent_v_mean.detach())
                        kl_d = approx_kl.detach()
                        kl_sum.add_(kl_d)
                        ep_kl_sum.add_(kl_d)
                        step_cnt += 1
                        ep_steps += 1

                if target_kl > 0.0 and ep_steps > 0 and float((ep_kl_sum / ep_steps).item()) > target_kl:
                    early_stop = True
                    break

            # Single 5-scalar CPU sync per update for metrics logging!
            if step_cnt > 0:
                m_vals = (
                    torch.stack((pg_sum, vf_sum, ent_m_sum, ent_v_sum, kl_sum)) / float(step_cnt)
                ).cpu().tolist()
            else:
                m_vals = [0.0, 0.0, 0.0, 0.0, 0.0]

            # Smoothly sync rolling-train PFSP weights onto the env pool every `pfsp_sync_every` updates
            if pfsp_sync_every > 0 and upd % pfsp_sync_every == 0 and hasattr(env, "set_config"):
                env.set_config(curriculum.make_sim_config())

            t_upd = time.perf_counter() - t_upd0
            global_steps += batch_steps
            sps = batch_steps / max(1e-6, t_roll + t_shape + t_ref + t_upd)

            # --- 3. Logging, Periodic Val Eval, Curriculum Advance & Atomic Checkpointing ---
            log_rec: dict[str, Any] = {
                "update": upd,
                "global_steps": global_steps,
                "stage": curriculum.current_stage,
                "sps": round(sps, 1),
                "rollout_s": round(t_roll, 3),
                "shaping_s": round(t_shape, 3),
                "ref_s": round(t_ref, 3),
                "update_s": round(t_upd, 3),
                "lr": cur_lr,
                "pg_loss": round(float(m_vals[0]), 5),
                "vf_loss": round(float(m_vals[1]), 5),
                "ent_move": round(float(m_vals[2]), 4),
                "ent_verb": round(float(m_vals[3]), 4),
                "approx_kl": round(float(m_vals[4]), 5),
                "early_stop": early_stop,
                "train_ep_done": ep_done_cnt,
                "train_win_rate": round(ep_wins / max(1, ep_done_cnt), 4) if ep_done_cnt > 0 else None,
                "train_avg_hits": round(ep_hits_sum / max(1, ep_done_cnt), 3) if ep_done_cnt > 0 else None,
            }
            if hbc_steps > 0:
                log_rec["human_bc_loss"] = round(hbc_loss_sum / hbc_steps, 5)
                log_rec["human_bc_move_acc"] = round(hbc_m_acc_sum / hbc_steps, 4)
                log_rec["human_bc_verb_acc"] = round(hbc_v_acc_sum / hbc_steps, 4)

            do_eval = (eval_every > 0) and (upd % eval_every == 0 or upd == num_updates or upd == stop_after_update)
            val_meta: dict[str, Any] = {}
            eval_stage = curriculum.current_stage
            if do_eval:
                eval_tiers = (
                    ("singles",)
                    if eval_stage == 1
                    else (("singles", "groups", "herds", "escape") if eval_stage == 2 else EVAL_TIER_NAMES)
                )
                val_rep = run_behavior_runner(
                    label=f"{run_name}@u{upd}",
                    agent_kind="policy",
                    model=model,
                    device=device,
                    split="val",
                    tiers=eval_tiers,
                    seeds_per_tier=eval_seeds_per_tier,
                    rtt_ms=eff_eval_rtt,
                    rtt_jitter_ms=eff_eval_jit,
                    ticks_per_step=int(ticks_per_step),
                    print_tables=True,
                    lib_path=lib_path,
                    env_factory=env_factory,
                    shard=str(shard),
                )
                ov = val_rep["overall"]
                val_score = (float(ov["win_rate"]), -float(ov["avg_hits_taken"]))
                val_meta = {
                    "eval_stage": eval_stage,
                    "val_overall": ov,
                    "val_tiers": val_rep["tiers"],
                    "buried_verbs": val_rep["buried_verbs"],
                }
                log_rec["val_win_rate"] = round(float(ov["win_rate"]), 4)
                log_rec["val_avg_hits"] = round(float(ov["avg_hits_taken"]), 3)
                log_rec["val_tiers"] = {
                    tn: {
                        "win_rate": round(float(ts["win_rate"]), 4),
                        "avg_hits": round(float(ts["avg_hits_taken"]), 3),
                    }
                    for tn, ts in (val_rep.get("tiers") or {}).items()
                }

                # Scope best_score per curriculum stage and stamp `eval_stage` BEFORE advancing!
                prev_stage_best = best_score_by_stage.get(eval_stage, (-1.0, -1e9))
                improved_stage = val_score > prev_stage_best
                if improved_stage:
                    best_score_by_stage[eval_stage] = val_score
                if eval_stage > best_stage or (eval_stage == best_stage and improved_stage):
                    best_stage = eval_stage
                    best_score = best_score_by_stage[eval_stage]
                    _save_policy_ckpt(
                        best_ckpt,
                        model,
                        metadata={
                            "run_name": run_name,
                            "update": upd,
                            "global_steps": global_steps,
                            "stage": eval_stage,
                            "ticks_per_step": int(ticks_per_step),
                            **val_meta,
                        },
                    )

                stage_changed, new_stage = curriculum.update_from_val_report(val_rep)
                if stage_changed:
                    print(
                        f"[PPO:{run_name}] Curriculum advanced -> Stage {new_stage} at update {upd}!",
                        flush=True,
                    )
                if hasattr(env, "set_config"):
                    env.set_config(curriculum.make_sim_config())

            training_state: dict[str, Any] = {
                "update": upd,
                "global_steps": global_steps,
                "stage": curriculum.current_stage,
                "ema_win": {str(k): v for k, v in curriculum.ema_win.items()},
                "ema_clean": {str(k): v for k, v in curriculum.ema_clean.items()},
                "scenario_weights": curriculum.scenario_weights,
                "best_stage": best_stage,
                "best_score": list(best_score),
                "best_score_by_stage": {str(k): list(v) for k, v in best_score_by_stage.items()},
                "optimizer": optimizer.state_dict(),
            }
            if ref_model is not None:
                training_state["ref_state_dict"] = ref_model.state_dict()
            _save_policy_ckpt(
                latest_ckpt,
                model,
                metadata={
                    "run_name": run_name,
                    "update": upd,
                    "global_steps": global_steps,
                    "stage": eval_stage if do_eval else curriculum.current_stage,
                    "next_stage": curriculum.current_stage,
                    "ticks_per_step": int(ticks_per_step),
                    **val_meta,
                },
                training_state=training_state,
            )

            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(log_rec) + "\n")

            if upd == 1 or upd % 10 == 0 or do_eval:
                elapsed_m = (time.perf_counter() - t_train0) / 60.0
                print(
                    f"[PPO:{run_name}] u={upd}/{num_updates} steps={global_steps:,} stage={curriculum.current_stage} "
                    f"sps={sps:,.0f} (roll={t_roll:.2f}s shape={t_shape:.2f}s ref={t_ref:.2f}s upd={t_upd:.2f}s) "
                    f"pg={log_rec['pg_loss']:+.4f} vf={log_rec['vf_loss']:.4f} "
                    f"ent={log_rec['ent_move']:.2f}/{log_rec['ent_verb']:.2f} kl={log_rec['approx_kl']:.4f} "
                    f"t={elapsed_m:.1f}m",
                    flush=True,
                )

            if stop_after_update is not None and upd >= stop_after_update:
                break

    return best_ckpt if best_ckpt.is_file() else latest_ckpt


def main() -> None:
    parser = argparse.ArgumentParser(description="FastStack Recurrent PPO trainer for combat_v2")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--stage", default="auto", choices=["1", "2", "3", "auto"])
    parser.add_argument("--shard", default="all", choices=["all", "surface", "caves"])
    parser.add_argument("--hidden-dim", type=int, default=256, choices=[256, 384])
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--attn-layers", type=int, default=2)
    parser.add_argument("--no-gru", action="store_true")
    parser.add_argument("--total-steps", type=int, default=10_000_000)
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--num-threads", type=int, default=8)
    parser.add_argument("--rollout-len", type=int, default=128)
    parser.add_argument("--bptt-len", type=int, default=64)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--num-minibatches", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--lr-end", type=float, default=3e-5)
    parser.add_argument("--gamma", type=float, default=0.999)
    parser.add_argument("--vf-coef", type=float, default=0.25)
    parser.add_argument("--ent-move", type=float, default=0.004)
    parser.add_argument("--ent-move-end", type=float, default=None)
    parser.add_argument("--ent-move-decay-start", type=float, default=0.0)
    parser.add_argument("--ent-verb", type=float, default=0.005)
    parser.add_argument("--ent-verb-end", type=float, default=None)
    parser.add_argument("--rust-reward-weight", type=float, default=None)
    parser.add_argument("--hit-taken-pen", type=float, default=None)
    parser.add_argument("--target-kl", type=float, default=0.015)
    parser.add_argument("--pfsp-max-weight", type=float, default=2.5)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--eval-seeds", type=int, default=80)
    parser.add_argument("--ticks-per-step", type=int, default=3)
    parser.add_argument("--rtt", type=float, default=None)
    parser.add_argument("--rtt-jitter", type=float, default=None)
    parser.add_argument("--eval-rtt", type=float, default=None)
    parser.add_argument("--eval-rtt-jitter", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path(".local/combat_train"))
    parser.add_argument("--init-ckpt", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--ref-ckpt", type=Path, default=None)
    parser.add_argument("--kl-init-coef", type=float, default=0.0)
    parser.add_argument("--kl-floor-coef", type=float, default=0.0)
    parser.add_argument("--kl-decay-frac", type=float, default=0.20)
    parser.add_argument("--kl-zero-frac", type=float, default=1.0)
    parser.add_argument("--cosine-lr", action="store_true")
    parser.add_argument("--allow-obs-expand", action="store_true")
    parser.add_argument("--unbury-verbs", action="store_true")
    parser.add_argument("--verb-bias-floor", type=float, default=-6.0)
    parser.add_argument("--human-demos-dir", type=str, default=None)
    parser.add_argument("--human-bc-coef", type=float, default=0.0)
    parser.add_argument("--human-bc-batch", type=int, default=16)
    parser.add_argument("--human-bc-seq-len", type=int, default=32)
    parser.add_argument("--human-bc-include-runs", type=str, default="human-beefalo_pair-axe-try2")
    parser.add_argument("--human-bc-label-smoothing", type=float, default=0.02)
    parser.add_argument("--glass-cannon", action="store_true")
    parser.add_argument("--glass-cannon-hit-penalty", type=float, default=None)
    parser.add_argument("--glass-cannon-zero-hit-bonus", type=float, default=None)
    parser.add_argument("--glass-cannon-max-hits", type=int, default=None)
    parser.add_argument("--swap-thrash-penalty", type=float, default=None)
    parser.add_argument("--craft-waste-penalty", type=float, default=None)
    parser.add_argument("--lantern-loop-pen", type=float, default=0.0)
    parser.add_argument("--focus-fire-bonus", type=float, default=0.0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    rcfg = CombatRewardConfig()
    if args.rust_reward_weight is not None:
        rcfg.rust_reward_weight = float(args.rust_reward_weight)
    if args.hit_taken_pen is not None:
        rcfg.hit_taken_pen = float(args.hit_taken_pen)
    rcfg.lantern_loop_pen = float(args.lantern_loop_pen)
    rcfg.focus_fire_bonus = float(args.focus_fire_bonus)
    rcfg.validate()
    inc_runs = tuple(r.strip() for r in str(args.human_bc_include_runs or "").split(",") if r.strip())

    out = train_ppo(
        run_name=args.run_name,
        stage=args.stage,
        shard=args.shard,
        hidden_dim=args.hidden_dim,
        d_model=args.d_model,
        num_attn_layers=args.attn_layers,
        use_gru=not args.no_gru,
        total_steps=args.total_steps,
        num_envs=args.num_envs,
        num_threads=args.num_threads,
        rollout_len=args.rollout_len,
        bptt_len=args.bptt_len,
        ppo_epochs=args.ppo_epochs,
        num_minibatches=args.num_minibatches,
        lr=args.lr,
        lr_end=args.lr_end,
        gamma=args.gamma,
        vf_coef=args.vf_coef,
        ent_move_coef=args.ent_move,
        ent_move_end=args.ent_move_end,
        ent_move_decay_start=args.ent_move_decay_start,
        ent_verb_coef=args.ent_verb,
        ent_verb_end=args.ent_verb_end,
        target_kl=args.target_kl,
        pfsp_max_weight=args.pfsp_max_weight,
        eval_every=args.eval_every,
        eval_seeds_per_tier=args.eval_seeds,
        ticks_per_step=args.ticks_per_step,
        rtt_mean_ms=args.rtt,
        rtt_jitter_ms=args.rtt_jitter,
        eval_rtt_ms=args.eval_rtt,
        eval_rtt_jitter_ms=args.eval_rtt_jitter,
        seed=args.seed,
        out_dir=args.out_dir,
        init_ckpt=args.init_ckpt,
        resume_ckpt=args.resume,
        ref_ckpt=args.ref_ckpt,
        kl_init_coef=args.kl_init_coef,
        kl_floor_coef=args.kl_floor_coef,
        kl_decay_frac=args.kl_decay_frac,
        kl_zero_frac=args.kl_zero_frac,
        cosine_lr=args.cosine_lr,
        allow_obs_expand=args.allow_obs_expand,
        unbury_verbs=args.unbury_verbs,
        verb_bias_floor=args.verb_bias_floor,
        human_demos_dir=args.human_demos_dir,
        human_bc_coef=args.human_bc_coef,
        human_bc_batch=args.human_bc_batch,
        human_bc_seq_len=args.human_bc_seq_len,
        human_bc_include_runs=inc_runs,
        human_bc_label_smoothing=args.human_bc_label_smoothing,
        glass_cannon_mode=True if args.glass_cannon else None,
        glass_cannon_hit_penalty=args.glass_cannon_hit_penalty,
        glass_cannon_zero_hit_bonus=args.glass_cannon_zero_hit_bonus,
        glass_cannon_max_hits=args.glass_cannon_max_hits,
        swap_thrash_penalty=args.swap_thrash_penalty,
        craft_waste_penalty=args.craft_waste_penalty,
        device_str=args.device,
        reward_cfg=rcfg,
    )
    print(f"[PPO:{args.run_name}] Finished. Best checkpoint: {out}", flush=True)


if __name__ == "__main__":
    main()
