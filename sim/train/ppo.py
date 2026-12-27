"""Vectorized CTDE Omni-Critic PPO trainer for `dst-ag-sim`.

Supports BOTH:
- **BC-kickstarted PPO** (`--init-bc <ckpt.pt>`): critic-only warmup + brief decaying
  Forward-KL tether (`kl -> 0`) + surgical logit unburying -> untethered outcome RL.
- **From-scratch PPO** (`--from-scratch`): orthogonal init, `kl = 0`, direct outcome RL.

Actor strictly observes the 196-float client-visible obs vector; training-only
Omni-Critic additionally observes the 16-float privileged `critic_extra` state.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from . import (
    CRITIC_EXTRA_DIM,
    MOVE_ACTIONS,
    OBS_DIM,
    OUTCOME_NAMES,
    TRAIN_SEED_BASE,
    VERB_ACTIONS,
)
from .env import ArenaVecEnv, MAX_VEC_ENVS, SimConfigSpec, _validate_int_range
from .eval import export_policy_replay, run_behavior_runner
from .model import (
    ActorCritic,
    ActorNet,
    load_checkpoint,
    load_checkpoint_with_training_state,
    masked_logits,
    save_checkpoint,
)


def compute_update_schedule(
    upd: int,
    num_updates: int,
    critic_warmup_updates: int,
    lr: float,
    lr_end: float,
    ent_move_coef: float,
    ent_verb_coef: float,
    ent_end_mult: float,
    kl_init_coef: float,
    kl_decay_frac: float,
    has_bc_ref: bool,
    allow_critic_only: bool = False,
) -> dict[str, float | bool]:
    """Compute update hyperparameters anchored to post-warmup actor updates.

    Critic-only warmup updates (`upd <= critic_warmup_updates`) do not consume the actor's
    KL decay, LR annealing, or entropy schedule. Rejects runs with zero actor-update budget
    unless `allow_critic_only=True`.
    """
    if num_updates < 1:
        raise ValueError(f"num_updates must be >= 1, got {num_updates}")
    if critic_warmup_updates < 0:
        raise ValueError(f"critic_warmup_updates must be >= 0, got {critic_warmup_updates}")
    actor_updates = num_updates - critic_warmup_updates
    if actor_updates <= 0 and not allow_critic_only:
        raise ValueError(
            f"No actor updates scheduled: num_updates={num_updates} <= critic_warmup_updates={critic_warmup_updates}. "
            f"Increase total_steps, lower critic_warmup_updates, or pass allow_critic_only=True."
        )
    if upd < 1 or upd > num_updates:
        raise ValueError(f"upd={upd} out of range 1..={num_updates}")

    in_critic_warmup = upd <= critic_warmup_updates
    if in_critic_warmup:
        actor_frac = 0.0
        cur_lr = float(lr)
        ent_mult = 1.0
        cur_kl = 0.0
    else:
        actor_upd = upd - critic_warmup_updates
        actor_frac = (actor_upd - 1) / max(1, actor_updates - 1)
        cur_lr = float(lr) + (float(lr_end) - float(lr)) * actor_frac
        ent_mult = 1.0 + (float(ent_end_mult) - 1.0) * actor_frac
        cur_kl = (
            float(kl_init_coef) * max(0.0, 1.0 - actor_frac / max(1e-6, float(kl_decay_frac)))
            if (has_bc_ref and kl_init_coef > 0.0)
            else 0.0
        )

    return {
        "in_critic_warmup": in_critic_warmup,
        "actor_frac": float(actor_frac),
        "cur_lr": float(cur_lr),
        "cur_ent_m": float(ent_move_coef) * ent_mult,
        "cur_ent_v": float(ent_verb_coef) * ent_mult,
        "cur_kl": float(cur_kl),
    }


def _resolve_devices(
    device_str: str = "cpu", rollout_device_str: str = "auto"
) -> tuple[torch.device, torch.device]:
    """Resolve `(train_device, rollout_device)` with fail-fast accelerator validation.

    - `device_str="auto"` picks `"cuda"` if available, else `"mps"` if available, else `"cpu"`.
    - `rollout_device_str="auto"` defaults to `"cpu"` when training on an accelerator (`mps`/`cuda`)
      to eliminate per-step host/device sync overhead during Rust rollouts, transferring each
      collected rollout batch once per PPO update. Pass `"train"` to keep rollouts on `train_device`.
    """
    dev_s = str(device_str).strip()
    if not dev_s:
        raise ValueError("device must be non-empty ('auto', 'cpu', 'mps', or 'cuda')")
    if dev_s == "auto":
        if torch.cuda.is_available():
            train_device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            train_device = torch.device("mps")
        else:
            train_device = torch.device("cpu")
    else:
        try:
            train_device = torch.device(dev_s)
        except RuntimeError as exc:
            raise ValueError(f"Invalid training device '{dev_s}': {exc}") from exc
        if train_device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError(f"Requested device '{dev_s}' but CUDA is not available")
            if train_device.index is not None and (
                train_device.index < 0 or train_device.index >= torch.cuda.device_count()
            ):
                raise RuntimeError(
                    f"Requested device '{dev_s}' out of range (cuda device count={torch.cuda.device_count()})"
                )
        elif train_device.type == "mps":
            if not torch.backends.mps.is_available():
                raise RuntimeError(f"Requested device '{dev_s}' but Apple MPS is not available")
            if train_device.index not in (None, 0):
                raise RuntimeError(f"Requested device '{dev_s}' out of range (only mps:0 is supported)")
        elif train_device.type != "cpu":
            raise ValueError(f"Unsupported training device '{dev_s}'; expected 'auto', 'cpu', 'mps', or 'cuda'")

    r_s = str(rollout_device_str).strip()
    if r_s == "auto":
        rollout_device = torch.device("cpu") if train_device.type != "cpu" else train_device
    elif r_s == "cpu":
        rollout_device = torch.device("cpu")
    elif r_s == "train":
        rollout_device = train_device
    else:
        raise ValueError(f"Unsupported rollout_device '{r_s}'; expected 'auto', 'cpu', or 'train'")
    return train_device, rollout_device


def _synchronize_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def _sync_module_weights(src: torch.nn.Module, dst: torch.nn.Module) -> None:
    """Copy parameters and buffers from `src` to `dst` in-place (no-op when aliased)."""
    if src is dst:
        return
    for dst_p, src_p in zip(dst.parameters(), src.parameters()):
        dst_p.copy_(src_p.detach().to(device=dst_p.device))
    for dst_b, src_b in zip(dst.buffers(), src.buffers()):
        dst_b.copy_(src_b.detach().to(device=dst_b.device))


def _score_from_meta(meta: Optional[dict]) -> Optional[tuple[float, float, float]]:
    if not isinstance(meta, dict):
        return None
    ov = meta.get("val_overall")
    if not isinstance(ov, dict):
        return None
    if not all(k in ov for k in ("win_rate", "ag_kill_rate", "mean_ag_dmg")):
        return None
    return (float(ov["win_rate"]), float(ov["ag_kill_rate"]), float(ov["mean_ag_dmg"]))


def _read_existing_best_score(best_ckpt: Path, device: torch.device) -> Optional[tuple[float, float, float]]:
    if not best_ckpt.is_file():
        return None
    _, meta = load_checkpoint(best_ckpt, device=device, load_critic=False)
    return _score_from_meta(meta)


def _compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    last_values: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Generalized Advantage Estimation over `[T, N]` tensors."""
    T, N = rewards.shape
    advantages = torch.zeros((T, N), dtype=torch.float32, device=rewards.device)
    last_gae = torch.zeros((N,), dtype=torch.float32, device=rewards.device)
    for t in reversed(range(T)):
        next_nonterminal = 1.0 - dones[t]
        next_val = last_values if t == T - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_val * next_nonterminal - values[t]
        last_gae = delta + gamma * gae_lambda * next_nonterminal * last_gae
        advantages[t] = last_gae
    returns = advantages + values
    return advantages, returns


MAX_INT32 = (1 << 31) - 1
MAX_SHAPING_FLOAT = 1e6


def _validate_finite_float(name: str, value: object, lo: float, hi: Optional[float] = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite number >= {lo}, got {value!r}")
    try:
        fv = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} out of float range: {value!r}") from exc
    if not math.isfinite(fv) or fv < lo or (hi is not None and fv > hi):
        bound = f"[{lo}, {hi}]" if hi is not None else f">= {lo}"
        raise ValueError(f"{name} must be finite and {bound}, got {value!r}")
    return fv


def _validate_nonneg_int(name: str, value: object, hi: int = MAX_INT32) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer in [0, {hi}], got {value!r}")
    iv = int(value)
    if iv < 0 or iv > hi:
        raise ValueError(f"{name} must be in [0, {hi}], got {iv}")
    return iv


def _validate_hp_shaping_coefs(
    hp_loss_coef: object, hp_heal_coef: object, prefix: str = ""
) -> tuple[float, float]:
    from decimal import Decimal

    loss = _validate_finite_float(f"{prefix}hp_loss_coef", hp_loss_coef, 0.0, MAX_SHAPING_FLOAT)
    heal = _validate_finite_float(f"{prefix}hp_heal_coef", hp_heal_coef, 0.0, MAX_SHAPING_FLOAT)
    max_heal_dec = Decimal("0.9") * Decimal(str(loss))
    max_heal_flt = 0.9 * loss
    if heal > 0.0 and (
        loss <= 0.0
        or heal >= loss
        or (Decimal(str(heal)) > max_heal_dec and heal > max_heal_flt)
    ):
        raise ValueError(
            f"{prefix}hp_heal_coef ({heal}) must be <= 0.9 * {prefix}hp_loss_coef ({float(max_heal_dec)}) "
            f"so damage+heal cannot be farmed"
        )
    return loss, heal


def _build_training_env_specs(
    num_envs: int,
    train_cfg: SimConfigSpec,
    exact_kit_frac: float,
    spawn_ruins_nightmare: bool,
    spider_frac: float = 0.5,
) -> list[tuple[int, SimConfigSpec]]:
    """Partition `num_envs` between domain-randomized and exact-kit (Spiders ON/OFF) pools."""
    n_exact = int(round(num_envs * exact_kit_frac))
    n_rand = num_envs - n_exact
    env_specs: list[tuple[int, SimConfigSpec]] = []
    if n_rand > 0:
        env_specs.append((n_rand, train_cfg))
    if n_exact > 0:
        if abs(spider_frac - 0.5) < 1e-9:
            n_exact_on = (n_exact + 1) // 2
        else:
            n_exact_on = max(0, min(n_exact, int(round(n_exact * spider_frac))))
        n_exact_off = n_exact - n_exact_on
        if n_exact_on > 0:
            env_specs.append(
                (
                    n_exact_on,
                    SimConfigSpec(
                        randomize=False,
                        spawn_ruins_nightmare=spawn_ruins_nightmare,
                        torch_skill=True,
                        spawn_spiders=True,
                        require_chest_open=True,
                        auto_reset=True,
                        ticks_per_step=train_cfg.ticks_per_step,
                        spawn_idle_wakeup=train_cfg.spawn_idle_wakeup,
                        rtt_mean_ms=train_cfg.rtt_mean_ms if train_cfg.rtt_mean_ms >= 0.0 else 200.0,
                        rtt_jitter_ms=train_cfg.rtt_jitter_ms if train_cfg.rtt_jitter_ms >= 0.0 else 25.0,
                        rtt_min_ms=train_cfg.rtt_min_ms if train_cfg.rtt_min_ms >= 0.0 else 150.0,
                        rtt_max_ms=train_cfg.rtt_max_ms if train_cfg.rtt_max_ms >= 0.0 else 250.0,
                        dense_reward_scale=1.0,
                        start_hambat_freshness=train_cfg.start_hambat_freshness,
                        start_bluecaps=train_cfg.start_bluecaps,
                    ),
                )
            )
        if n_exact_off > 0:
            env_specs.append(
                (
                    n_exact_off,
                    SimConfigSpec(
                        randomize=False,
                        spawn_ruins_nightmare=spawn_ruins_nightmare,
                        torch_skill=True,
                        spawn_spiders=False,
                        require_chest_open=True,
                        auto_reset=True,
                        ticks_per_step=train_cfg.ticks_per_step,
                        spawn_idle_wakeup=train_cfg.spawn_idle_wakeup,
                        rtt_mean_ms=train_cfg.rtt_mean_ms if train_cfg.rtt_mean_ms >= 0.0 else 200.0,
                        rtt_jitter_ms=train_cfg.rtt_jitter_ms if train_cfg.rtt_jitter_ms >= 0.0 else 25.0,
                        rtt_min_ms=train_cfg.rtt_min_ms if train_cfg.rtt_min_ms >= 0.0 else 150.0,
                        rtt_max_ms=train_cfg.rtt_max_ms if train_cfg.rtt_max_ms >= 0.0 else 250.0,
                        dense_reward_scale=1.0,
                        start_hambat_freshness=train_cfg.start_hambat_freshness,
                        start_bluecaps=train_cfg.start_bluecaps,
                    ),
                )
            )
    return env_specs


def _allocate_pool_threads(specs: list[tuple[int, SimConfigSpec]], total_threads: int) -> list[int]:
    """Allocate a total worker-thread budget across sub-pools proportionally to env count."""
    if not specs:
        raise ValueError("_allocate_pool_threads requires at least one pool")
    pool_counts = [_validate_int_range("pool_num_envs", n, 1, MAX_VEC_ENVS) for n, _ in specs]
    total_threads = _validate_int_range("num_threads", total_threads, 0, MAX_VEC_ENVS)
    if total_threads == 0:
        return [0 for _ in specs]
    if len(specs) == 1:
        return [total_threads]
    if total_threads <= len(specs):
        return [1 for _ in specs]
    total_envs = sum(pool_counts)
    alloc = [1 for _ in specs]
    remaining = total_threads - len(specs)
    # Distribute remaining threads proportionally by pool size, largest remainder first.
    raw_extra = [remaining * n / total_envs for n in pool_counts]
    floors = [int(math.floor(x)) for x in raw_extra]
    for i, f in enumerate(floors):
        alloc[i] += f
    leftover = remaining - sum(floors)
    order = sorted(range(len(specs)), key=lambda i: (raw_extra[i] - floors[i], pool_counts[i]), reverse=True)
    for i in order[:leftover]:
        alloc[i] += 1
    return alloc


def _compute_dense_with_shadow_bonus(
    dense_rust: np.ndarray,
    prev_ag_hp_frac: np.ndarray,
    cur_ag_hp_frac: np.ndarray,
    is_done: np.ndarray,
    done_stats: list[dict],
    ep_sh_kills: np.ndarray,
    cur_dmg_scale: float,
    shadow_kill_bonus: float,
    shadow_kill_cap: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract per-step shadow kills via training-only AG HP delta (and done_stats on terminal)
    and apply a strictly per-episode capped shadow-kill bonus without double-counting Rust's +0.05."""
    ag_dmg_r = np.where(
        is_done, 0.0, 5.0 * np.maximum(0.0, prev_ag_hp_frac - cur_ag_hp_frac)
    ).astype(np.float32)
    sh_r_est = np.where(is_done, 0.0, np.maximum(0.0, dense_rust - ag_dmg_r))
    sh_k_delta = np.where((~is_done) & (sh_r_est >= 0.025), np.rint(sh_r_est / 0.05), 0).astype(np.int32)
    if done_stats:
        for s in done_stats:
            ei = int(s["env_idx"])
            sh_k_delta[ei] = max(0, int(s["shadow_kills"]) - int(ep_sh_kills[ei]))
    if shadow_kill_bonus > 0.0:
        ag_dense_rust = np.maximum(0.0, dense_rust - 0.05 * sh_k_delta.astype(np.float32))
        rem_cap = np.maximum(0, shadow_kill_cap - ep_sh_kills)
        paid_sh = np.minimum(sh_k_delta, rem_cap)
        sh_bonus = (paid_sh.astype(np.float32) * float(shadow_kill_bonus)).astype(np.float32)
        dense_term = (cur_dmg_scale * ag_dense_rust + sh_bonus).astype(np.float32)
    else:
        dense_term = (cur_dmg_scale * dense_rust).astype(np.float32)
    next_ep_sh_kills = np.where(is_done, 0, ep_sh_kills + sh_k_delta).astype(np.int32)
    return dense_term, next_ep_sh_kills


def _compute_tentacle_prox_penalty(
    obs_np: np.ndarray,
    is_done: np.ndarray,
    tentacle_prox_pen: float,
    radius: float = 5.2,
    unemerged_mult: float = 1.0,
) -> np.ndarray:
    """Non-farmable tentacle danger-zone shaping from client-visible obs[131:147]:
    returns penalty >= 0.0 (zero anywhere at/outside `radius` or on terminal auto-reset steps).
    `obs[131:147]` slots are `[pres, rx, rz, emerged]` (`emerged=1` for Active/AtkPre/AtkLoop,
    `0` for Blood/Breach); `unemerged_mult` scales unemerged decals so Wilson isn't scared off
    stunned AG by fresh blood drops while still respecting emerged tentacles."""
    radius = _validate_finite_float("tentacle_prox_radius", radius, 0.5, 25.0)
    unemerged_mult = _validate_finite_float("tentacle_unemerged_mult", unemerged_mult, 0.0, 1.0)
    num_envs = obs_np.shape[0]
    if tentacle_prox_pen <= 0.0:
        return np.zeros((num_envs,), dtype=np.float32)
    t_slots = obs_np[:, 131:147].reshape(num_envs, 4, 4)
    t_pres = t_slots[:, :, 0] > 0.5
    t_dist = np.hypot(t_slots[:, :, 1], t_slots[:, :, 2]) * 25.0
    t_dist = np.where(t_pres, t_dist, 99.0)
    t_emerged = t_slots[:, :, 3] > 0.5
    slot_w = np.where(t_emerged, 1.0, float(unemerged_mult))
    slot_pen = np.where(
        t_dist < radius,
        float(tentacle_prox_pen) * ((radius - t_dist) / radius) * slot_w,
        0.0,
    )
    max_pen = slot_pen.max(axis=1)
    return np.where(~is_done, max_pen, 0.0).astype(np.float32)


def _compute_shadow_atk_prox_penalty(
    obs_np: np.ndarray,
    is_done: np.ndarray,
    shadow_atk_prox_pen: float,
    radius: float = 4.1,
    beak_mult: float = 1.5,
) -> np.ndarray:
    """Non-farmable, strictly client-visible shadow windup dodge penalty (`obs[95:131]`).

    Fires ONLY during a shadow's pre-impact windup (`s.attacking` and `atk_el < 0.533s`,
    i.e. `obs[b+6] < 0.27`) when Wilson is inside `radius` (`4.1u` = `3.5u` hit reach + RTT
    buffer). Drops to 0 immediately after impact (`>= 0.533s`) so Wilson steps out to make the
    shadow whiff and steps right back in to counter-attack during recovery. Strictly `>= 0`
    (subtracted from reward).
    """
    num_envs = obs_np.shape[0]
    if shadow_atk_prox_pen <= 0.0:
        return np.zeros((num_envs,), dtype=np.float32)
    s_slots = obs_np[:, 95:131].reshape(num_envs, 4, 9)
    s_pres = s_slots[:, :, 0] > 0.5
    s_beak = s_slots[:, :, 3] > 0.5
    s_atk = s_slots[:, :, 5] > 0.5
    s_windup = s_pres & s_atk & (s_slots[:, :, 6] < 0.27)
    s_dist = np.where(s_windup, s_slots[:, :, 8] * 25.0, 99.0)
    slot_w = np.where(s_beak, float(beak_mult), 1.0)
    slot_pen = np.where(
        s_dist < radius,
        float(shadow_atk_prox_pen) * ((radius - s_dist) / radius) * slot_w,
        0.0,
    )
    max_pen = slot_pen.max(axis=1)
    return np.where(~is_done, max_pen, 0.0).astype(np.float32)


def _compute_cavein_prox_penalty(
    obs_np: np.ndarray,
    is_done: np.ndarray,
    cavein_prox_pen: float,
    radius: float = 3.5,
) -> np.ndarray:
    """Non-farmable, strictly client-visible falling cave-in dodge penalty (`obs[59:95]`).

    Penalizes lingering within `radius` (`3.5u` = `3.0u` `PILLAR_FALLING_HIT_RADIUS` + RTT
    buffer) of any `falling` `ruins_cavein_obstacle` (`obs[b+4] > 0.5`). Strictly `>= 0`
    (subtracted from reward).
    """
    num_envs = obs_np.shape[0]
    if cavein_prox_pen <= 0.0:
        return np.zeros((num_envs,), dtype=np.float32)
    p_slots = obs_np[:, 59:95].reshape(num_envs, 6, 6)
    p_fall = (p_slots[:, :, 0] > 0.5) & (p_slots[:, :, 4] > 0.5)
    p_dist = np.hypot(p_slots[:, :, 1], p_slots[:, :, 2]) * 25.0
    p_dist = np.where(p_fall, p_dist, 99.0)
    slot_pen = np.where(
        p_dist < radius,
        float(cavein_prox_pen) * ((radius - p_dist) / radius),
        0.0,
    )
    max_pen = slot_pen.max(axis=1)
    return np.where(~is_done, max_pen, 0.0).astype(np.float32)


def _compute_stun_close_bonus(
    obs_np: np.ndarray,
    prev_ag_stun: np.ndarray,
    is_done: np.ndarray,
    ep_stun_bonuses: np.ndarray,
    stun_close_bonus: float,
    stun_close_cap: int = 35,
    ideal_dist: float = 5.0,
    max_dist: float = 14.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Non-farmable, strictly client-visible one-time-per-stun proximity bonus from `obs[36:59]`.
    Fires once when AG transitions into StunPre/StunLoop (`obs[50]` or `obs[51]`), rewarding
    staying close (`<= ideal_dist` -> full bonus, `>= max_dist` -> 0) so Wilson immediately
    punishes pillar stuns with full melee combos instead of running 15-22u away."""
    cur_stun = (obs_np[:, 36] > 0.5) & ((obs_np[:, 50] > 0.5) | (obs_np[:, 51] > 0.5))
    onset = (~is_done) & cur_stun & (~prev_ag_stun)
    if stun_close_bonus > 0.0 and stun_close_cap > 0:
        ag_dist = obs_np[:, 39] * 25.0
        closeness = np.clip((float(max_dist) - ag_dist) / max(1e-6, float(max_dist - ideal_dist)), 0.0, 1.0)
        eligible = onset & (ep_stun_bonuses < stun_close_cap) & (closeness > 0.0)
        bonus = np.where(eligible, float(stun_close_bonus) * closeness, 0.0).astype(np.float32)
        next_cnt = np.where(is_done, 0, ep_stun_bonuses + eligible.astype(np.int32)).astype(np.int32)
    else:
        bonus = np.zeros((obs_np.shape[0],), dtype=np.float32)
        next_cnt = np.where(is_done, 0, ep_stun_bonuses).astype(np.int32)
    next_stun = np.where(is_done, False, cur_stun)
    return bonus, next_stun, next_cnt


def _compute_column_stun_bonus(
    obs_np: np.ndarray,
    prev_ag_stun: np.ndarray,
    prev_ag_charging: np.ndarray,
    prev2_ag_charging: np.ndarray,
    is_done: np.ndarray,
    ep_stun_bonuses: np.ndarray,
    col_stun_bonus: float = 0.8,
    leap_stun_bonus: float = 0.25,
    stun_close_cap: int = 35,
    full_dist: float = 6.5,
    max_dist: float = 9.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """`rev 14` pillar-hiding column-stun conversion bonus from strictly client-visible `obs[36:59]`.

    Distinguishes true Charge->Pillar-Slam column stuns (`prev_ag_charging | prev2_ag_charging`
    before `StunPre`/`StunLoop` onset -> `+col_stun_bonus`, default `+0.8` when Wilson is `< 8u`
    ready to punish) from Phase 2 leap stuns (`+leap_stun_bonus`, default `+0.25`). Strictly
    one-time-per-stun and capped per episode so it is non-farmable."""
    ag_vis = obs_np[:, 36] > 0.5
    cur_stun = ag_vis & ((obs_np[:, 50] > 0.5) | (obs_np[:, 51] > 0.5))
    cur_charging = ag_vis & (obs_np[:, 48] > 0.5)
    onset = (~is_done) & cur_stun & (~prev_ag_stun)
    is_col_stun = prev_ag_charging | prev2_ag_charging
    if (col_stun_bonus > 0.0 or leap_stun_bonus > 0.0) and stun_close_cap > 0:
        ag_dist = obs_np[:, 39] * 25.0
        closeness = np.clip((float(max_dist) - ag_dist) / max(1e-6, float(max_dist - full_dist)), 0.0, 1.0)
        raw_b = np.where(is_col_stun, float(col_stun_bonus), float(leap_stun_bonus)) * closeness
        eligible = onset & (ep_stun_bonuses < stun_close_cap) & (raw_b > 0.0)
        bonus = np.where(eligible, raw_b, 0.0).astype(np.float32)
        next_cnt = np.where(is_done, 0, ep_stun_bonuses + eligible.astype(np.int32)).astype(np.int32)
    else:
        bonus = np.zeros((obs_np.shape[0],), dtype=np.float32)
        next_cnt = np.where(is_done, 0, ep_stun_bonuses).astype(np.int32)
    next_stun = np.where(is_done, False, cur_stun)
    next_prev2 = np.where(is_done, False, prev_ag_charging)
    next_prev1 = np.where(is_done, False, cur_charging)
    return bonus, next_stun, next_prev1, next_prev2, next_cnt


def _compute_ag_hit_penalty(
    obs_np: np.ndarray,
    prev_hp: np.ndarray,
    cur_hp: np.ndarray,
    prev_ag_atk: np.ndarray,
    prev_ag_leap_air: np.ndarray,
    is_done: np.ndarray,
    is_death: np.ndarray,
    ag_hit_pen: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`rev 14` sharper penalty (`>= 0`, subtracted from reward) when Wilson takes an AG hit
    (100 raw -> >= 10 HP armored through 90% Thulecite, >= 20 HP through 80% Footballhat)
    while AG is in an attack/charge/leap-impact window within melee/knockback range."""
    ag_vis = obs_np[:, 36] > 0.5
    ag_dist = obs_np[:, 39] * 25.0
    cur_ag_atk = ag_vis & ((obs_np[:, 48] > 0.5) | (obs_np[:, 49] > 0.5) | (obs_np[:, 54] > 0.5))
    cur_leap_air = ag_vis & (obs_np[:, 54] > 0.5)
    ring2_win = ag_vis & ((obs_np[:, 50] > 0.5) | (obs_np[:, 51] > 0.5) | (obs_np[:, 52] > 0.5)) & (obs_np[:, 56] <= 0.06)
    if ag_hit_pen > 0.0:
        hp_lost = np.where(
            is_death,
            prev_hp,
            np.where(is_done, 0.0, np.maximum(0.0, prev_hp - cur_hp)),
        )
        in_light = obs_np[:, 8] > 0.5
        hit = (
            (hp_lost >= 9.0)
            & (in_light | is_death)
            & (ag_dist <= 7.5)
            & (cur_ag_atk | prev_ag_atk | prev_ag_leap_air | ring2_win)
        )
        pen = np.where(hit, float(ag_hit_pen), 0.0).astype(np.float32)
    else:
        pen = np.zeros((obs_np.shape[0],), dtype=np.float32)
    next_ag_atk = np.where(is_done, False, cur_ag_atk)
    next_leap_air = np.where(is_done, False, cur_leap_air)
    return pen, next_ag_atk, next_leap_air


def _compute_hp_shaping(
    prev_hp: np.ndarray,
    cur_hp: np.ndarray,
    is_done: np.ndarray,
    is_death: np.ndarray,
    hp_loss_coef: float,
    hp_heal_coef: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute non-farmable HP delta shaping (`hp_lost`, `hp_gained`, `hp_reward`).
    Requires `hp_heal_coef <= 0.9 * hp_loss_coef` so damage+heal round-trips are strictly negative;
    terminal/auto-reset steps never grant heal reward."""
    hp_lost = np.where(
        is_death,
        prev_hp,
        np.where(is_done, 0.0, np.maximum(0.0, prev_hp - cur_hp)),
    ).astype(np.float32)
    hp_gained = np.where(
        is_done,
        0.0,
        np.maximum(0.0, cur_hp - prev_hp),
    ).astype(np.float32)
    hp_reward = (float(hp_heal_coef) * hp_gained - float(hp_loss_coef) * hp_lost).astype(np.float32)
    return hp_lost, hp_gained, hp_reward


def _compute_hat_craft_bonus(
    prev_hats: np.ndarray,
    cur_hats: np.ndarray,
    prev_skins: np.ndarray,
    cur_skins: np.ndarray,
    is_done: np.ndarray,
    ep_hat_crafts: np.ndarray,
    hat_craft_bonus: float,
    hat_craft_cap: int = 3,
    low_hat_thresh: float = 1.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Non-farmable low-armor replacement credit bridge (`obs[17]*4` hats, `obs[24]*10` pig skins).

    Pays `hat_craft_bonus` ONLY when Wilson crafts a replacement football helmet while at `<= 1`
    helmet (`prev_hats <= 1.5`), strictly verifying pigskin consumption (`cur_skins < prev_skins - 0.5`)
    and enforcing a per-episode cap (`hat_craft_cap`). Never fires on terminal/auto-reset steps
    and never rewards helmet hoarding when already carrying >= 2 helmets.
    """
    crafted = (~is_done) & (cur_hats > prev_hats + 0.5) & (cur_skins < prev_skins - 0.5)
    needed = crafted & (prev_hats <= low_hat_thresh)
    if hat_craft_bonus > 0.0 and hat_craft_cap > 0:
        eligible = needed & (ep_hat_crafts < hat_craft_cap)
        bonus = np.where(eligible, float(hat_craft_bonus), 0.0).astype(np.float32)
        next_cnt = np.where(is_done, 0, ep_hat_crafts + eligible.astype(np.int32)).astype(np.int32)
    else:
        bonus = np.zeros_like(prev_hats, dtype=np.float32)
        next_cnt = np.where(is_done, 0, ep_hat_crafts).astype(np.int32)
    return bonus, next_cnt


def _validate_bluecap_heal_bonus(
    bluecap_heal_bonus: object,
    hp_loss_coef: float,
    hp_heal_coef: float,
    prefix: str = "",
) -> float:
    from decimal import Decimal

    bonus = _validate_finite_float(f"{prefix}bluecap_heal_bonus", bluecap_heal_bonus, 0.0, MAX_SHAPING_FLOAT)
    if bonus > 0.0:
        max_total_dec = Decimal("0.9") * Decimal("20") * Decimal(str(hp_loss_coef))
        cur_total_dec = Decimal(str(bonus)) + Decimal("20") * Decimal(str(hp_heal_coef))
        max_total_flt = 0.9 * 20.0 * hp_loss_coef
        cur_total_flt = bonus + 20.0 * hp_heal_coef
        if hp_loss_coef <= 0.0 or (cur_total_dec > max_total_dec and cur_total_flt > max_total_flt):
            raise ValueError(
                f"{prefix}bluecap_heal_bonus ({bonus}) + 20*hp_heal_coef ({20.0 * hp_heal_coef}) "
                f"must be <= 0.9 * 20 * {prefix}hp_loss_coef ({float(max_total_dec):.4f}) "
                f"so damage+bluecap heal cannot be farmed"
            )
    return bonus


def _compute_bluecap_heal_bonus(
    prev_hp: np.ndarray,
    cur_hp: np.ndarray,
    prev_san: np.ndarray,
    prev_blues: np.ndarray,
    cur_blues: np.ndarray,
    is_done: np.ndarray,
    ep_blue_heals: np.ndarray,
    bluecap_heal_bonus: float,
    bluecap_heal_cap: int = 3,
    low_hp_thresh: float = 60.0,
    low_san_hp_thresh: float = 85.0,
    low_san_thresh: float = 20.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Non-farmable low-HP emergency raw blue_cap credit bridge (`obs[0]*150` hp, `obs[2]*200` san, `obs[20]*5` blues).

    Pays `bluecap_heal_bonus` ONLY when Wilson genuinely consumes a blue_cap (`cur_blues < prev_blues - 0.5`)
    and heals HP (`cur_hp > prev_hp + 5.0`) while critically hurt (`prev_hp <= 60`) or already near-insane
    and hurt (`prev_hp <= 85` and `prev_san <= 20`). Never rewards early Phase 1 high-HP sanity-crashing eats,
    never fires on terminal/auto-reset steps, and enforces `bluecap_heal_cap` per episode.
    """
    ate_blue = (~is_done) & (cur_blues < prev_blues - 0.5) & (cur_hp > prev_hp + 5.0)
    needed = ate_blue & ((prev_hp <= low_hp_thresh) | ((prev_hp <= low_san_hp_thresh) & (prev_san <= low_san_thresh)))
    if bluecap_heal_bonus > 0.0 and bluecap_heal_cap > 0:
        eligible = needed & (ep_blue_heals < bluecap_heal_cap)
        bonus = np.where(eligible, float(bluecap_heal_bonus), 0.0).astype(np.float32)
        next_cnt = np.where(is_done, 0, ep_blue_heals + eligible.astype(np.int32)).astype(np.int32)
    else:
        bonus = np.zeros_like(prev_hp, dtype=np.float32)
        next_cnt = np.where(is_done, 0, ep_blue_heals).astype(np.int32)
    return bonus, next_cnt


def _compute_discipline_penalties(
    pre_obs: np.ndarray,
    v_act: np.ndarray,
    torch_ag_pen: float = 0.0,
    light_in_light_pen: float = 0.0,
    overcraft_pen: float = 0.0,
    weak_ag_pen: float = 0.0,
    dark_unequip_pen: float = 0.0,
    bare_head_pen: float = 0.0,
) -> np.ndarray:
    """Strictly non-negative (`>= 0`, subtracted from reward) client-visible discipline penalties.

    Computed from `pre_obs` (before `ArenaVecEnv.step` overwrites its buffer) and `v_act`:
    1. `torch_ag_pen`: issuing `ATTACK_AG` (verb 1) while holding a torch (`obs[13] > 0.5`),
       preventing AG ignition that burns down arena `flower_cave` lights and triggers fire DPS.
    2. `light_in_light_pen`: holding a carried light (`lantern` `obs[12]` or `torch` `obs[13]`)
       while already safely inside confirmed hands-free/stationary light (fresh glowberry
       with full combat vision `obs[10] >= 0.65`, OR inside a lit `flower_cave` / landed
       ground torch AND not attacking a dark target outside stationary light), nudging
       Wilson to wield his Ham Bat and conserve light fuel without penalizing light needed
       for `CanEntitySeeTarget`. Excludes `obs[147]` ground lanterns (lit state unknown).
    3. `overcraft_pen`: issuing `CRAFT_FOOTBALLHAT` (verb 11) with `>= 3` hats (`obs[17]*4 >= 2.9`,
       i.e. crafting a 4th+ hat) or `CRAFT_TORCH` (verb 12) with `>= 1` torch (`obs[18]*3 >= 0.9`,
       i.e. crafting a 2nd+ torch, matching AGENTS.md's single-torch policy).
    """
    n = pre_obs.shape[0]
    pen = np.zeros((n,), dtype=np.float32)
    if torch_ag_pen > 0.0:
        torch_ag = (pre_obs[:, 13] > 0.5) & (v_act == 1)
        pen += np.where(torch_ag, float(torch_ag_pen), 0.0).astype(np.float32)
    if light_in_light_pen > 0.0:
        holding_light = (pre_obs[:, 12] > 0.5) | (pre_obs[:, 13] > 0.5)
        fresh_glow = pre_obs[:, 10] >= 0.65
        f1x, f1z, f1r = pre_obs[:, 150] * 25.0, pre_obs[:, 151] * 25.0, pre_obs[:, 152] * 10.0
        f1d = np.hypot(f1x, f1z)
        in_f1 = (f1r > 1.5) & (f1d <= f1r - 1.2)
        f2x, f2z, f2r = pre_obs[:, 153] * 25.0, pre_obs[:, 154] * 25.0, pre_obs[:, 155] * 10.0
        f2d = np.hypot(f2x, f2z)
        in_f2 = (f2r > 1.5) & (f2d <= f2r - 1.2)
        in_gt = np.zeros((n,), dtype=bool)
        for slot in range(4):
            base = 156 + slot * 4
            gt_d = np.hypot(pre_obs[:, base + 1] * 25.0, pre_obs[:, base + 2] * 25.0)
            in_gt |= (pre_obs[:, base] > 0.5) & (pre_obs[:, base + 3] > 0.5) & (gt_d <= 2.2)
        in_stat_light = in_f1 | in_f2 | in_gt
        # Without fresh glowberry, Player::can_see_point checks illumination AT the target.
        # Exempt active swings (`obs[7] > 0.5`), corrective/deployment light verbs
        # (`EQUIP_HAMBAT=4`, `DROP_LANTERN=7`, `TOSS_TORCH=14`), non-AG attacks, dark-AG
        # attacks, and approaching a dark stunned AG (`StunPre=50/StunLoop=51/StunPst=52`)
        # so Wilson can keep light while closing in to deploy stationary light without thrashing.
        is_swinging = pre_obs[:, 7] > 0.5
        is_light_release = (v_act == 4) | (v_act == 7) | (v_act == 14)
        is_non_ag_atk = (v_act == 2) | (v_act == 3) | (v_act == 16)
        ag_vis = pre_obs[:, 36] > 0.5
        ag_x, ag_z = pre_obs[:, 37] * 25.0, pre_obs[:, 38] * 25.0
        ag_in_stat = ag_vis & (
            ((f1r > 1.5) & (np.hypot(ag_x - f1x, ag_z - f1z) <= f1r - 0.5))
            | ((f2r > 1.5) & (np.hypot(ag_x - f2x, ag_z - f2z) <= f2r - 0.5))
        )
        for slot in range(4):
            base = 156 + slot * 4
            gtx, gtz = pre_obs[:, base + 1] * 25.0, pre_obs[:, base + 2] * 25.0
            ag_in_stat |= ag_vis & (pre_obs[:, base] > 0.5) & (pre_obs[:, base + 3] > 0.5) & (
                np.hypot(ag_x - gtx, ag_z - gtz) <= 4.5
            )
        ag_stunned = (pre_obs[:, 50] > 0.5) | (pre_obs[:, 51] > 0.5) | (pre_obs[:, 52] > 0.5)
        dark_ag_stun = ag_vis & ag_stunned & (~ag_in_stat)
        stat_target_ok = (
            (~is_swinging)
            & (~is_non_ag_atk)
            & (~dark_ag_stun)
            & ((v_act != 1) | ag_in_stat)
        )
        in_ext_light = (~is_light_release) & (fresh_glow | (in_stat_light & stat_target_ok))
        pen += np.where(holding_light & in_ext_light, float(light_in_light_pen), 0.0).astype(np.float32)
    if overcraft_pen > 0.0:
        over_hat = (v_act == 11) & (pre_obs[:, 17] * 4.0 >= 2.9)
        gt_cnt = np.zeros((n,), dtype=np.float32)
        for slot in range(4):
            gt_cnt += (pre_obs[:, 156 + slot * 4] > 0.5).astype(np.float32)
        over_torch = (v_act == 12) & ((pre_obs[:, 18] * 3.0 + gt_cnt) >= 0.9)
        # 1 lightbulb adds +19.2% lantern fuel (90s / 468s); refueling at >= 78% clips & wastes the bulb.
        over_refuel = (v_act == 13) & (pre_obs[:, 15] >= 0.78)
        pen += np.where(over_hat | over_torch | over_refuel, float(overcraft_pen), 0.0).astype(np.float32)
    if weak_ag_pen > 0.0:
        # Penalize melee attacking AG or mobs (1=AG, 2=BEAK, 3=CRAWLER, 16=SPIDER) while holding
        # lantern or empty-handed instead of dropping lantern / tossing torch & equipping hambat;
        # torch-on-AG is handled separately by `torch_ag_pen`.
        is_melee_atk = (v_act == 1) | (v_act == 2) | (v_act == 3) | (v_act == 16)
        weak_melee = is_melee_atk & (pre_obs[:, 11] < 0.5) & (pre_obs[:, 13] < 0.5)
        pen += np.where(weak_melee, float(weak_ag_pen), 0.0).astype(np.float32)
    if dark_unequip_pen > 0.0:
        # Penalize calling EQUIP_HAMBAT (verb 4) while holding lantern/torch with NO external light
        # covering Wilson (glowberry, lit flower_cave, ground lantern, or ground torch). Unequipping
        # the only light source plunges Wilson into pitch darkness (AG vanishes -> EQUIP_LANTERN loop);
        # DROP_LANTERN (verb 7) or TOSS_TORCH (verb 14) must be used instead.
        holding_light = (pre_obs[:, 12] > 0.5) | (pre_obs[:, 13] > 0.5)
        has_glow = pre_obs[:, 10] > 0.02
        f1d = np.hypot(pre_obs[:, 150] * 25.0, pre_obs[:, 151] * 25.0)
        f1r = pre_obs[:, 152] * 10.0
        in_f1 = (f1r > 0.8) & (f1d <= f1r)
        f2d = np.hypot(pre_obs[:, 153] * 25.0, pre_obs[:, 154] * 25.0)
        f2r = pre_obs[:, 155] * 10.0
        in_f2 = (f2r > 0.8) & (f2d <= f2r)
        gl_d = np.hypot(pre_obs[:, 148] * 25.0, pre_obs[:, 149] * 25.0)
        in_gl = (pre_obs[:, 147] > 0.5) & (gl_d <= 4.5)
        in_gt = np.zeros((n,), dtype=bool)
        for slot in range(4):
            base = 156 + slot * 4
            gt_d = np.hypot(pre_obs[:, base + 1] * 25.0, pre_obs[:, base + 2] * 25.0)
            in_gt |= (pre_obs[:, base] > 0.5) & (pre_obs[:, base + 3] > 0.5) & (gt_d <= 4.5)
        has_ext_light = has_glow | in_f1 | in_f2 | in_gl | in_gt
        dark_unequip = (v_act == 4) & holding_light & (~has_ext_light)
        pen += np.where(dark_unequip, float(dark_unequip_pen), 0.0).astype(np.float32)
    if bare_head_pen > 0.0:
        # Strictly client-visible anti-unarmored-death penalty (`obs[16]` head_pct, `obs[24]` skins,
        # `obs[22]` grass): fires ONLY while bare-headed with craftable football-hat materials and
        # not currently issuing CRAFT_FOOTBALLHAT (verb 11).
        bare_head = (
            (pre_obs[:, 16] < 0.01)
            & (pre_obs[:, 24] * 10.0 >= 0.9)
            & (pre_obs[:, 22] * 40.0 >= 2.9)
            & (v_act != 11)
        )
        pen += np.where(bare_head, float(bare_head_pen), 0.0).astype(np.float32)
    return pen


def _compute_wall_push_penalty(
    pre_obs: np.ndarray,
    post_obs: np.ndarray,
    m_act: np.ndarray,
    v_act: np.ndarray,
    is_done: np.ndarray,
    wall_push_pen: float = 0.0,
) -> np.ndarray:
    """Strictly non-negative anti-stall penalty when Wilson actively pushes into a cliff/wall/blocker.

    Fires ONLY on non-terminal steps when `m_act != 0` and `v_act == 0` while Wilson is NOT busy
    (`pre_obs[6] < 0.5`), NOT swinging (`pre_obs[7] < 0.5`), and NOT flinching (`pre_obs[26] < 0.05`),
    yet post-step velocity magnitude `hypot(obs[3], obs[4])` is `< 0.12` (`< 0.72 u/s` vs `6.0 u/s`).
    """
    n = pre_obs.shape[0]
    if wall_push_pen <= 0.0:
        return np.zeros((n,), dtype=np.float32)
    free_move = (
        (~is_done)
        & (m_act != 0)
        & (v_act == 0)
        & (pre_obs[:, 6] < 0.5)
        & (pre_obs[:, 7] < 0.5)
        & (pre_obs[:, 26] < 0.05)
    )
    speed_norm = np.hypot(post_obs[:, 3], post_obs[:, 4])
    stalled = free_move & (speed_norm < 0.12)
    return np.where(stalled, float(wall_push_pen), 0.0).astype(np.float32)


class _MixedArenaVecEnv:
    """Combines multiple `ArenaVecEnv` pools (e.g. domain-randomized + exact Day 9.74 kit)
    behind the exact same `reset`/`step` interface without modifying the Rust simulator."""

    def __init__(
        self,
        specs: list[tuple[int, SimConfigSpec]],
        num_threads: int,
        lib_path: Optional[Path] = None,
    ) -> None:
        self._specs = [(n, cfg) for n, cfg in specs if n > 0]
        if not self._specs:
            raise ValueError("_MixedArenaVecEnv requires at least one non-empty pool")
        self.num_envs = _validate_int_range("num_envs", sum(n for n, _ in self._specs), 1, MAX_VEC_ENVS)
        self._num_threads = _validate_int_range("num_threads", num_threads, 0, MAX_VEC_ENVS)
        self._lib_path = lib_path
        self.pool_threads = _allocate_pool_threads(self._specs, self._num_threads)
        self._stack = contextlib.ExitStack()
        self._pools: list[tuple[int, int, ArenaVecEnv]] = []

    def __enter__(self) -> "_MixedArenaVecEnv":
        if self._pools:
            raise RuntimeError("_MixedArenaVecEnv is already open")
        offset = 0
        try:
            for (count, cfg), p_threads in zip(self._specs, self.pool_threads):
                env = self._stack.enter_context(
                    ArenaVecEnv(
                        num_envs=count,
                        num_threads=p_threads,
                        config=cfg,
                        with_critic_extra=True,
                        lib_path=self._lib_path,
                    )
                )
                self._pools.append((offset, offset + count, env))
                offset += count
        except Exception:
            self._pools.clear()
            self._stack.close()
            raise
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._pools.clear()
        self._stack.close()

    def reset(self, seeds: Sequence[int] | np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if not self._pools:
            raise RuntimeError("_MixedArenaVecEnv is not open")
        arr = np.asarray(seeds, dtype=np.uint64)
        if arr.shape != (self.num_envs,):
            raise ValueError(f"Expected {self.num_envs} seeds, got shape {arr.shape}")
        obs_l, ext_l, mm_l, vm_l = [], [], [], []
        for s, e, env in self._pools:
            o, ex, mm, vm = env.reset(arr[s:e])
            assert ex is not None
            obs_l.append(o)
            ext_l.append(ex)
            mm_l.append(mm)
            vm_l.append(vm)
        return (
            np.concatenate(obs_l, axis=0),
            np.concatenate(ext_l, axis=0),
            np.concatenate(mm_l, axis=0),
            np.concatenate(vm_l, axis=0),
        )

    def step(
        self,
        moves: np.ndarray | Sequence[int],
        verbs: np.ndarray | Sequence[int],
        collect_stats: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict]]:
        if not self._pools:
            raise RuntimeError("_MixedArenaVecEnv is not open")
        m_arr = np.asarray(moves, dtype=np.uint8)
        v_arr = np.asarray(verbs, dtype=np.uint8)
        if m_arr.shape != (self.num_envs,) or v_arr.shape != (self.num_envs,):
            raise ValueError(f"Action shapes must be ({self.num_envs},), got {m_arr.shape}, {v_arr.shape}")
        obs_l, ext_l, rew_l, done_l, out_l, mm_l, vm_l = [], [], [], [], [], [], []
        stats_all: list[dict] = []
        for s, e, env in self._pools:
            o, ex, r, d, oc, mm, vm, st = env.step(m_arr[s:e], v_arr[s:e], collect_stats=collect_stats)
            assert ex is not None
            obs_l.append(o)
            ext_l.append(ex)
            rew_l.append(r)
            done_l.append(d)
            out_l.append(oc)
            mm_l.append(mm)
            vm_l.append(vm)
            for item in st:
                item["env_idx"] = int(item["env_idx"]) + s
                stats_all.append(item)
        return (
            np.concatenate(obs_l, axis=0),
            np.concatenate(ext_l, axis=0),
            np.concatenate(rew_l, axis=0),
            np.concatenate(done_l, axis=0),
            np.concatenate(out_l, axis=0),
            np.concatenate(mm_l, axis=0),
            np.concatenate(vm_l, axis=0),
            stats_all,
        )


def train_ppo(
    run_name: str,
    init_bc: Optional[str] = None,
    init_ckpt: Optional[str] = None,
    resume_ckpt: Optional[str] = None,
    arch: str = "gru",
    hidden_dim: int = 256,
    total_steps: int = 20_000_000,
    num_envs: int = 256,
    num_threads: int = 8,
    rollout_len: int = 128,
    ppo_epochs: int = 4,
    num_minibatches: int = 8,
    lr: float = 3e-4,
    lr_end: float = 5e-5,
    gamma: float = 0.998,
    gae_lambda: float = 0.95,
    clip_coef: float = 0.2,
    target_kl: float = 0.0,
    vf_coef: float = 0.5,
    ent_move_coef: float = 0.006,
    ent_verb_coef: float = 0.004,
    ent_end_mult: float = 0.35,
    max_grad_norm: float = 0.5,
    critic_warmup_updates: Optional[int] = None,
    allow_critic_only: bool = False,
    kl_init_coef: Optional[float] = None,
    kl_decay_frac: float = 0.12,
    step_penalty: float = 0.0015,
    hp_loss_coef: float = 0.025,
    hp_heal_coef: float = 0.0,
    dmg_scale: float = 2.5,
    dmg_scale_end: float = 0.5,
    adaptive_anneal_win: float = 0.40,
    win_bonus: float = 20.0,
    death_pen: float = -5.0,
    timeout_pen: float = -6.0,
    ag_kill_bonus: float = 3.0,
    shadow_kill_bonus: float = 0.0,
    shadow_kill_cap: int = 6,
    hat_craft_bonus: float = 0.0,
    hat_craft_cap: int = 3,
    bluecap_heal_bonus: float = 0.0,
    bluecap_heal_cap: int = 3,
    exact_kit_frac: float = 0.0,
    spider_frac: float = 0.5,
    tentacle_prox_pen: float = 0.0,
    tentacle_prox_radius: float = 5.2,
    tentacle_unemerged_mult: float = 1.0,
    shadow_atk_prox_pen: float = 0.0,
    shadow_atk_prox_radius: float = 4.1,
    cavein_prox_pen: float = 0.0,
    cavein_prox_radius: float = 3.5,
    stun_close_bonus: float = 0.0,
    stun_close_cap: int = 35,
    torch_ag_pen: float = 0.0,
    light_in_light_pen: float = 0.0,
    overcraft_pen: float = 0.0,
    wall_push_pen: float = 0.0,
    weak_ag_pen: float = 0.0,
    dark_unequip_pen: float = 0.0,
    bare_head_pen: float = 0.0,
    unbury_bias: float = -2.0,
    eval_every: int = 40,
    eval_seeds: int = 25,
    seed: int = 101,
    out_dir: Path | str = Path(".local/train/ppo"),
    device_str: str = "cpu",
    rollout_device_str: str = "auto",
    torch_threads: int = 8,
    spawn_ruins_nightmare: bool = False,
    stop_after_update: Optional[int] = None,
    ticks_per_step: int = 3,
    spawn_idle_wakeup: bool = False,
    start_hambat_freshness: float = -1.0,
    start_bluecaps: int = -1,
    rtt_mean_ms: float = -1.0,
    rtt_jitter_ms: float = -1.0,
    rtt_min_ms: float = -1.0,
    rtt_max_ms: float = -1.0,
    eval_rtt_ms: float = 200.0,
    eval_rtt_jitter_ms: float = 0.0,
    allow_engine_fingerprint_mismatch: bool = False,
    lib_path: Optional[Path] = None,
) -> Path:
    init_modes = sum(1 for x in (init_bc, init_ckpt, resume_ckpt) if x)
    if init_modes > 1:
        raise ValueError("Specify at most one of init_bc, init_ckpt, or resume_ckpt")

    torch.manual_seed(seed)
    np.random.seed(seed)
    device, rollout_device = _resolve_devices(device_str, rollout_device_str)
    if (device.type == "cpu" or rollout_device.type == "cpu") and torch_threads > 0:
        torch.set_num_threads(torch_threads)
    hybrid_rollout = rollout_device != device

    run_dir = Path(out_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"
    best_ckpt = run_dir / "best.pt"
    latest_ckpt = run_dir / "latest.pt"

    if rollout_len < 1:
        raise ValueError(f"rollout_len must be >= 1, got {rollout_len}")
    if num_envs < 1 or num_minibatches < 1 or num_envs % num_minibatches != 0:
        raise ValueError(
            f"num_envs ({num_envs}) must be positive and divisible by num_minibatches ({num_minibatches})"
        )
    envs_per_mb = num_envs // num_minibatches
    if rollout_len * envs_per_mb < 2:
        raise ValueError(
            f"Actor minibatch must have at least 2 samples for finite advantage normalization "
            f"(got rollout_len={rollout_len} * envs_per_mb={envs_per_mb} = {rollout_len * envs_per_mb})"
        )
    shadow_kill_bonus = _validate_finite_float("shadow_kill_bonus", shadow_kill_bonus, 0.0, MAX_SHAPING_FLOAT)
    shadow_kill_cap = _validate_nonneg_int("shadow_kill_cap", shadow_kill_cap, hi=MAX_INT32)
    hat_craft_bonus = _validate_finite_float("hat_craft_bonus", hat_craft_bonus, 0.0, MAX_SHAPING_FLOAT)
    hat_craft_cap = _validate_nonneg_int("hat_craft_cap", hat_craft_cap, hi=MAX_INT32)
    target_kl = _validate_finite_float("target_kl", target_kl, 0.0, MAX_SHAPING_FLOAT)
    exact_kit_frac = _validate_finite_float("exact_kit_frac", exact_kit_frac, 0.0, 1.0)
    spider_frac = _validate_finite_float("spider_frac", spider_frac, 0.0, 1.0)
    tentacle_prox_pen = _validate_finite_float("tentacle_prox_pen", tentacle_prox_pen, 0.0, MAX_SHAPING_FLOAT)
    tentacle_prox_radius = _validate_finite_float("tentacle_prox_radius", tentacle_prox_radius, 0.5, 25.0)
    tentacle_unemerged_mult = _validate_finite_float("tentacle_unemerged_mult", tentacle_unemerged_mult, 0.0, 1.0)
    shadow_atk_prox_pen = _validate_finite_float("shadow_atk_prox_pen", shadow_atk_prox_pen, 0.0, MAX_SHAPING_FLOAT)
    shadow_atk_prox_radius = _validate_finite_float("shadow_atk_prox_radius", shadow_atk_prox_radius, 0.5, 25.0)
    cavein_prox_pen = _validate_finite_float("cavein_prox_pen", cavein_prox_pen, 0.0, MAX_SHAPING_FLOAT)
    cavein_prox_radius = _validate_finite_float("cavein_prox_radius", cavein_prox_radius, 0.5, 25.0)
    stun_close_bonus = _validate_finite_float("stun_close_bonus", stun_close_bonus, 0.0, MAX_SHAPING_FLOAT)
    stun_close_cap = _validate_nonneg_int("stun_close_cap", stun_close_cap, hi=MAX_INT32)
    torch_ag_pen = _validate_finite_float("torch_ag_pen", torch_ag_pen, 0.0, MAX_SHAPING_FLOAT)
    light_in_light_pen = _validate_finite_float("light_in_light_pen", light_in_light_pen, 0.0, MAX_SHAPING_FLOAT)
    overcraft_pen = _validate_finite_float("overcraft_pen", overcraft_pen, 0.0, MAX_SHAPING_FLOAT)
    wall_push_pen = _validate_finite_float("wall_push_pen", wall_push_pen, 0.0, MAX_SHAPING_FLOAT)
    weak_ag_pen = _validate_finite_float("weak_ag_pen", weak_ag_pen, 0.0, MAX_SHAPING_FLOAT)
    dark_unequip_pen = _validate_finite_float("dark_unequip_pen", dark_unequip_pen, 0.0, MAX_SHAPING_FLOAT)
    bare_head_pen = _validate_finite_float("bare_head_pen", bare_head_pen, 0.0, MAX_SHAPING_FLOAT)
    hp_loss_coef, hp_heal_coef = _validate_hp_shaping_coefs(hp_loss_coef, hp_heal_coef)
    bluecap_heal_bonus = _validate_bluecap_heal_bonus(bluecap_heal_bonus, hp_loss_coef, hp_heal_coef)
    bluecap_heal_cap = _validate_nonneg_int("bluecap_heal_cap", bluecap_heal_cap, hi=MAX_INT32)

    batch_steps = num_envs * rollout_len
    num_updates = max(1, (total_steps + batch_steps - 1) // batch_steps)

    bc_ref_actor = None
    resumed_ts: Optional[dict] = None
    start_update = 0
    global_steps = 0
    cur_dmg_scale = float(dmg_scale)
    anneal_unlocked = False
    best_score = (-1.0, -1.0, -1.0)  # (win_rate, ag_kill_rate, mean_ag_dmg)

    # Preserve any pre-existing superior best.pt in run_dir so warm-starts or resumes cannot clobber it.
    existing_best = _read_existing_best_score(best_ckpt, torch.device("cpu"))
    if existing_best is not None:
        best_score = existing_best

    if resume_ckpt:
        model, ckpt_meta, resumed_ts = load_checkpoint_with_training_state(
            resume_ckpt, device=device, require_full=True
        )
        assert resumed_ts is not None
        arch = model.arch
        hidden_dim = model.hidden_dim
        saved_ne = int(resumed_ts["num_envs"])
        saved_rl = int(resumed_ts["rollout_len"])
        if saved_ne != num_envs or saved_rl != rollout_len:
            raise ValueError(
                f"Resume rollout batch size mismatch: checkpoint used num_envs={saved_ne}, rollout_len={saved_rl}, "
                f"but resume requested num_envs={num_envs}, rollout_len={rollout_len}. "
                f"Match original batch dimensions for --resume or use --init-ckpt for a fresh schedule."
            )
        start_update = int(resumed_ts["update"])
        global_steps = int(resumed_ts["global_steps"])
        cur_dmg_scale = float(resumed_ts["cur_dmg_scale"])
        anneal_unlocked = bool(resumed_ts["anneal_unlocked"])
        dmg_scale_end = float(resumed_ts["dmg_scale_end"])
        adaptive_anneal_win = float(resumed_ts["adaptive_anneal_win"])
        shadow_kill_bonus = _validate_finite_float(
            "resumed shadow_kill_bonus", resumed_ts["shadow_kill_bonus"], 0.0, MAX_SHAPING_FLOAT
        )
        shadow_kill_cap = _validate_nonneg_int("resumed shadow_kill_cap", resumed_ts["shadow_kill_cap"], hi=MAX_INT32)
        hat_craft_bonus = _validate_finite_float(
            "resumed hat_craft_bonus", resumed_ts.get("hat_craft_bonus", 0.0), 0.0, MAX_SHAPING_FLOAT
        )
        hat_craft_cap = _validate_nonneg_int("resumed hat_craft_cap", resumed_ts.get("hat_craft_cap", 3), hi=MAX_INT32)
        exact_kit_frac = _validate_finite_float("resumed exact_kit_frac", resumed_ts["exact_kit_frac"], 0.0, 1.0)
        spider_frac = _validate_finite_float(
            "resumed spider_frac", resumed_ts.get("spider_frac", spider_frac), 0.0, 1.0
        )
        target_kl = _validate_finite_float(
            "resumed target_kl", resumed_ts.get("target_kl", target_kl), 0.0, MAX_SHAPING_FLOAT
        )
        tentacle_prox_pen = _validate_finite_float(
            "resumed tentacle_prox_pen", resumed_ts["tentacle_prox_pen"], 0.0, MAX_SHAPING_FLOAT
        )
        tentacle_prox_radius = _validate_finite_float(
            "resumed tentacle_prox_radius", resumed_ts["tentacle_prox_radius"], 0.5, 25.0
        )
        tentacle_unemerged_mult = _validate_finite_float(
            "resumed tentacle_unemerged_mult", resumed_ts.get("tentacle_unemerged_mult", 1.0), 0.0, 1.0
        )
        shadow_atk_prox_pen = _validate_finite_float(
            "resumed shadow_atk_prox_pen", resumed_ts.get("shadow_atk_prox_pen", shadow_atk_prox_pen), 0.0, MAX_SHAPING_FLOAT
        )
        shadow_atk_prox_radius = _validate_finite_float(
            "resumed shadow_atk_prox_radius", resumed_ts.get("shadow_atk_prox_radius", shadow_atk_prox_radius), 0.5, 25.0
        )
        cavein_prox_pen = _validate_finite_float(
            "resumed cavein_prox_pen", resumed_ts.get("cavein_prox_pen", cavein_prox_pen), 0.0, MAX_SHAPING_FLOAT
        )
        cavein_prox_radius = _validate_finite_float(
            "resumed cavein_prox_radius", resumed_ts.get("cavein_prox_radius", cavein_prox_radius), 0.5, 25.0
        )
        stun_close_bonus = _validate_finite_float(
            "resumed stun_close_bonus", resumed_ts.get("stun_close_bonus", 0.0), 0.0, MAX_SHAPING_FLOAT
        )
        stun_close_cap = _validate_nonneg_int(
            "resumed stun_close_cap", resumed_ts.get("stun_close_cap", 35), hi=MAX_INT32
        )
        torch_ag_pen = _validate_finite_float(
            "resumed torch_ag_pen", resumed_ts["torch_ag_pen"], 0.0, MAX_SHAPING_FLOAT
        )
        light_in_light_pen = _validate_finite_float(
            "resumed light_in_light_pen", resumed_ts["light_in_light_pen"], 0.0, MAX_SHAPING_FLOAT
        )
        overcraft_pen = _validate_finite_float(
            "resumed overcraft_pen", resumed_ts["overcraft_pen"], 0.0, MAX_SHAPING_FLOAT
        )
        wall_push_pen = _validate_finite_float(
            "resumed wall_push_pen", resumed_ts.get("wall_push_pen", 0.0), 0.0, MAX_SHAPING_FLOAT
        )
        weak_ag_pen = _validate_finite_float(
            "resumed weak_ag_pen", resumed_ts.get("weak_ag_pen", 0.0), 0.0, MAX_SHAPING_FLOAT
        )
        dark_unequip_pen = _validate_finite_float(
            "resumed dark_unequip_pen", resumed_ts.get("dark_unequip_pen", 0.0), 0.0, MAX_SHAPING_FLOAT
        )
        hp_loss_coef, hp_heal_coef = _validate_hp_shaping_coefs(
            resumed_ts["hp_loss_coef"], resumed_ts["hp_heal_coef"], prefix="resumed "
        )
        bluecap_heal_bonus = _validate_bluecap_heal_bonus(
            resumed_ts.get("bluecap_heal_bonus", 0.0), hp_loss_coef, hp_heal_coef, prefix="resumed "
        )
        bluecap_heal_cap = _validate_nonneg_int(
            "resumed bluecap_heal_cap", resumed_ts.get("bluecap_heal_cap", 3), hi=MAX_INT32
        )
        # Restore full warmup & actor schedules from the required persisted training state.
        critic_warmup_updates = _validate_nonneg_int(
            "resumed critic_warmup_updates", resumed_ts["critic_warmup_updates"], hi=MAX_INT32
        )
        allow_critic_only = bool(resumed_ts["allow_critic_only"])
        kl_init_coef = _validate_finite_float(
            "resumed kl_init_coef", resumed_ts["kl_init_coef"], 0.0, MAX_SHAPING_FLOAT
        )
        kl_decay_frac = float(resumed_ts["kl_decay_frac"])
        lr = float(resumed_ts["lr"])
        lr_end = float(resumed_ts["lr_end"])
        ent_move_coef = float(resumed_ts["ent_move_coef"])
        ent_verb_coef = float(resumed_ts["ent_verb_coef"])
        ent_end_mult = float(resumed_ts["ent_end_mult"])
        saved_bs = resumed_ts.get("best_score")
        if isinstance(saved_bs, (list, tuple)) and len(saved_bs) == 3:
            best_score = max(best_score, (float(saved_bs[0]), float(saved_bs[1]), float(saved_bs[2])))
        if start_update >= num_updates:
            raise ValueError(
                f"resume_ckpt {resume_ckpt} is already at update {start_update} >= num_updates={num_updates}; "
                f"increase total_steps to continue training."
            )
        ref_sd = resumed_ts.get("bc_ref_actor_state_dict")
        if kl_init_coef > 0.0:
            if ref_sd is None:
                # Check whether any remaining update actually needs BC KL regularization.
                next_sched = compute_update_schedule(
                    upd=min(num_updates, max(start_update + 1, critic_warmup_updates + 1)),
                    num_updates=num_updates,
                    critic_warmup_updates=critic_warmup_updates,
                    lr=lr,
                    lr_end=lr_end,
                    ent_move_coef=ent_move_coef,
                    ent_verb_coef=ent_verb_coef,
                    ent_end_mult=ent_end_mult,
                    kl_init_coef=kl_init_coef,
                    kl_decay_frac=kl_decay_frac,
                    has_bc_ref=True,
                    allow_critic_only=allow_critic_only,
                )
                if float(next_sched["cur_kl"]) > 0.0:
                    raise ValueError(
                        f"resume_ckpt {resume_ckpt} requires remaining BC KL regularization "
                        f"(kl_init_coef={kl_init_coef}) but lacks bc_ref_actor_state_dict"
                    )
            else:
                with torch.random.fork_rng(devices=[]):
                    bc_ref_actor = ActorNet(obs_dim=OBS_DIM, hidden_dim=hidden_dim, arch=arch).to(device)
                    bc_ref_actor.load_state_dict(ref_sd)
                    bc_ref_actor.eval()
                    for p in bc_ref_actor.parameters():
                        p.requires_grad_(False)
        print(
            f"[PPO:{run_name}] Resumed full training state from {resume_ckpt} "
            f"(arch={arch}, hidden={hidden_dim}, start_upd={start_update}, warmup={critic_warmup_updates}, "
            f"kl_init={kl_init_coef}, has_bc_ref={bc_ref_actor is not None}, best={best_score})"
        )
    elif init_ckpt:
        model, ckpt_meta = load_checkpoint(
            init_ckpt,
            device=device,
            load_critic=True,
            allow_engine_fingerprint_mismatch=allow_engine_fingerprint_mismatch,
        )
        arch = model.arch
        hidden_dim = model.hidden_dim
        critic_warmup_updates = _validate_nonneg_int(
            "critic_warmup_updates", 0 if critic_warmup_updates is None else critic_warmup_updates, hi=MAX_INT32
        )
        kl_init_coef = _validate_finite_float(
            "kl_init_coef", 0.0 if kl_init_coef is None else kl_init_coef, 0.0, MAX_SHAPING_FLOAT
        )
        if kl_init_coef > 0.0:
            bc_ref_actor = copy.deepcopy(model.actor).to(device)
            bc_ref_actor.eval()
            for p in bc_ref_actor.parameters():
                p.requires_grad_(False)
        print(
            f"[PPO:{run_name}] Warm-started weights only from {init_ckpt} "
            f"(arch={arch}, hidden={hidden_dim}, warmup={critic_warmup_updates}, "
            f"kl_init={kl_init_coef}, preserved_best={existing_best})"
        )
    elif init_bc:
        model, bc_meta = load_checkpoint(init_bc, device=device, load_critic=False)
        arch = model.arch
        hidden_dim = model.hidden_dim
        critic_warmup_updates = _validate_nonneg_int(
            "critic_warmup_updates", 12 if critic_warmup_updates is None else critic_warmup_updates, hi=MAX_INT32
        )
        kl_init_coef = _validate_finite_float(
            "kl_init_coef", 0.02 if kl_init_coef is None else kl_init_coef, 0.0, MAX_SHAPING_FLOAT
        )
        unburied = model.actor.unbury_verb_biases(min_bias=unbury_bias)
        print(
            f"[PPO:{run_name}] Loaded BC init {init_bc} (arch={arch}, hidden={hidden_dim}, "
            f"unburied_verb_biases={unburied})"
        )
        if kl_init_coef > 0.0:
            bc_ref_actor = copy.deepcopy(model.actor).to(device)
            bc_ref_actor.eval()
            for p in bc_ref_actor.parameters():
                p.requires_grad_(False)
    else:
        model = ActorCritic(hidden_dim=hidden_dim, arch=arch).to(device)
        critic_warmup_updates = _validate_nonneg_int(
            "critic_warmup_updates", 0 if critic_warmup_updates is None else critic_warmup_updates, hi=MAX_INT32
        )
        kl_init_coef = _validate_finite_float(
            "kl_init_coef", 0.0 if kl_init_coef is None else kl_init_coef, 0.0, MAX_SHAPING_FLOAT
        )
        if kl_init_coef > 0.0:
            raise ValueError("kl_init_coef > 0 requires --init-bc or --init-ckpt")
        print(f"[PPO:{run_name}] Scratch init (arch={arch}, hidden={hidden_dim})")

    if stop_after_update is not None and stop_after_update <= start_update:
        raise ValueError(
            f"stop_after_update ({stop_after_update}) must exceed start_update ({start_update})"
        )
    # Validate update/warmup schedule up front before launching workers.
    compute_update_schedule(
        upd=start_update + 1,
        num_updates=num_updates,
        critic_warmup_updates=critic_warmup_updates,
        lr=lr,
        lr_end=lr_end,
        ent_move_coef=ent_move_coef,
        ent_verb_coef=ent_verb_coef,
        ent_end_mult=ent_end_mult,
        kl_init_coef=kl_init_coef,
        kl_decay_frac=kl_decay_frac,
        has_bc_ref=bc_ref_actor is not None,
        allow_critic_only=allow_critic_only,
    )

    actor_opt = torch.optim.Adam(model.actor.parameters(), lr=lr, eps=1e-5)
    critic_opt = torch.optim.Adam(model.critic.parameters(), lr=lr * 1.5, eps=1e-5)
    if resumed_ts is not None:
        if "actor_opt" in resumed_ts:
            actor_opt.load_state_dict(resumed_ts["actor_opt"])
        if "critic_opt" in resumed_ts:
            critic_opt.load_state_dict(resumed_ts["critic_opt"])

    train_cfg = SimConfigSpec(
        randomize=True,
        spawn_ruins_nightmare=spawn_ruins_nightmare,
        torch_skill=True,
        spawn_spiders=True,  # Under randomize=True, Rust samples 50/50 spiders ON/OFF per episode
        require_chest_open=True,
        auto_reset=True,
        ticks_per_step=ticks_per_step,
        spawn_idle_wakeup=spawn_idle_wakeup,
        rtt_mean_ms=rtt_mean_ms,
        rtt_jitter_ms=rtt_jitter_ms,
        rtt_min_ms=rtt_min_ms,
        rtt_max_ms=rtt_max_ms,
        dense_reward_scale=1.0,  # Keep raw Rust dense deltas intact; scale cleanly in train_rew below
        start_hambat_freshness=start_hambat_freshness,
        start_bluecaps=start_bluecaps,
    )

    env_specs = _build_training_env_specs(
        num_envs=num_envs,
        train_cfg=train_cfg,
        exact_kit_frac=exact_kit_frac,
        spawn_ruins_nightmare=spawn_ruins_nightmare,
        spider_frac=spider_frac,
    )
    n_exact = sum(n for n, cfg in env_specs if not cfg.randomize)
    n_rand = num_envs - n_exact

    # Hybrid CPU-rollout shadow copy eliminates per-step host/device sync stalls on MPS/CUDA.
    # Isolate shadow construction from global RNG so seeded rollouts stay identical to CPU mode (F-001).
    if hybrid_rollout:
        with torch.random.fork_rng(devices=[]):
            rollout_model = ActorCritic(hidden_dim=hidden_dim, arch=arch).to(rollout_device)
            rollout_model.eval()
            for p in rollout_model.parameters():
                p.requires_grad_(False)
            _sync_module_weights(model, rollout_model)
            if bc_ref_actor is not None and arch == "gru":
                rollout_bc_ref: Optional[ActorNet] = ActorNet(
                    obs_dim=OBS_DIM, hidden_dim=hidden_dim, arch=arch
                ).to(rollout_device)
                rollout_bc_ref.eval()
                for p in rollout_bc_ref.parameters():
                    p.requires_grad_(False)
                _sync_module_weights(bc_ref_actor, rollout_bc_ref)
            else:
                rollout_bc_ref = bc_ref_actor
    else:
        rollout_model = model
        rollout_bc_ref = bc_ref_actor

    # Pre-allocate rollout tensors on rollout_device (transferred once per update when hybrid)
    b_obs = torch.zeros((rollout_len, num_envs, OBS_DIM), dtype=torch.float32, device=rollout_device)
    b_extra = torch.zeros((rollout_len, num_envs, CRITIC_EXTRA_DIM), dtype=torch.float32, device=rollout_device)
    b_mm = torch.zeros((rollout_len, num_envs, MOVE_ACTIONS), dtype=torch.uint8, device=rollout_device)
    b_vm = torch.zeros((rollout_len, num_envs, VERB_ACTIONS), dtype=torch.uint8, device=rollout_device)
    b_mact = torch.zeros((rollout_len, num_envs), dtype=torch.int64, device=rollout_device)
    b_vact = torch.zeros((rollout_len, num_envs), dtype=torch.int64, device=rollout_device)
    b_logp = torch.zeros((rollout_len, num_envs), dtype=torch.float32, device=rollout_device)
    b_val = torch.zeros((rollout_len, num_envs), dtype=torch.float32, device=rollout_device)
    b_rew = torch.zeros((rollout_len, num_envs), dtype=torch.float32, device=rollout_device)
    b_done = torch.zeros((rollout_len, num_envs), dtype=torch.float32, device=rollout_device)
    b_prev_done = torch.zeros((rollout_len, num_envs), dtype=torch.float32, device=rollout_device)
    b_rew_np = np.zeros((rollout_len, num_envs), dtype=np.float32)
    b_done_np = np.zeros((rollout_len, num_envs), dtype=np.float32)
    b_prev_done_np = np.zeros((rollout_len, num_envs), dtype=np.float32)

    recent_eps: list[dict] = []
    t_start = time.perf_counter()

    step_rust = 0.0005 * (ticks_per_step / 3.0)
    env_cm = (
        ArenaVecEnv(
            num_envs=num_envs,
            num_threads=num_threads,
            config=train_cfg,
            with_critic_extra=True,
            lib_path=lib_path,
        )
        if len(env_specs) == 1 and env_specs[0][1] is train_cfg
        else _MixedArenaVecEnv(env_specs, num_threads=num_threads, lib_path=lib_path)
    )
    with env_cm as env:
        init_seeds = np.arange(
            TRAIN_SEED_BASE + seed * 10_000,
            TRAIN_SEED_BASE + seed * 10_000 + num_envs,
            dtype=np.uint64,
        )
        obs_np, extra_np, mm_np, vm_np = env.reset(init_seeds)
        assert extra_np is not None

        h_actor = rollout_model.actor.init_hidden(num_envs, rollout_device)
        h_critic = rollout_model.critic.init_hidden(num_envs, rollout_device)
        h_ref = rollout_bc_ref.init_hidden(num_envs, rollout_device) if rollout_bc_ref is not None else None
        prev_done_np = np.zeros((num_envs,), dtype=np.float32)
        prev_done_any = False
        prev_ag_dead = np.zeros((num_envs,), dtype=bool)

        # Light episode-phase stagger (0..120 steps across envs) so parallel envs desync naturally
        stagger_rng = np.random.default_rng(seed + 777)
        for s_i in range(60):
            active_m = (np.arange(num_envs) % 60) > s_i
            mv_s = np.where(active_m, stagger_rng.integers(0, MOVE_ACTIONS, size=num_envs), 0).astype(np.uint8)
            vb_s = np.zeros((num_envs,), dtype=np.uint8)
            obs_np, extra_np, _, d_s, _, mm_np, vm_np, _ = env.step(mv_s, vb_s, collect_stats=False)
            assert extra_np is not None
        prev_hp = (obs_np[:, 0] * 150.0).astype(np.float32).copy()
        prev_san = (obs_np[:, 2] * 200.0).astype(np.float32).copy()
        prev_blues = (obs_np[:, 20] * 5.0).astype(np.float32).copy()
        prev_hats = (obs_np[:, 17] * 4.0).astype(np.float32).copy()
        prev_skins = (obs_np[:, 24] * 10.0).astype(np.float32).copy()
        prev_ag_hp_frac = extra_np[:, 0].astype(np.float32).copy()
        ep_sh_kills = np.zeros((num_envs,), dtype=np.int32)
        ep_hat_crafts = np.zeros((num_envs,), dtype=np.int32)
        ep_blue_heals = np.zeros((num_envs,), dtype=np.int32)
        ep_stun_bonuses = np.zeros((num_envs,), dtype=np.int32)
        prev_ag_stun = ((obs_np[:, 36] > 0.5) & ((obs_np[:, 50] > 0.5) | (obs_np[:, 51] > 0.5))).copy()

        threads_desc = (
            f"{sum(env.pool_threads)} ({env.pool_threads})"
            if isinstance(env, _MixedArenaVecEnv)
            else str(num_threads)
        )
        dev_desc = f"{device} (rollout={rollout_device})" if hybrid_rollout else str(device)
        print(
            f"[PPO:{run_name}] Starting {num_updates} updates ({num_updates * batch_steps:,} env-steps, "
            f"device={dev_desc}, N={num_envs} [rand={n_rand}, exact9.74={n_exact}], T={rollout_len}, "
            f"threads={threads_desc}, torch_threads={torch.get_num_threads()}, "
            f"sh_bonus={shadow_kill_bonus}x{shadow_kill_cap}, hat_bonus={hat_craft_bonus}x{hat_craft_cap}, "
            f"blue_bonus={bluecap_heal_bonus}x{bluecap_heal_cap}, "
            f"tent_pen={tentacle_prox_pen}@{tentacle_prox_radius:.1f}u(unem={tentacle_unemerged_mult}), "
            f"sh_atk_pen={shadow_atk_prox_pen}@{shadow_atk_prox_radius:.1f}u, "
            f"ci_pen={cavein_prox_pen}@{cavein_prox_radius:.1f}u, "
            f"stun_close={stun_close_bonus}x{stun_close_cap}, hp={hp_loss_coef}/{hp_heal_coef})"
        )

        for upd in range(start_update + 1, num_updates + 1):
            sched = compute_update_schedule(
                upd=upd,
                num_updates=num_updates,
                critic_warmup_updates=critic_warmup_updates,
                lr=lr,
                lr_end=lr_end,
                ent_move_coef=ent_move_coef,
                ent_verb_coef=ent_verb_coef,
                ent_end_mult=ent_end_mult,
                kl_init_coef=kl_init_coef,
                kl_decay_frac=kl_decay_frac,
                has_bc_ref=bc_ref_actor is not None,
                allow_critic_only=allow_critic_only,
            )
            cur_lr = float(sched["cur_lr"])
            cur_ent_m = float(sched["cur_ent_m"])
            cur_ent_v = float(sched["cur_ent_v"])
            cur_kl = float(sched["cur_kl"])
            in_critic_warmup = bool(sched["in_critic_warmup"])

            for pg in actor_opt.param_groups:
                pg["lr"] = cur_lr
            for pg in critic_opt.param_groups:
                pg["lr"] = cur_lr * 1.5

            # Adaptive outcome annealing: keep full AG damage signal until policy enters the winning basin
            # (val_win_rate >= adaptive_anneal_win), then gently shift focus toward pure ChestOpened outcome.
            if anneal_unlocked:
                cur_dmg_scale = max(dmg_scale_end, cur_dmg_scale * 0.992)

            track_ref = rollout_bc_ref is not None and h_ref is not None and (cur_kl > 0.0 or (in_critic_warmup and kl_init_coef > 0.0))
            init_ha = h_actor.detach().clone() if h_actor is not None else None
            init_hc = h_critic.detach().clone() if h_critic is not None else None
            init_href = h_ref.detach().clone() if (h_ref is not None and cur_kl > 0.0) else None

            t_roll0 = time.perf_counter()
            rollout_model.eval()
            for t in range(rollout_len):
                obs_t = torch.from_numpy(obs_np).to(rollout_device)
                extra_t = torch.from_numpy(extra_np).to(rollout_device)
                mm_t = torch.from_numpy(mm_np).to(rollout_device)
                vm_t = torch.from_numpy(vm_np).to(rollout_device)

                b_prev_done_np[t] = prev_done_np
                if h_actor is not None and prev_done_any:
                    reset_m = (1.0 - torch.from_numpy(prev_done_np).to(rollout_device)).view(1, num_envs, 1)
                    h_actor = h_actor * reset_m
                    h_critic = h_critic * reset_m
                    if track_ref:
                        h_ref = h_ref * reset_m

                b_obs[t] = obs_t
                b_extra[t] = extra_t
                b_mm[t] = mm_t
                b_vm[t] = vm_t

                m_act, v_act, logp, val, h_actor, h_critic = rollout_model.rollout_step(
                    obs_t, extra_t, mm_t, vm_t, h_actor, h_critic
                )
                if track_ref:
                    assert rollout_bc_ref is not None
                    with torch.no_grad():
                        _, _, h_ref = rollout_bc_ref.forward_step(obs_t, h_ref)
                b_mact[t] = m_act
                b_vact[t] = v_act
                b_logp[t] = logp
                b_val[t] = val

                # Pack (move, verb) into one uint8 GPU->CPU transfer to halve per-step PCIe syncs.
                if rollout_device.type == "cpu":
                    m_act_np = m_act.numpy().astype(np.uint8)
                    v_act_np = v_act.numpy().astype(np.uint8)
                else:
                    acts_cpu = torch.stack((m_act, v_act), dim=0).to(dtype=torch.uint8).cpu().numpy()
                    m_act_np, v_act_np = acts_cpu[0], acts_cpu[1]
                # Compute client-visible discipline penalties on `obs_np` BEFORE `env.step` mutates it in-place.
                pre_obs_wall = obs_np[:, [6, 7, 26]].copy() if wall_push_pen > 0.0 else None
                disc_pen_pre = (
                    _compute_discipline_penalties(
                        obs_np,
                        v_act_np,
                        torch_ag_pen=torch_ag_pen,
                        light_in_light_pen=light_in_light_pen,
                        overcraft_pen=overcraft_pen,
                        weak_ag_pen=weak_ag_pen,
                        dark_unequip_pen=dark_unequip_pen,
                        bare_head_pen=bare_head_pen,
                    )
                    if (
                        torch_ag_pen > 0.0
                        or light_in_light_pen > 0.0
                        or overcraft_pen > 0.0
                        or weak_ag_pen > 0.0
                        or dark_unequip_pen > 0.0
                        or bare_head_pen > 0.0
                    )
                    else None
                )
                obs_np, extra_np, rew_np, done_np, out_np, mm_np, vm_np, done_stats = env.step(
                    m_act_np,
                    v_act_np,
                    collect_stats=True,
                )
                assert extra_np is not None

                # Exact algebraic decomposition of Rust step reward (preserves engine fingerprint & Truth Gate):
                # rew_np = -0.0005 + dense_rust + term_rust, where dense_rust = 5*dmg_delta/10000 + 0.05*sh_kills.
                is_done = done_np != 0
                is_win = is_done & ((out_np == 1) | (out_np == 2))
                is_timeout = is_done & (out_np == 4)
                is_death = is_done & (out_np == 3)
                term_rust = np.where(is_done, np.where(is_win, 10.0, -10.0), 0.0).astype(np.float32)
                dense_rust = np.maximum(0.0, rew_np - term_rust + step_rust).astype(np.float32)

                cur_ag_hp_frac = extra_np[:, 0].astype(np.float32)
                dense_term, ep_sh_kills = _compute_dense_with_shadow_bonus(
                    dense_rust=dense_rust,
                    prev_ag_hp_frac=prev_ag_hp_frac,
                    cur_ag_hp_frac=cur_ag_hp_frac,
                    is_done=is_done,
                    done_stats=done_stats,
                    ep_sh_kills=ep_sh_kills,
                    cur_dmg_scale=cur_dmg_scale,
                    shadow_kill_bonus=shadow_kill_bonus,
                    shadow_kill_cap=shadow_kill_cap,
                )
                prev_ag_hp_frac = cur_ag_hp_frac.copy()

                # Non-farmable HP discipline (penalize HP lost; optionally return <=0.9x on real bluecap heals).
                cur_hp = (obs_np[:, 0] * 150.0).astype(np.float32)
                cur_san = (obs_np[:, 2] * 200.0).astype(np.float32)
                cur_blues = (obs_np[:, 20] * 5.0).astype(np.float32)
                _, _, hp_rew = _compute_hp_shaping(
                    prev_hp=prev_hp,
                    cur_hp=cur_hp,
                    is_done=is_done,
                    is_death=is_death,
                    hp_loss_coef=hp_loss_coef,
                    hp_heal_coef=hp_heal_coef,
                )
                blue_rew, ep_blue_heals = _compute_bluecap_heal_bonus(
                    prev_hp=prev_hp,
                    cur_hp=cur_hp,
                    prev_san=prev_san,
                    prev_blues=prev_blues,
                    cur_blues=cur_blues,
                    is_done=is_done,
                    ep_blue_heals=ep_blue_heals,
                    bluecap_heal_bonus=bluecap_heal_bonus,
                    bluecap_heal_cap=bluecap_heal_cap,
                )
                prev_hp = cur_hp.copy()
                prev_san = cur_san.copy()
                prev_blues = cur_blues.copy()

                cur_hats = (obs_np[:, 17] * 4.0).astype(np.float32)
                cur_skins = (obs_np[:, 24] * 10.0).astype(np.float32)
                hat_rew, ep_hat_crafts = _compute_hat_craft_bonus(
                    prev_hats=prev_hats,
                    cur_hats=cur_hats,
                    prev_skins=prev_skins,
                    cur_skins=cur_skins,
                    is_done=is_done,
                    ep_hat_crafts=ep_hat_crafts,
                    hat_craft_bonus=hat_craft_bonus,
                    hat_craft_cap=hat_craft_cap,
                )
                prev_hats = cur_hats.copy()
                prev_skins = cur_skins.copy()

                # One-time HWM milestone when AG dies (bridges 3s chest-spawn window before +win_bonus).
                ag_dead_now = (~is_done) & (extra_np[:, 1] > 0.5)
                kill_bonus = np.where(ag_dead_now & (~prev_ag_dead), ag_kill_bonus, 0.0).astype(np.float32)
                prev_ag_dead = np.where(is_done, False, prev_ag_dead | ag_dead_now)

                # Non-farmable tentacle danger-zone shaping (pure client-visible obs[131:147]):
                # penalizes lingering inside `tentacle_prox_radius` of any tentacle so Wilson avoids
                # 60-dmg flinch-locks before the 0.45s AtkPre + 200ms RTT window closes. Strictly <= 0.
                t_pen = _compute_tentacle_prox_penalty(
                    obs_np,
                    is_done,
                    tentacle_prox_pen,
                    radius=tentacle_prox_radius,
                    unemerged_mult=tentacle_unemerged_mult,
                )
                sh_atk_pen = _compute_shadow_atk_prox_penalty(
                    obs_np,
                    is_done,
                    shadow_atk_prox_pen,
                    radius=shadow_atk_prox_radius,
                )
                ci_pen = _compute_cavein_prox_penalty(
                    obs_np,
                    is_done,
                    cavein_prox_pen,
                    radius=cavein_prox_radius,
                )
                stun_rew, prev_ag_stun, ep_stun_bonuses = _compute_stun_close_bonus(
                    obs_np=obs_np,
                    prev_ag_stun=prev_ag_stun,
                    is_done=is_done,
                    ep_stun_bonuses=ep_stun_bonuses,
                    stun_close_bonus=stun_close_bonus,
                    stun_close_cap=stun_close_cap,
                )
                # Pre-step discipline penalties come solely from `pre_obs` and `v_act` (never auto-reset
                # post-step state), so keep them intact on terminal transitions too.
                disc_pen = disc_pen_pre if disc_pen_pre is not None else 0.0
                if wall_push_pen > 0.0 and pre_obs_wall is not None:
                    free_move = (
                        (~is_done)
                        & (m_act_np != 0)
                        & (v_act_np == 0)
                        & (pre_obs_wall[:, 0] < 0.5)
                        & (pre_obs_wall[:, 1] < 0.5)
                        & (pre_obs_wall[:, 2] < 0.05)
                    )
                    wall_pen = np.where(
                        free_move & (np.hypot(obs_np[:, 3], obs_np[:, 4]) < 0.12),
                        float(wall_push_pen),
                        0.0,
                    ).astype(np.float32)
                else:
                    wall_pen = 0.0

                term_train = np.where(
                    is_win,
                    win_bonus,
                    np.where(is_timeout, timeout_pen, np.where(is_death, death_pen, 0.0)),
                ).astype(np.float32)
                train_rew = (
                    -step_penalty
                    + hp_rew
                    + blue_rew
                    + hat_rew
                    + stun_rew
                    - t_pen
                    - sh_atk_pen
                    - ci_pen
                    - disc_pen
                    - wall_pen
                    + dense_term
                    + kill_bonus
                    + term_train
                ).astype(np.float32)

                b_rew_np[t] = train_rew
                done_f_np = is_done.astype(np.float32)
                b_done_np[t] = done_f_np
                prev_done_np = done_f_np
                prev_done_any = bool(is_done.any())
                if done_stats:
                    recent_eps.extend(done_stats)
                    if len(recent_eps) > 400:
                        recent_eps = recent_eps[-400:]

            # Bulk-copy staged rewards/done flags once per rollout instead of 512 tiny per-step H2D copies.
            b_rew.copy_(torch.from_numpy(b_rew_np))
            b_done.copy_(torch.from_numpy(b_done_np))
            b_prev_done.copy_(torch.from_numpy(b_prev_done_np))

            global_steps += batch_steps
            _synchronize_device(rollout_device)
            t_roll = time.perf_counter() - t_roll0

            # Bootstrap final value & GAE on rollout_device
            with torch.no_grad():
                obs_last = torch.from_numpy(obs_np).to(rollout_device)
                extra_last = torch.from_numpy(extra_np).to(rollout_device)
                hc_boot = h_critic
                if hc_boot is not None and prev_done_any:
                    hc_boot = hc_boot * (1.0 - torch.from_numpy(prev_done_np).to(rollout_device)).view(1, num_envs, 1)
                last_val, _ = rollout_model.critic.forward_step(obs_last, extra_last, hc_boot)
                advantages, returns = _compute_gae(b_rew, b_val, b_done, last_val, gamma, gae_lambda)

            # PPO Update on train device (single batch transfer when hybrid)
            t_upd0 = time.perf_counter()
            if hybrid_rollout:
                nb = device.type == "cuda"
                u_obs = b_obs.to(device, non_blocking=nb)
                u_extra = b_extra.to(device, non_blocking=nb)
                u_pd = b_prev_done.to(device, non_blocking=nb)
                u_mm = b_mm.to(device, non_blocking=nb)
                u_vm = b_vm.to(device, non_blocking=nb)
                u_mact = b_mact.to(device, non_blocking=nb)
                u_vact = b_vact.to(device, non_blocking=nb)
                u_logp = b_logp.to(device, non_blocking=nb)
                u_val = b_val.to(device, non_blocking=nb)
                u_adv = advantages.to(device, non_blocking=nb)
                u_ret = returns.to(device, non_blocking=nb)
                u_ha = init_ha.to(device, non_blocking=nb) if init_ha is not None else None
                u_hc = init_hc.to(device, non_blocking=nb) if init_hc is not None else None
                u_href = init_href.to(device, non_blocking=nb) if init_href is not None else None
            else:
                u_obs, u_extra, u_pd = b_obs, b_extra, b_prev_done
                u_mm, u_vm, u_mact, u_vact = b_mm, b_vm, b_mact, b_vact
                u_logp, u_val, u_adv, u_ret = b_logp, b_val, advantages, returns
                u_ha, u_hc, u_href = init_ha, init_hc, init_href

            model.train()
            # Accumulate minibatch scalar logs on-device to eliminate per-minibatch GPU->CPU .item() stalls.
            vf_sum = torch.zeros((), dtype=torch.float32, device=device)
            ent_m_sum = torch.zeros((), dtype=torch.float32, device=device)
            ent_v_sum = torch.zeros((), dtype=torch.float32, device=device)
            kl_sum = torch.zeros((), dtype=torch.float32, device=device)
            vf_cnt = ent_cnt = kl_cnt = 0
            actor_kl_stopped = False

            for _ in range(ppo_epochs):
                env_perm = torch.randperm(num_envs, device="cpu").to(device)
                for mb in range(num_minibatches):
                    idx = env_perm[mb * envs_per_mb : (mb + 1) * envs_per_mb]
                    mb_obs = u_obs[:, idx]
                    mb_extra = u_extra[:, idx]
                    mb_pd = u_pd[:, idx]
                    mb_mm = u_mm[:, idx]
                    mb_vm = u_vm[:, idx]
                    mb_mact = u_mact[:, idx]
                    mb_vact = u_vact[:, idx]
                    mb_old_logp = u_logp[:, idx]
                    mb_old_val = u_val[:, idx]
                    mb_adv = u_adv[:, idx]
                    mb_ret = u_ret[:, idx]
                    mb_ha = u_ha[:, idx].contiguous() if u_ha is not None else None
                    mb_hc = u_hc[:, idx].contiguous() if u_hc is not None else None
                    mb_href = u_href[:, idx].contiguous() if u_href is not None else None

                    if in_critic_warmup:
                        new_val, _ = model.critic.forward_sequence(mb_obs, mb_extra, mb_pd, mb_hc)
                        vf_loss = F.smooth_l1_loss(new_val, mb_ret, beta=2.0)
                        critic_opt.zero_grad(set_to_none=True)
                        vf_loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.critic.parameters(), max_grad_norm)
                        critic_opt.step()
                        vf_sum += vf_loss.detach()
                        vf_cnt += 1
                        continue

                    if actor_kl_stopped:
                        new_val, _ = model.critic.forward_sequence(mb_obs, mb_extra, mb_pd, mb_hc)
                        v_clipped = mb_old_val + torch.clamp(new_val - mb_old_val, -clip_coef * 5.0, clip_coef * 5.0)
                        vf_loss = torch.max(
                            F.smooth_l1_loss(new_val, mb_ret, beta=2.0, reduction="none"),
                            F.smooth_l1_loss(v_clipped, mb_ret, beta=2.0, reduction="none"),
                        ).mean()
                        if vf_coef > 0.0:
                            critic_opt.zero_grad(set_to_none=True)
                            (vf_coef * vf_loss).backward()
                            torch.nn.utils.clip_grad_norm_(model.critic.parameters(), max_grad_norm)
                            critic_opt.step()
                        vf_sum += vf_loss.detach()
                        vf_cnt += 1
                        continue

                    new_logp, ent_m, ent_v, new_val, m_lp_all, v_lp_all = model.evaluate_sequences(
                        mb_obs, mb_extra, mb_pd, mb_mm, mb_vm, mb_mact, mb_vact, mb_ha, mb_hc
                    )
                    log_ratio = new_logp - mb_old_logp
                    ratio = log_ratio.exp()
                    with torch.no_grad():
                        approx_kl = ((ratio - 1.0) - log_ratio).mean()

                    if target_kl > 0.0 and float(approx_kl.item()) > 1.5 * target_kl:
                        actor_kl_stopped = True
                        kl_sum += approx_kl.detach()
                        kl_cnt += 1
                        v_clipped = mb_old_val + torch.clamp(new_val - mb_old_val, -clip_coef * 5.0, clip_coef * 5.0)
                        vf_loss = torch.max(
                            F.smooth_l1_loss(new_val, mb_ret, beta=2.0, reduction="none"),
                            F.smooth_l1_loss(v_clipped, mb_ret, beta=2.0, reduction="none"),
                        ).mean()
                        if vf_coef > 0.0:
                            critic_opt.zero_grad(set_to_none=True)
                            (vf_coef * vf_loss).backward()
                            torch.nn.utils.clip_grad_norm_(model.critic.parameters(), max_grad_norm)
                            critic_opt.step()
                        vf_sum += vf_loss.detach()
                        vf_cnt += 1
                        continue

                    adv_norm = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                    pg1 = -adv_norm * ratio
                    pg2 = -adv_norm * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                    pg_loss = torch.max(pg1, pg2).mean()

                    # Huber value loss for stability under +/-10 terminal rewards
                    v_clipped = mb_old_val + torch.clamp(new_val - mb_old_val, -clip_coef * 5.0, clip_coef * 5.0)
                    vf_loss_unclipped = F.smooth_l1_loss(new_val, mb_ret, beta=2.0, reduction="none")
                    vf_loss_clipped = F.smooth_l1_loss(v_clipped, mb_ret, beta=2.0, reduction="none")
                    vf_loss = torch.max(vf_loss_unclipped, vf_loss_clipped).mean()

                    # Do not force random movement entropy while Wilson is busy crafting/eating/flinching
                    # (`obs[..., 6] > 0.5`), otherwise stochastic move exploration aborts 1.1s crafts / 0.85s eats!
                    not_busy = (mb_obs[..., 6] < 0.5).to(dtype=ent_m.dtype)
                    ent_m_mean = (ent_m * not_busy).sum() / not_busy.sum().clamp_min(1.0)
                    ent_v_mean = ent_v.mean()
                    actor_loss = pg_loss - cur_ent_m * ent_m_mean - cur_ent_v * ent_v_mean

                    if cur_kl > 0.0 and bc_ref_actor is not None:
                        with torch.no_grad():
                            ref_m, ref_v, _ = bc_ref_actor.forward_sequence(mb_obs, mb_pd, mb_href)
                            ref_m_lp = F.log_softmax(masked_logits(ref_m, mb_mm), dim=-1)
                            ref_v_lp = F.log_softmax(masked_logits(ref_v, mb_vm), dim=-1)
                        # Forward KL: KL(pi_new || pi_bc) on legal actions
                        kl_m = (m_lp_all.exp() * (m_lp_all - ref_m_lp)).sum(dim=-1).mean()
                        kl_v = (v_lp_all.exp() * (v_lp_all - ref_v_lp)).sum(dim=-1).mean()
                        bc_kl = kl_m + kl_v
                        actor_loss = actor_loss + cur_kl * bc_kl

                    actor_opt.zero_grad(set_to_none=True)
                    critic_opt.zero_grad(set_to_none=True)
                    (actor_loss + vf_coef * vf_loss).backward()
                    torch.nn.utils.clip_grad_norm_(model.actor.parameters(), max_grad_norm)
                    torch.nn.utils.clip_grad_norm_(model.critic.parameters(), max_grad_norm)
                    actor_opt.step()
                    critic_opt.step()

                    vf_sum += vf_loss.detach()
                    ent_m_sum += ent_m_mean.detach()
                    ent_v_sum += ent_v_mean.detach()
                    kl_sum += approx_kl.detach()
                    vf_cnt += 1
                    ent_cnt += 1
                    kl_cnt += 1

            _sync_module_weights(model, rollout_model)
            _synchronize_device(device)
            t_upd = time.perf_counter() - t_upd0
            total_dt = time.perf_counter() - t_start
            sps = global_steps / max(1e-6, total_dt)
            upd_sps = batch_steps / max(1e-6, t_roll + t_upd)

            if upd == 1 or upd % 5 == 0 or upd == num_updates:
                tr_n = len(recent_eps)
                tr_win = 100.0 * sum(1 for e in recent_eps if e["outcome"] == 2) / max(1, tr_n)
                tr_kill = 100.0 * sum(1 for e in recent_eps if e["ag_hp_end"] <= 0.0 or e["outcome"] in (1, 2)) / max(1, tr_n)
                tr_p2 = 100.0 * sum(1 for e in recent_eps if e["entered_phase2"]) / max(1, tr_n)
                tr_dmg = float(np.mean([e["ag_damage"] for e in recent_eps])) if tr_n else 0.0
                tr_ret = float(np.mean([e["episode_return"] for e in recent_eps])) if tr_n else 0.0
                tr_sec = float(np.mean([e["sim_secs"] for e in recent_eps])) if tr_n else 0.0
                vf_mean = float(vf_sum.item()) / max(1, vf_cnt)
                ent_m_val = float(ent_m_sum.item()) / ent_cnt if ent_cnt else 0.0
                ent_v_val = float(ent_v_sum.item()) / ent_cnt if ent_cnt else 0.0
                kl_val = float(kl_sum.item()) / kl_cnt if kl_cnt else 0.0
                print(
                    f"[{run_name}] upd {upd:4d}/{num_updates} | steps={global_steps:9,d} | "
                    f"sps={upd_sps:7,.0f} (roll={t_roll:.2f}s upd={t_upd:.2f}s) | "
                    f"tr_win={tr_win:4.1f}% kill={tr_kill:4.1f}% p2={tr_p2:4.1f}% dmg={tr_dmg:5.0f} ret={tr_ret:+5.2f} t={tr_sec:5.1f}s | "
                    f"vf={vf_mean:.3f} entM={ent_m_val:.2f} "
                    f"entV={ent_v_val:.2f} kl={kl_val:.4f}"
                    + (" [CRITIC_WARMUP]" if in_critic_warmup else "")
                )

            run_eval = upd % eval_every == 0 or upd == num_updates
            should_stop = stop_after_update is not None and upd >= stop_after_update
            if run_eval:
                rep = run_behavior_runner(
                    label=f"{run_name}@upd{upd}",
                    agent_kind="policy",
                    model=rollout_model,
                    device=rollout_device,
                    split="val",
                    rtt_ms=eval_rtt_ms,
                    rtt_jitter_ms=eval_rtt_jitter_ms,
                    ticks_per_step=ticks_per_step,
                    spawn_idle_wakeup=spawn_idle_wakeup,
                    start_hambat_freshness=start_hambat_freshness,
                    start_bluecaps=start_bluecaps,
                    deterministic=True,
                    max_seeds_per_queue=eval_seeds,
                    print_tables=True,
                    num_threads=min(8, max(1, num_threads)),
                    lib_path=lib_path,
                )
                ov = rep["overall"]
                if ov["takeover_rate"] > 0.0:
                    raise RuntimeError(f"Truth Gate violation: takeover_rate={ov['takeover_rate']} > 0!")
                if ov["win_rate"] >= adaptive_anneal_win and not anneal_unlocked:
                    anneal_unlocked = True
                    print(
                        f"  >>> [{run_name}] Win rate {ov['win_rate']*100:.1f}% >= {adaptive_anneal_win*100:.0f}%: "
                        f"unlocking adaptive dense annealing ({cur_dmg_scale:.2f} -> {dmg_scale_end:.2f})"
                    )
                score = (ov["win_rate"], ov["ag_kill_rate"], ov["mean_ag_dmg"])
                meta = {
                    "run_name": run_name,
                    "init_bc": init_bc,
                    "init_ckpt": init_ckpt,
                    "resume_ckpt": resume_ckpt,
                    "update": upd,
                    "global_steps": global_steps,
                    "elapsed_sec": round(total_dt, 1),
                    "mean_sps": round(sps, 1),
                    "dmg_scale": round(cur_dmg_scale, 3),
                    "kl_coef": round(cur_kl, 4),
                    "val_overall": ov,
                    "val_queues": rep["queues"],
                    "buried_verbs": rep["buried_verbs"],
                }
                is_new_best = score > best_score
                if is_new_best:
                    best_score = score
                t_state = {
                    "update": upd,
                    "global_steps": global_steps,
                    "num_envs": num_envs,
                    "rollout_len": rollout_len,
                    "best_score": list(best_score),
                    "cur_dmg_scale": cur_dmg_scale,
                    "anneal_unlocked": anneal_unlocked,
                    "dmg_scale_end": dmg_scale_end,
                    "adaptive_anneal_win": adaptive_anneal_win,
                    "shadow_kill_bonus": shadow_kill_bonus,
                    "shadow_kill_cap": shadow_kill_cap,
                    "hat_craft_bonus": hat_craft_bonus,
                    "hat_craft_cap": hat_craft_cap,
                    "bluecap_heal_bonus": bluecap_heal_bonus,
                    "bluecap_heal_cap": bluecap_heal_cap,
                    "exact_kit_frac": exact_kit_frac,
                    "spider_frac": spider_frac,
                    "target_kl": target_kl,
                    "tentacle_prox_pen": tentacle_prox_pen,
                    "tentacle_prox_radius": tentacle_prox_radius,
                    "tentacle_unemerged_mult": tentacle_unemerged_mult,
                    "shadow_atk_prox_pen": shadow_atk_prox_pen,
                    "shadow_atk_prox_radius": shadow_atk_prox_radius,
                    "cavein_prox_pen": cavein_prox_pen,
                    "cavein_prox_radius": cavein_prox_radius,
                    "stun_close_bonus": stun_close_bonus,
                    "stun_close_cap": stun_close_cap,
                    "torch_ag_pen": torch_ag_pen,
                    "light_in_light_pen": light_in_light_pen,
                    "overcraft_pen": overcraft_pen,
                    "wall_push_pen": wall_push_pen,
                    "weak_ag_pen": weak_ag_pen,
                    "dark_unequip_pen": dark_unequip_pen,
                    "hp_loss_coef": hp_loss_coef,
                    "hp_heal_coef": hp_heal_coef,
                    "critic_warmup_updates": critic_warmup_updates,
                    "allow_critic_only": allow_critic_only,
                    "kl_init_coef": kl_init_coef,
                    "kl_decay_frac": kl_decay_frac,
                    "lr": lr,
                    "lr_end": lr_end,
                    "ent_move_coef": ent_move_coef,
                    "ent_verb_coef": ent_verb_coef,
                    "ent_end_mult": ent_end_mult,
                    "actor_opt": actor_opt.state_dict(),
                    "critic_opt": critic_opt.state_dict(),
                    "bc_ref_actor_state_dict": bc_ref_actor.state_dict() if bc_ref_actor is not None else None,
                }
                save_checkpoint(latest_ckpt, model, metadata=meta, training_state=t_state)
                if is_new_best:
                    save_checkpoint(best_ckpt, model, metadata=meta, training_state=t_state)
                    print(
                        f"  >>> NEW BEST [{run_name}] Win={ov['win_rate']*100:.1f}% "
                        f"Kill={ov['ag_kill_rate']*100:.1f}% Dmg={ov['mean_ag_dmg']:.0f} -> {best_ckpt}"
                    )
                with metrics_path.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(meta) + "\n")
                if should_stop:
                    break
            elif should_stop:
                # Off-cycle interruption: persist exact training state without running validation
                # or altering validation-gated state (`anneal_unlocked`, `best_score`).
                stop_meta = {
                    "run_name": run_name,
                    "init_bc": init_bc,
                    "init_ckpt": init_ckpt,
                    "resume_ckpt": resume_ckpt,
                    "update": upd,
                    "global_steps": global_steps,
                    "elapsed_sec": round(total_dt, 1),
                    "mean_sps": round(sps, 1),
                    "dmg_scale": round(cur_dmg_scale, 3),
                    "kl_coef": round(cur_kl, 4),
                    "interrupted_off_cycle": True,
                }
                t_state = {
                    "update": upd,
                    "global_steps": global_steps,
                    "num_envs": num_envs,
                    "rollout_len": rollout_len,
                    "best_score": list(best_score),
                    "cur_dmg_scale": cur_dmg_scale,
                    "anneal_unlocked": anneal_unlocked,
                    "dmg_scale_end": dmg_scale_end,
                    "adaptive_anneal_win": adaptive_anneal_win,
                    "shadow_kill_bonus": shadow_kill_bonus,
                    "shadow_kill_cap": shadow_kill_cap,
                    "hat_craft_bonus": hat_craft_bonus,
                    "hat_craft_cap": hat_craft_cap,
                    "bluecap_heal_bonus": bluecap_heal_bonus,
                    "bluecap_heal_cap": bluecap_heal_cap,
                    "exact_kit_frac": exact_kit_frac,
                    "spider_frac": spider_frac,
                    "target_kl": target_kl,
                    "tentacle_prox_pen": tentacle_prox_pen,
                    "tentacle_prox_radius": tentacle_prox_radius,
                    "tentacle_unemerged_mult": tentacle_unemerged_mult,
                    "shadow_atk_prox_pen": shadow_atk_prox_pen,
                    "shadow_atk_prox_radius": shadow_atk_prox_radius,
                    "cavein_prox_pen": cavein_prox_pen,
                    "cavein_prox_radius": cavein_prox_radius,
                    "stun_close_bonus": stun_close_bonus,
                    "stun_close_cap": stun_close_cap,
                    "torch_ag_pen": torch_ag_pen,
                    "light_in_light_pen": light_in_light_pen,
                    "overcraft_pen": overcraft_pen,
                    "wall_push_pen": wall_push_pen,
                    "weak_ag_pen": weak_ag_pen,
                    "dark_unequip_pen": dark_unequip_pen,
                    "hp_loss_coef": hp_loss_coef,
                    "hp_heal_coef": hp_heal_coef,
                    "critic_warmup_updates": critic_warmup_updates,
                    "allow_critic_only": allow_critic_only,
                    "kl_init_coef": kl_init_coef,
                    "kl_decay_frac": kl_decay_frac,
                    "lr": lr,
                    "lr_end": lr_end,
                    "ent_move_coef": ent_move_coef,
                    "ent_verb_coef": ent_verb_coef,
                    "ent_end_mult": ent_end_mult,
                    "actor_opt": actor_opt.state_dict(),
                    "critic_opt": critic_opt.state_dict(),
                    "bc_ref_actor_state_dict": bc_ref_actor.state_dict() if bc_ref_actor is not None else None,
                }
                save_checkpoint(latest_ckpt, model, metadata=stop_meta, training_state=t_state)
                break

    # Export replays from best checkpoint (or latest if resumed into a fresh dir without a new best)
    selected_ckpt = best_ckpt if best_ckpt.is_file() else latest_ckpt
    best_model, _ = load_checkpoint(selected_ckpt, device=rollout_device, load_critic=False)
    rep_dir = run_dir / "replays"
    rep_dir.mkdir(parents=True, exist_ok=True)
    for tag, sd, sp_on in [("spiders_on", 10_000, True), ("spiders_off", 20_000, False)]:
        rp = rep_dir / f"{run_name}_{tag}_seed{sd}.json"
        st = export_policy_replay(
            model=best_model,
            agent_kind="policy",
            seed=sd,
            spawn_spiders=sp_on,
            rtt_ms=eval_rtt_ms,
            rtt_jitter_ms=eval_rtt_jitter_ms,
            ticks_per_step=ticks_per_step,
            spawn_idle_wakeup=spawn_idle_wakeup,
            start_hambat_freshness=start_hambat_freshness,
            start_bluecaps=start_bluecaps,
            out_path=rp,
            label=f"{run_name}_{tag}_seed{sd}",
            device=rollout_device,
            deterministic=True,
            lib_path=lib_path,
        )
        print(
            f"[PPO:{run_name}] Replay {rp} -> {OUTCOME_NAMES[st['outcome']]} "
            f"(t={st['sim_secs']:.1f}s, ag_dmg={st['ag_damage']:.0f}, hp={st['wilson_hp_end']:.1f})"
        )
    return selected_ckpt


def main() -> None:
    parser = argparse.ArgumentParser(description="Vectorized CTDE PPO trainer for dst-ag-sim")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--init-bc", type=str, default=None)
    parser.add_argument("--init-ckpt", type=str, default=None, help="Weights-only warm start into a fresh schedule")
    parser.add_argument("--resume", type=str, default=None, help="Resume full training state (optimizers, update, best score)")
    parser.add_argument("--arch", default="gru", choices=["mlp", "gru"])
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--total-steps", type=int, default=20_000_000)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--num-threads", type=int, default=8)
    parser.add_argument("--rollout-len", type=int, default=128)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--num-minibatches", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lr-end", type=float, default=5e-5)
    parser.add_argument("--gamma", type=float, default=0.998)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--target-kl", type=float, default=0.0, help="Early-stop actor minibatches when approx_kl > 1.5*target_kl (0=disabled)")
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--ent-move-coef", type=float, default=0.006)
    parser.add_argument("--ent-verb-coef", type=float, default=0.004)
    parser.add_argument("--ent-end-mult", type=float, default=0.35)
    parser.add_argument("--critic-warmup", type=int, default=None)
    parser.add_argument("--allow-critic-only", action="store_true")
    parser.add_argument("--kl-init", type=float, default=None)
    parser.add_argument("--kl-decay-frac", type=float, default=0.12)
    parser.add_argument("--step-penalty", type=float, default=0.0015)
    parser.add_argument("--hp-loss-coef", type=float, default=0.025)
    parser.add_argument("--hp-heal-coef", type=float, default=0.0)
    parser.add_argument("--dmg-scale", type=float, default=2.5)
    parser.add_argument("--dmg-scale-end", type=float, default=0.5)
    parser.add_argument("--adaptive-anneal-win", type=float, default=0.40)
    parser.add_argument("--win-bonus", type=float, default=20.0)
    parser.add_argument("--death-pen", type=float, default=-5.0)
    parser.add_argument("--timeout-pen", type=float, default=-6.0)
    parser.add_argument("--ag-kill-bonus", type=float, default=3.0)
    parser.add_argument("--shadow-kill-bonus", type=float, default=0.0)
    parser.add_argument("--shadow-kill-cap", type=int, default=6)
    parser.add_argument("--hat-craft-bonus", type=float, default=0.0)
    parser.add_argument("--hat-craft-cap", type=int, default=3)
    parser.add_argument("--bluecap-heal-bonus", type=float, default=0.0)
    parser.add_argument("--bluecap-heal-cap", type=int, default=3)
    parser.add_argument("--exact-kit-frac", type=float, default=0.0)
    parser.add_argument("--spider-frac", type=float, default=0.5, help="Fraction of exact Day 9.74 envs with Spiders=ON (default 0.5)")
    parser.add_argument("--tentacle-prox-pen", type=float, default=0.0)
    parser.add_argument("--tentacle-prox-radius", type=float, default=5.2)
    parser.add_argument("--tentacle-unemerged-mult", type=float, default=1.0, help="Multiplier on tentacle_prox_pen for unemerged Blood/Breach decals (default 1.0)")
    parser.add_argument("--shadow-atk-prox-pen", type=float, default=0.0, help="Non-farmable penalty for lingering inside a shadow's pre-impact windup strike zone")
    parser.add_argument("--shadow-atk-prox-radius", type=float, default=4.1)
    parser.add_argument("--cavein-prox-pen", type=float, default=0.0, help="Non-farmable penalty for lingering under a falling ruins_cavein_obstacle")
    parser.add_argument("--cavein-prox-radius", type=float, default=3.5)
    parser.add_argument("--stun-close-bonus", type=float, default=0.0, help="One-time-per-stun proximity bonus when AG enters StunPre/StunLoop close to Wilson")
    parser.add_argument("--stun-close-cap", type=int, default=35, help="Per-episode cap on stun_close_bonus payouts")
    parser.add_argument("--torch-ag-pen", type=float, default=0.0, help="Non-farmable penalty for ATTACK_AG while holding torch")
    parser.add_argument("--light-in-light-pen", type=float, default=0.0, help="Non-farmable penalty for holding lantern/torch while already inside bright light")
    parser.add_argument("--overcraft-pen", type=float, default=0.0, help="Non-farmable penalty for crafting a 4th+ hat (hats>=3) or 2nd+ torch (torches>=1)")
    parser.add_argument("--wall-push-pen", type=float, default=0.0, help="Non-farmable anti-stall penalty when pushing move!=0 with ~0 speed into a wall/cliff")
    parser.add_argument("--weak-ag-pen", type=float, default=0.0, help="Non-farmable penalty for swinging lantern/bare-hands at AG or mobs")
    parser.add_argument("--dark-unequip-pen", type=float, default=0.0, help="Non-farmable penalty for EQUIP_HAMBAT while holding light with no external light (prevents dark lantern<->hambat thrashing)")
    parser.add_argument("--eval-every", type=int, default=40)
    parser.add_argument("--eval-seeds", type=int, default=25)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--out-dir", type=str, default=".local/train/ppo")
    parser.add_argument("--device", type=str, default="cpu", help="Training device: cpu, mps, cuda, or auto")
    parser.add_argument(
        "--rollout-device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "train"],
        help="Rollout/eval device: auto (cpu when training on mps/cuda), cpu, or train",
    )
    parser.add_argument("--torch-threads", type=int, default=8)
    parser.add_argument("--ruins-nightmare", action="store_true")
    args = parser.parse_args()

    train_ppo(
        run_name=args.run_name,
        init_bc=args.init_bc,
        init_ckpt=args.init_ckpt,
        resume_ckpt=args.resume,
        arch=args.arch,
        hidden_dim=args.hidden_dim,
        total_steps=args.total_steps,
        num_envs=args.num_envs,
        num_threads=args.num_threads,
        rollout_len=args.rollout_len,
        ppo_epochs=args.ppo_epochs,
        num_minibatches=args.num_minibatches,
        lr=args.lr,
        lr_end=args.lr_end,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_coef=args.clip_coef,
        target_kl=args.target_kl,
        vf_coef=args.vf_coef,
        ent_move_coef=args.ent_move_coef,
        ent_verb_coef=args.ent_verb_coef,
        ent_end_mult=args.ent_end_mult,
        critic_warmup_updates=args.critic_warmup,
        allow_critic_only=args.allow_critic_only,
        kl_init_coef=args.kl_init,
        kl_decay_frac=args.kl_decay_frac,
        step_penalty=args.step_penalty,
        hp_loss_coef=args.hp_loss_coef,
        hp_heal_coef=args.hp_heal_coef,
        dmg_scale=args.dmg_scale,
        dmg_scale_end=args.dmg_scale_end,
        adaptive_anneal_win=args.adaptive_anneal_win,
        win_bonus=args.win_bonus,
        death_pen=args.death_pen,
        timeout_pen=args.timeout_pen,
        ag_kill_bonus=args.ag_kill_bonus,
        shadow_kill_bonus=args.shadow_kill_bonus,
        shadow_kill_cap=args.shadow_kill_cap,
        hat_craft_bonus=args.hat_craft_bonus,
        hat_craft_cap=args.hat_craft_cap,
        bluecap_heal_bonus=args.bluecap_heal_bonus,
        bluecap_heal_cap=args.bluecap_heal_cap,
        exact_kit_frac=args.exact_kit_frac,
        spider_frac=args.spider_frac,
        tentacle_prox_pen=args.tentacle_prox_pen,
        tentacle_prox_radius=args.tentacle_prox_radius,
        tentacle_unemerged_mult=args.tentacle_unemerged_mult,
        shadow_atk_prox_pen=args.shadow_atk_prox_pen,
        shadow_atk_prox_radius=args.shadow_atk_prox_radius,
        cavein_prox_pen=args.cavein_prox_pen,
        cavein_prox_radius=args.cavein_prox_radius,
        stun_close_bonus=args.stun_close_bonus,
        stun_close_cap=args.stun_close_cap,
        torch_ag_pen=args.torch_ag_pen,
        light_in_light_pen=args.light_in_light_pen,
        overcraft_pen=args.overcraft_pen,
        wall_push_pen=args.wall_push_pen,
        weak_ag_pen=args.weak_ag_pen,
        dark_unequip_pen=args.dark_unequip_pen,
        eval_every=args.eval_every,
        eval_seeds=args.eval_seeds,
        seed=args.seed,
        out_dir=args.out_dir,
        device_str=args.device,
        rollout_device_str=args.rollout_device,
        torch_threads=args.torch_threads,
        spawn_ruins_nightmare=args.ruins_nightmare,
    )


if __name__ == "__main__":
    main()
