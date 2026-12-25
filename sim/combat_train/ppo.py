"""FastStack Vectorized Recurrent PPO Trainer with 3-Stage Curriculum & PFSP (`combat_v1`).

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
    GOAL_DEFEND_ONLY,
    GOAL_EVADE_AND_ESCAPE,
    GOAL_OFFSET,
    MAX_MOBS,
    MOB_FEAT_DIM,
    MOB_OFFSET,
    MOVE_ACTIONS,
    OBS_DIM,
    SELF_OFFSET,
    TRAIN_SEED_MIN,
    V_CRAFT_ARMORWOOD,
    V_CRAFT_FOOTBALLHAT,
    V_CRAFT_TORCH,
    V_EQUIP_AXE,
    V_EQUIP_HAMBAT,
    V_EQUIP_PICKAXE,
    V_EQUIP_SPEAR,
    VERB_ACTIONS,
    WILSON_MAX_HP,
)
from .behavior_runner import run_behavior_runner
from .env import CombatSimConfig, CombatVecEnv
from .model import (
    CUDAGraphRolloutRunner,
    CombatActorCritic,
    configure_torch_fast,
    forward_kl_masked,
    load_checkpoint,
    load_checkpoint_with_training_state,
    make_adam_fast,
    make_autocast,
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
    death_pen: float = -10.0
    timeout_pen: float = -6.0
    low_hit_win_bonus: float = 3.0       # Full bonus for 0-hit win, decays linearly to 0 at >=3 hits
    step_penalty: float = 0.002
    hp_loss_coef: float = 0.030          # Per HP lost (non-farmable)
    hp_heal_coef: float = 0.0            # MUST satisfy <= 0.9 * hp_loss_coef
    unprovoked_attack_pen: float = 0.05  # Attacking non-hostile bystander in DEFEND_ONLY
    torch_slurtle_pen: float = 0.20      # Igniting slurtle/snurtle (300 dmg explosion!)
    dark_unequip_pen: float = 0.08       # Unequipping only light source in dark cave/night
    overcraft_pen: float = 0.05          # Hoarding >= 3 hats or >= 2 torches
    escape_progress_coef: float = 0.02   # Bounded escape bearing progress in EVADE_AND_ESCAPE
    rust_reward_weight: float = 1.0      # Weight on simulator's own step reward (damage/kill deltas)

    def validate(self) -> None:
        if self.hp_loss_coef < 0.0 or self.hp_heal_coef < 0.0:
            raise ValueError("hp_loss_coef and hp_heal_coef must be >= 0")
        if self.hp_heal_coef > 0.0 and self.hp_heal_coef > 0.9 * self.hp_loss_coef + 1e-12:
            raise ValueError(
                f"Anti-reward-hacking guard violated: hp_heal_coef ({self.hp_heal_coef}) "
                f"must be <= 0.9 * hp_loss_coef ({0.9 * self.hp_loss_coef:.6f})"
            )


def compute_combat_shaping(
    pre_obs: np.ndarray,
    post_obs: np.ndarray,
    moves: np.ndarray,
    verbs: np.ndarray,
    rust_rew: np.ndarray,
    dones: np.ndarray,
    done_infos: list[dict[str, Any]],
    cfg: CombatRewardConfig,
) -> np.ndarray:
    """Compute anti-reward-hacking outcome-dominant shaped rewards `[N]` from client-visible obs & infos."""
    N = pre_obs.shape[0]
    is_done = dones != 0
    rew = cfg.rust_reward_weight * rust_rew.astype(np.float32) - float(cfg.step_penalty)

    # 1. Non-farmable HP delta discipline (never grants heal reward on terminal auto-reset)
    pre_hp = pre_obs[:, SELF_OFFSET + 0] * WILSON_MAX_HP
    post_hp = post_obs[:, SELF_OFFSET + 0] * WILSON_MAX_HP
    hp_lost = np.where(is_done, 0.0, np.maximum(0.0, pre_hp - post_hp))
    hp_gained = np.where(is_done, 0.0, np.maximum(0.0, post_hp - pre_hp))
    rew += (cfg.hp_heal_coef * hp_gained - cfg.hp_loss_coef * hp_lost).astype(np.float32)

    # 2. Torch-on-slurtle / snurtle safety guard & selective-target guard (purely from pre_obs + verbs)
    is_atk = verbs >= ATTACK_SLOT_OFFSET
    if np.any(is_atk):
        slot_k = np.clip(verbs - ATTACK_SLOT_OFFSET, 0, MAX_MOBS - 1)
        env_arange = np.arange(N)
        mobs_pre = pre_obs[:, MOB_OFFSET : MOB_OFFSET + MAX_MOBS * MOB_FEAT_DIM].reshape(N, MAX_MOBS, MOB_FEAT_DIM)
        tgt_sp = np.rint(mobs_pre[env_arange, slot_k, 1]).astype(np.int32)
        tgt_is_goal = mobs_pre[env_arange, slot_k, 11] > 0.5
        tgt_targeting = mobs_pre[env_arange, slot_k, 12] > 0.5
        tgt_hostile = mobs_pre[env_arange, slot_k, 13] > 0.5

        holding_torch = pre_obs[:, SELF_OFFSET + 20 + 6] > 0.5
        if cfg.torch_slurtle_pen > 0.0:
            bad_ignite = is_atk & holding_torch & ((tgt_sp == 21) | (tgt_sp == 22))
            rew -= np.where(bad_ignite, cfg.torch_slurtle_pen, 0.0).astype(np.float32)

        in_defend = pre_obs[:, GOAL_OFFSET + GOAL_DEFEND_ONLY] > 0.5
        if cfg.unprovoked_attack_pen > 0.0:
            unprovoked = is_atk & in_defend & (~tgt_is_goal) & (~tgt_targeting) & (~tgt_hostile)
            rew -= np.where(unprovoked, cfg.unprovoked_attack_pen, 0.0).astype(np.float32)

    # 3. Dark unequip discipline (switching from lantern/torch to weapon when dark & needs_light)
    if cfg.dark_unequip_pen > 0.0:
        holding_light = (pre_obs[:, SELF_OFFSET + 20 + 5] > 0.5) | (pre_obs[:, SELF_OFFSET + 20 + 6] > 0.5)
        needs_light = pre_obs[:, SELF_OFFSET + 17] > 0.5
        glow_low = pre_obs[:, SELF_OFFSET + 16] < 0.05
        switching_wpn = (
            (verbs == V_EQUIP_HAMBAT)
            | (verbs == V_EQUIP_SPEAR)
            | (verbs == V_EQUIP_AXE)
            | (verbs == V_EQUIP_PICKAXE)
        )
        went_dark = (~is_done) & (post_obs[:, SELF_OFFSET + 14] < 0.5)
        rew -= np.where(holding_light & needs_light & glow_low & switching_wpn & went_dark, cfg.dark_unequip_pen, 0.0).astype(np.float32)

    # 4. Overcraft discipline (hoarding >= 3 hats or >= 2 torches)
    if cfg.overcraft_pen > 0.0:
        over_torch = (verbs == V_CRAFT_TORCH) & (pre_obs[:, SELF_OFFSET + 41] * 4.0 >= 1.5)
        over_hat = (verbs == V_CRAFT_FOOTBALLHAT) & (pre_obs[:, SELF_OFFSET + 42] * 4.0 >= 2.5)
        over_armor = (verbs == V_CRAFT_ARMORWOOD) & (pre_obs[:, SELF_OFFSET + 43] * 4.0 >= 2.5)
        rew -= np.where(over_torch | over_hat | over_armor, cfg.overcraft_pen, 0.0).astype(np.float32)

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

    # 6. Outcome-dominant terminal reward & low-hit quality bonus
    for info in done_infos:
        ei = int(info.get("env_idx", 0))
        if not (0 <= ei < N):
            continue
        if info.get("won"):
            hits = int(info.get("hits_taken", 0))
            clean_mult = max(0.0, 1.0 - hits / 3.0)
            rew[ei] += float(cfg.win_bonus + cfg.low_hit_win_bonus * clean_mult)
        elif info.get("escaped"):
            hits = int(info.get("hits_taken", 0))
            clean_mult = max(0.0, 1.0 - hits / 3.0)
            rew[ei] += float(cfg.escape_bonus + cfg.low_hit_win_bonus * 0.5 * clean_mult)
        elif info.get("died"):
            rew[ei] += float(cfg.death_pen)
        elif info.get("timed_out"):
            rew[ei] += float(cfg.timeout_pen)

    return rew.astype(np.float32)


# ---------------------------------------------------------------------------
# 3-Stage Curriculum & PFSP Hard-Slice Scheduler
# ---------------------------------------------------------------------------


@dataclass
class CurriculumScheduler:
    """Manages `--stage 1|2|3|auto` progression + PFSP hard-slice scenario weighting."""

    mode: str = "auto"  # "1", "2", "3", or "auto"
    current_stage: int = 1
    scenario_weights: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mode in ("1", "2", "3"):
            self.current_stage = int(self.mode)
        elif self.mode != "auto":
            raise ValueError(f"stage mode must be '1', '2', '3', or 'auto', got {self.mode!r}")

    def update_from_val_report(self, val_report: dict[str, Any]) -> tuple[bool, int]:
        """Advance stage (when mode=='auto') and refresh PFSP weights from Val eval.
        Returns `(stage_changed, current_stage)`."""
        tiers = val_report.get("tiers") or {}
        buried = val_report.get("buried_verbs") or []
        old_stage = self.current_stage

        # Update PFSP weights: scenarios/species below target bar get boosted sampling weight
        by_sc = val_report.get("by_scenario") or {}
        if by_sc:
            weights: dict[str, float] = {}
            for sc_id, st in by_sc.items():
                wr = float(st.get("win_rate", 0.0))
                # PFSP hard-slice exponent: (1 - win_rate)^2 + 0.15 floor
                weights[str(sc_id)] = round(max(0.15, (1.0 - wr) ** 2 + 0.15), 4)
            self.scenario_weights = weights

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

        return self.current_stage != old_stage, self.current_stage

    def make_sim_config(self) -> CombatSimConfig:
        return CombatSimConfig(
            stage=self.current_stage,
            split="train",
            auto_reset=True,
            randomize=True,
            rtt_mean_ms=185.0,
            rtt_jitter_ms=35.0,
            rtt_min_ms=120.0,
            rtt_max_ms=260.0,
            scenario_weights=self.scenario_weights or None,
        )


# ---------------------------------------------------------------------------
# Vectorized Recurrent PPO Training Loop
# ---------------------------------------------------------------------------


def train_ppo(
    run_name: str,
    *,
    stage: str = "auto",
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
    lr: float = 3e-4,
    lr_end: float = 5e-5,
    gamma: float = 0.995,
    gae_lambda: float = 0.95,
    clip_coef: float = 0.2,
    vf_coef: float = 0.5,
    ent_move_coef: float = 0.008,
    ent_verb_coef: float = 0.006,
    ent_end_mult: float = 0.35,
    kl_init_coef: float = 0.0,
    kl_decay_frac: float = 0.20,
    max_grad_norm: float = 0.5,
    target_kl: float = 0.03,
    eval_every: int = 25,
    eval_seeds_per_tier: int = 16,
    seed: int = 42,
    out_dir: Path | str = Path(".local/combat_train"),
    init_ckpt: Optional[Path | str] = None,
    resume_ckpt: Optional[Path | str] = None,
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

    rcfg = reward_cfg if reward_cfg is not None else CombatRewardConfig()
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

    curriculum = CurriculumScheduler(mode=str(stage))
    ref_model: Optional[CombatActorCritic] = None
    start_update = 0
    global_steps = 0
    best_score = (-1.0, -1e9)  # (val_win_rate, -val_avg_hits)

    if resume_ckpt is not None:
        model, _, ts = load_checkpoint_with_training_state(resume_ckpt, device=device, require_full=True)
        assert ts is not None
        start_update = int(ts.get("update", 0))
        global_steps = int(ts.get("global_steps", 0))
        curriculum.current_stage = int(ts.get("stage", curriculum.current_stage))
        curriculum.scenario_weights = dict(ts.get("scenario_weights") or {})
        saved_best = ts.get("best_score")
        if isinstance(saved_best, (list, tuple)) and len(saved_best) == 2:
            best_score = (float(saved_best[0]), float(saved_best[1]))
    elif init_ckpt is not None:
        model, _ = load_checkpoint(init_ckpt, device=device)
        if kl_init_coef > 0.0:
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

    optimizer = make_adam_fast(model.parameters(), lr=lr, eps=1e-5, device=device)
    if resume_ckpt is not None and ts is not None and "optimizer" in ts:
        optimizer.load_state_dict(ts["optimizer"])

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
        prev_done_np = np.zeros((num_envs,), dtype=np.float32)

        for upd in range(start_update + 1, num_updates + 1):
            frac = (upd - 1) / max(1, num_updates - 1)
            cur_lr = lr + (lr_end - lr) * frac
            ent_mult = 1.0 + (ent_end_mult - 1.0) * frac
            cur_ent_m = ent_move_coef * ent_mult
            cur_ent_v = ent_verb_coef * ent_mult
            cur_kl = (
                kl_init_coef * max(0.0, 1.0 - frac / max(1e-6, kl_decay_frac))
                if (ref_model is not None and kl_init_coef > 0.0)
                else 0.0
            )
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            # --- 1. Rollout collection ---
            t_roll0 = time.perf_counter()
            model.eval()
            ep_wins = 0
            ep_done_cnt = 0
            ep_hits_sum = 0.0

            for t in range(rollout_len):
                obs_t = torch.from_numpy(obs_np).to(device, non_blocking=True)
                mm_t = torch.from_numpy(mm_np).to(device, non_blocking=True)
                vm_t = torch.from_numpy(vm_np).to(device, non_blocking=True)
                pd_t = torch.from_numpy(prev_done_np).to(device, non_blocking=True)

                if hidden is not None and float(prev_done_np.max()) > 0.5:
                    hidden = hidden * (1.0 - pd_t).view(1, num_envs, 1)
                if b_h_init is not None and (t % bptt_len == 0):
                    assert hidden is not None
                    b_h_init[t // bptt_len].copy_(hidden)

                b_obs[t] = obs_t
                b_mm[t] = mm_t
                b_vm[t] = vm_t
                b_prev_done[t] = pd_t

                if rollout_graph is not None:
                    m_act, v_act, logp, val, hidden = rollout_graph.step(obs_t, mm_t, vm_t, hidden)
                else:
                    with make_autocast(device, use_bf16):
                        m_act, v_act, logp, val, hidden = model.rollout_step(obs_t, mm_t, vm_t, hidden)

                b_mact[t] = m_act
                b_vact[t] = v_act
                b_logp[t] = logp
                b_val[t] = val

                acts_cpu = torch.stack((m_act, v_act), dim=0).to(dtype=torch.uint8).cpu().numpy()
                m_np, v_np = acts_cpu[0], acts_cpu[1]
                pre_obs_copy = obs_np.copy()

                obs_np, mm_np, vm_np, rust_rew_np, done_np, done_infos = env.step(
                    m_np, v_np, collect_infos=True
                )
                shaped_rew_np = compute_combat_shaping(
                    pre_obs_copy, obs_np, m_np, v_np, rust_rew_np, done_np, done_infos, rcfg
                )

                b_rew[t] = torch.from_numpy(shaped_rew_np).to(device, non_blocking=True)
                done_f = (done_np != 0).astype(np.float32)
                b_done[t] = torch.from_numpy(done_f).to(device, non_blocking=True)
                prev_done_np = done_f

                for info in done_infos:
                    ep_done_cnt += 1
                    if info.get("won") or info.get("escaped"):
                        ep_wins += 1
                    ep_hits_sum += float(info.get("hits_taken", 0))

            # Bootstrap final value on GPU
            with torch.no_grad():
                last_obs_t = torch.from_numpy(obs_np).to(device, non_blocking=True)
                h_boot = hidden
                if h_boot is not None and float(prev_done_np.max()) > 0.5:
                    h_boot = h_boot * (1.0 - torch.from_numpy(prev_done_np).to(device)).view(1, num_envs, 1)
                with make_autocast(device, use_bf16):
                    _, _, next_val, _ = model.forward_step(last_obs_t, h_boot)
                adv, ret = compute_gae_gpu(b_rew, b_done, b_val, next_val, gamma=gamma, gae_lambda=gae_lambda)
            t_roll = time.perf_counter() - t_roll0

            # --- 2. BPTT PPO Optimization ---
            t_upd0 = time.perf_counter()
            model.train()
            num_chunks = rollout_len // bptt_len
            pg_losses: list[float] = []
            vf_losses: list[float] = []
            ent_ms: list[float] = []
            ent_vs: list[float] = []
            approx_kls: list[float] = []
            early_stop = False

            for _ in range(ppo_epochs):
                env_perm = torch.randperm(num_envs, device=device)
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

                        with make_autocast(device, use_bf16):
                            new_lp, ent_m, ent_v, new_val, m_log, v_log = model.evaluate_sequences(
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

                            ent_loss = -(cur_ent_m * ent_m.mean() + cur_ent_v * ent_v.mean())
                            loss = pg_loss + vf_coef * vf_loss + ent_loss

                            if cur_kl > 0.0 and ref_model is not None:
                                with torch.no_grad():
                                    ref_m, ref_v, _, _ = ref_model.forward_sequence(o_ch, pd_ch, h0_ch)
                                kl_m = forward_kl_masked(ref_m, m_log, mm_ch).mean()
                                kl_v = forward_kl_masked(ref_v, v_log, vm_ch).mean()
                                loss = loss + cur_kl * (kl_m + kl_v)

                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                        optimizer.step()

                        pg_losses.append(float(pg_loss.item()))
                        vf_losses.append(float(vf_loss.item()))
                        ent_ms.append(float(ent_m.mean().item()))
                        ent_vs.append(float(ent_v.mean().item()))
                        approx_kls.append(float(approx_kl.item()))

                if target_kl > 0.0 and approx_kls and float(np.mean(approx_kls[-num_minibatches * num_chunks :])) > target_kl:
                    early_stop = True
                    break

            t_upd = time.perf_counter() - t_upd0
            global_steps += batch_steps
            sps = batch_steps / max(1e-6, t_roll + t_upd)

            # --- 3. Logging, Periodic Val Eval, Curriculum Advance & Atomic Checkpointing ---
            log_rec: dict[str, Any] = {
                "update": upd,
                "global_steps": global_steps,
                "stage": curriculum.current_stage,
                "sps": round(sps, 1),
                "rollout_s": round(t_roll, 3),
                "update_s": round(t_upd, 3),
                "lr": cur_lr,
                "pg_loss": round(float(np.mean(pg_losses)), 5),
                "vf_loss": round(float(np.mean(vf_losses)), 5),
                "ent_move": round(float(np.mean(ent_ms)), 4),
                "ent_verb": round(float(np.mean(ent_vs)), 4),
                "approx_kl": round(float(np.mean(approx_kls)), 5),
                "early_stop": early_stop,
                "train_ep_done": ep_done_cnt,
                "train_win_rate": round(ep_wins / max(1, ep_done_cnt), 4) if ep_done_cnt > 0 else None,
                "train_avg_hits": round(ep_hits_sum / max(1, ep_done_cnt), 3) if ep_done_cnt > 0 else None,
            }

            do_eval = (eval_every > 0) and (upd % eval_every == 0 or upd == num_updates or upd == stop_after_update)
            val_meta: dict[str, Any] = {}
            if do_eval:
                eval_tiers = (
                    ("singles",)
                    if curriculum.current_stage == 1
                    else (("singles", "groups", "herds", "escape") if curriculum.current_stage == 2 else EVAL_TIER_NAMES)
                )
                val_rep = run_behavior_runner(
                    label=f"{run_name}@u{upd}",
                    agent_kind="policy",
                    model=model,
                    device=device,
                    split="val",
                    tiers=eval_tiers,
                    seeds_per_tier=eval_seeds_per_tier,
                    print_tables=True,
                    lib_path=lib_path,
                    env_factory=env_factory,
                )
                ov = val_rep["overall"]
                val_score = (float(ov["win_rate"]), -float(ov["avg_hits_taken"]))
                val_meta = {
                    "val_overall": ov,
                    "val_tiers": val_rep["tiers"],
                    "buried_verbs": val_rep["buried_verbs"],
                }
                log_rec["val_win_rate"] = round(float(ov["win_rate"]), 4)
                log_rec["val_avg_hits"] = round(float(ov["avg_hits_taken"]), 3)

                stage_changed, new_stage = curriculum.update_from_val_report(val_rep)
                if stage_changed:
                    print(
                        f"[PPO:{run_name}] Curriculum advanced -> Stage {new_stage} at update {upd}!",
                        flush=True,
                    )
                if hasattr(env, "set_config"):
                    env.set_config(curriculum.make_sim_config())

                if val_score > best_score:
                    best_score = val_score
                    save_checkpoint(
                        best_ckpt,
                        model,
                        metadata={
                            "run_name": run_name,
                            "update": upd,
                            "global_steps": global_steps,
                            "stage": curriculum.current_stage,
                            **val_meta,
                        },
                    )

            training_state = {
                "update": upd,
                "global_steps": global_steps,
                "stage": curriculum.current_stage,
                "scenario_weights": curriculum.scenario_weights,
                "best_score": list(best_score),
                "optimizer": optimizer.state_dict(),
            }
            save_checkpoint(
                latest_ckpt,
                model,
                metadata={
                    "run_name": run_name,
                    "update": upd,
                    "global_steps": global_steps,
                    "stage": curriculum.current_stage,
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
                    f"sps={sps:,.0f} (roll={t_roll:.2f}s upd={t_upd:.2f}s) "
                    f"pg={log_rec['pg_loss']:+.4f} vf={log_rec['vf_loss']:.4f} "
                    f"ent={log_rec['ent_move']:.2f}/{log_rec['ent_verb']:.2f} kl={log_rec['approx_kl']:.4f} "
                    f"t={elapsed_m:.1f}m",
                    flush=True,
                )

            if stop_after_update is not None and upd >= stop_after_update:
                break

    return best_ckpt if best_ckpt.is_file() else latest_ckpt


def main() -> None:
    parser = argparse.ArgumentParser(description="FastStack Recurrent PPO trainer for combat_v1")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--stage", default="auto", choices=["1", "2", "3", "auto"])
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
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lr-end", type=float, default=5e-5)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--eval-seeds", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path(".local/combat_train"))
    parser.add_argument("--init-ckpt", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    out = train_ppo(
        run_name=args.run_name,
        stage=args.stage,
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
        eval_every=args.eval_every,
        eval_seeds_per_tier=args.eval_seeds,
        seed=args.seed,
        out_dir=args.out_dir,
        init_ckpt=args.init_ckpt,
        resume_ckpt=args.resume,
        device_str=args.device,
    )
    print(f"[PPO:{args.run_name}] Finished. Best checkpoint: {out}", flush=True)


if __name__ == "__main__":
    main()
