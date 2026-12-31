"""Recurrent on-policy PPO for dst_native_v1.

Example (from the repository root):
python -m sim.native_train.ppo --shard overworld --num-envs 64 --total-steps 200000 \
    --d-model 128 --n-layers 2 --gru-dim 256 --device auto --out-dir .local/native_train
"""

from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import ENT_END, ENT_FEAT, IDS, INV_END, MASKS, OBS, PRIV_OBS
from .behavior_runner import format_behavior_runner_report
from .env import DstNativePool, MultiScenarioPool, SCENARIOS, stage_scenarios
from .eval import (VAL_SEED_MIN, _build_eval_actor_fn, client_tensors, decode_terminal_outcome,
                   effective_ticks_per_step, episode_outcome, evaluate_policy,
                   resolve_effective_shard, scenario_configs, write_report)
from .model import (DstNativeV1ActorCritic, ModelConfig, _read_checkpoint, configure_torch_fast, load_checkpoint,
                    make_adam_fast, make_autocast, resolve_device, save_checkpoint)


@dataclass(frozen=True)
class PPOConfig:
    shard: str = "overworld"
    num_envs: int = 64
    total_steps: int = 200_000
    rollout_len: int = 128
    bptt_len: int = 64
    ppo_epochs: int = 4
    num_minibatches: int = 8
    grad_accum_steps: int = 1
    gamma: float = 0.995
    gae_lambda: float = 0.95
    lr: float = 3e-4
    clip_coef: float = 0.2
    target_kl: float = 0.02
    max_grad_norm: float = 0.5
    ent_verb: float = 0.02
    ent_move: float = 0.01
    ent_arg: float = 0.005
    aux_coef: float = 0.1
    eval_every: int = 10
    eval_episodes: int = 2
    eval_steps: int | None = None
    eval_max_lanes: int | None = None
    eval_telemetry: bool = True
    seed: int = 42
    device: str = "auto"
    model: ModelConfig = field(default_factory=ModelConfig)
    out_dir: Path = Path(".local/native_train")
    lib_path: Path | None = None
    resume: Path | None = None
    init_actor: Path | None = None
    real_lua: bool = False
    pool_options: dict | None = None
    eval_pool_options: dict | None = None
    stage: str | None = None
    tracker_url: str | None = None
    tracker_token: str | None = None
    tracker_experiment: str | None = None
    tracker_run_name: str | None = None
    auto_milestone_replays: bool = True
    compile: bool = False

    def __post_init__(self):
        if self.resume is not None and self.init_actor is not None:
            raise ValueError("resume and init_actor are mutually exclusive")
        if type(self.compile) is not bool:
            raise ValueError(f"compile must be a bool, got {self.compile!r}")
        if type(self.eval_telemetry) is not bool:
            raise ValueError(f"eval_telemetry must be a bool, got {self.eval_telemetry!r}")
        if self.eval_max_lanes is not None and (type(self.eval_max_lanes) is not int or self.eval_max_lanes < 1):
            raise ValueError("eval_max_lanes must be a positive integer")
        effective_shard = resolve_effective_shard(self.shard, self.pool_options)
        resolve_effective_shard(effective_shard, self.eval_pool_options)
        for key in ("num_envs", "total_steps", "rollout_len", "bptt_len", "ppo_epochs",
                    "num_minibatches", "grad_accum_steps", "eval_every", "eval_episodes", "eval_steps"):
            if key == "eval_steps" and self.eval_steps is None:
                continue
            if getattr(self, key) <= 0:
                raise ValueError(f"{key} must be positive")
        for key in ("gamma", "gae_lambda", "clip_coef"):
            if not 0 <= getattr(self, key) <= 1:
                raise ValueError(f"{key} must be in [0,1]")
        for key in ("lr", "max_grad_norm", "target_kl"):
            if not 0 < getattr(self, key) < math.inf:
                raise ValueError(f"{key} must be finite and positive")
        for key in ("ent_verb", "ent_move", "ent_arg", "aux_coef"):
            if not 0 <= getattr(self, key) < math.inf:
                raise ValueError(f"{key} must be finite and non-negative")
        if not 0 <= self.seed < VAL_SEED_MIN:
            raise ValueError("training seeds must be in [0,1000000)")


@dataclass
class Performance:
    win: float = 0.5
    returns: float = 0.0
    regret: float = 0.0
    episodes: int = 0

    def update(self, won, episode_return, regret):
        alpha = 0.1 if self.episodes else 1.0
        self.win += alpha * (float(won) - self.win)
        self.returns += alpha * (float(episode_return) - self.returns)
        self.regret += alpha * (float(regret) - self.regret)
        self.episodes += 1


def _validate_training_seed(seed):
    if type(seed) is not int or not 0 <= seed < VAL_SEED_MIN:
        raise ValueError(f"training seed must be an int in [0, {VAL_SEED_MIN}), got {seed!r}")


class Curriculum:
    """PFSP across scenarios and prioritized level replay within each scenario.

    Keep native workers running through full episodes. PFSP weights the
    on-policy loss of their lanes. PLR resamples seeds only on done.
    """

    def __init__(self, seed, state=None, *, max_seeds_per_scenario=4096):
        if max_seeds_per_scenario < 1:
            raise ValueError("max_seeds_per_scenario must be positive")
        self.max_seeds_per_scenario = max_seeds_per_scenario
        self.rng = np.random.default_rng(seed)
        self.scenarios = defaultdict(Performance)
        self.seeds = defaultdict(dict)
        if state is not None:
            self.rng.bit_generator.state = state["rng"]
            # Earlier checkpoints used numeric built-in IDs.
            names = {s.scenario_id: s.name for s in SCENARIOS}
            for key, stats in state["scenarios"].items():
                self.scenarios[names.get(key, key)] = Performance(**stats)
            for sid, entries in state["seeds"].items():
                for key in entries:
                    _validate_training_seed(key)
                if len(entries) > max_seeds_per_scenario:
                    best = sorted(entries, key=lambda k: entries[k]["regret"], reverse=True)
                    entries = {k: entries[k] for k in best[:max_seeds_per_scenario]}
                self.seeds[names.get(sid, sid)] = {k: Performance(**v) for k, v in entries.items()}

    def state_dict(self):
        return dict(rng=self.rng.bit_generator.state,
                    scenarios={k: asdict(v) for k, v in self.scenarios.items()},
                    seeds={s: {k: asdict(v) for k, v in entries.items()} for s, entries in self.seeds.items()})

    def observe(self, sid, seed, won, episode_return, regret):
        _validate_training_seed(seed)
        self.scenarios[sid].update(won, episode_return, regret)
        entries = self.seeds[sid]
        if seed not in entries and len(entries) >= self.max_seeds_per_scenario:
            del entries[min(entries, key=lambda k: entries[k].regret)]
        entries.setdefault(seed, Performance()).update(won, episode_return, regret)

    def weights(self, scenarios):
        raw = []
        for spec in scenarios:
            stats = self.scenarios[spec.name]
            deficit = 0.7 * (1 - stats.win) + 0.15 * (1 - math.tanh(stats.returns / 5))
            raw.append(0.1 + deficit ** 2)
        w = np.asarray(raw, dtype=np.float32)
        return w / w.mean()

    def sample_seed(self, sid):
        candidates = self.seeds[sid]
        if candidates and self.rng.random() < 0.5:
            priorities = np.asarray([0.01 + v.regret for v in candidates.values()])
            return int(self.rng.choice(list(candidates), p=priorities / priorities.sum()))
        return int(self.rng.integers(VAL_SEED_MIN))


def td_errors(rewards, dones, values, next_value, gamma):
    future = torch.cat((values[1:], next_value[None]), dim=0).float()
    return rewards.float() + gamma * (~dones.bool()) * future - values.float()


def compute_gae(rewards, dones, values, next_value, gamma=0.995, gae_lambda=0.95):
    """Vectorized over workers. The reverse recurrence never bootstraps across done."""
    deltas = td_errors(rewards, dones, values, next_value, gamma)
    carry = gamma * gae_lambda * (~dones.bool())
    advantage = torch.empty_like(deltas)
    gae = torch.zeros_like(next_value, dtype=torch.float32)
    for t in reversed(range(len(deltas))):
        gae = deltas[t] + carry[t] * gae
        advantage[t] = gae
    return advantage, advantage + values.float()


def _make_pool(cfg):
    configs = scenario_configs(cfg.shard, cfg.num_envs, cfg.seed, cfg.real_lua,
                               cfg.pool_options, training=True)
    return MultiScenarioPool.from_configs(configs, cfg.lib_path)


def _aux_step_labels(batch, next_obs, next_ids):
    """Predict visible damage and attack starts, excluding ambiguous prefab matches."""
    obs, ids, _ = batch
    curr = obs[:, INV_END:ENT_END].reshape(-1, 32, ENT_FEAT)
    nxt = next_obs[:, INV_END:ENT_END].reshape(-1, 32, ENT_FEAT)
    # Slots are distance-ranked and may reorder. Hashes identify a prefab,
    # not an individual. Do not label an identity swap in a pack as a windup.
    before, after = ids[:, 32:64], next_ids[:, 32:64]
    same = (before == after) & (before != 0)
    for hashes in (before, after):
        same &= (hashes[:, :, None] == hashes[:, None, :]).sum(-1) == 1
    watching = same & (curr[..., 15] > 0) & (curr[..., 11] == 0) & (nxt[..., 0] > 0)
    hit = next_obs[:, 5] * next_obs[:, 6] < obs[:, 5] * obs[:, 6]
    return watching, nxt[..., 11], hit


def _aux_loss(out, batch, denoms=None):
    def mean(loss, mask, denom=None):
        d = mask.sum().clamp_min(1) if denom is None else denom
        return (loss * mask).sum() / d
    valid = batch["valid"] & ~batch["dones"].bool()
    hit = F.binary_cross_entropy_with_logits(out["incoming_hit"], batch["hit"].float(), reduction="none")
    wind = F.binary_cross_entropy_with_logits(out["windup_next"], batch["windup"], reduction="none")
    loss = (mean(hit, valid, denoms["hit"] if denoms else None)
            + mean(wind, valid[..., None] & batch["watching"], denoms["wind"] if denoms else None))
    if "priv" in batch:
        # Privileged HP labels are loss targets only, and only for visible combatants.
        frac = batch["priv"][..., 16::16]
        has_combat = batch["obs"][..., INV_END + 15:ENT_END:ENT_FEAT] > 0
        loss = loss + mean((out["hp_frac"].sigmoid() - frac).square(),
                           has_combat & batch["valid"][..., None],
                           denoms["hp"] if denoms else None)
    return loss


RISK_HORIZON_TICKS = 150  # 5.0 seconds at 30 Hz DST sim rate
RISK_HORIZON_STEPS = 75   # 5.0 seconds at default 15 Hz (ticks_per_step == 2)


def risk_horizon_steps(ticks_per_step: int = 2) -> int:
    """Convert the exact 5-second (150-tick) Risk Advisor window into policy steps."""
    ticks = effective_ticks_per_step({"ticks_per_step": ticks_per_step})
    if RISK_HORIZON_TICKS % ticks != 0:
        raise ValueError(
            f"Risk Advisor 5s horizon requires ticks_per_step dividing {RISK_HORIZON_TICKS} "
            f"(30 Hz * 5s); got {ticks}"
        )
    return RISK_HORIZON_TICKS // ticks


def _resolve_pool_ticks(pool, cfg: PPOConfig) -> int:
    pool_ticks = getattr(pool, "ticks_per_step", None)
    cfg_has_ticks = cfg.pool_options is not None and cfg.pool_options.get("ticks_per_step") is not None
    cfg_ticks = effective_ticks_per_step(cfg.pool_options)
    if pool_ticks is not None:
        if not isinstance(pool_ticks, int) or isinstance(pool_ticks, bool):
            raise TypeError(f"pool.ticks_per_step must be an int, got {pool_ticks!r}")
        if cfg_has_ticks and pool_ticks != cfg_ticks:
            raise ValueError(
                f"supplied pool ticks_per_step ({pool_ticks}) disagrees with PPOConfig ({cfg_ticks})"
            )
        return effective_ticks_per_step({"ticks_per_step": pool_ticks})
    return cfg_ticks


def compute_risk_targets(length: int, num_envs: int, completed, hp_step_dmg: np.ndarray,
                         *, horizon: int = RISK_HORIZON_STEPS):
    """Exact masked supervised targets for the zero-cheat Risk Advisor head."""
    win_target = np.zeros((length, num_envs), dtype=np.float32)
    win_valid = np.zeros((length, num_envs), dtype=np.bool_)
    death_target = np.zeros((length, num_envs), dtype=np.float32)
    death_valid = np.zeros((length, num_envs), dtype=np.bool_)
    dmg_target = np.zeros((length, num_envs), dtype=np.float32)
    dmg_valid = np.zeros((length, num_envs), dtype=np.bool_)
    by_lane = defaultdict(list)
    for t, i, _, _, _, outcome in completed:
        by_lane[int(i)].append((int(t), outcome))
    for i in range(num_envs):
        start = 0
        for end, outcome in by_lane.get(i, ()):
            won = float(outcome in ("victory", "survived"))
            died = outcome == "death"
            win_target[start:end + 1, i] = won
            win_valid[start:end + 1, i] = True
            for t in range(start, end + 1):
                death_target[t, i] = 1.0 if (died and (end - t) < horizon) else 0.0
                death_valid[t, i] = True
                dmg_end = min(end + 1, t + horizon)
                dmg_target[t, i] = min(300.0, float(hp_step_dmg[t:dmg_end, i].sum())) / 150.0
                dmg_valid[t, i] = True
            start = end + 1
        # Unfinished trailing episode: any step with a full observed survival window is valid.
        safe_end = length - horizon
        for t in range(start, safe_end + 1):
            death_target[t, i] = 0.0
            death_valid[t, i] = True
            dmg_target[t, i] = min(300.0, float(hp_step_dmg[t:t + horizon, i].sum())) / 150.0
            dmg_valid[t, i] = True
    return dict(
        risk_win_target=win_target, risk_win_valid=win_valid,
        risk_death_target=death_target, risk_death_valid=death_valid,
        risk_dmg_target=dmg_target, risk_dmg_valid=dmg_valid,
    )


def _risk_loss(out, batch, denoms=None):
    def mean(loss, mask, denom=None):
        d = mask.sum().clamp_min(1) if denom is None else denom
        return (loss * mask).sum() / d
    valid = batch["valid"]
    w_mask = valid & batch["risk_win_valid"]
    d_mask = valid & batch["risk_death_valid"]
    g_mask = valid & batch["risk_dmg_valid"]
    loss = out["risk_win_logit"].new_zeros(())
    if w_mask.any():
        loss = loss + mean(
            F.binary_cross_entropy_with_logits(out["risk_win_logit"], batch["risk_win_target"], reduction="none"),
            w_mask, denoms["win"] if denoms else None,
        )
    if d_mask.any():
        loss = loss + mean(
            F.binary_cross_entropy_with_logits(
                out["risk_death_5s_logit"], batch["risk_death_target"], reduction="none",
            ),
            d_mask, denoms["death"] if denoms else None,
        )
    if g_mask.any():
        loss = loss + mean(
            F.smooth_l1_loss(out["risk_dmg_norm"], batch["risk_dmg_target"], reduction="none", beta=0.25),
            g_mask, denoms["dmg"] if denoms else None,
        )
    return loss


def _check_compile_device(device: torch.device, enabled: bool) -> None:
    if enabled and device.type != "cuda":
        raise ValueError(f"compile=True is only supported on CUDA (got {device.type})")


def _build_rollout_step_fn(model: DstNativeV1ActorCritic, device: torch.device, compiled: bool):
    """Actor-only rollout step (critic evaluation is deferred to 1 post-rollout batch)."""
    def _step(obs, ids, masks, hx, prev_done):
        out = model.actor(obs, ids, masks, hx, None, False, prev_done, False, False, False)
        return out["actions"], out["log_prob"], out["next_hx"]

    if not compiled:
        return _step
    _check_compile_device(device, True)
    # PyTorch 2.6 CUDAGraphTreeManager.__init__ captures a dummy empty graph under
    # warnings.catch_warnings(record=True), which still raises under `python -W error`.
    warnings.filterwarnings("ignore", message=r"^The CUDA Graph is empty\.",
                            category=UserWarning, module=r"^torch\.cuda\.graphs$")
    return torch.compile(_step, mode="reduce-overhead", fullgraph=True)


class RolloutCollector:
    def __init__(self, pool: DstNativePool | MultiScenarioPool, model, cfg, curriculum, *,
                 critic_trunk_fn=None):
        self.pool, self.model, self.cfg, self.curriculum = pool, model, cfg, curriculum
        self.critic_trunk_fn = critic_trunk_fn
        self.risk_horizon = risk_horizon_steps(_resolve_pool_ticks(pool, cfg))
        if getattr(pool, "step_damage", None) is None:
            raise RuntimeError("rollout collection requires authoritative pool.step_damage")
        self.device = next(model.parameters()).device
        _check_compile_device(self.device, cfg.compile)
        self.bf16 = configure_torch_fast(self.device)
        self.specs = pool.scenarios
        n = pool.num_envs
        self.use_next_seeds = getattr(pool, "supports_next_seeds", False) is True
        self.seeds = np.array([curriculum.sample_seed(s.name) for s in self.specs], dtype=np.uint64)
        self.next_seeds = (
            np.array([curriculum.sample_seed(s.name) for s in self.specs], dtype=np.uint64)
            if self.use_next_seeds else None
        )
        self.batch = pool.reset(seeds=self.seeds)
        self.hx = torch.zeros(n, model.config.gru_dim, device=self.device)
        self.critic_hx = torch.zeros_like(self.hx)
        self.prev_done = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.returns = np.zeros(n)
        self.lengths = np.zeros(n, dtype=np.int64)
        self.regret = np.zeros(n)
        self.last_timings: dict[str, float] = {}
        self._cudagraphs = cfg.compile and self.device.type == "cuda"
        self._rollout_fn = _build_rollout_step_fn(model, self.device, cfg.compile)
        # Reusable pinned host staging buffers eliminate per-step cudaHostAlloc overhead on CUDA/WSL2.
        self._pinned = None
        if self.device.type == "cuda":
            self._pinned = dict(
                obs=torch.empty((n, OBS), dtype=torch.float32, pin_memory=True),
                ids=torch.empty((n, IDS), dtype=torch.int64, pin_memory=True),
                masks=torch.empty((n, MASKS), dtype=torch.uint8, pin_memory=True),
                priv=(torch.empty((n, PRIV_OBS), dtype=torch.float32, pin_memory=True)
                      if pool.priv_obs is not None else None),
                done=torch.empty((n,), dtype=torch.bool, pin_memory=True),
            )

    def _stage_inputs(self, batch, priv_raw, *, non_blocking=True):
        if priv_raw is not None and not np.isfinite(priv_raw).all():
            raise ValueError("non-finite privileged observation")
        if self._pinned is None:
            obs, ids, masks = client_tensors(batch, self.device)
            priv = None
            if priv_raw is not None:
                arr = priv_raw.copy() if not priv_raw.flags.writeable else priv_raw
                priv = torch.from_numpy(arr).to(self.device)
            return obs, ids, masks, priv
        obs_np, ids_np, masks_np = batch
        p = self._pinned
        np.copyto(p["obs"].numpy(), obs_np)
        np.copyto(p["ids"].numpy(), ids_np)
        np.copyto(p["masks"].numpy(), masks_np)
        obs = p["obs"].to(self.device, non_blocking=non_blocking)
        ids = p["ids"].to(self.device, non_blocking=non_blocking)
        masks = p["masks"].to(self.device, non_blocking=non_blocking)
        priv = None
        if priv_raw is not None:
            if p["priv"] is None:
                p["priv"] = torch.empty((len(obs_np), PRIV_OBS), dtype=torch.float32, pin_memory=True)
            np.copyto(p["priv"].numpy(), priv_raw)
            priv = p["priv"].to(self.device, non_blocking=non_blocking)
        return obs, ids, masks, priv

    def _stage_done(self, dones_np):
        if self._pinned is not None:
            np.not_equal(dones_np, 0, out=self._pinned["done"].numpy())
            return self._pinned["done"].to(self.device, non_blocking=True)
        return torch.from_numpy(np.not_equal(dones_np, 0)).to(self.device)

    @torch.no_grad()
    def collect(self, length):
        model, device, cfg = self.model, self.device, self.cfg
        model.eval()
        n = self.pool.num_envs
        data = defaultdict(list)
        completed = []
        hp_step_dmg = np.zeros((length, n), dtype=np.float32)
        rewards_cpu = np.empty((length, n), dtype=np.float32)
        dones_cpu = np.empty((length, n), dtype=np.uint8)
        aux_on = model.config.aux_heads
        if aux_on:
            watching_cpu = np.empty((length, n, 32), dtype=np.bool_)
            windup_cpu = np.empty((length, n, 32), dtype=np.float32)
            hit_cpu = np.empty((length, n), dtype=np.bool_)
        weights = self.curriculum.weights(self.specs)
        t_fwd = t_step = t_reset = 0.0
        for t in range(length):
            t0 = time.monotonic()
            obs, ids, masks, priv = self._stage_inputs(self.batch, self.pool.priv_obs)
            if self._cudagraphs:
                torch.compiler.cudagraph_mark_step_begin()
            with make_autocast(device, self.bf16):
                actions, log_prob, next_hx = self._rollout_fn(
                    obs, ids, masks, self.hx, self.prev_done,
                )
            if self._cudagraphs:
                # Detach retained tensors from CUDA Graph Trees' reused output buffers.
                actions, log_prob, next_hx = actions.clone(), log_prob.clone(), next_hx.clone()
            # Synchronizes CUDA stream before next step reuses pinned host buffers.
            action = actions.cpu().numpy()
            t1 = time.monotonic()
            t_fwd += t1 - t0
            if self.use_next_seeds:
                new_obs, new_ids, new_masks, rewards, dones = self.pool.step(
                    action, next_seeds=self.next_seeds,
                )
            else:
                new_obs, new_ids, new_masks, rewards, dones = self.pool.step(action)
            t2 = time.monotonic()
            t_step += t2 - t1
            if not np.isfinite(new_obs).all() or not np.isfinite(rewards).all():
                raise ValueError("non-finite environment transition")
            native_dmg = self.pool.step_damage
            if native_dmg is None:
                raise RuntimeError("rollout collection requires authoritative pool.step_damage")
            dmg_arr = np.asarray(native_dmg, dtype=np.float32)
            if not np.isfinite(dmg_arr).all():
                raise ValueError("non-finite environment step_damage")
            hp_step_dmg[t] = np.maximum(0.0, dmg_arr)
            rewards_cpu[t] = rewards
            dones_cpu[t] = dones
            for key, x in (("obs", obs), ("ids", ids), ("masks", masks), ("hx", self.hx),
                           ("prev_done", self.prev_done), ("actions", actions), ("log_prob", log_prob)):
                data[key].append(x)
            if priv is not None:
                data["priv"].append(priv)
            if aux_on:
                watching_cpu[t], windup_cpu[t], hit_cpu[t] = _aux_step_labels(self.batch, new_obs, new_ids)
            self.prev_done = self._stage_done(dones)
            self.hx = next_hx
            self.returns += rewards
            self.lengths += 1
            self.batch = (new_obs, new_ids, new_masks)
            if dones.any():
                outcomes = self.pool.outcomes
                if cfg.real_lua and outcomes is None:
                    raise RuntimeError("real_lua training requires authoritative pool.outcomes")
                for i in np.flatnonzero(dones):
                    outcome = (decode_terminal_outcome(int(outcomes[i])) if cfg.real_lua or outcomes is not None
                               else episode_outcome(self.specs[i], self.lengths[i], rewards[i],
                                                    real_lua=False, pool_options=cfg.pool_options))
                    completed.append((t, i, int(self.seeds[i]), self.lengths[i], self.returns[i], outcome))
                    self.returns[i] = self.lengths[i] = 0
                    if self.use_next_seeds:
                        # Done lane already reset directly into self.next_seeds[i] inside pool.step.
                        self.seeds[i] = self.next_seeds[i]
                        self.next_seeds[i] = self.curriculum.sample_seed(self.specs[i].name)
                    else:
                        self.seeds[i] = self.curriculum.sample_seed(self.specs[i].name)
                if not self.use_next_seeds:
                    tr0 = time.monotonic()
                    # Replace only auto-reset lanes with explicit, recorded PLR seeds.
                    self.batch = self.pool.reset(dones, self.seeds)
                    t_reset += time.monotonic() - tr0

        # Synchronous staging drains all prior pinned H2D transfers before batched critic pass.
        tc0 = time.monotonic()
        boot_obs, boot_ids, _, boot_priv = self._stage_inputs(
            self.batch, self.pool.priv_obs, non_blocking=False,
        )
        batch = {k: torch.stack(v) for k, v in data.items()}
        all_obs = torch.cat((batch["obs"], boot_obs[None]), dim=0)
        all_ids = torch.cat((batch["ids"], boot_ids[None]), dim=0)
        all_done = torch.cat((batch["prev_done"], self.prev_done[None]), dim=0)
        all_priv = (torch.cat((batch["priv"], boot_priv[None]), dim=0)
                    if "priv" in batch else None)
        # Chunked batched critic evaluation keeps peak VRAM bounded on 8 GiB GPUs while
        # replacing `length` tiny batch-N launches with a few wide matmuls.
        val_chunks, hid_chunks = [], []
        chx = self.critic_hx
        chunk_t = max(1, min(cfg.bptt_len, length + 1))
        for s in range(0, length + 1, chunk_t):
            e = min(length + 1, s + chunk_t)
            with make_autocast(device, self.bf16):
                cout = model.critic(
                    all_obs[s:e], all_ids[s:e],
                    None if all_priv is None else all_priv[s:e],
                    chx, all_done[s:e],
                    trunk_fn=self.critic_trunk_fn, return_hidden=True,
                )
            val_chunks.append(cout["value"])
            hid_chunks.append(cout["hidden"])
            chx = cout["next_hx"]
        all_values = torch.cat(val_chunks, dim=0)
        all_hidden = torch.cat(hid_chunks, dim=0)
        batch["values"] = all_values[:length]
        bootstrap = all_values[length]
        if length == 1:
            batch["critic_hx"] = self.critic_hx[None]
        else:
            batch["critic_hx"] = torch.cat((self.critic_hx[None], all_hidden[:length - 1]), dim=0)
        self.critic_hx = all_hidden[length - 1]
        t_critic = time.monotonic() - tc0
        self.last_timings = dict(
            t_fwd=t_fwd, t_step=t_step, t_reset=t_reset, t_critic=t_critic,
        )
        batch["rewards"] = torch.from_numpy(rewards_cpu).to(device)
        batch["dones"] = torch.from_numpy(dones_cpu).to(device)
        if aux_on:
            batch["watching"] = torch.from_numpy(watching_cpu).to(device)
            batch["windup"] = torch.from_numpy(windup_cpu).to(device)
            batch["hit"] = torch.from_numpy(hit_cpu).to(device)
        for rk, rv in compute_risk_targets(
            length, self.pool.num_envs, completed, hp_step_dmg, horizon=self.risk_horizon
        ).items():
            batch[rk] = torch.from_numpy(rv).to(device)
        inputs = (batch["rewards"], batch["dones"], batch["values"], bootstrap, cfg.gamma)
        adv, batch["returns"] = compute_gae(*inputs, cfg.gae_lambda)
        batch["adv"] = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-8)
        batch["weights"] = torch.from_numpy(weights).to(device).expand_as(adv)
        # Segmented episode TD residuals include partial episodes across updates.
        regrets = td_errors(*inputs).abs().cpu().numpy()
        starts = np.zeros(self.pool.num_envs, dtype=np.int64)
        for t, i, seed, count, ret, outcome in completed:
            spec = self.specs[i]
            won = outcome in ("victory", "survived")
            total = self.regret[i] + regrets[starts[i]:t + 1, i].sum()
            self.curriculum.observe(spec.name, seed, won, ret, total / count)
            self.regret[i] = 0
            starts[i] = t + 1
        for i, start in enumerate(starts):
            self.regret[i] += regrets[start:, i].sum()
        return batch


def recurrent_minibatches(rollout, bptt_len, num_minibatches):
    """Shuffle whole [time,worker] spans. Mask off the tail of a short final span."""
    t, n = rollout["rewards"].shape
    device = rollout["rewards"].device
    starts = torch.arange(0, t, bptt_len, device=device).repeat_interleave(n)
    lanes = torch.arange(n, device=device).repeat(math.ceil(t / bptt_len))
    order = torch.randperm(len(lanes), device=device)
    for indices in order.tensor_split(min(num_minibatches, len(order))):
        start, lane = starts[indices], lanes[indices]
        times = start + torch.arange(min(bptt_len, t), device=device)[:, None]
        valid = times < t
        times = times.clamp_max(t - 1)
        mb = {k: (x[start, lane] if k in ("hx", "critic_hx") else x[times, lane])
              for k, x in rollout.items()}
        mb["valid"] = valid
        yield mb


def schedule(cfg, progress):
    remaining = 1 - progress
    lr = cfg.lr * 0.5 * (1 + math.cos(math.pi * progress))
    return dict(actor_lr=lr, critic_lr=1.5 * lr,
                ent_verb_coef=cfg.ent_verb * math.sqrt(remaining),
                ent_move_coef=cfg.ent_move * remaining,
                ent_arg_coef=cfg.ent_arg * remaining ** 2)


def checkpoint_score(report):
    """Rank real wins first. Before the first win, retain progress on difficult fights."""
    overall = report["overall"]
    alarms = len(report["buried_verbs"]) + len(report["spammed_verbs"])
    progress = overall["avg_return"] if not overall["win_rate"] else 0.0
    # Only a fully instrumented Guardian-only evaluation has this aggregate.
    # Keep its score distinct on resume, even after the first victory.
    guardian = ()
    if "avg_guardian_preterminal_depletion" in overall:
        guardian = (overall["avg_guardian_preterminal_depletion"] if not overall["win_rate"] else 0.0,)
    return (report["health_pass"], report["passed"], overall["win_rate"],
            *guardian, progress, -overall["death_rate"], overall["clean_win_rate"],
            -overall["avg_dmg_taken"], -overall["avg_dmg_first_5s"], -overall["avg_hits_taken"],
            overall["avg_return"], -alarms, report["standoff"]["passed"])


def _slice_microbatch(mb, sl):
    return {k: (v[sl] if k in ("hx", "critic_hx") else v[:, sl]) for k, v in mb.items()}


def _microbatch_denoms(mb, aux_heads):
    valid = mb["valid"]
    aux_denoms = None
    if aux_heads:
        av = valid & ~mb["dones"].bool()
        aux_denoms = dict(
            hit=av.sum().clamp_min(1),
            wind=(av[..., None] & mb["watching"]).sum().clamp_min(1),
        )
        if "priv" in mb:
            has_combat = mb["obs"][..., INV_END + 15:ENT_END:ENT_FEAT] > 0
            aux_denoms["hp"] = (has_combat & valid[..., None]).sum().clamp_min(1)
    risk_denoms = dict(
        win=(valid & mb["risk_win_valid"]).sum().clamp_min(1),
        death=(valid & mb["risk_death_valid"]).sum().clamp_min(1),
        dmg=(valid & mb["risk_dmg_valid"]).sum().clamp_min(1),
    )
    return valid.sum().clamp_min(1), aux_denoms, risk_denoms


def ppo_update(model, rollout, actor_opt, critic_opt, cfg, progress, bf16, *,
               actor_trunk_fn=None, critic_trunk_fn=None):
    model.train()
    device = next(model.parameters()).device
    rates = schedule(cfg, progress)
    for opt, key in ((actor_opt, "actor_lr"), (critic_opt, "critic_lr")):
        for group in opt.param_groups:
            group["lr"] = rates[key]
    logs = []
    early_stop = False
    kl_value = 0.0
    for _ in range(cfg.ppo_epochs):
        for mb in recurrent_minibatches(rollout, cfg.bptt_len, cfg.num_minibatches):
            mb_lanes = mb["valid"].shape[1]
            chunks = min(cfg.grad_accum_steps, mb_lanes)
            denom, aux_denoms, risk_denoms = _microbatch_denoms(mb, model.config.aux_heads)
            actor_opt.zero_grad(set_to_none=True)
            critic_opt.zero_grad(set_to_none=True)
            acc = torch.zeros(12, device=device, dtype=torch.float32)
            # Split minibatch lanes across grad_accum_steps microbatches and backprop the
            # disjoint actor+aux and critic graphs sequentially (~2x lower peak VRAM on 8 GB
            # GPUs with mathematically identical gradients).
            bounds = np.linspace(0, mb_lanes, chunks + 1, dtype=np.int64)
            kl_acc = 0.0
            for c in range(chunks):
                sub = mb if chunks == 1 else _slice_microbatch(mb, slice(int(bounds[c]), int(bounds[c + 1])))
                valid = sub["valid"]
                weight = sub["weights"] * valid

                def reduce(x):
                    return (x * weight).sum() / denom

                with make_autocast(device, bf16):
                    out = model.evaluate_actor(sub["obs"], sub["ids"], sub["masks"], sub["hx"],
                                               sub["actions"], done_mask=sub["prev_done"],
                                               validate_inputs=False, trunk_fn=actor_trunk_fn)
                logratio = out["log_prob"] - sub["log_prob"]
                kl_part = ((logratio.detach().expm1() - logratio.detach()) * valid).sum() / denom
                kl_part_val = kl_part.item()
                if not math.isfinite(kl_part_val):
                    actor_opt.zero_grad(set_to_none=True)
                    critic_opt.zero_grad(set_to_none=True)
                    raise FloatingPointError("non-finite PPO KL divergence")
                kl_acc += kl_part_val
                # Check KL before backward (expm1(x) - x >= 0, so partial sums are monotonic):
                # avoids actor backward + critic forward/backward on early-stop minibatches while
                # still computing exact full-minibatch last_kl via lightweight no_grad forward.
                if kl_acc > cfg.target_kl:
                    del out, logratio, kl_part
                    actor_opt.zero_grad(set_to_none=True)
                    critic_opt.zero_grad(set_to_none=True)
                    if c + 1 < chunks:
                        with torch.no_grad():
                            for rem_c in range(c + 1, chunks):
                                rsub = _slice_microbatch(mb, slice(int(bounds[rem_c]), int(bounds[rem_c + 1])))
                                with make_autocast(device, bf16):
                                    rout = model.evaluate_actor(
                                        rsub["obs"], rsub["ids"], rsub["masks"], rsub["hx"],
                                        rsub["actions"], done_mask=rsub["prev_done"],
                                        validate_inputs=False, trunk_fn=actor_trunk_fn,
                                    )
                                rlogratio = rout["log_prob"] - rsub["log_prob"]
                                rkl = ((rlogratio.expm1() - rlogratio) * rsub["valid"]).sum() / denom
                                rkl_val = rkl.item()
                                if not math.isfinite(rkl_val):
                                    raise FloatingPointError("non-finite PPO KL divergence")
                                kl_acc += rkl_val
                    kl_value = kl_acc
                    early_stop = True
                    break
                ratio = logratio.exp()
                clipped = ratio.clamp(1 - cfg.clip_coef, 1 + cfg.clip_coef)
                objective = torch.minimum(ratio * sub["adv"], clipped * sub["adv"])
                entropy = (
                    out["ent_verb"] * rates["ent_verb_coef"]
                    + out["ent_move_reg"] * rates["ent_move_coef"]
                    + out["ent_arg_reg"] * rates["ent_arg_coef"]
                )
                actor_loss = -reduce(objective + entropy)
                aux = _aux_loss(out, sub, aux_denoms) if model.config.aux_heads else actor_loss.new_zeros(())
                risk = _risk_loss(out, sub, risk_denoms)
                (actor_loss + cfg.aux_coef * aux + risk).backward()
                actor_metrics = torch.stack([
                    actor_loss.detach().float(), aux.detach().float(),
                    risk.detach().float(), kl_part.float(),
                    *(reduce(out[k].detach()) for k in ("ent_verb", "ent_move", "ent_arg")),
                    reduce((ratio.detach() != clipped.detach()).float()),
                    reduce(out["p_win"].detach()), reduce(out["p_death_5s"].detach()),
                    reduce(out["expected_dmg_5s"].detach()),
                ])
                del out, logratio, ratio, clipped, objective, entropy, actor_loss, aux, risk

                with make_autocast(device, bf16):
                    cout = model.critic(sub["obs"], sub["ids"], sub.get("priv"),
                                        sub["critic_hx"], sub["prev_done"],
                                        trunk_fn=critic_trunk_fn)
                critic_loss = reduce(model.critic.loss(cout, sub["returns"], reduction="none"))
                critic_loss.backward()
                critic_val = critic_loss.detach().float()
                del cout, critic_loss

                acc = acc + torch.cat((actor_metrics[:1], critic_val[None], actor_metrics[1:]))
            if early_stop:
                break
            kl_value = acc[4].item()
            if not math.isfinite(kl_value):
                actor_opt.zero_grad(set_to_none=True)
                critic_opt.zero_grad(set_to_none=True)
                raise FloatingPointError("non-finite PPO KL divergence")
            if kl_value > cfg.target_kl:
                actor_opt.zero_grad(set_to_none=True)
                critic_opt.zero_grad(set_to_none=True)
                early_stop = True
                break
            # Clip policy+aux, risk_head, and critic strictly independently so
            # supervised risk gradients can never shrink clipped PPO policy updates.
            for params in (model.policy_parameters(), model.risk_parameters(), model.critic.parameters()):
                torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm, error_if_nonfinite=True)
            actor_opt.step()
            critic_opt.step()
            model.actor.enforce_survival_bias_floor()
            logs.append(acc)
        if early_stop:
            break
    if not logs:
        raise RuntimeError(f"first on-policy minibatch exceeded target KL ({kl_value:g}). Check recurrent states")
    names = ("actor_loss", "critic_loss", "aux_loss", "risk_loss", "approx_kl",
             "ent_verb", "ent_move", "ent_arg", "clip_frac",
             "risk_p_win", "risk_p_death_5s", "risk_exp_dmg_5s")
    metrics = dict(zip(names, torch.stack(logs).mean(0).tolist(), strict=True))
    return dict(**rates, **metrics, early_stop=early_stop, last_kl=kl_value, minibatches=len(logs))


def _train(cfg, pool):
    effective_shard = resolve_effective_shard(cfg.shard, cfg.pool_options)
    if pool.num_envs != cfg.num_envs:
        raise ValueError("pool and PPO num_envs disagree")
    if cfg.real_lua and pool.outcomes is None:
        raise RuntimeError("real_lua training requires authoritative pool.outcomes")
    if getattr(pool, "step_damage", None) is None:
        raise RuntimeError("training requires authoritative pool.step_damage")
    risk_horizon_steps(_resolve_pool_ticks(pool, cfg))
    pool_shards = {spec.shard for spec in pool.scenarios}
    if effective_shard != "all" and pool_shards - {effective_shard}:
        raise ValueError(
            f"supplied pool scenarios ({sorted(pool_shards)}) conflict with shard {effective_shard!r}"
        )
    if effective_shard == "all" and len(pool_shards) == 1:
        effective_shard = next(iter(pool_shards))
    device = resolve_device(cfg.device)
    _check_compile_device(device, cfg.compile)
    torch.manual_seed(cfg.seed)
    model = DstNativeV1ActorCritic(cfg.model).to(device)
    if cfg.init_actor is not None:
        # Read once for shard metadata and actor weights. Keep the freshly seeded
        # critic, auxiliary heads and RNG stream untouched.
        parent, _ = _read_checkpoint(cfg.init_actor, cfg.model)
        shard = parent["training_state"].get("shard")
        if shard != effective_shard:
            raise ValueError(f"init_actor shard mismatch: checkpoint {shard!r}, training {effective_shard!r}")
        model.actor.load_state_dict(parent["actor_state_dict"], strict=True)
        del parent
    actor_opt = make_adam_fast(model.actor_parameters(), cfg.lr, device=device)
    critic_opt = make_adam_fast(model.critic.parameters(), 1.5 * cfg.lr, device=device)
    state = {}
    if cfg.resume:
        _, state = load_checkpoint(cfg.resume, device, model=model, actor_opt=actor_opt, critic_opt=critic_opt)
        if state.get("shard") != effective_shard:
            raise ValueError(f"resume shard mismatch: checkpoint {state.get('shard')!r}, training {effective_shard!r}")
    steps, update = state.get("steps", 0), state.get("update", 0)
    if steps >= cfg.total_steps:
        raise ValueError("total_steps must exceed checkpoint steps")
    out = Path(cfg.out_dir)
    best = None
    if (out / "best.pt").exists():
        if not cfg.resume:
            raise ValueError("best.pt already exists; resume training or choose a fresh output directory")
        # An interrupted best.pt publish can leave latest.pt claiming a score
        # that was never saved. Compare against the policy actually on disk.
        saved, _ = _read_checkpoint(out / "best.pt", cfg.model)
        best = saved["training_state"]["best_score"]
        opts = cfg.eval_pool_options or {}
        guardian = (cfg.real_lua and opts.get("enable_priv_obs")
                    and set(opts.get("scenario_mix") or ()) == {"ancient_guardian"})
        if saved["training_state"]["shard"] != effective_shard or len(best) != (13 if guardian else 12):
            raise ValueError("incompatible best.pt shard or scoring; resume into a new output directory")
        del saved
    curriculum = Curriculum(cfg.seed, state.get("curriculum"))
    actor_trunk_fn = (torch.compile(model.actor._encode_trunk, mode="default", fullgraph=True)
                      if cfg.compile else None)
    critic_trunk_fn = (torch.compile(model.critic._encode_trunk, mode="default", fullgraph=True)
                       if cfg.compile else None)
    eval_actor_fn = (_build_eval_actor_fn(model.actor, device, True)
                     if (cfg.compile and not cfg.eval_telemetry) else None)
    collector = RolloutCollector(pool, model, cfg, curriculum, critic_trunk_fn=critic_trunk_fn)
    out.mkdir(parents=True, exist_ok=True)
    import os as _os
    import shutil as _shutil
    import sys as _sys
    from ..train_monitor.lineage import classify_stage, sha256_file
    from ..train_monitor.reporter import TrainingReporter
    tracking_configured = bool(cfg.tracker_url or _os.environ.get("DST_TRACKER_URL"))
    pinned_parent: Path | None = None
    parent_sha_override: str | None = None
    parent_path = cfg.resume or cfg.init_actor
    if tracking_configured and parent_path is not None:
        # Pin the exact parent checkpoint bytes before the training loop can overwrite latest.pt.
        # Never fall back to passing the mutable parent path to the async background thread.
        snap_dir = out / ".tracker_snapshots"
        tmp_pin: Path | None = None
        try:
            snap_dir.mkdir(parents=True, exist_ok=True)
            cand = snap_dir / f"resume-parent-{_os.getpid()}-{int(time.time() * 1000)}.pt"
            tmp_pin = cand.with_suffix(".pt.tmp")
            _shutil.copy2(parent_path, tmp_pin)
            tmp_pin.replace(cand)
            pinned_parent = cand
        except OSError as exc:
            if tmp_pin is not None:
                try:
                    tmp_pin.unlink(missing_ok=True)
                except OSError as clean_exc:
                    print(f"[train_monitor] parent snapshot cleanup failed: {clean_exc}", file=_sys.stderr)
            print(f"[train_monitor] parent snapshot failed ({exc}); falling back to synchronous digest", file=_sys.stderr)
            parent_sha_override = sha256_file(parent_path, use_cache=False)
            pinned_parent = None
    mix_names = (cfg.pool_options or {}).get("scenario_mix") or ()
    stage_label = classify_stage(explicit_stage=cfg.stage, scenario_names=mix_names, run_name=out.name)
    reporter = TrainingReporter.from_env(
        tracker_url=cfg.tracker_url,
        token=cfg.tracker_token,
        out_dir=out,
        experiment=cfg.tracker_experiment or f"{effective_shard}-{stage_label}",
        run_key=cfg.tracker_run_name or out.name,
        run_name=cfg.tracker_run_name or out.name,
        shard=effective_shard,
        stage=stage_label,
        total_steps=cfg.total_steps,
        params={
            "initialization": "resume" if cfg.resume else "init_actor" if cfg.init_actor else "fresh",
            "shard": effective_shard, "stage": stage_label, "num_envs": cfg.num_envs,
            "total_steps": cfg.total_steps, "rollout_len": cfg.rollout_len,
            "bptt_len": cfg.bptt_len, "ppo_epochs": cfg.ppo_epochs,
            "num_minibatches": cfg.num_minibatches, "grad_accum_steps": cfg.grad_accum_steps,
            "lr": cfg.lr, "target_kl": cfg.target_kl, "compile": cfg.compile,
            "eval_telemetry": cfg.eval_telemetry, "real_lua": cfg.real_lua,
            "eval_max_lanes": cfg.eval_max_lanes, "eval_episodes": cfg.eval_episodes,
            "eval_steps": cfg.eval_steps, "gamma": cfg.gamma, "gae_lambda": cfg.gae_lambda,
            **{f"model.{k}": v for k, v in asdict(cfg.model).items()},
        },
        pool_options=cfg.pool_options,
        eval_pool_options=cfg.eval_pool_options,
        start_step=steps,
        start_update=update,
        parent_checkpoint=pinned_parent,
        parent_checkpoint_sha256=parent_sha_override,
        auto_milestone_replays=cfg.auto_milestone_replays,
    )
    if reporter is None and pinned_parent is not None:
        try:
            pinned_parent.unlink(missing_ok=True)
        except OSError as clean_exc:
            print(f"[train_monitor] unused parent snapshot cleanup failed: {clean_exc}", file=_sys.stderr)
    completed_cleanly = False
    try:
        with (out / "metrics.jsonl").open("a" if cfg.resume else "w", encoding="utf-8") as log:
            while steps < cfg.total_steps:
                started = time.monotonic()
                length = min(cfg.rollout_len, math.ceil((cfg.total_steps - steps) / cfg.num_envs))
                rollout = collector.collect(length)
                t_after_rollout = time.monotonic()
                metrics = ppo_update(model, rollout, actor_opt, critic_opt, cfg, steps / cfg.total_steps,
                                     collector.bf16, actor_trunk_fn=actor_trunk_fn,
                                     critic_trunk_fn=critic_trunk_fn)
                t_after_update = time.monotonic()
                steps += length * cfg.num_envs
                update += 1
                metrics.update(steps=steps, update=update, device=str(device), bf16=collector.bf16,
                               compiled=cfg.compile,
                               samples_per_second=length * cfg.num_envs / (t_after_update - started),
                               t_rollout=t_after_rollout - started,
                               t_update=t_after_update - t_after_rollout,
                               **collector.last_timings,
                               reward_sum=rollout["rewards"].sum().item(), episodes=int(rollout["dones"].sum().item()),
                               privileged="priv" in rollout, shard=effective_shard,
                               scenario_weights={s.name: float(w) for s, w in zip(
                                   collector.specs, rollout["weights"][0].tolist())},
                               ema={sid: asdict(stats) for sid, stats in curriculum.scenarios.items()})
                del rollout
                improved = False
                eval_report = None
                eval_tables = None
                if update % cfg.eval_every == 0 or steps >= cfg.total_steps:
                    t_eval0 = time.monotonic()
                    eval_dir = out / f"eval-{steps:09d}"
                    report = evaluate_policy(
                        model, shard=effective_shard, episodes_per_scenario=cfg.eval_episodes, max_steps=cfg.eval_steps,
                        max_lanes=cfg.eval_max_lanes,
                        lib_path=cfg.lib_path,
                        telemetry_dir=(eval_dir if cfg.eval_telemetry else None),
                        checkpoint_step=steps,
                        label=f"step {steps}", real_lua=cfg.real_lua, pool_options=cfg.eval_pool_options,
                        actor_fn=eval_actor_fn, cudagraphs=(eval_actor_fn is not None))
                    write_report(report, eval_dir / "report.json")
                    tables = format_behavior_runner_report(report)
                    (eval_dir / "behavior.txt").write_text(tables + "\n", encoding="utf-8")
                    print(tables, flush=True)
                    ov = report["overall"]
                    score = checkpoint_score(report)
                    if best is None or score > best:
                        best, improved = score, True
                    metrics.update(validation=ov, gates_passed=report["passed"], new_best=improved,
                                   buried_verbs=report["buried_verbs"], spammed_verbs=report["spammed_verbs"],
                                   standoff=report["standoff"]["passed"],
                                   t_eval=time.monotonic() - t_eval0)
                    eval_report, eval_tables = report, tables
                state = dict(steps=steps, update=update, best_score=best, shard=effective_shard,
                             curriculum=curriculum.state_dict(), seed=cfg.seed)
                payload = dict(actor_opt=actor_opt, critic_opt=critic_opt, training_state=state)
                save_checkpoint(out / "latest.pt", model, **payload)
                if improved:
                    save_checkpoint(out / "best.pt", model, **payload)
                line = json.dumps(metrics, allow_nan=False)
                print(line, file=log, flush=True)
                print(line, flush=True)
                if reporter is not None:
                    reporter.log_update(metrics)
                    if eval_report is not None:
                        reporter.log_eval(
                            step=steps, update=update, report=eval_report, behavior_text=eval_tables,
                            is_best=improved, best_checkpoint=(out / "best.pt") if improved else None,
                        )
        completed_cleanly = True
    finally:
        if reporter is not None:
            try:
                reporter.finish("finished" if completed_cleanly else "failed")
            except Exception:
                pass
    return model, state


def train_ppo(config: PPOConfig, pool: DstNativePool | MultiScenarioPool | None = None):
    """A supplied pool belongs to the caller. Resume restores learning state at new episode boundaries."""
    with _make_pool(config) if pool is None else nullcontext(pool) as env:
        return _train(config, env)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        allow_abbrev=False,
    )
    defaults = PPOConfig()
    parser.add_argument("--shard", choices=("overworld", "caves", "all"), default=defaults.shard)
    parser.add_argument("--stage", choices=("stage_a", "stage_b", "full"),
                        help="curriculum stage preset (populates scenario_mix for real_lua)")
    parser.add_argument("--device", default="auto", help="auto, cpu, mps, or cuda")
    for name in ("num_envs", "total_steps", "rollout_len", "bptt_len", "ppo_epochs", "num_minibatches",
                 "grad_accum_steps", "eval_every", "eval_episodes", "eval_steps", "seed"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(defaults, name))
    for name in ("gamma", "gae_lambda", "lr", "target_kl", "max_grad_norm", "clip_coef",
                 "ent_verb", "ent_move", "ent_arg", "aux_coef"):
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(defaults, name))
    for name in ("d_model", "n_layers", "n_heads", "gru_dim"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(defaults.model, name))
    parser.add_argument("--aux-heads", action="store_true")
    parser.add_argument("--eval-max-lanes", type=int, help="Maximum simultaneous validation environments")
    parser.add_argument("--value-mode", choices=("hl_gauss", "scalar"), default="hl_gauss")
    parser.add_argument("--out-dir", type=Path, default=defaults.out_dir)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--resume", type=Path, help="restore learning state and start fresh episodes")
    source.add_argument("--init-actor", type=Path, help="start a fresh run with only the checkpoint actor weights")
    parser.add_argument("--lib-path", type=Path)
    parser.add_argument("--real-lua", action="store_true")
    parser.add_argument("--compile", action="store_true",
                        help="enable torch.compile (CUDA Graphs rollout + Triton PPO on CUDA)")
    parser.add_argument("--no-eval-telemetry", dest="eval_telemetry", action="store_false",
                        help="skip writing per-episode .rl.jsonl sidecars during training eval")
    parser.add_argument("--tracker-url", default=None, help="Training Monitor ingest URL (or set DST_TRACKER_URL)")
    parser.add_argument("--tracker-token", default=None, help="Bearer token for tracker (or set DST_TRACKER_TOKEN)")
    parser.add_argument("--tracker-experiment", default=None, help="MLflow experiment name override")
    parser.add_argument("--tracker-run-name", default=None, help="Campaign run_key / display name override")
    parser.add_argument("--no-auto-replays", dest="auto_milestone_replays", action="store_false",
                        help="disable automatic milestone replay recording on new best.pt")
    parser.add_argument("--pool-options", type=json.loads, help="JSON training pool options")
    parser.add_argument("--eval-pool-options", type=json.loads, help="JSON validation pool options")
    args = vars(parser.parse_args(argv))
    stage = args["stage"]
    if stage is not None:
        pool_opts = dict(args["pool_options"] or {})
        eff_shard = resolve_effective_shard(args["shard"], pool_opts)
        train_names = list(stage_scenarios(eff_shard, stage))
        pool_opts.setdefault("scenario_mix", train_names)
        args["pool_options"] = pool_opts
        eval_opts = dict(args["eval_pool_options"] or {})
        eval_shard = resolve_effective_shard(eff_shard, eval_opts)
        eval_opts.setdefault("scenario_mix", list(stage_scenarios(eval_shard, stage)))
        args["eval_pool_options"] = eval_opts
    model = ModelConfig(**{k: args.pop(k) for k in asdict(defaults.model) if k in args})
    train_ppo(PPOConfig(model=model, **args))


if __name__ == "__main__":
    main()
