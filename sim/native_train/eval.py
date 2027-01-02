"""Greedy held-out validation. Privileged diagnostics stay outside policy inference."""

from __future__ import annotations

import argparse
import contextlib
import errno
import hashlib
import io
import itertools
import json
import math
import os
import struct
import tempfile
import threading
import time
import uuid
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None
try:
    import msvcrt
except ImportError:  # pragma: no cover - POSIX
    msvcrt = None

import numpy as np
import torch

from . import IDS, INV_END, MASKS, OBS, PRIV_OBS, SELF_END
from .behavior_runner import VerbCensus, build_report, format_behavior_runner_report
from .env import (ALL_REAL_LUA_SCENARIOS, SURVIVAL_SCENARIOS, DstNativePool, MultiScenarioPool,
                  PoolConfig, ScenarioSpec, _pack_real_lua_configs, check_guardian_bank,
                  is_locked_bank_path, is_resolved_sealed_path, is_verified_locked_test_bank,
                  is_verified_locked_test_bank_bytes, scenario_shard, scenarios_for_shard,
                  stage_scenarios, validate_actions, validate_arena_bank_native, validate_masks)
from .model import configure_torch_fast, klei_hash, load_checkpoint, make_autocast, resolve_device
from .replay_io import default_telemetry_suffix, export_episode_telemetry, telemetry_step, validate_ticks_per_step

VAL_SEED_MIN = 1_000_000
SIM_HORIZON = 900


# RealLuaEnv uses ForageSurvive for wanted loot too. Only these tasks win on time.
SURVIVAL = set(SURVIVAL_SCENARIOS)


def effective_ticks_per_step(pool_options: Mapping | None) -> int:
    ticks = (pool_options or {}).get("ticks_per_step")
    if ticks is None:
        return 2
    validate_ticks_per_step(ticks)
    return ticks


def resolve_effective_shard(shard: str, pool_options: Mapping | None) -> str:
    if shard not in ("overworld", "caves", "all"):
        raise ValueError(f"unknown shard {shard!r}")
    opts = pool_options or {}
    if opts.get("shard") is not None:
        selected = opts["shard"]
        if selected not in ("overworld", "caves"):
            raise ValueError("pool shard must be overworld or caves")
        if shard not in ("all", selected):
            raise ValueError(f"pool shard {selected!r} conflicts with shard {shard!r}")
        shard = selected
    mix = opts.get("scenario_mix")
    lanes = opts.get("lane_scenarios")
    if mix is not None and lanes is not None:
        raise ValueError("scenario_mix and lane_scenarios are mutually exclusive")
    if lanes is not None:
        if isinstance(lanes, (str, bytes)) or not isinstance(lanes, Sequence) or not lanes:
            raise ValueError("lane_scenarios must be a non-empty sequence of scenario names")
        required = set()
        has_cross = False
        for name in lanes:
            item_shard = scenario_shard(name)
            if item_shard is None:
                has_cross = True
            else:
                required.add(item_shard)
        if len(required) > 1:
            raise ValueError("single native pool lane_scenarios cannot span both overworld and caves")
        if shard != "all" and required - {shard}:
            raise ValueError(f"lane_scenarios conflicts with shard {shard!r}")
        if shard == "all" and has_cross and len(required) != 1:
            raise ValueError(
                "cross-shard scenarios in lane_scenarios require an unambiguous shard ('overworld' or 'caves')"
            )
        return next(iter(required)) if len(required) == 1 else shard
    if mix is not None:
        if isinstance(mix, (str, bytes)) or not isinstance(mix, Sequence) or not (1 <= len(mix) <= 256):
            raise ValueError("scenario_mix must be a sequence of 1..=256 scenario names")
        required = set()
        has_cross = False
        for name in mix:
            item_shard = scenario_shard(name)
            if item_shard is None:
                has_cross = True
            else:
                required.add(item_shard)
        if shard != "all" and required - {shard}:
            raise ValueError(f"scenario_mix conflicts with shard {shard!r}")
        if shard == "all" and has_cross and len(required) != 1:
            raise ValueError(
                "cross-shard scenarios in scenario_mix require an unambiguous shard ('overworld' or 'caves')"
            )
        return next(iter(required)) if len(required) == 1 else shard
    return shard


def decode_terminal_outcome(code: int) -> str:
    try:
        return {1: "victory", 2: "death", 3: "survived", 4: "timeout"}[code]
    except KeyError:
        raise ValueError(f"invalid terminal outcome code {code}") from None


SCENARIO_DURATIONS = {
    "overworld_survival": 260,
    "caves_survival": 260,
    "ancient_guardian": 900,
    "spider_combat": 45,
    "ow_s1_spider_zero_hit": 45,
    "ow_s1_spider_warrior": 60,
    "ow_s1_catcoon_frog_bee": 60,
    "ow_s1_hound_types": 75,
    "ow_s1_merm_swamp": 75,
    "ow_s1_marotter": 75,
    "ow_s2_evade_overwhelmed": 75,
    "cv_s1_cave_spiders": 75,
    "cv_s1_bat_group": 75,
    "ow_s1_tallbird": 90,
    "ow_s1_pig_werepig": 90,
    "ow_s1_tentacle_solo": 90,
    "cv_s1_slurtle_snurtle": 90,
    "cv_s1_bunnyman_solo": 90,
    "cv_s1_molebat": 90,
    "cv_s1_slurper": 90,
    "cv_s2_dropperweb_avoid": 90,
    "cv_s2_bunnyman_meat_avoid": 90,
    "cv_s2_evade_ruins_disaster": 90,
    "ow_s1_voltgoat": 105,
    "ow_s2_marotter_coast_pair": 105,
    "ow_s2_killerbee_frog_group": 105,
    "cv_s1_mushgnome": 105,
    "cv_s1_shadow_monkey_single": 105,
    "ow_s1_spider_den_t1": 120,
    "ow_s1_beefalo": 120,
    "ow_s1_clockwork_single": 120,
    "ow_s1_shadow_surface": 120,
    "ow_s2_spider_pack_den": 120,
    "ow_s2_hounds_with_pigs": 120,
    "ow_s2_swamp_tentacle_hazard": 120,
    "ow_s2_midfight_gear_light": 120,
    "ow_s2_stand_ground": 120,
    "ow_s2_forage_scavenge": 120,
    "cv_s1_worm_single": 120,
    "cv_s1_shadow_nightmare": 120,
    "cv_s1_ruins_clockwork_single": 120,
    "cv_s2_cave_spider_corridor": 120,
    "cv_s2_slurper_shadow": 120,
    "cv_s2_dark_light_stress": 120,
    "cv_s2_stand_ground_caves": 120,
    "cv_s2_forage_caves": 120,
    "ow_s2_clockwork_pair": 150,
    "ow_s2_shadow_pair": 150,
    "cv_s2_ruins_clockwork_pair": 150,
    "cv_s2_shadow_pair": 150,
    "ow_s2_spider_den_t2": 180,
    "ow_s2_beefalo_herd_split": 180,
    "ow_s2_clockwork_trio_hambat": 180,
    "cv_s2_depthworm_wave": 180,
    "ow_s2_spider_den_t3": 210,
}


def _duration(name):
    return SCENARIO_DURATIONS.get(name, 260 if name in SURVIVAL else 90)


def episode_outcome(spec: ScenarioSpec, steps: int, terminal_reward: float, horizon=None,
                    *, real_lua=False, pool_options=None):
    """Classify a done transition before the ABI's automatic reset obscures its outcome."""
    opts = pool_options or {}
    if horizon is None:
        horizon = opts.get("max_episode_steps")
    if real_lua:
        ticks = opts.get("ticks_per_step") or 2

        def to_steps(seconds):
            return (seconds * 30 + ticks - 1) // ticks

        if horizon is not None:
            early = steps < horizon
        elif spec.name in ("overworld_mix", "caves_mix"):
            # Random draws can time out only at a native duration. Only survival
            # lasts 260 seconds, even though scavenge shares its task bit.
            mix = opts.get("scenario_mix")
            durations = {_duration(name) for name in mix} if mix else set(SCENARIO_DURATIONS.values())
            early = steps not in map(to_steps, durations)
            spec = replace(spec, combat=steps != to_steps(260))
        else:
            early = steps < to_steps(_duration(spec.name))
        if early:
            return "death" if terminal_reward < 0 else "victory"
        if terminal_reward <= -2.0:
            return "death"
        if terminal_reward >= 1.5:
            return "victory"
    elif terminal_reward <= -4:
        return "death"
    elif spec.combat and terminal_reward >= 4:
        return "victory"
    elif steps < (horizon or SIM_HORIZON):
        return "unknown"
    return "timeout" if spec.combat else "survived"


def _training_lanes(size, weights):
    """Largest remainders with a one-lane minimum and stable ties."""
    total = sum(weights)
    quotas = [size * weight for weight in weights]
    lanes = [max(1, quota // total) for quota in quotas]
    # Tiny groups can push the minimum allocation over budget. Take from
    # the most overrepresented eligible group until the budget fits.
    while sum(lanes) > size:
        eligible = (i for i in reversed(range(len(lanes))) if lanes[i] > 1)
        lanes[max(eligible, key=lambda i: lanes[i] * total - quotas[i])] -= 1
    order = sorted(range(len(lanes)), key=lambda i: quotas[i] - lanes[i] * total, reverse=True)
    for i in order[:size - sum(lanes)]:
        lanes[i] += 1
    return lanes


def scenario_configs(shard, size, seed, real_lua, options, *, training):
    """Training splits a lane budget independently of worker count; validation runs size episodes per scenario."""
    shard = resolve_effective_shard(shard, options)
    specs = scenarios_for_shard(shard)
    opts = options or {}
    if not real_lua and opts.get("num_workers") is not None:
        raise ValueError("num_workers requires real_lua=True")
    workers = opts.get("num_workers") if real_lua else None
    if workers is not None and (type(workers) is not int or workers < 1):
        raise ValueError("num_workers must be a positive integer")
    lane_names = opts.get("lane_scenarios") if real_lua else None
    raw_mix = opts.get("scenario_mix") if real_lua else None
    mix = raw_mix
    weights = None
    if lane_names is not None:
        if len(lane_names) != size:
            raise ValueError(f"lane_scenarios length ({len(lane_names)}) must equal requested envs ({size})")
        if shard not in ("overworld", "caves"):
            raise ValueError("lane_scenarios requires an unambiguous shard ('overworld' or 'caves')")
        base = scenarios_for_shard(shard)[0]
        unique_lanes = tuple(dict.fromkeys(lane_names))
        has_combat = any(name not in SURVIVAL for name in unique_lanes)
        spec_name = unique_lanes[0] if len(unique_lanes) == 1 else f"{shard}_mix"
        specs = [replace(base, name=spec_name, combat=has_combat)]
    elif real_lua and (mix or opts.get("shard")):
        names = Counter(mix or []) if training else dict.fromkeys(mix or [])
        # Decouple curriculum topology from worker count: collapse into an aggregate
        # mix only when no scenario list was supplied or there are fewer lanes than scenarios.
        if not names or (training and len(names) > size):
            if shard == "all":
                raise ValueError(
                    "mixed overworld and caves scenario_mix cannot collapse into a single "
                    "native pool; provide enough environments and workers for separate pools"
                )
            selected = opts.get("shard") or shard
            base = scenarios_for_shard(selected)[0]
            # The ABI doesn't identify a random draw. Default shard pools include both kinds.
            has_survival = not names or any(name in SURVIVAL for name in names)
            has_combat = not names or any(name not in SURVIVAL for name in names)
            if has_survival and has_combat and opts.get("max_episode_steps") is not None:
                raise ValueError("max_episode_steps makes aggregate survival and combat outcomes "
                                 "ambiguous; specify separate scenarios with enough workers and lanes")
            specs = [replace(base, name=f"{selected}_mix", combat=has_combat)]
            mix = None
        else:
            specs = []
            for name in names:
                item_shard = scenario_shard(name) or opts.get("shard") or shard
                if item_shard not in ("overworld", "caves"):
                    raise ValueError(
                        f"cross-shard scenario {name!r} requires an unambiguous shard ('overworld' or 'caves')"
                    )
                base = scenarios_for_shard(item_shard)[0]
                specs.append(replace(base, name=name, combat=name not in SURVIVAL))
            if training:
                weights = list(names.values())
    if real_lua and opts.get("arena_bank_path"):
        required_by_shard: dict[str, set[str]] = {}
        if (lane_names is not None and not isinstance(lane_names, (str, bytes))
                and isinstance(lane_names, Sequence) and lane_names):
            required_by_shard[shard] = set(lane_names)
        elif raw_mix:
            for name in raw_mix:
                item_shard = scenario_shard(name) or opts.get("shard") or shard
                required_by_shard.setdefault(item_shard, set()).add(name)
        elif opts.get("shard"):
            selected_shard = opts["shard"]
            required_by_shard[selected_shard] = set(stage_scenarios(selected_shard, "full"))
        else:
            for s in specs:
                required_by_shard.setdefault(s.shard, set()).add(s.name)
        effective_names = set().union(*required_by_shard.values()) if required_by_shard else set()
        has_guardian = "ancient_guardian" in effective_names
        has_general = any(name != "ancient_guardian" for name in effective_names)
        if has_guardian and has_general:
            raise ValueError(
                "ancient_guardian requires a separate worldgen arena pool and cannot share "
                "arena_bank_path with non-Guardian scenarios; pass --stage full or an explicit scenario_mix"
            )
        allow_locked = not training and bool(opts.get("allow_locked_test_eval"))
        bank_path = Path(opts["arena_bank_path"]).expanduser()
        if has_guardian:
            check_guardian_bank(
                bank_path,
                "train" if training else "val",
                allow_locked_test=allow_locked,
            )
        elif has_general:
            if not allow_locked and is_locked_bank_path(bank_path):
                raise ValueError("locked test or sealed bank cannot be used without allow_locked_test_eval=True")
            if not bank_path.is_file():
                raise FileNotFoundError(f"Arena bank {bank_path} does not exist")
            _validate_dstca001_bank(bank_path, required_by_shard, allow_locked=allow_locked)
    count = len(specs)
    if training and size < count:
        raise ValueError(f"{shard} requires at least {count} environments for a mixed batch")
    allocation = _training_lanes(size, weights or [1] * count) if training else [size] * count
    configs = []
    for i, spec in enumerate(specs):
        lanes = allocation[i]
        config = dict(opts, scenario_mix=[spec.name]) if mix else (dict(opts) if opts else None)
        if real_lua and config is not None:
            config.pop("num_workers", None)
        configs.append(PoolConfig(lanes, spec, seed, real_lua, config))
    if training and real_lua:
        # Pack same-shard fixed-scenario configs into lane_scenarios pools first, then
        # allocate the single global worker budget across the resulting native pools.
        return _pack_real_lua_configs(configs, pack_workers=workers)
    if workers is not None:
        if training and workers < len(configs):
            raise ValueError(f"{shard} requires at least {len(configs)} workers for a mixed batch")
        packed_count = len(configs)
        out = []
        for i, c in enumerate(configs):
            share = workers // packed_count + (i < workers % packed_count)
            out.append(PoolConfig(c.num_envs, c.scenario, c.seed, c.real_lua,
                                  dict(c.options or {}, num_workers=min(c.num_envs, 256, max(1, share)))))
        return out
    return configs


def validation_configs(shard, episodes, seed, real_lua, options):
    return scenario_configs(shard, episodes, seed, real_lua, options, training=False)


def client_tensors(batch, device):
    obs, ids, masks = batch
    dev = torch.device(device)
    if dev.type == "cuda":
        return (
            torch.from_numpy(obs).pin_memory().to(dev, non_blocking=True),
            torch.from_numpy(ids.astype(np.int64)).pin_memory().to(dev, non_blocking=True),
            torch.from_numpy(masks).pin_memory().to(dev, non_blocking=True),
        )
    return (torch.from_numpy(obs).to(dev), torch.from_numpy(ids.astype(np.int64)).to(dev),
            torch.from_numpy(masks).to(dev))


@torch.inference_mode()
def run_standoff_probe(actor, *, lib_path=None):
    """Synthetic 2 s intent probe, separate from simulator results and hit receipts."""
    device = next(actor.parameters()).device
    cases = list(itertools.product(("bishop", "knight"), (12, 16), (False, True),
                                   ((1, 0), (-1, 0), (0, 1), (0, -1))))
    n = len(cases)
    with DstNativePool(lib_path, n, DstNativePool.SPIDER_COMBAT) as pool:
        obs, ids, masks = pool.reset()
    distances = np.array([c[1] for c in cases], dtype=np.float32)
    waypoint = np.array([c[2] for c in cases])
    relative = np.array([c[3] for c in cases], dtype=np.float32) * distances[:, None]
    ids[:, 32] = [klei_hash(c[0]) for c in cases]
    ids[:, 64] = klei_hash("idle_loop")
    obs[:, INV_END + 14] = 0  # no aggro
    obs[:, 46] = waypoint
    obs[:, SELF_END - 24:SELF_END] = 1  # illuminated, uncluttered, no web
    angles = (np.arange(9) - 1) * (np.pi / 4)
    velocity = (np.stack((np.cos(angles), np.sin(angles)), axis=1) * 6).astype(np.float32)
    velocity[0] = 0
    best = distances.copy()
    attacked = np.zeros(n, dtype=bool)
    hx = None
    for _ in range(30):
        obs[:, INV_END + 1:INV_END + 3] = relative / 32
        obs[:, INV_END + 3] = np.linalg.norm(relative, axis=1) / 32
        obs[waypoint, 47:50] = obs[waypoint, INV_END + 1:INV_END + 4]
        out = actor(*client_tensors((obs, ids, masks), device), hx=hx,
                    deterministic=True, validate_inputs=False)
        hx = out["next_hx"]
        actions = out["actions"].cpu().numpy()
        validate_actions(actions, masks)
        attacked |= actions[:, 1] == 1
        v = velocity[actions[:, 0]]
        relative -= v / 15
        best = np.minimum(best, np.linalg.norm(relative, axis=1))
        obs[:, :2] = v / 10
        moving = actions[:, 0] != 0
        obs[moving, 2:4] = v[moving] * (1 / 6, -1 / 6)
        obs[:, 4] = moving * 0.6
        obs[:, 13] = moving
        if (attacked | (distances - best >= 2)).all():
            break
    passed = attacked | (distances - best >= 2)
    return dict(passed=int(passed.sum()), total=n, synthetic=True, cases=[
        dict(prefab=c[0], dist=c[1], waypoint=c[2], bearing=list(c[3]),
             closed_u=float(distances[i] - best[i]), attack_intent=bool(attacked[i]), passed=bool(passed[i]))
        for i, c in enumerate(cases)
    ])


def _vitals(obs):
    inv = obs[:, SELF_END:INV_END].reshape(-1, 32, 32)
    hp = (obs[:, 5] * obs[:, 6] * 300).round()
    armor = (inv[..., 7] * (inv[..., 23] > 0)).sum(-1)
    food = (inv[..., 6] * inv[..., 8]).sum(-1)
    return hp, armor, food


def read_step_charlie_hits(pool, n: int) -> np.ndarray | None:
    """Read authoritative per-lane Charlie strike counts if exposed by the native pool."""
    raw = getattr(pool, "step_charlie_hits", None)
    if raw is None or not isinstance(raw, np.ndarray):
        return None
    if raw.shape != (n,):
        raise ValueError(f"step_charlie_hits shape must be ({n},), got {raw.shape}")
    if raw.dtype.kind not in ("u", "i"):
        raise ValueError(f"step_charlie_hits must have integer dtype, got {raw.dtype}")
    if (raw < 0).any():
        raise ValueError("negative step_charlie_hits")
    return raw


def _actor_finite_mask(out) -> torch.Tensor:
    ok = torch.isfinite(out["verb_logits"]).all(dim=-1)
    for k in ("verb_probs", "move_probs", "log_prob", "entropy",
              "p_win", "p_death_5s", "expected_dmg_5s", "next_hx"):
        t = out[k]
        ok = ok & (torch.isfinite(t).all(dim=-1) if t.ndim > 1 else torch.isfinite(t))
    return ok


def _build_eval_actor_fn(actor, device: torch.device, compiled: bool):
    def _step(obs, ids, masks, hx):
        out = actor(obs, ids, masks, hx, None, True, None, False, False, False)
        return out["actions"], out["verb_logits"], out["next_hx"], _actor_finite_mask(out)

    if not compiled or device.type != "cuda":
        return _step
    return torch.compile(_step, mode="reduce-overhead", fullgraph=True)


@torch.inference_mode()
def _evaluate_batch(model, pool, seeds, max_steps, telemetry_dir, checkpoint_step, pool_options,
                    real_lua, *, actor_fn=None, cudagraphs: bool = False, census=None, actor_lanes=None,
                    on_consumed=None):
    """One episode per lane. Mask completions out of every subsequent metric."""
    device = next(model.parameters()).device
    bf16 = configure_torch_fast(device)
    if (pool_options or {}).get("ticks_per_step") is None:
        pool_ticks = getattr(pool, "ticks_per_step", None)
        ticks = (effective_ticks_per_step({"ticks_per_step": pool_ticks})
                 if isinstance(pool_ticks, int) and not isinstance(pool_ticks, bool)
                 else effective_ticks_per_step(pool_options))
        pool_options = dict(pool_options or {}, ticks_per_step=ticks)
    # The ABI reports damage per complete policy step. Only include steps
    # ending by tick 150, so a straddling step cannot leak later damage.
    ticks = effective_ticks_per_step(pool_options)
    early_steps = 150 // ticks
    batch = pool.reset(seeds=seeds)
    n = len(seeds)
    active = np.ones(n, dtype=bool)
    episodes, rows = [], [[] for _ in range(n)]
    hp, armor, food = _vitals(batch[0])
    specs = pool.scenarios
    if real_lua:
        specs = [replace(spec, shard="caves" if obs[35] else "overworld")
                 for spec, obs in zip(specs, batch[0])]
    guardians = [i for i, spec in enumerate(specs) if spec.name == "ancient_guardian"
                 and real_lua and pool_options.get("enable_priv_obs")]
    for spec, seed, health in zip(specs, seeds, hp):
        # Re-simulation needs the evaluation limit, even when this seed won early.
        horizon = pool_options.get("max_episode_steps")
        if horizon is None and real_lua and spec.name in SCENARIO_DURATIONS:
            horizon = (_duration(spec.name) * 30 + ticks - 1) // ticks
        if max_steps is not None:
            horizon = min(max_steps, horizon) if horizon is not None else max_steps
        episodes.append(dict(scenario=spec.name, shard=spec.shard, seed=int(seed), steps=0,
                             horizon_steps=horizon,
                             damage_taken=0., damage_first_5s=0., hp_drops=0, armor_lost=0., food_lost=0.,
                             charlie_hits=0, charlie_telemetry_available=None,
                             last_visible_hp=float(health), outcome="truncated", won=False,
                             **{"return": 0.}))
    if census is None:
        census = VerbCensus()
    need_telemetry = telemetry_dir is not None
    actor_only = not need_telemetry
    step_actor = actor_fn if actor_only else None
    width = actor_lanes if step_actor is not None and actor_lanes is not None else n
    hx = torch.zeros(width, model.config.gru_dim, device=device) if actor_only else None
    critic_hx = None
    use_masked_step = getattr(pool, "supports_masked_step", False) is True
    staging = None
    pin = device.type == "cuda"
    if pin or width > n:
        staging = (
            torch.empty((width, OBS), dtype=torch.float32, pin_memory=pin),
            torch.empty((width, IDS), dtype=torch.int64, pin_memory=pin),
            torch.empty((width, MASKS), dtype=torch.uint8, pin_memory=pin),
        )
    batch_consumed = False
    for t in itertools.count() if max_steps is None else range(max_steps):
        obs, ids, masks = batch
        validate_masks(masks[active] if use_masked_step else masks)
        if not np.isfinite(obs[active] if use_masked_step else obs).all():
            raise ValueError("non-finite validation observation")
        # Keep the compiled actor shape fixed on a short final batch. Repeat a
        # valid lane only for inference, never in the simulator or report.
        if staging is not None:
            for dst, src in zip(staging, batch):
                np.copyto(dst[:n].numpy(), src)
                if width > n:
                    np.copyto(dst[n:].numpy(), src[-1])
            tensors = tuple(x.to(device, non_blocking=pin) for x in staging)
        else:
            tensors = client_tensors(batch, device)
        if actor_only:
            if step_actor is not None and cudagraphs:
                torch.compiler.cudagraph_mark_step_begin()
            with make_autocast(device, bf16):
                if step_actor is not None:
                    act_t, verb_logits_t, next_hx, finite_t = step_actor(*tensors, hx)
                else:
                    out = model.actor(*tensors, hx=hx, deterministic=True, validate_inputs=False)
                    act_t, verb_logits_t, next_hx = out["actions"], out["verb_logits"], out["next_hx"]
                    finite_t = _actor_finite_mask(out)
            if step_actor is not None and cudagraphs:
                hx = next_hx.clone()
            else:
                hx = next_hx
            actions = act_t[:n].cpu().numpy()
            verb_logits = verb_logits_t[:n].cpu().numpy()
            finite = finite_t[:n].cpu().numpy()
            if not finite[active].all():
                raise ValueError("non-finite validation policy output")
            validate_actions(actions[active], masks[active])
            census.observe(actions[active], masks[active, 9:18], verb_logits[active])
        else:
            with make_autocast(device, bf16):
                out = model(*tensors, hx=hx, critic_hx=critic_hx,
                            deterministic=True, validate_inputs=False)
            hx, critic_hx = out["next_hx"], out["next_critic_hx"]
            actions = out["actions"].cpu().numpy()
            validate_actions(actions[active] if use_masked_step else actions,
                             masks[active] if use_masked_step else masks)
            keys = ["verb_logits", "log_prob", "entropy", "value", "verb_probs", "move_probs",
                    "p_win", "p_death_5s", "expected_dmg_5s"]
            metrics = {k: out[k].cpu().numpy() for k in keys}
            if not all(np.isfinite(v[active] if use_masked_step else v).all() for v in metrics.values()):
                raise ValueError("non-finite validation policy output")
            census.observe(actions[active], masks[active, 9:18], metrics["verb_logits"][active])
        if guardians:
            # PrivGlobal.hostile_hp_frac (priv_obs.rs) tracks goal-only HP (Guardian HP,
            # excluding non-goal shadows). Read after inference and before step overwrites
            # the borrowed view with a reset episode. When `allow_locked_test_eval` is set,
            # `enable_priv_obs` is forbidden by the Rust gate so depletion is omitted cleanly.
            priv = pool.priv_obs
            if priv is None:
                if not (pool_options or {}).get("allow_locked_test_eval"):
                    raise RuntimeError("Guardian evaluation requires the enabled privileged observation channel")
            else:
                if priv.shape != (n, PRIV_OBS):
                    raise RuntimeError("Guardian evaluation requires the enabled privileged observation channel")
                for i in guardians:
                    if active[i]:
                        hp_frac = float(priv[i, 11])
                        if not 0 <= hp_frac <= 1:
                            raise ValueError("invalid Guardian HP fraction in privileged observations")
                        episodes[i]["guardian_preterminal_depletion"] = 1.0 - hp_frac
        try:
            if use_masked_step:
                active_u8 = active.astype(np.uint8)
                next_obs, next_ids, next_masks, rewards, dones = pool.step(actions, active_mask=active_u8)
            else:
                next_obs, next_ids, next_masks, rewards, dones = pool.step(actions)
        except BaseException:
            # MultiScenarioPool.step() advances component pools sequentially, so a mid-step
            # failure may occur after an earlier component pool already stepped held-out
            # trajectories. Conservatively mark the batch consumed before re-raising.
            if not batch_consumed and on_consumed is not None:
                batch_consumed = True
                on_consumed()
            raise
        if not batch_consumed and on_consumed is not None:
            batch_consumed = True
            on_consumed()
        if not np.isfinite(rewards[active]).all() or not np.isfinite(next_obs[active]).all():
            raise ValueError("non-finite validation transition")
        next_hp, next_armor, next_food = _vitals(next_obs)
        outcomes = pool.outcomes
        step_damage = pool.step_damage
        step_charlie = read_step_charlie_hits(pool, n)
        if real_lua and outcomes is None:
            raise RuntimeError("real_lua evaluation requires authoritative pool.outcomes")
        if step_damage is None:
            raise RuntimeError("evaluation requires authoritative pool.step_damage")
        if not np.isfinite(step_damage[active]).all():
            raise ValueError("non-finite validation step_damage")
        for i in np.flatnonzero(active):
            ep = episodes[i]
            ep["return"] += float(rewards[i])
            ep["steps"] += 1
            dmg = max(0.0, float(step_damage[i]))
            ep["damage_taken"] += dmg
            if ep["steps"] <= early_steps:
                ep["damage_first_5s"] += dmg
            # Each damaged step counts once, including the auto-reset transition.
            ep["hp_drops"] += int(dmg > 0.0)
            if step_charlie is not None:
                ep["charlie_hits"] += int(step_charlie[i])
                if ep["charlie_telemetry_available"] is None:
                    ep["charlie_telemetry_available"] = True
            else:
                ep["charlie_telemetry_available"] = False
            if need_telemetry:
                rows[i].append(telemetry_step(
                    step=t, obs=obs[i], ids=ids[i], masks=masks[i], action=actions[i],
                    reward=rewards[i], cum_reward=ep["return"],
                    **{k: metrics[k][i] for k in keys[1:]},
                ))
            if dones[i]:
                active[i] = False
                ep["outcome"] = (decode_terminal_outcome(int(outcomes[i])) if real_lua or outcomes is not None
                                 else episode_outcome(specs[i], t + 1, rewards[i], real_lua=False,
                                                      pool_options=pool_options))
                ep["won"] = ep["outcome"] in ("survived", "victory")
            else:
                ep["armor_lost"] += max(0., float(armor[i] - next_armor[i]))
                ep["food_lost"] += max(0., float(food[i] - next_food[i]))
                ep["last_visible_hp"] = float(next_hp[i])
        if not active.any():
            break
        hp, armor, food = next_hp, next_armor, next_food
        batch = (next_obs, next_ids, next_masks)
    if not batch_consumed and on_consumed is not None:
        batch_consumed = True
        on_consumed()
    for ep in episodes:
        ep["charlie_telemetry_available"] = bool(ep["charlie_telemetry_available"])
        if not ep["charlie_telemetry_available"]:
            ep["charlie_hits"] = None
    if telemetry_dir is not None:
        tel_dir = Path(telemetry_dir).expanduser()
        tel_suffix = default_telemetry_suffix()
        for ep, records in zip(episodes, rows):
            dest = tel_dir / f"{ep['scenario']}-{ep['seed']}{tel_suffix}"
            ep["telemetry"] = str(export_episode_telemetry(
                dest, records, scenario=ep["scenario"], seed=ep["seed"], checkpoint_step=checkpoint_step,
                ticks_per_step=pool_options["ticks_per_step"], overwrite=False))
    return episodes, census


def _validation_batches(configs, limit):
    """Split before packing so each batch can reuse the entire worker budget."""
    batch, remaining = [], limit
    for config in configs:
        start = 0
        while start < config.num_envs:
            size = min(remaining, config.num_envs - start)
            part = config
            if size != config.num_envs:
                options = config.options
                lanes = (options or {}).get("lane_scenarios")
                if lanes is not None:
                    options = dict(options, lane_scenarios=lanes[start:start + size])
                part = replace(config, num_envs=size, options=options)
            batch.append(part)
            start += size
            remaining -= size
            if not remaining:
                yield batch
                batch, remaining = [], limit
    if batch:
        yield batch


_is_resolved_sealed_path = is_resolved_sealed_path
_is_verified_locked_test_bank = is_verified_locked_test_bank
_LOCKED_EVAL_RESERVATION_TOKEN = object()
_LOCKED_EVAL_DIR = Path(__file__).resolve().parents[2] / ".local" / "native_train" / "locked_test_evals"
_RESERVED_PLACEHOLDER_IDS: dict[Path, tuple[int, int]] = {}
_VALID_REAL_LUA_SCENARIOS = frozenset(ALL_REAL_LUA_SCENARIOS)
_DSTCA001_HEADER_BYTES = 64
_DSTCA001_ARENA_STRIDE = 1600
_DSTCA001_ITEM_STRIDE = 16
_DSTCA001_PLAYER_RADIUS = np.float32(0.5)
_COORD_LOCKS_GUARD = threading.Lock()
_COORD_LOCKS: dict[Path, list] = {}
_WIN_LOCK_RETRY_ERRNOS = frozenset(
    code for name in ("EACCES", "EDEADLK", "EDEADLOCK", "EAGAIN")
    if (code := getattr(errno, name, None)) is not None
)
_WIN_LOCK_RETRY_WINERRORS = frozenset({32, 33})  # ERROR_SHARING_VIOLATION, ERROR_LOCK_VIOLATION


def _is_transient_win_lock_error(exc: OSError) -> bool:
    winerror = getattr(exc, "winerror", None)
    if winerror is not None:
        return winerror in _WIN_LOCK_RETRY_WINERRORS
    return exc.errno in _WIN_LOCK_RETRY_ERRNOS


@contextlib.contextmanager
def _locked_eval_mutex(locked_dir: Path, ckpt_id: str, bank_id: str):
    """Cross-process + intra-process mutex serializing locked-eval claims and markers."""
    locked_dir = Path(locked_dir)
    locked_dir.mkdir(parents=True, exist_ok=True)
    coord_path = (locked_dir / f".coord_{ckpt_id}_{bank_id}.lock").resolve()
    with _COORD_LOCKS_GUARD:
        entry = _COORD_LOCKS.get(coord_path)
        if entry is None:
            entry = [threading.RLock(), 0, None]
            _COORD_LOCKS[coord_path] = entry
    rlock = entry[0]
    rlock.acquire()
    try:
        if entry[1] == 0:
            fd = os.open(str(coord_path), os.O_CREAT | os.O_RDWR, 0o600)
            try:
                if fcntl is not None:
                    fcntl.flock(fd, fcntl.LOCK_EX)
                elif msvcrt is not None:  # pragma: no cover - Windows
                    while True:
                        os.lseek(fd, 0, os.SEEK_SET)
                        try:
                            msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
                            break
                        except OSError as exc:
                            if not _is_transient_win_lock_error(exc):
                                raise
                            time.sleep(0.01)
            except BaseException:
                os.close(fd)
                raise
            entry[2] = fd
        entry[1] += 1
        try:
            yield
        finally:
            entry[1] -= 1
            if entry[1] == 0:
                fd = entry[2]
                entry[2] = None
                if fd is not None:
                    try:
                        if fcntl is not None:
                            fcntl.flock(fd, fcntl.LOCK_UN)
                        elif msvcrt is not None:  # pragma: no cover - Windows
                            os.lseek(fd, 0, os.SEEK_SET)
                            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                    finally:
                        os.close(fd)
    finally:
        rlock.release()
# Exact mirror of `Scenario::accepts_archetype` in `sim/dst-rust-sim/crates/dst-rl/src/real_lua_env/roster.rs`.
_DSTCA001_SCENARIO_ARCHETYPES: dict[str, frozenset[int]] = {
    "ow_s1_marotter": frozenset({1}),
    "ow_s2_marotter_coast_pair": frozenset({1}),
    "ow_s1_tallbird": frozenset({4}),
    "ow_s1_beefalo": frozenset({5}),
    "ow_s2_beefalo_herd_split": frozenset({5}),
    "ow_s1_merm_swamp": frozenset({6}),
    "ow_s1_tentacle_solo": frozenset({6}),
    "ow_s2_swamp_tentacle_hazard": frozenset({6}),
    "ow_s2_hounds_with_pigs": frozenset({7}),
    "ow_s1_spider_den_t1": frozenset({8}),
    "ow_s2_spider_pack_den": frozenset({8}),
    "ow_s2_spider_den_t2": frozenset({8}),
    "ow_s2_spider_den_t3": frozenset({8}),
    "cv_s1_mushgnome": frozenset({10}),
    "cv_s1_cave_spiders": frozenset({11}),
    "cv_s2_cave_spider_corridor": frozenset({11}),
    "cv_s2_slurper_shadow": frozenset({12}),
    "cv_s2_ruins_clockwork_pair": frozenset({13}),
    "cv_s1_ruins_clockwork_single": frozenset({12, 13}),
    "cv_s2_evade_ruins_disaster": frozenset({12, 13}),
    "cv_s1_bunnyman_solo": frozenset({14}),
    "cv_s2_bunnyman_meat_avoid": frozenset({14}),
    "ancient_guardian": frozenset(),
}


def _scenario_required_archetypes(name: str, shard_name: str) -> frozenset[int]:
    if name in _DSTCA001_SCENARIO_ARCHETYPES:
        return _DSTCA001_SCENARIO_ARCHETYPES[name]
    if shard_name == "overworld":
        return frozenset(range(0, 9))
    if shard_name == "caves":
        return frozenset(range(9, 15))
    return frozenset()


def _dstca001_good_pos(x: float, z: float) -> bool:
    return math.isfinite(x) and math.isfinite(z) and abs(x) <= 64.0 and abs(z) <= 64.0


def _dstca001_good_circle(x: float, z: float, radius: float) -> bool:
    return _dstca001_good_pos(x, z) and math.isfinite(radius) and 0.0 <= radius <= 64.0


def _dstca001_clears_terrain(
    passable_grid: tuple[int, ...],
    origin_x: float,
    origin_z: float,
    grid_res: float,
    x: float,
    z: float,
) -> bool:
    """Exact f32 port of `arena_bin::clears_terrain` (`PLAYER_RADIUS = 0.5f32`, 64x64 passable bitmask)."""
    r = _DSTCA001_PLAYER_RADIUS
    cell = np.float32(grid_res)
    ox = np.float32(origin_x)
    oz = np.float32(origin_z)
    px = np.float32(x)
    pz = np.float32(z)
    side = np.float32(64.0) * cell
    ix_f = (px - ox) / cell
    iz_f = (pz - oz) / cell
    if not (np.float32(0.0) <= ix_f < np.float32(64.0) and np.float32(0.0) <= iz_f < np.float32(64.0)):
        return False
    if ((passable_grid[int(iz_f)] >> int(ix_f)) & 1) == 0:
        return False
    if px - r < ox or pz - r < oz or px + r > ox + side or pz + r > oz + side:
        return False
    x0 = int((px - r - ox) / cell)
    x1 = min(int((px + r - ox) / cell), 63)
    z0 = int((pz - r - oz) / cell)
    z1 = min(int((pz + r - oz) / cell), 63)
    r_sq = r * r
    for cz in range(z0, z1 + 1):
        row = passable_grid[cz]
        top = oz + np.float32(cz) * cell
        top_end = top + cell
        z_clamped = top if pz < top else (top_end if pz > top_end else pz)
        dz = pz - z_clamped
        dz_sq = dz * dz
        for cx in range(x0, x1 + 1):
            if row & (1 << cx):
                continue
            left = ox + np.float32(cx) * cell
            left_end = left + cell
            x_clamped = left if px < left else (left_end if px > left_end else px)
            dx = px - x_clamped
            if dx * dx + dz_sq < r_sq:
                return False
    return True


def _validate_dstca001_bank(
    bank_path: Path,
    required_by_shard: Mapping[str, set[str]],
    *,
    allow_locked: bool,
) -> None:
    """Validate DSTCA001 structure, split bounds, item geometry, player anchors, and archetype coverage."""
    data = bank_path.read_bytes()
    if len(data) < _DSTCA001_HEADER_BYTES or data[:8] != b"DSTCA001":
        raise ValueError(
            f"expected a DSTCA001 binary arena bank for non-Guardian scenarios at {bank_path}"
        )
    if not allow_locked and is_verified_locked_test_bank_bytes(
        data[:16], resolved_sealed=is_resolved_sealed_path(bank_path),
    ):
        raise ValueError("locked test or sealed bank cannot be used without allow_locked_test_eval=True")
    (
        version, split, num_arenas, num_obs, num_lights, num_webs, num_spawns,
        arena_stride, obs_stride, light_stride, web_stride, spawn_stride,
    ) = struct.unpack_from("<12I", data, 8)
    if version != 1:
        raise ValueError(f"unsupported DSTCA001 version {version} at {bank_path} (expected 1)")
    if (
        arena_stride != _DSTCA001_ARENA_STRIDE
        or obs_stride != _DSTCA001_ITEM_STRIDE
        or light_stride != _DSTCA001_ITEM_STRIDE
        or web_stride != _DSTCA001_ITEM_STRIDE
        or spawn_stride != _DSTCA001_ITEM_STRIDE
    ):
        raise ValueError(
            f"unexpected DSTCA001 strides at {bank_path}: arena={arena_stride}, "
            f"obs={obs_stride}, light={light_stride}, web={web_stride}, spawn={spawn_stride}"
        )
    expected_len = (
        _DSTCA001_HEADER_BYTES
        + num_arenas * _DSTCA001_ARENA_STRIDE
        + (num_obs + num_lights + num_webs + num_spawns) * _DSTCA001_ITEM_STRIDE
    )
    if len(data) < expected_len:
        raise ValueError(
            f"truncated DSTCA001 bank at {bank_path}: {len(data)} bytes < expected {expected_len}"
        )
    max_split = 2 if allow_locked else 1
    if split > max_split:
        raise ValueError(f"invalid DSTCA001 split {split} at {bank_path} (max {max_split})")
    obs_base = _DSTCA001_HEADER_BYTES + num_arenas * _DSTCA001_ARENA_STRIDE
    light_base = obs_base + num_obs * _DSTCA001_ITEM_STRIDE
    web_base = light_base + num_lights * _DSTCA001_ITEM_STRIDE
    spawn_base = web_base + num_webs * _DSTCA001_ITEM_STRIDE
    archetypes_by_shard: dict[str, set[int]] = {"overworld": set(), "caves": set()}
    for i in range(num_arenas):
        off = _DSTCA001_HEADER_BYTES + i * _DSTCA001_ARENA_STRIDE
        arena_id = struct.unpack_from("<I", data, off)[0]
        rec_split = data[off + 4]
        rec_shard = data[off + 5]
        rec_arch = data[off + 7]
        if rec_split > max_split or rec_split != split:
            raise ValueError(f"invalid DSTCA001 arena split {rec_split} at index {i} in {bank_path}")
        shard_name = "overworld" if rec_shard == 0 else ("caves" if rec_shard == 1 else None)
        if shard_name is None or shard_name not in required_by_shard:
            continue
        size_u, grid_res, origin_x, origin_z = struct.unpack_from("<4f", data, off + 8)
        obs_off, obs_cnt, light_off, light_cnt, web_off, web_cnt, spawn_off, spawn_cnt = struct.unpack_from(
            "<8I", data, off + 32,
        )
        if (
            size_u != 64.0
            or grid_res != 1.0
            or not _dstca001_good_pos(origin_x, origin_z)
            or spawn_cnt == 0
            or spawn_cnt > 256
            or obs_cnt > 1024
            or light_cnt > 1024
            or web_cnt > 1024
            or obs_off + obs_cnt > num_obs
            or light_off + light_cnt > num_lights
            or web_off + web_cnt > num_webs
            or spawn_off + spawn_cnt > num_spawns
        ):
            raise ValueError(f"invalid DSTCA001 arena geometry at index {i} in {bank_path}")
        obs_circles: list[tuple[float, float, float]] = []
        for j in range(obs_cnt):
            ox, oz, orad = struct.unpack_from("<3f", data, obs_base + (obs_off + j) * _DSTCA001_ITEM_STRIDE)
            if not _dstca001_good_circle(ox, oz, orad):
                raise ValueError(f"invalid DSTCA001 obstacle geometry at arena index {i} in {bank_path}")
            obs_circles.append((ox, oz, orad))
        for j in range(light_cnt):
            lx, lz, lrad = struct.unpack_from("<3f", data, light_base + (light_off + j) * _DSTCA001_ITEM_STRIDE)
            if not _dstca001_good_circle(lx, lz, lrad):
                raise ValueError(f"invalid DSTCA001 light geometry at arena index {i} in {bank_path}")
        for j in range(web_cnt):
            wx, wz, wrad = struct.unpack_from("<3f", data, web_base + (web_off + j) * _DSTCA001_ITEM_STRIDE)
            if not _dstca001_good_circle(wx, wz, wrad):
                raise ValueError(f"invalid DSTCA001 web geometry at arena index {i} in {bank_path}")
        spawns: list[tuple[float, float, int]] = []
        for j in range(spawn_cnt):
            item_off = spawn_base + (spawn_off + j) * _DSTCA001_ITEM_STRIDE
            sx, sz, sclr = struct.unpack_from("<3f", data, item_off)
            srole = data[item_off + 12]
            if srole > 3 or not _dstca001_good_circle(sx, sz, sclr):
                raise ValueError(f"invalid DSTCA001 spawn geometry at arena index {i} in {bank_path}")
            spawns.append((sx, sz, srole))
        passable_grid = struct.unpack_from("<64Q", data, off + 64)
        has_player_anchor = False
        for sx, sz, srole in spawns:
            if srole not in (0, 2):
                continue
            if not _dstca001_clears_terrain(passable_grid, origin_x, origin_z, grid_res, sx, sz):
                continue
            sx32, sz32 = np.float32(sx), np.float32(sz)
            clear = True
            for ox, oz, orad in obs_circles:
                dx = sx32 - np.float32(ox)
                dz = sz32 - np.float32(oz)
                lim = np.float32(orad) + _DSTCA001_PLAYER_RADIUS
                if dx * dx + dz * dz < lim * lim:
                    clear = False
                    break
            if clear:
                has_player_anchor = True
                break
        if not has_player_anchor:
            raise ValueError(f"DSTCA001 arena {arena_id} at index {i} in {bank_path} has no clear player anchor")
        archetypes_by_shard[shard_name].add(rec_arch)
    for shard_name, scenarios in required_by_shard.items():
        avail = archetypes_by_shard.get(shard_name, set())
        for scenario_name in sorted(scenarios):
            required = _scenario_required_archetypes(scenario_name, shard_name)
            if not (avail & required):
                raise ValueError(
                    f"no matching {shard_name} arenas for {scenario_name!r} in {bank_path} "
                    f"(required archetypes {sorted(required)}, bank has {sorted(avail)})"
                )


def _validate_real_lua_scenario_names(opts: Mapping | None) -> None:
    if not opts:
        return
    for key in ("scenario_mix", "lane_scenarios"):
        names = opts.get(key)
        if names is None or isinstance(names, (str, bytes)) or not isinstance(names, Sequence):
            continue
        for name in names:
            if name not in _VALID_REAL_LUA_SCENARIOS:
                raise ValueError(
                    f"unknown real_lua scenario {name!r} in {key}; must be in the supported native roster"
                )


def _planned_telemetry_paths(
    packed_batches: Sequence[tuple[list[PoolConfig], list[PoolConfig]]],
    seed: int,
    telemetry_dir: Path | str | None,
) -> list[Path]:
    if telemetry_dir is None:
        return []
    out_dir = Path(telemetry_dir).expanduser()
    tel_suffix = default_telemetry_suffix()
    planned: list[Path] = []
    offset = 0
    for _batch, pool_configs in packed_batches:
        for cfg in pool_configs:
            opts = cfg.options or {}
            lanes = opts.get("lane_scenarios")
            mix = opts.get("scenario_mix")
            if lanes is not None:
                lane_names = list(lanes)
            elif mix is not None and len(mix) == 1:
                lane_names = [mix[0]] * cfg.num_envs
            else:
                lane_names = [cfg.spec.name] * cfg.num_envs
            for name in lane_names:
                ep_seed = seed + offset
                offset += 1
                planned.append(out_dir / f"{name}-{ep_seed}{tel_suffix}")
    return planned


def _preflight_telemetry_destinations(
    packed_batches: Sequence[tuple[list[PoolConfig], list[PoolConfig]]],
    seed: int,
    telemetry_dir: Path | str | None,
) -> list[Path]:
    """Fail fast before reserving or stepping any locked shard if telemetry output cannot be written."""
    if telemetry_dir is None:
        return []
    out_dir = Path(telemetry_dir).expanduser()
    _assert_not_in_locked_eval_dir(out_dir)
    if (out_dir.exists() or out_dir.is_symlink()) and not out_dir.is_dir():
        raise NotADirectoryError(f"telemetry_dir {out_dir} exists and is not a directory")
    planned = _planned_telemetry_paths(packed_batches, seed, out_dir)
    for dest in planned:
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(
                f"Telemetry destination {dest} already exists; choose a fresh --telemetry-dir before running evaluation"
            )
    out_dir.mkdir(parents=True, exist_ok=True)
    token = f"{os.getpid()}_{uuid.uuid4().hex[:8]}"
    probe_src = out_dir / f".telemetry_link_src.{token}"
    probe_dst = out_dir / f".telemetry_link_dst.{token}"
    try:
        with probe_src.open("x", encoding="utf-8") as fh:
            fh.write("")
        os.link(probe_src, probe_dst)
    finally:
        probe_dst.unlink(missing_ok=True)
        probe_src.unlink(missing_ok=True)
    return planned


def _prepare_validation_batches(
    shard: str,
    episodes_per_scenario: int,
    max_steps: int | None,
    max_lanes: int | None,
    seed: int,
    real_lua: bool,
    normalized: dict,
    *,
    telemetry_dir: Path | str | None = None,
    lib_path: str | Path | None = None,
):
    """Validate and eagerly pack every evaluation batch before opening any pool or consuming a shard."""
    if max_lanes is not None and (type(max_lanes) is not int or max_lanes < 1):
        raise ValueError("max_lanes must be a positive integer")
    if real_lua:
        _validate_real_lua_scenario_names(normalized)
        if normalized.get("allow_locked_test_eval") and normalized.get("enable_priv_obs"):
            raise ValueError("allow_locked_test_eval forbids enable_priv_obs")
    configs = validation_configs(shard, episodes_per_scenario, seed, real_lua,
                                 normalized if normalized or real_lua else None)
    n = episodes_per_scenario * len(configs)
    horizon = normalized.get("max_episode_steps")
    resolved_max_steps = max_steps
    if resolved_max_steps is None:
        # Without an override RealLuaEnv terminates each scenario at its own horizon.
        resolved_max_steps = horizon or (None if real_lua else SIM_HORIZON)
    if (episodes_per_scenario < 1 or (resolved_max_steps is not None and resolved_max_steps < 1)
            or not VAL_SEED_MIN <= seed <= 2 * VAL_SEED_MIN - n):
        raise ValueError("require positive evaluation sizes and validation seeds in [1000000,2000000)")
    eval_workers = normalized.get("num_workers") if real_lua else None
    width = min(max_lanes or n, n)
    packed_batches = []
    validated_native_keys: set[tuple] = set()
    for batch in _validation_batches(configs, width):
        pool_configs = _pack_real_lua_configs(batch, pack_workers=eval_workers) if real_lua else batch
        if real_lua:
            for cfg in pool_configs:
                _validate_real_lua_scenario_names(cfg.options)
                opts = cfg.options or {}
                if opts.get("arena_bank_path"):
                    key = (
                        cfg.spec.scenario_id,
                        cfg.spec.shard,
                        opts.get("arena_bank_path"),
                        tuple(sorted(set(opts.get("lane_scenarios") or opts.get("scenario_mix") or (cfg.spec.name,)))),
                        bool(opts.get("allow_locked_test_eval")),
                    )
                    if key not in validated_native_keys:
                        validate_arena_bank_native(cfg, lib_path=lib_path)
                        validated_native_keys.add(key)
        packed_batches.append((batch, pool_configs))
    _preflight_telemetry_destinations(packed_batches, seed, telemetry_dir)
    return packed_batches, resolved_max_steps, width


def evaluate_policy(model, *, shard="all", episodes_per_scenario=4, max_steps=None,
                    seed=VAL_SEED_MIN, lib_path=None, telemetry_dir=None, checkpoint_step=None,
                    worst_k=3, label="validation", real_lua=False, pool_options=None,
                    actor_fn=None, cudagraphs: bool = False, max_lanes=None, on_consumed=None,
                    locked_test_rerun: bool = False, _locked_eval_token=None):
    if type(worst_k) is not int or worst_k < 1:
        raise ValueError("worst_k must be a positive integer")
    ticks = effective_ticks_per_step(pool_options)
    normalized = dict(pool_options or {}, ticks_per_step=ticks)
    if normalized.get("allow_locked_test_eval") and _locked_eval_token is not _LOCKED_EVAL_RESERVATION_TOKEN:
        raise PermissionError(
            "Locked test evaluation (`allow_locked_test_eval=True`) requires the one-shot "
            "reservation lifecycle; invoke `python -m sim.native_train.eval` instead of calling "
            "`evaluate_policy()` directly."
        )
    telemetry_dir = Path(telemetry_dir).expanduser() if telemetry_dir is not None else None
    packed_batches, max_steps, width = _prepare_validation_batches(
        shard, episodes_per_scenario, max_steps, max_lanes, seed, real_lua,
        normalized if pool_options or real_lua else {},
        telemetry_dir=telemetry_dir,
        lib_path=lib_path,
    )
    episodes, census = [], VerbCensus()
    was_training = model.training
    model.eval()
    try:
        for batch, pool_configs in packed_batches:
            first = seed + len(episodes)
            seeds = np.arange(first, first + sum(c.num_envs for c in batch), dtype=np.uint64)
            batch_shards = tuple(sorted({c.scenario.shard for c in batch}))
            batch_on_consumed = (lambda s=batch_shards: on_consumed(s)) if on_consumed is not None else None
            with MultiScenarioPool.from_configs(pool_configs, lib_path) as pool:
                results, _ = _evaluate_batch(
                    model, pool, seeds, max_steps, telemetry_dir, checkpoint_step, normalized, real_lua,
                    actor_fn=actor_fn, cudagraphs=cudagraphs, census=census, actor_lanes=width,
                    on_consumed=batch_on_consumed)
                episodes.extend(results)
                abi = pool.spec.as_tuple()
        standoff = run_standoff_probe(model.actor, lib_path=lib_path)
        is_locked = _is_verified_locked_test_bank(normalized, real_lua)
        raw_bank = normalized.get("arena_bank_path")
        bank_name = Path(raw_bank).name if raw_bank else None
        return build_report(episodes, census, standoff, spec=abi, worst_k=worst_k, label=label,
                            backend="real_lua" if real_lua else "SimPool",
                            split="locked_test" if is_locked else "validation_seeds",
                            locked_test=is_locked,
                            locked_test_rerun=bool(locked_test_rerun) if is_locked else False,
                            arena_bank_name=bank_name)
    finally:
        model.train(was_training)


def _artifact_identity_tag(path: Path) -> str:
    resolved = path.expanduser().resolve()
    h = hashlib.sha256()
    if resolved.is_file():
        with resolved.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    else:
        h.update(str(resolved).encode("utf-8"))
    return h.hexdigest()[:12]


def _default_eval_out_path(
    checkpoint: Path,
    shard: str,
    pool_options: Mapping | None,
    real_lua: bool,
    *,
    ckpt_id: str | None = None,
    bank_id: str | None = None,
) -> Path:
    if not _is_verified_locked_test_bank(pool_options, real_lua):
        return Path(".local/native_train/validation.json")
    raw_bank = (pool_options or {}).get("arena_bank_path")
    bank_path = Path(raw_bank).expanduser().resolve() if raw_bank else None
    resolved_bank_id = bank_id if bank_id is not None else (_artifact_identity_tag(bank_path) if bank_path else "none")
    resolved_ckpt_id = ckpt_id if ckpt_id is not None else _artifact_identity_tag(checkpoint.expanduser().resolve())
    eff_shard = resolve_effective_shard(shard, pool_options)
    return (
        _LOCKED_EVAL_DIR
        / f"{eff_shard}_{resolved_ckpt_id}_{resolved_bank_id}.json"
    )


def _constituent_shards(eff_shard: str) -> tuple[str, ...]:
    if eff_shard == "all":
        return ("overworld", "caves")
    return (eff_shard,)


def _locked_lock_path(canonical_out_path: Path, shard_name: str, ckpt_id: str, bank_id: str) -> Path:
    return Path(canonical_out_path).parent / f"{shard_name}_{ckpt_id}_{bank_id}.lock"


def _locked_done_path(canonical_out_path: Path, shard_name: str, ckpt_id: str, bank_id: str) -> Path:
    return Path(canonical_out_path).parent / f"{shard_name}_{ckpt_id}_{bank_id}.done"


def _locked_oneshot_path(canonical_out_path: Path, shard_name: str, ckpt_id: str, bank_id: str) -> Path:
    return Path(canonical_out_path).parent / f"{shard_name}_{ckpt_id}_{bank_id}.oneshot"


def _has_inflight_marker(canonical_out_path: Path, shard_name: str, ckpt_id: str, bank_id: str) -> bool:
    prefix = f"{shard_name}_{ckpt_id}_{bank_id}.inflight."
    return any(Path(canonical_out_path).parent.glob(f"{prefix}*"))


def _has_prior_locked_consumption(canonical_out_path: Path, eff_shard: str, ckpt_id: str, bank_id: str) -> bool:
    out_path = Path(canonical_out_path)
    shards = _constituent_shards(eff_shard)
    for shard_name in shards:
        if _locked_done_path(out_path, shard_name, ckpt_id, bank_id).exists():
            return True
        if _locked_oneshot_path(out_path, shard_name, ckpt_id, bank_id).exists():
            return True
        if _locked_lock_path(out_path, shard_name, ckpt_id, bank_id).exists():
            return True
        if _has_inflight_marker(out_path, shard_name, ckpt_id, bank_id):
            return True
    for existing_scope in (eff_shard, "all", *shards):
        if (out_path.parent / f"{existing_scope}_{ckpt_id}_{bank_id}.json").exists():
            return True
    return False


def _try_claim_oneshot_markers(
    canonical_out_path: Path,
    eff_shard: str,
    ckpt_id: str,
    bank_id: str,
) -> dict[str, Path] | None:
    """Atomically claim first-evaluation one-shot status across every constituent shard.

    Serialized by `_locked_eval_mutex` so a losing concurrent caller that observes `.oneshot` and
    publishes `.inflight.*` or `.done` can never invalidate the winner's first-evaluation claim.
    """
    out_path = Path(canonical_out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    shards = _constituent_shards(eff_shard)
    with _locked_eval_mutex(out_path.parent, ckpt_id, bank_id):
        if _has_prior_locked_consumption(out_path, eff_shard, ckpt_id, bank_id):
            return None
        created: dict[str, Path] = {}
        try:
            for shard_name in shards:
                oneshot_path = _locked_oneshot_path(out_path, shard_name, ckpt_id, bank_id)
                with oneshot_path.open("x", encoding="utf-8") as fh:
                    fh.write("")
                created[shard_name] = oneshot_path
        except FileExistsError:
            for path in reversed(list(created.values())):
                path.unlink(missing_ok=True)
            return None
        except BaseException:
            for path in reversed(list(created.values())):
                path.unlink(missing_ok=True)
            raise
        return created


def _claim_explicit_locked_eval(
    canonical_out_path: Path,
    eff_shard: str,
    ckpt_id: str,
    bank_id: str,
) -> tuple[dict[str, Path], dict[str, Path], bool]:
    """Atomically claim one-shot (if first) and advertise `.inflight.*` for an explicit --out run."""
    canonical_out_path = Path(canonical_out_path)
    with _locked_eval_mutex(canonical_out_path.parent, ckpt_id, bank_id):
        claimed_oneshot = _try_claim_oneshot_markers(
            canonical_out_path, eff_shard, ckpt_id, bank_id,
        )
        owned_oneshot = claimed_oneshot if claimed_oneshot is not None else {}
        is_rerun = claimed_oneshot is None
        try:
            inflight = _reserve_explicit_inflight_paths(
                canonical_out_path, eff_shard, ckpt_id, bank_id,
            )
        except BaseException:
            for path in reversed(list(owned_oneshot.values())):
                path.unlink(missing_ok=True)
            raise
        return owned_oneshot, inflight, is_rerun


def _reserve_explicit_inflight_paths(
    canonical_out_path: Path,
    eff_shard: str,
    ckpt_id: str,
    bank_id: str,
) -> dict[str, Path]:
    """Advertise an in-progress explicit --out locked evaluation so default runs cannot overlap it.

    Uses a unique per-run marker name so explicit --out runs never collide with each other or
    unlink reservations owned by another process.
    """
    canonical_out_path = Path(canonical_out_path)
    canonical_out_path.parent.mkdir(parents=True, exist_ok=True)
    token = f"{os.getpid()}_{uuid.uuid4().hex[:8]}"
    created: dict[str, Path] = {}
    try:
        for shard_name in _constituent_shards(eff_shard):
            inflight_path = canonical_out_path.parent / f"{shard_name}_{ckpt_id}_{bank_id}.inflight.{token}"
            with inflight_path.open("x", encoding="utf-8") as fh:
                fh.write("")
            created[shard_name] = inflight_path
    except BaseException:
        for path in reversed(list(created.values())):
            path.unlink(missing_ok=True)
        raise
    return created


def _mark_locked_shards_consumed(
    canonical_out_path: Path,
    shards: tuple[str, ...] | list[str],
    ckpt_id: str,
    bank_id: str,
) -> list[Path]:
    """Write permanent monotonic `.done` markers for consumed held-out shards.

    Kept separate from transient `.lock` / `.inflight.*` reservations so a concurrent default run
    failing and rolling back its `.lock` can never delete a durable completion marker written by
    another run.
    """
    canonical_out_path = Path(canonical_out_path)
    canonical_out_path.parent.mkdir(parents=True, exist_ok=True)
    marked: list[Path] = []
    with _locked_eval_mutex(canonical_out_path.parent, ckpt_id, bank_id):
        for shard_name in shards:
            done_path = _locked_done_path(canonical_out_path, shard_name, ckpt_id, bank_id)
            try:
                with done_path.open("x", encoding="utf-8") as fh:
                    fh.write("")
            except FileExistsError:
                pass
            marked.append(done_path)
    return marked


def _record_locked_shard_locks(canonical_out_path: Path, eff_shard: str, ckpt_id: str, bank_id: str) -> list[Path]:
    """Record durable `.done` markers for constituent shards (used by explicit --out runs)."""
    return _mark_locked_shards_consumed(canonical_out_path, _constituent_shards(eff_shard), ckpt_id, bank_id)


def _reserve_locked_report_paths(out_path: Path, eff_shard: str, ckpt_id: str, bank_id: str) -> list[Path]:
    """Atomically reserve one-shot `.oneshot` claims, transient `.lock` files, and the default report placeholder.

    Rejects immediately if any constituent shard already has a durable `.done` marker, a `.oneshot`
    claim, an active `.lock` or `.inflight.*` reservation, or an existing overlapping `.json` report.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    shards = _constituent_shards(eff_shard)
    with _locked_eval_mutex(out_path.parent, ckpt_id, bank_id):
        for shard_name in shards:
            done_path = _locked_done_path(out_path, shard_name, ckpt_id, bank_id)
            if done_path.exists():
                raise FileExistsError(
                    f"Refusing to repeat locked test evaluation for {eff_shard}; shard {shard_name} was already consumed ({done_path}). Pass an explicit --out path to replace it."
                )
            oneshot_path = _locked_oneshot_path(out_path, shard_name, ckpt_id, bank_id)
            if oneshot_path.exists():
                raise FileExistsError(
                    f"Refusing to repeat locked test evaluation for {eff_shard}; shard {shard_name} already claimed one-shot evaluation ({oneshot_path}). Pass an explicit --out path to replace it."
                )
            if _has_inflight_marker(out_path, shard_name, ckpt_id, bank_id):
                raise FileExistsError(
                    f"Refusing to overlap in-progress locked test evaluation for {eff_shard}; shard {shard_name} is currently running. Pass an explicit --out path to replace it."
                )
        # Fail closed if an older overlapping report already exists without markers.
        for existing_scope in (eff_shard, "all", *shards):
            existing_report = out_path.parent / f"{existing_scope}_{ckpt_id}_{bank_id}.json"
            if existing_report.exists():
                raise FileExistsError(
                    f"Refusing to repeat locked test evaluation for {eff_shard}; existing report {existing_report} covers an overlapping shard. Pass an explicit --out path to replace it."
                )
        targets = [
            *(_locked_oneshot_path(out_path, s, ckpt_id, bank_id) for s in shards),
            *(_locked_lock_path(out_path, s, ckpt_id, bank_id) for s in shards),
            out_path,
        ]
        resolved_out = out_path.resolve()
        placeholder_id: tuple[int, int] | None = None
        created: list[Path] = []
        try:
            for target in targets:
                with target.open("x", encoding="utf-8") as fh:
                    fh.write("")
                    if target == out_path:
                        st = os.fstat(fh.fileno())
                        placeholder_id = (st.st_dev, st.st_ino)
                created.append(target)
            if placeholder_id is None:
                raise OSError(f"Failed to capture placeholder file identity for {out_path}")
            _RESERVED_PLACEHOLDER_IDS[resolved_out] = placeholder_id
        except FileExistsError as exc:
            _RESERVED_PLACEHOLDER_IDS.pop(resolved_out, None)
            for path in reversed(created):
                path.unlink(missing_ok=True)
            raise FileExistsError(
                f"Refusing to overwrite or overlap existing locked test report {out_path}; pass an explicit --out path to replace it."
            ) from exc
        except BaseException:
            _RESERVED_PLACEHOLDER_IDS.pop(resolved_out, None)
            for path in reversed(created):
                path.unlink(missing_ok=True)
            raise
        return created


def _reserve_locked_report_path(path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as fh:
            fh.write("")
    except FileExistsError as exc:
        raise FileExistsError(
            f"Refusing to overwrite existing locked test report {path}; pass an explicit --out path to replace it."
        ) from exc


def _effective_replace_path(path: Path) -> Path:
    """Return the exact `(resolved_parent / name)` directory entry targeted by `os.replace`."""
    expanded = Path(path).expanduser()
    if expanded.name in ("", ".", ".."):
        return expanded.resolve()
    return expanded.parent.resolve() / expanded.name


def _assert_not_in_locked_eval_dir(out_path: Path) -> None:
    """Reserve `_LOCKED_EVAL_DIR` exclusively for canonical locked-eval reports and markers.

    Checks BOTH the fully resolved target AND the actual `os.replace` entry (`parent.resolve() / name`)
    using lexical containment and filesystem identity (`os.path.samefile`) against the deepest
    existing ancestor of `_LOCKED_EVAL_DIR` so case-insensitive aliases (`.LOCAL/...`), symlinks
    pointing into OR out of `_LOCKED_EVAL_DIR`, and bind mounts cannot bypass the guard.
    """
    locked_dir = _LOCKED_EVAL_DIR.resolve()
    anchor = locked_dir
    while not anchor.exists() and anchor.parent != anchor:
        anchor = anchor.parent
    anchor_exists = anchor.exists()
    rem_locked = tuple(p.casefold() for p in locked_dir.parts[len(anchor.parts):]) if anchor_exists else ()
    expanded = Path(out_path).expanduser()
    targets = (_effective_replace_path(expanded), expanded.resolve())
    for target in targets:
        if target == locked_dir or locked_dir in target.parents:
            raise PermissionError(
                f"Refusing to write explicit --out {out_path} inside reserved locked-evaluation directory "
                f"{locked_dir}; choose an output path outside .local/native_train/locked_test_evals"
            )
        if anchor_exists:
            for cand in (target, *target.parents):
                try:
                    is_same = cand.exists() and os.path.samefile(cand, anchor)
                except OSError:
                    is_same = False
                if not is_same:
                    continue
                rem_out = tuple(p.casefold() for p in target.parts[len(cand.parts):])
                if len(rem_out) >= len(rem_locked) and rem_out[:len(rem_locked)] == rem_locked:
                    raise PermissionError(
                        f"Refusing to write explicit --out {out_path} inside reserved locked-evaluation directory "
                        f"{locked_dir}; choose an output path outside .local/native_train/locked_test_evals"
                    )


def _preflight_explicit_out_path(
    out_path: Path,
    *,
    planned_telemetry_paths: Sequence[Path] = (),
) -> None:
    """Validate an explicit --out destination before reserving or consuming any held-out shard."""
    raw = str(out_path)
    if raw.endswith(("/", os.sep)):
        raise IsADirectoryError(f"--out path {out_path} points to a directory")
    expanded = Path(out_path).expanduser()
    _assert_not_in_locked_eval_dir(expanded)
    if expanded.is_symlink():
        raise ValueError(
            f"Refusing to write explicit --out {out_path}: destination is a symlink; pass a direct file path"
        )
    if expanded.exists() and expanded.is_dir():
        raise IsADirectoryError(f"--out path {out_path} is an existing directory")
    replace_target = _effective_replace_path(expanded)
    parent = replace_target.parent
    if parent.exists() and not parent.is_dir():
        raise NotADirectoryError(f"parent of --out path {out_path} is not a directory: {parent}")
    parent.mkdir(parents=True, exist_ok=True)
    probe = parent / f".{replace_target.name}.write_probe.{os.getpid()}_{uuid.uuid4().hex[:8]}"
    try:
        with probe.open("x", encoding="utf-8") as fh:
            fh.write("")
    finally:
        probe.unlink(missing_ok=True)
    for tel_path in planned_telemetry_paths:
        tel_target = _effective_replace_path(tel_path)
        same_parent = False
        if replace_target.parent == tel_target.parent:
            same_parent = True
        else:
            try:
                same_parent = os.path.samefile(replace_target.parent, tel_target.parent)
            except OSError:
                same_parent = False
        if same_parent and replace_target.name.casefold() == tel_target.name.casefold():
            raise ValueError(
                f"Explicit --out path {out_path} collides with planned episode telemetry destination "
                f"{tel_path}; choose a distinct --out path"
            )


def write_report(report, path, *, overwrite=True, expected_placeholder_id: tuple[int, int] | None = None):
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if expected_placeholder_id is not None:
        flags = os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(str(path), flags)
        except FileNotFoundError as exc:
            raise FileExistsError(
                f"Refusing to overwrite {path}: reserved placeholder was removed or replaced by another writer"
            ) from exc
        try:
            st = os.fstat(fd)
            if (st.st_dev, st.st_ino) != expected_placeholder_id or st.st_size != 0:
                raise FileExistsError(
                    f"Refusing to overwrite {path}: reserved placeholder was replaced by another writer"
                )
            data = payload.encode("utf-8")
            view = memoryview(data)
            written = 0
            try:
                while written < len(view):
                    n = os.write(fd, view[written:])
                    if n <= 0:
                        raise OSError(f"short write to {path}")
                    written += n
                os.fsync(fd)
                try:
                    pub_st = os.lstat(str(path))
                except FileNotFoundError as exc:
                    raise FileExistsError(
                        f"Published locked report {path} was removed during write"
                    ) from exc
                if (pub_st.st_dev, pub_st.st_ino) != expected_placeholder_id:
                    raise FileExistsError(
                        f"Published locked report {path} was replaced by another writer during write"
                    )
            except BaseException:
                try:
                    os.ftruncate(fd, 0)
                except OSError:
                    pass
                raise
        finally:
            os.close(fd)
        return
    if overwrite:
        tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}_{uuid.uuid4().hex[:8]}"
        try:
            with tmp_path.open("x", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp_path, path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        return
    try:
        with path.open("x", encoding="utf-8") as fh:
            fh.write(payload)
    except FileExistsError as exc:
        raise FileExistsError(
            f"Refusing to overwrite existing locked test report {path}; pass an explicit --out path to replace it."
        ) from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--shard", choices=("overworld", "caves", "all"), default="all")
    parser.add_argument("--stage", choices=("stage_a", "stage_b", "full"))
    parser.add_argument("--episodes-per-scenario", type=int, default=4)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--max-lanes", type=int, help="Maximum simultaneous validation environments")
    parser.add_argument("--seed", type=int, default=VAL_SEED_MIN)
    parser.add_argument("--worst-k", type=int, default=3)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--lib-path", type=Path)
    parser.add_argument("--real-lua", action="store_true")
    parser.add_argument("--pool-options", type=json.loads, help="JSON object for dst_pool_create_with_config")
    parser.add_argument("--telemetry-dir", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.worst_k < 1:
        raise ValueError("worst_k must be a positive integer")
    if args.episodes_per_scenario < 1:
        raise ValueError("episodes_per_scenario must be a positive integer")
    if args.max_steps is not None and args.max_steps < 1:
        raise ValueError("max_steps must be a positive integer")
    if args.max_lanes is not None and args.max_lanes < 1:
        raise ValueError("max_lanes must be a positive integer")
    telemetry_dir = args.telemetry_dir.expanduser() if args.telemetry_dir is not None else None
    explicit_out_path = args.out.expanduser() if args.out is not None else None
    pool_options = dict(args.pool_options) if args.pool_options else None
    eff_shard = resolve_effective_shard(args.shard, pool_options)
    if args.stage is not None:
        pool_options = dict(pool_options or {})
        pool_options.setdefault("scenario_mix", list(stage_scenarios(eff_shard, args.stage)))
    pinned_ckpt_bytes = None
    pinned_ckpt_id = None
    pinned_bank_id = None
    pinned_bank_tmpdir = None
    eval_pool_options = dict(pool_options) if pool_options else None
    owned_oneshot_files: dict[str, Path] = {}
    reserved_shard_files: dict[str, Path] = {}
    reserved_report_path: Path | None = None
    reserved_report_id: tuple[int, int] | None = None
    try:
        # Whenever locked evaluation is permitted, pin the arena bank bytes BEFORE classifying
        # whether the bank is locked so a symlink retarget or overwrite cannot bypass reservation
        # or cause evaluate_policy to read different geometry across batches.
        is_locked_test = False
        raw_bank = (eval_pool_options or {}).get("arena_bank_path")
        if args.real_lua and (eval_pool_options or {}).get("allow_locked_test_eval") and raw_bank:
            bank_src = Path(raw_bank).expanduser().resolve()
            if not bank_src.is_file():
                raise FileNotFoundError(
                    f"Arena bank {raw_bank} must exist as a readable file before locked-capable evaluation"
                )
            bank_sealed = is_resolved_sealed_path(bank_src)
            pinned_bank_bytes = bank_src.read_bytes()
            pinned_bank_id = hashlib.sha256(pinned_bank_bytes).hexdigest()[:12]
            pinned_bank_tmpdir = tempfile.TemporaryDirectory(prefix="dst_locked_bank_")
            sub = Path(pinned_bank_tmpdir.name) / ("sealed" if bank_sealed else "locked")
            sub.mkdir(parents=True, exist_ok=True)
            pinned_bank_path = sub / bank_src.name
            pinned_bank_path.write_bytes(pinned_bank_bytes)
            eval_pool_options["arena_bank_path"] = str(pinned_bank_path)
            is_locked_test = is_verified_locked_test_bank_bytes(pinned_bank_bytes, resolved_sealed=bank_sealed)
        # Validate scenario/bank compatibility AND eagerly pack every batch BEFORE reserving
        # or consuming any held-out shard.
        preflight_ticks = effective_ticks_per_step(eval_pool_options)
        preflight_opts = (
            dict(eval_pool_options or {}, ticks_per_step=preflight_ticks)
            if (eval_pool_options or args.real_lua)
            else {}
        )
        packed_batches, _max_steps, _width = _prepare_validation_batches(
            args.shard, args.episodes_per_scenario, args.max_steps, args.max_lanes,
            args.seed, args.real_lua, preflight_opts,
            telemetry_dir=telemetry_dir,
            lib_path=args.lib_path,
        )
        planned_telemetry = _planned_telemetry_paths(packed_batches, args.seed, telemetry_dir)
        if explicit_out_path is not None:
            _preflight_explicit_out_path(explicit_out_path, planned_telemetry_paths=planned_telemetry)
        reserve_locked = is_locked_test and explicit_out_path is None
        if is_locked_test:
            # Pin the exact checkpoint bytes before hashing and reserving/recording locks so
            # concurrent writes to best.pt/latest.pt cannot diverge from the reserved identity.
            pinned_ckpt_bytes = args.checkpoint.expanduser().resolve().read_bytes()
            pinned_ckpt_id = hashlib.sha256(pinned_ckpt_bytes).hexdigest()[:12]
        canonical_out_path = _default_eval_out_path(
            args.checkpoint, args.shard, eval_pool_options, args.real_lua,
            ckpt_id=pinned_ckpt_id, bank_id=pinned_bank_id,
        )
        out_path = explicit_out_path or canonical_out_path
        bank_tag = pinned_bank_id or "none"
        locked_test_rerun = False
        attempted_consumed_shards: set[str] = set()
        durably_marked_shards: set[str] = set()

        def mark_consumed(shards: tuple[str, ...] | list[str] | None = None) -> None:
            if not is_locked_test:
                return
            target_shards = tuple(shards) if shards else _constituent_shards(eff_shard)
            attempted_consumed_shards.update(target_shards)
            pending = tuple(s for s in target_shards if s not in durably_marked_shards)
            if not pending:
                return
            for shard_name in pending:
                _mark_locked_shards_consumed(
                    canonical_out_path, (shard_name,), pinned_ckpt_id, bank_tag,
                )
                durably_marked_shards.add(shard_name)

        report_written = False
        try:
            if reserve_locked:
                _reserve_locked_report_paths(
                    canonical_out_path, eff_shard, pinned_ckpt_id, bank_tag,
                )
                owned_oneshot_files = {
                    s: _locked_oneshot_path(canonical_out_path, s, pinned_ckpt_id, bank_tag)
                    for s in _constituent_shards(eff_shard)
                }
                reserved_shard_files = {
                    s: _locked_lock_path(canonical_out_path, s, pinned_ckpt_id, bank_tag)
                    for s in _constituent_shards(eff_shard)
                }
                reserved_report_path = canonical_out_path
                reserved_report_id = _RESERVED_PLACEHOLDER_IDS.pop(canonical_out_path.resolve(), None)
                if reserved_report_id is None:
                    # Fallback only if `_reserve_locked_report_paths` was patched in a test without
                    # calling the real implementation; fail closed if ownership cannot be verified.
                    st = canonical_out_path.stat()
                    if st.st_size != 0:
                        raise FileExistsError(
                            f"Refusing to publish locked report {canonical_out_path}: reserved placeholder is non-empty"
                        )
                    reserved_report_id = (st.st_dev, st.st_ino)
            elif is_locked_test:
                owned_oneshot_files, reserved_shard_files, locked_test_rerun = _claim_explicit_locked_eval(
                    canonical_out_path, eff_shard, pinned_ckpt_id, bank_tag,
                )
            ckpt_source = io.BytesIO(pinned_ckpt_bytes) if pinned_ckpt_bytes is not None else args.checkpoint
            model, state = load_checkpoint(ckpt_source, resolve_device(args.device))
            eval_kwargs = dict(
                shard=args.shard, episodes_per_scenario=args.episodes_per_scenario,
                max_steps=args.max_steps, max_lanes=args.max_lanes, seed=args.seed, lib_path=args.lib_path,
                telemetry_dir=telemetry_dir, checkpoint_step=state.get("steps"),
                worst_k=args.worst_k, label=args.checkpoint.name, real_lua=args.real_lua,
                pool_options=eval_pool_options,
            )
            if (eval_pool_options or {}).get("allow_locked_test_eval"):
                eval_kwargs["_locked_eval_token"] = _LOCKED_EVAL_RESERVATION_TOKEN
            if is_locked_test:
                eval_kwargs["on_consumed"] = mark_consumed
                eval_kwargs["locked_test_rerun"] = locked_test_rerun
            report = evaluate_policy(model, **eval_kwargs)
            if is_locked_test and isinstance(report, dict):
                report = dict(
                    report,
                    locked_test=True,
                    locked_test_rerun=bool(locked_test_rerun),
                    locked_test_one_shot=not bool(locked_test_rerun),
                )
            mark_consumed()
            if reserve_locked:
                if reserved_report_id is None:
                    raise RuntimeError(
                        f"Refusing to publish locked report {out_path}: reserved placeholder identity is unknown"
                    )
                write_report(report, out_path, overwrite=True, expected_placeholder_id=reserved_report_id)
            else:
                if explicit_out_path is not None:
                    _assert_not_in_locked_eval_dir(out_path)
                write_report(report, out_path, overwrite=True)
            report_written = True
        finally:
            # Release transient `.lock` / `.inflight.*` reservations UNLESS a shard was already
            # consumed and its durable `.done` marker failed to write (e.g. ENOSPC/inodes).
            # Release owned `.oneshot` claims ONLY for shards where no evaluation step ran;
            # retain `.oneshot` permanently once held-out evaluation begins.
            # Only unlink an unwritten default `.json` placeholder if it is still the exact
            # empty placeholder file this run created (matching dev/inode); never touch `.done`.
            unmarked_consumed = attempted_consumed_shards - durably_marked_shards
            cleanup_ctx = (
                _locked_eval_mutex(canonical_out_path.parent, pinned_ckpt_id, bank_tag)
                if is_locked_test and pinned_ckpt_id is not None
                else contextlib.nullcontext()
            )
            with cleanup_ctx:
                for shard_name, res_path in reversed(list(reserved_shard_files.items())):
                    if shard_name in unmarked_consumed:
                        continue
                    res_path.unlink(missing_ok=True)
                for shard_name, oneshot_path in reversed(list(owned_oneshot_files.items())):
                    if shard_name in attempted_consumed_shards:
                        continue
                    oneshot_path.unlink(missing_ok=True)
                if reserved_report_path is not None and not report_written:
                    try:
                        cur_st = reserved_report_path.stat()
                        same_placeholder = (
                            reserved_report_id is not None
                            and (cur_st.st_dev, cur_st.st_ino) == reserved_report_id
                            and cur_st.st_size == 0
                        )
                    except OSError:
                        same_placeholder = False
                    if same_placeholder:
                        reserved_report_path.unlink(missing_ok=True)
    finally:
        if pinned_bank_tmpdir is not None:
            pinned_bank_tmpdir.cleanup()
    print(format_behavior_runner_report(report))


if __name__ == "__main__":
    main()
