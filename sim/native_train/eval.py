"""Greedy held-out validation. Privileged diagnostics stay outside policy inference."""

from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from . import IDS, INV_END, MASKS, OBS, PRIV_OBS, SELF_END
from .behavior_runner import VerbCensus, build_report, format_behavior_runner_report
from .env import (SURVIVAL_SCENARIOS, DstNativePool, MultiScenarioPool, PoolConfig, ScenarioSpec,
                  _pack_real_lua_configs, check_guardian_bank, scenario_shard, scenarios_for_shard, stage_scenarios,
                  validate_actions, validate_masks)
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
    mix = opts.get("scenario_mix") if real_lua else None
    if mix and "ancient_guardian" in mix and opts.get("arena_bank_path"):
        if set(mix) != {"ancient_guardian"}:
            raise ValueError("ancient_guardian requires a separate worldgen arena pool")
        check_guardian_bank(Path(opts["arena_bank_path"]), "train" if training else "val")
    weights = None
    if real_lua and (mix or opts.get("shard")):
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
                    real_lua, *, actor_fn=None, cudagraphs: bool = False, census=None, actor_lanes=None):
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
            # PrivGlobal.hostile_hp_frac (priv_obs.rs) is the lone Guardian's HP.
            # Read after inference and before step overwrites the borrowed view
            # with a reset episode. This excludes damage on the final transition.
            priv = pool.priv_obs
            if priv is None or priv.shape != (n, PRIV_OBS):
                raise RuntimeError("Guardian evaluation requires the enabled privileged observation channel")
            for i in guardians:
                if active[i]:
                    hp_frac = float(priv[i, 11])
                    if not 0 <= hp_frac <= 1:
                        raise ValueError("invalid Guardian HP fraction in privileged observations")
                    episodes[i]["guardian_preterminal_depletion"] = 1.0 - hp_frac
        if use_masked_step:
            active_u8 = active.astype(np.uint8)
            next_obs, next_ids, next_masks, rewards, dones = pool.step(actions, active_mask=active_u8)
        else:
            next_obs, next_ids, next_masks, rewards, dones = pool.step(actions)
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
    for ep in episodes:
        ep["charlie_telemetry_available"] = bool(ep["charlie_telemetry_available"])
        if not ep["charlie_telemetry_available"]:
            ep["charlie_hits"] = None
    if telemetry_dir is not None:
        tel_suffix = default_telemetry_suffix()
        for ep, records in zip(episodes, rows):
            dest = Path(telemetry_dir) / f"{ep['scenario']}-{ep['seed']}{tel_suffix}"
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


def evaluate_policy(model, *, shard="all", episodes_per_scenario=4, max_steps=None,
                    seed=VAL_SEED_MIN, lib_path=None, telemetry_dir=None, checkpoint_step=None,
                    worst_k=3, label="validation", real_lua=False, pool_options=None,
                    actor_fn=None, cudagraphs: bool = False, max_lanes=None):
    if max_lanes is not None and (type(max_lanes) is not int or max_lanes < 1):
        raise ValueError("max_lanes must be a positive integer")
    ticks = effective_ticks_per_step(pool_options)
    normalized = dict(pool_options or {}, ticks_per_step=ticks)
    configs = validation_configs(shard, episodes_per_scenario, seed, real_lua,
                                 normalized if pool_options or real_lua else None)
    n = episodes_per_scenario * len(configs)
    horizon = normalized.get("max_episode_steps")
    if max_steps is None:
        # Without an override RealLuaEnv terminates each scenario at its own horizon.
        max_steps = horizon or (None if real_lua else SIM_HORIZON)
    if (episodes_per_scenario < 1 or (max_steps is not None and max_steps < 1)
            or not VAL_SEED_MIN <= seed <= 2 * VAL_SEED_MIN - n):
        raise ValueError("require positive evaluation sizes and validation seeds in [1000000,2000000)")
    eval_workers = normalized.get("num_workers") if real_lua else None
    width = min(max_lanes or n, n)
    episodes, census = [], VerbCensus()
    was_training = model.training
    model.eval()
    try:
        for batch in _validation_batches(configs, width):
            pool_configs = _pack_real_lua_configs(batch, pack_workers=eval_workers) if real_lua else batch
            first = seed + len(episodes)
            seeds = np.arange(first, first + sum(c.num_envs for c in batch), dtype=np.uint64)
            with MultiScenarioPool.from_configs(pool_configs, lib_path) as pool:
                results, _ = _evaluate_batch(
                    model, pool, seeds, max_steps, telemetry_dir, checkpoint_step, normalized, real_lua,
                    actor_fn=actor_fn, cudagraphs=cudagraphs, census=census, actor_lanes=width)
                episodes.extend(results)
                abi = pool.spec.as_tuple()
        standoff = run_standoff_probe(model.actor, lib_path=lib_path)
        return build_report(episodes, census, standoff, spec=abi, worst_k=worst_k, label=label,
                            backend="real_lua" if real_lua else "SimPool")
    finally:
        model.train(was_training)


def write_report(report, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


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
    parser.add_argument("--out", type=Path, default=Path(".local/native_train/validation.json"))
    args = parser.parse_args(argv)
    pool_options = dict(args.pool_options) if args.pool_options else None
    if args.stage is not None:
        pool_options = dict(pool_options or {})
        eff_shard = resolve_effective_shard(args.shard, pool_options)
        pool_options.setdefault("scenario_mix", list(stage_scenarios(eff_shard, args.stage)))
    model, state = load_checkpoint(args.checkpoint, resolve_device(args.device))
    report = evaluate_policy(
        model, shard=args.shard, episodes_per_scenario=args.episodes_per_scenario,
        max_steps=args.max_steps, max_lanes=args.max_lanes, seed=args.seed, lib_path=args.lib_path,
        telemetry_dir=args.telemetry_dir, checkpoint_step=state.get("steps"),
        worst_k=args.worst_k, label=args.checkpoint.name, real_lua=args.real_lua,
        pool_options=pool_options)
    write_report(report, args.out)
    print(format_behavior_runner_report(report))


if __name__ == "__main__":
    main()
