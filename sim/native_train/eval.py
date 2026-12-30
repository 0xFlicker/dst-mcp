"""Greedy held-out validation. No access to the locked test split or critic state inputs."""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from . import INV_END, SELF_END
from .behavior_runner import VerbCensus, build_report, format_behavior_runner_report
from .env import (DstNativePool, MultiScenarioPool, PoolConfig, ScenarioSpec,
                  scenarios_for_shard, validate_actions, validate_masks)
from .model import configure_torch_fast, klei_hash, load_checkpoint, make_autocast, resolve_device
from .replay_io import export_episode_telemetry, telemetry_step

VAL_SEED_MIN = 1_000_000
SIM_HORIZON = 900


def episode_outcome(spec: ScenarioSpec, steps: int, terminal_reward: float, horizon=SIM_HORIZON,
                    *, real_lua=False):
    """Classify a done transition before the ABI's automatic reset obscures its outcome."""
    threshold = 2.2 if real_lua else 4
    if terminal_reward <= -threshold:
        return "death"
    if (real_lua or spec.combat) and terminal_reward >= threshold:
        return "victory"
    if real_lua or steps >= horizon:
        return "timeout" if spec.combat else "survived"
    return "unknown"


def validation_configs(shard, episodes, seed, real_lua, options):
    listed = scenarios_for_shard(shard)
    opts = options or {}
    if not real_lua or not (opts.get("scenario_mix") or opts.get("shard")):
        return [PoolConfig(episodes, s, seed, real_lua, options) for s in listed]
    # Give each named scenario its own pool so a random draw cannot be
    # attributed to an unrelated built-in tier. A shard-only pool samples Rust's mix.
    mix = opts.get("scenario_mix")
    selected = opts.get("shard") or ("caves" if shard == "caves" else "overworld")
    base = scenarios_for_shard(selected)[0]
    configs = []
    for name in dict.fromkeys(mix or [f"{selected}_mix"]):
        config = dict(opts, scenario_mix=[name]) if mix else opts
        configs.append(PoolConfig(episodes, replace(base, name=name), seed, True, config))
    return configs


def client_tensors(batch, device):
    obs, ids, masks = batch
    return (torch.from_numpy(obs).to(device), torch.from_numpy(ids.astype(np.int64)).to(device),
            torch.from_numpy(masks).to(device))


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
    obs[:, 45] = waypoint
    obs[:, 49:73] = 1  # illuminated, uncluttered, no web
    angles = (np.arange(9) - 1) * (np.pi / 4)
    velocity = (np.stack((np.cos(angles), np.sin(angles)), axis=1) * 6).astype(np.float32)
    velocity[0] = 0
    best = distances.copy()
    attacked = np.zeros(n, dtype=bool)
    hx = None
    for _ in range(30):
        obs[:, INV_END + 1:INV_END + 3] = relative / 32
        obs[:, INV_END + 3] = np.linalg.norm(relative, axis=1) / 32
        obs[waypoint, 46:49] = obs[waypoint, INV_END + 1:INV_END + 4]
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


@torch.inference_mode()
def _evaluate_batch(model, pool, seeds, max_steps, telemetry_dir, checkpoint_step, horizon, real_lua):
    """One episode per lane. Mask completions out of every subsequent metric."""
    device = next(model.parameters()).device
    bf16 = configure_torch_fast(device)
    batch = pool.reset(seeds=seeds)
    n = len(seeds)
    active = np.ones(n, dtype=bool)
    episodes, rows = [], [[] for _ in range(n)]
    hp, armor, food = _vitals(batch[0])
    specs = pool.scenarios
    if real_lua:
        # Named mixes override the constructor scenario. Use client-visible
        # shard and ForageSurvive task bits from the first observation.
        specs = [replace(spec, shard="caves" if obs[35] else "overworld", combat=not bool(obs[44]))
                 for spec, obs in zip(specs, batch[0])]
    for spec, seed, health in zip(specs, seeds, hp):
        episodes.append(dict(scenario=spec.name, shard=spec.shard, seed=int(seed), steps=0,
                             damage_taken=0., hp_drops=0, armor_lost=0., food_lost=0.,
                             last_visible_hp=float(health), outcome="truncated", won=False,
                             **{"return": 0.}))
    census = VerbCensus()
    hx = critic_hx = None
    for t in itertools.count() if max_steps is None else range(max_steps):
        obs, ids, masks = batch
        validate_masks(masks)
        if not np.isfinite(obs).all():
            raise ValueError("non-finite validation observation")
        with make_autocast(device, bf16):
            out = model(*client_tensors(batch, device), hx=hx, critic_hx=critic_hx,
                        deterministic=True, validate_inputs=False)
        hx, critic_hx = out["next_hx"], out["next_critic_hx"]
        actions = out["actions"].cpu().numpy()
        validate_actions(actions, masks)
        keys = ["verb_logits", "log_prob", "entropy", "value", "verb_probs", "move_probs"]
        metrics = {k: out[k].cpu().numpy() for k in keys}
        if not all(np.isfinite(v).all() for v in metrics.values()):
            raise ValueError("non-finite validation policy output")
        census.observe(actions[active], masks[active, 9:18], metrics["verb_logits"][active])
        next_obs, next_ids, next_masks, rewards, dones = pool.step(actions)
        if not np.isfinite(rewards).all() or not np.isfinite(next_obs).all():
            raise ValueError("non-finite validation transition")
        next_hp, next_armor, next_food = _vitals(next_obs)
        for i in np.flatnonzero(active):
            ep = episodes[i]
            ep["return"] += float(rewards[i])
            ep["steps"] += 1
            if telemetry_dir is not None:
                rows[i].append(telemetry_step(
                    step=t, obs=obs[i], ids=ids[i], masks=masks[i], action=actions[i],
                    reward=rewards[i], cum_reward=ep["return"],
                    **{k: metrics[k][i] for k in keys[1:]},
                ))
            if dones[i]:
                active[i] = False
                ep["outcome"] = episode_outcome(specs[i], t + 1, rewards[i], horizon, real_lua=real_lua)
                ep["won"] = ep["outcome"] in ("survived", "victory")
            else:
                ep["damage_taken"] += max(0., float(hp[i] - next_hp[i]))
                ep["hp_drops"] += int(hp[i] > next_hp[i])
                ep["armor_lost"] += max(0., float(armor[i] - next_armor[i]))
                ep["food_lost"] += max(0., float(food[i] - next_food[i]))
                ep["last_visible_hp"] = float(next_hp[i])
        if not active.any():
            break
        hp, armor, food = next_hp, next_armor, next_food
        batch = (next_obs, next_ids, next_masks)
    if telemetry_dir is not None:
        for ep, records in zip(episodes, rows):
            dest = Path(telemetry_dir) / f"{ep['scenario']}-{ep['seed']}.rl.jsonl"
            ep["telemetry"] = str(export_episode_telemetry(
                dest, records, scenario=ep["scenario"], seed=ep["seed"], checkpoint_step=checkpoint_step))
    return episodes, census


def evaluate_policy(model, *, shard="all", episodes_per_scenario=4, max_steps=None,
                    seed=VAL_SEED_MIN, lib_path=None, telemetry_dir=None, checkpoint_step=None,
                    worst_k=3, label="validation", real_lua=False, pool_options=None):
    configs = validation_configs(shard, episodes_per_scenario, seed, real_lua, pool_options)
    n = episodes_per_scenario * len(configs)
    horizon = (pool_options or {}).get("max_episode_steps")
    if max_steps is None:
        # Without an override RealLuaEnv terminates each scenario at its own horizon.
        max_steps = horizon or (None if real_lua else SIM_HORIZON)
    if (episodes_per_scenario < 1 or (max_steps is not None and max_steps < 1)
            or not VAL_SEED_MIN <= seed <= 2 * VAL_SEED_MIN - n):
        raise ValueError("require positive evaluation sizes and validation seeds in [1000000,2000000)")
    was_training = model.training
    model.eval()
    try:
        with MultiScenarioPool.from_configs(configs, lib_path) as pool:
            episodes, census = _evaluate_batch(
                model, pool, np.arange(seed, seed + n, dtype=np.uint64),
                max_steps, telemetry_dir, checkpoint_step, horizon or SIM_HORIZON, real_lua)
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
    parser.add_argument("--episodes-per-scenario", type=int, default=4)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--seed", type=int, default=VAL_SEED_MIN)
    parser.add_argument("--worst-k", type=int, default=3)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--lib-path", type=Path)
    parser.add_argument("--real-lua", action="store_true")
    parser.add_argument("--pool-options", type=json.loads, help="JSON object for dst_pool_create_with_config")
    parser.add_argument("--telemetry-dir", type=Path)
    parser.add_argument("--out", type=Path, default=Path(".local/native_train/validation.json"))
    args = parser.parse_args(argv)
    model, state = load_checkpoint(args.checkpoint, resolve_device(args.device))
    report = evaluate_policy(
        model, shard=args.shard, episodes_per_scenario=args.episodes_per_scenario,
        max_steps=args.max_steps, seed=args.seed, lib_path=args.lib_path,
        telemetry_dir=args.telemetry_dir, checkpoint_step=state.get("steps"),
        worst_k=args.worst_k, label=args.checkpoint.name, real_lua=args.real_lua,
        pool_options=args.pool_options)
    write_report(report, args.out)
    print(format_behavior_runner_report(report))


if __name__ == "__main__":
    main()
