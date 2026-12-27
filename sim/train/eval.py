"""4-Table Behavior Runner evaluator & HTML5 viewer replay exporter for dst-ag-sim.

Evaluates Random, Rust ScriptedBaseline, or PyTorch checkpoints strictly on held-out
disjoint Day 9.74 World 7 queues (stratified across Spiders ON and Spiders OFF at 200ms RTT).
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch

from . import (
    EXPECTED_ENGINE_FINGERPRINT,
    EXPECTED_OBS_SCHEMA_HASH,
    MOVE_ACTIONS,
    OUTCOME_NAMES,
    TEST_SEEDS_SPIDERS_OFF,
    TEST_SEEDS_SPIDERS_ON,
    VAL_SEEDS_SPIDERS_OFF,
    VAL_SEEDS_SPIDERS_ON,
    VERB_ACTIONS,
    VERB_NAMES,
)
from .env import ArenaVecEnv, ReplayRecorder, ScriptedBaselineBatch, SimConfigSpec
from .model import ActorCritic, load_checkpoint


@dataclass
class QueueReport:
    name: str
    episodes: list[dict]
    verb_counts: np.ndarray
    logit_sum: np.ndarray
    logit_min: np.ndarray
    logit_steps: int
    trajectories: Optional[dict[int, tuple[np.ndarray, np.ndarray]]] = None


def _episode_rng(action_seed: int, ep_seed: int, spawn_spiders: bool) -> np.random.Generator:
    """Per-episode deterministic action RNG so batch size never alters stochastic trajectories."""
    return np.random.default_rng(
        np.random.SeedSequence([int(action_seed), int(ep_seed), 1 if spawn_spiders else 0])
    )


def _sample_categorical(
    probs_row: np.ndarray,
    rng: np.random.Generator,
    *,
    ep_seed: Optional[int] = None,
    head: str = "action",
) -> int:
    """Batch-invariant inverse-CDF categorical sampling using a per-episode Generator.
    Raises ValueError on nonfinite, negative, empty, or zero-mass probability rows."""
    p = np.asarray(probs_row, dtype=np.float64)
    if p.ndim != 1 or p.size == 0:
        raise ValueError(f"Invalid {head} probability shape {p.shape} (seed={ep_seed})")
    if not np.all(np.isfinite(p)):
        raise ValueError(f"Non-finite {head} probabilities encountered (seed={ep_seed})")
    if np.any(p < 0.0):
        raise ValueError(f"Negative {head} probability {float(np.min(p))} encountered (seed={ep_seed})")
    total = float(p.sum())
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError(f"Zero-mass {head} probability distribution (sum={total}, seed={ep_seed})")
    cdf = np.cumsum(p) / total
    cdf[-1] = 1.0
    u = float(rng.random())
    idx = int(np.searchsorted(cdf, u, side="right"))
    return min(idx, len(p) - 1)


def _run_queue(
    queue_name: str,
    seeds: Sequence[int],
    spawn_spiders: bool,
    rtt_ms: float,
    agent_kind: str,
    model: Optional[ActorCritic],
    device: torch.device,
    deterministic: bool = True,
    num_threads: int = 8,
    action_seed: int = 12345,
    record_trajectories: bool = False,
    *,
    rtt_jitter_ms: float = 0.0,
    ticks_per_step: int = 3,
    spawn_idle_wakeup: bool = False,
    start_hambat_freshness: float = -1.0,
    start_bluecaps: int = -1,
    diverse_loadouts: bool = False,
    loadout_preset: int = 0,
    lib_path: Optional[Path] = None,
) -> QueueReport:
    n = len(seeds)
    rtt_min = max(0.0, rtt_ms - rtt_jitter_ms) if rtt_jitter_ms > 0.0 else rtt_ms
    rtt_max = (rtt_ms + rtt_jitter_ms) if rtt_jitter_ms > 0.0 else rtt_ms
    cfg = SimConfigSpec(
        randomize=False,
        spawn_spiders=spawn_spiders,
        require_chest_open=True,
        auto_reset=False,
        ticks_per_step=ticks_per_step,
        spawn_idle_wakeup=spawn_idle_wakeup,
        rtt_mean_ms=rtt_ms,
        rtt_jitter_ms=rtt_jitter_ms,
        rtt_min_ms=rtt_min,
        rtt_max_ms=rtt_max,
        start_hambat_freshness=start_hambat_freshness,
        start_bluecaps=start_bluecaps,
        diverse_loadouts=diverse_loadouts,
        loadout_preset=loadout_preset,
    )
    verb_counts = np.zeros((VERB_ACTIONS,), dtype=np.int64)
    logit_sum = np.zeros((VERB_ACTIONS,), dtype=np.float64)
    logit_min = np.full((VERB_ACTIONS,), np.inf, dtype=np.float64)
    logit_steps = 0
    rec_moves: Optional[list[list[int]]] = [[] for _ in range(n)] if record_trajectories else None
    rec_verbs: Optional[list[list[int]]] = [[] for _ in range(n)] if record_trajectories else None

    with ArenaVecEnv(
        num_envs=n,
        num_threads=min(num_threads, n),
        config=cfg,
        with_critic_extra=False,
        lib_path=lib_path,
    ) as env:
        obs, _, mm, vm = env.reset(seeds)
        alive = np.ones((n,), dtype=bool)
        episodes: list[Optional[dict]] = [None] * n

        ep_rngs = [_episode_rng(action_seed, int(sd), spawn_spiders) for sd in seeds]
        baseline = ScriptedBaselineBatch(n, lib_path=lib_path) if agent_kind == "baseline" else None
        h_actor = model.actor.init_hidden(n, device) if (model is not None and deterministic) else None
        h_actors_single = (
            [model.actor.init_hidden(1, device) for _ in range(n)]
            if (model is not None and not deterministic)
            else None
        )

        try:
            eff_tps = max(1, min(6, int(ticks_per_step)))
            max_steps = int(math.ceil(27_000 / eff_tps)) + 50
            for _ in range(max_steps):
                if not np.any(alive):
                    break
                alive_idx = np.nonzero(alive)[0]
                if agent_kind == "random":
                    moves = np.zeros((n,), dtype=np.uint8)
                    verbs = np.zeros((n,), dtype=np.uint8)
                    for i in alive_idx:
                        legal = np.nonzero(vm[i])[0]
                        moves[i] = int(ep_rngs[i].integers(0, MOVE_ACTIONS))
                        verbs[i] = int(ep_rngs[i].choice(legal)) if len(legal) > 0 else 0
                elif agent_kind == "baseline":
                    assert baseline is not None
                    moves, verbs = baseline.act_batch(obs)
                else:
                    assert model is not None
                    obs_t = torch.from_numpy(obs).to(device)
                    mm_t = torch.from_numpy(mm).to(device)
                    vm_t = torch.from_numpy(vm).to(device)
                    if deterministic:
                        m_t, v_t, h_actor, raw_v_logits = model.act_inference(
                            obs_t, mm_t, vm_t, h_actor, deterministic=True
                        )
                        moves = m_t.cpu().numpy().astype(np.uint8)
                        verbs = v_t.cpu().numpy().astype(np.uint8)
                        if len(alive_idx) > 0:
                            lv = raw_v_logits.cpu().numpy()[alive_idx]
                            logit_sum += lv.sum(axis=0, dtype=np.float64)
                            logit_min = np.minimum(logit_min, lv.min(axis=0))
                            logit_steps += len(alive_idx)
                    else:
                        # Execute each alive episode with exact [1, OBS_DIM] inference shape so
                        # floating-point probabilities match single-episode export_policy_replay bit-for-bit.
                        assert h_actors_single is not None
                        moves = np.zeros((n,), dtype=np.uint8)
                        verbs = np.zeros((n,), dtype=np.uint8)
                        for i in alive_idx:
                            mp_i, vp_i, h_next, raw_v_i = model.act_probs(
                                obs_t[i : i + 1], mm_t[i : i + 1], vm_t[i : i + 1], h_actors_single[i]
                            )
                            h_actors_single[i] = h_next
                            moves[i] = _sample_categorical(
                                mp_i.cpu().numpy()[0], ep_rngs[i], ep_seed=int(seeds[i]), head="move"
                            )
                            verbs[i] = _sample_categorical(
                                vp_i.cpu().numpy()[0], ep_rngs[i], ep_seed=int(seeds[i]), head="verb"
                            )
                            lv_i = raw_v_i.cpu().numpy()[0]
                            logit_sum += lv_i.astype(np.float64)
                            logit_min = np.minimum(logit_min, lv_i)
                            logit_steps += 1

                for i in alive_idx:
                    verb_counts[int(verbs[i])] += 1
                    if rec_moves is not None and rec_verbs is not None:
                        rec_moves[int(i)].append(int(moves[i]))
                        rec_verbs[int(i)].append(int(verbs[i]))

                obs, _, _, dones, _, mm, vm, done_stats = env.step(moves, verbs, collect_stats=True)
                if done_stats:
                    for st in done_stats:
                        i = st["env_idx"]
                        if alive[i]:
                            episodes[i] = st
                            alive[i] = False
        finally:
            if baseline is not None:
                baseline.close()

        # Defensive fallback for any unfinished slot
        for i in range(n):
            if episodes[i] is None:
                episodes[i] = env.get_stats(i)

    trajs = (
        {
            int(seeds[i]): (
                np.asarray(rec_moves[i], dtype=np.uint8),
                np.asarray(rec_verbs[i], dtype=np.uint8),
            )
            for i in range(n)
        }
        if (rec_moves is not None and rec_verbs is not None)
        else None
    )
    return QueueReport(
        name=queue_name,
        episodes=[e for e in episodes if e is not None],
        verb_counts=verb_counts,
        logit_sum=logit_sum,
        logit_min=logit_min,
        logit_steps=logit_steps,
        trajectories=trajs,
    )


def summarize_queue(q: QueueReport) -> dict:
    eps = q.episodes
    n = max(1, len(eps))
    wins = sum(1 for e in eps if e["outcome"] == 2)  # ChestOpened
    ag_kills = sum(1 for e in eps if e["ag_hp_end"] <= 0.0 or e["outcome"] in (1, 2))
    p2 = sum(1 for e in eps if e["entered_phase2"])
    deaths = sum(1 for e in eps if e["outcome"] == 3)
    timeouts = sum(1 for e in eps if e["outcome"] == 4)
    verbs_issued = sum(e["verbs_issued"] for e in eps)
    verbs_ok = sum(e["verbs_ok"] for e in eps)
    takeovers = sum(e["takeovers"] for e in eps)

    total_charges = sum(int(e.get("charges_started", 0)) for e in eps)
    total_col_stuns = sum(int(e.get("column_stuns", 0)) for e in eps)

    return {
        "queue": q.name,
        "n": len(eps),
        "win_rate": wins / n,
        "ag_kill_rate": ag_kills / n,
        "phase2_rate": p2 / n,
        "death_rate": deaths / n,
        "timeout_rate": timeouts / n,
        "verbs_issued_total": int(verbs_issued),
        "verbs_accepted_total": int(verbs_ok),
        "action_ok_rate": (verbs_ok / verbs_issued) if verbs_issued > 0 else None,
        "takeover_rate": takeovers / n,
        "mean_return": float(np.mean([e["episode_return"] for e in eps])),
        "mean_ag_dmg": float(np.mean([e["ag_damage"] for e in eps])),
        "max_ag_dmg": float(np.max([e["ag_damage"] for e in eps])),
        "mean_sim_secs": float(np.mean([e["sim_secs"] for e in eps])),
        "mean_charges_started": float(total_charges) / n,
        "mean_col_stuns": float(total_col_stuns) / n,
        "charge_stun_conv": (float(total_col_stuns) / float(total_charges)) if total_charges > 0 else None,
        "mean_leap_stuns": float(np.mean([e["leap_stuns"] for e in eps])),
        "mean_shadow_kills": float(np.mean([e["shadow_kills"] for e in eps])),
        "mean_spider_kills": float(np.mean([e["spider_kills"] for e in eps])),
        "hits_taken": {
            "ag": float(np.mean([e["ag_hits_taken"] for e in eps])),
            "shadow": float(np.mean([e["shadow_hits_taken"] for e in eps])),
            "spider": float(np.mean([e["spider_hits_taken"] for e in eps])),
            "cavein": float(np.mean([e["cavein_hits_taken"] for e in eps])),
            "tentacle": float(np.mean([e["tentacle_hits_taken"] for e in eps])),
            "charlie": float(np.mean([e["charlie_hits"] for e in eps])),
        },
        "resources_left": {
            "hats": float(np.mean([e["hats_left"] for e in eps])),
            "lantern_pct": float(np.mean([e["lantern_pct_end"] for e in eps])),
            "bulbs": float(np.mean([e["bulbs_left"] for e in eps])),
            "torches": float(np.mean([e["torches_left"] for e in eps])),
            "glows": float(np.mean([e["glows_left"] for e in eps])),
            "blues": float(np.mean([e["blues_left"] for e in eps])),
            "grass": float(np.mean([e["grass_left"] for e in eps])),
            "skins": float(np.mean([e["skins_left"] for e in eps])),
        },
    }


def run_behavior_runner(
    label: str,
    agent_kind: str,
    model: Optional[ActorCritic] = None,
    device: torch.device = torch.device("cpu"),
    split: str = "val",
    rtt_ms: float = 200.0,
    deterministic: bool = True,
    max_seeds_per_queue: Optional[int] = None,
    print_tables: bool = True,
    action_seed: int = 12345,
    trajectories_out: Optional[dict[tuple[int, bool], tuple[np.ndarray, np.ndarray]]] = None,
    *,
    rtt_jitter_ms: float = 0.0,
    ticks_per_step: int = 3,
    spawn_idle_wakeup: bool = False,
    start_hambat_freshness: float = -1.0,
    start_bluecaps: int = -1,
    diverse_loadouts: bool = False,
    loadout_preset: int = 0,
    num_threads: int = 8,
    lib_path: Optional[Path] = None,
) -> dict:
    """Run the full 4-table Behavior Runner across both stratified Day 9.74 / Proper-Kit / Ruins-Rush queues."""
    if split == "val":
        s_on, s_off = VAL_SEEDS_SPIDERS_ON, VAL_SEEDS_SPIDERS_OFF
    elif split == "test":
        s_on, s_off = TEST_SEEDS_SPIDERS_ON, TEST_SEEDS_SPIDERS_OFF
    else:
        raise ValueError(f"Unknown split={split!r}; expected 'val' or 'test'")
    if max_seeds_per_queue is not None:
        s_on = s_on[:max_seeds_per_queue]
        s_off = s_off[:max_seeds_per_queue]

    if model is not None:
        model.eval()

    hz_tag = f"{30.0 / max(1, ticks_per_step):.0f}Hz"
    if loadout_preset > 0:
        kit_tag = f"Preset{loadout_preset}"
    elif diverse_loadouts:
        kit_tag = "RuinsRush"
    elif start_hambat_freshness > 0.0 or start_bluecaps >= 0:
        kit_tag = "ProperKit"
    else:
        kit_tag = "Day9.74"
    rtt_tag = f"{rtt_ms:.0f}±{rtt_jitter_ms:.0f}ms" if rtt_jitter_ms > 0.0 else f"{rtt_ms:.0f}ms"
    rec_flag = trajectories_out is not None
    q_on = _run_queue(
        f"{kit_tag} {hz_tag} Sp=ON  @{rtt_tag}",
        s_on,
        True,
        rtt_ms,
        agent_kind,
        model,
        device,
        deterministic=deterministic,
        num_threads=num_threads,
        action_seed=action_seed,
        record_trajectories=rec_flag,
        rtt_jitter_ms=rtt_jitter_ms,
        ticks_per_step=ticks_per_step,
        spawn_idle_wakeup=spawn_idle_wakeup,
        start_hambat_freshness=start_hambat_freshness,
        start_bluecaps=start_bluecaps,
        diverse_loadouts=diverse_loadouts,
        loadout_preset=loadout_preset,
        lib_path=lib_path,
    )
    q_off = _run_queue(
        f"{kit_tag} {hz_tag} Sp=OFF @{rtt_tag}",
        s_off,
        False,
        rtt_ms,
        agent_kind,
        model,
        device,
        deterministic=deterministic,
        num_threads=num_threads,
        action_seed=action_seed,
        record_trajectories=rec_flag,
        rtt_jitter_ms=rtt_jitter_ms,
        ticks_per_step=ticks_per_step,
        spawn_idle_wakeup=spawn_idle_wakeup,
        start_hambat_freshness=start_hambat_freshness,
        start_bluecaps=start_bluecaps,
        diverse_loadouts=diverse_loadouts,
        loadout_preset=loadout_preset,
        lib_path=lib_path,
    )
    if trajectories_out is not None:
        if q_on.trajectories is not None:
            for sd, pair in q_on.trajectories.items():
                trajectories_out[(int(sd), True)] = pair
        if q_off.trajectories is not None:
            for sd, pair in q_off.trajectories.items():
                trajectories_out[(int(sd), False)] = pair

    all_eps = q_on.episodes + q_off.episodes
    total_vcounts = q_on.verb_counts + q_off.verb_counts
    total_lsteps = q_on.logit_steps + q_off.logit_steps
    mean_logits = (
        (q_on.logit_sum + q_off.logit_sum) / max(1, total_lsteps)
        if total_lsteps > 0
        else None
    )
    min_logits = np.minimum(q_on.logit_min, q_off.logit_min) if total_lsteps > 0 else None

    sum_on = summarize_queue(q_on)
    sum_off = summarize_queue(q_off)
    sum_all = summarize_queue(
        QueueReport("OVERALL", all_eps, total_vcounts, q_on.logit_sum + q_off.logit_sum, np.minimum(q_on.logit_min, q_off.logit_min), total_lsteps)
    )

    total_steps = int(total_vcounts.sum())
    verb_census = []
    buried_verbs = []
    for v in range(VERB_ACTIONS):
        pct = 100.0 * float(total_vcounts[v]) / max(1, total_steps)
        ml = float(mean_logits[v]) if mean_logits is not None else None
        mn = float(min_logits[v]) if min_logits is not None else None
        buried = bool(total_vcounts[v] == 0 and ml is not None and ml < -12.0)
        if buried:
            buried_verbs.append(VERB_NAMES[v])
        verb_census.append(
            {
                "verb": VERB_NAMES[v],
                "count": int(total_vcounts[v]),
                "pct": pct,
                "mean_logit": ml,
                "min_logit": mn,
                "buried": buried,
            }
        )

    report = {
        "label": label,
        "split": split,
        "rtt_ms": rtt_ms,
        "rtt_jitter_ms": rtt_jitter_ms,
        "ticks_per_step": int(ticks_per_step),
        "spawn_idle_wakeup": bool(spawn_idle_wakeup),
        "start_hambat_freshness": float(start_hambat_freshness),
        "start_bluecaps": int(start_bluecaps),
        "diverse_loadouts": bool(diverse_loadouts),
        "loadout_preset": int(loadout_preset),
        "deterministic": deterministic,
        "action_seed": int(action_seed),
        "obs_schema_hash": f"{EXPECTED_OBS_SCHEMA_HASH:016x}",
        "engine_fingerprint": f"{EXPECTED_ENGINE_FINGERPRINT:016x}",
        "overall": sum_all,
        "queues": [sum_on, sum_off],
        "verb_census": verb_census,
        "buried_verbs": buried_verbs,
    }

    if print_tables:
        print(f"\n================ Behavior Runner: {label} ({split}, {rtt_ms:.0f}ms RTT) ================")
        print(f"Schema lock: obs={report['obs_schema_hash']} | fp={report['engine_fingerprint']} | action_seed={action_seed}")
        print("\n[Table 1] Execution & Invariant Health")
        ok_rate = sum_all["action_ok_rate"]
        ok_str = (
            f"{ok_rate*100:.1f}% ({sum_all['verbs_accepted_total']}/{sum_all['verbs_issued_total']})"
            if ok_rate is not None
            else "N/A (0 issued)"
        )
        print(
            f"  episodes={sum_all['n']} | action_ok={ok_str} | "
            f"takeover_rate={sum_all['takeover_rate']*100:.2f}% | timeout={sum_all['timeout_rate']*100:.1f}% | "
            f"mean_t={sum_all['mean_sim_secs']:.1f}s | charlie_hits/ep={sum_all['hits_taken']['charlie']:.2f}"
        )
        ht = sum_all["hits_taken"]
        rl = sum_all["resources_left"]
        print("\n[Table 2] Damage Sources & End-of-Episode Supplies")
        print(
            f"  hits_taken/ep: ag={ht['ag']:.2f} shadow={ht['shadow']:.2f} spider={ht['spider']:.2f} "
            f"cavein={ht['cavein']:.2f} tentacle={ht['tentacle']:.2f} charlie={ht['charlie']:.2f}"
        )
        print(
            f"  supplies_left: hats={rl['hats']:.2f} lantern={rl['lantern_pct']*100:.0f}% bulbs={rl['bulbs']:.1f} "
            f"torches={rl['torches']:.2f} glows={rl['glows']:.2f} blues={rl['blues']:.2f} "
            f"grass={rl['grass']:.1f} skins={rl['skins']:.1f}"
        )
        conv = sum_all.get("charge_stun_conv")
        conv_str = f"{conv*100:.1f}%" if conv is not None else "N/A"
        print("\n[Table 3] Milestone Attainment & Verb/Logit Census")
        print(
            f"  ChestOpened={sum_all['win_rate']*100:.1f}% | AgKilled={sum_all['ag_kill_rate']*100:.1f}% | "
            f"Phase2={sum_all['phase2_rate']*100:.1f}% | mean_AG_dmg={sum_all['mean_ag_dmg']:.0f}/10000 "
            f"(max={sum_all['max_ag_dmg']:.0f}) | col_stuns={sum_all['mean_col_stuns']:.1f}/"
            f"{sum_all.get('mean_charges_started', 0.0):.1f} ({conv_str}) | "
            f"leap_stuns={sum_all['mean_leap_stuns']:.1f} | sh_kills={sum_all['mean_shadow_kills']:.1f}"
        )
        top_verbs = sorted(verb_census, key=lambda x: x["count"], reverse=True)
        used_str = ", ".join(
            f"{v['verb']}:{v['pct']:.1f}%"
            + (f"(L={v['mean_logit']:.1f})" if v["mean_logit"] is not None else "")
            for v in top_verbs
            if v["count"] > 0
        )
        zero_verbs = [v["verb"] for v in verb_census if v["count"] == 0]
        print(f"  active_verbs: {used_str}")
        if zero_verbs:
            print(f"  zero_use_verbs: {', '.join(zero_verbs)}")
        if buried_verbs:
            print(f"  WARNING buried verbs (logit < -12): {', '.join(buried_verbs)}")
        print("\n[Table 4] Stratified Per-Queue Scorecard")
        for qs in (sum_on, sum_off, sum_all):
            print(
                f"  {qs['queue']:29s} | n={qs['n']:3d} | Win={qs['win_rate']*100:5.1f}% | "
                f"Kill={qs['ag_kill_rate']*100:5.1f}% | P2={qs['phase2_rate']*100:5.1f}% | "
                f"Dmg={qs['mean_ag_dmg']:6.0f} | Ret={qs['mean_return']:+6.2f} | t={qs['mean_sim_secs']:5.1f}s"
            )
    return report


def export_policy_replay(
    model: Optional[ActorCritic],
    agent_kind: str,
    seed: int,
    spawn_spiders: bool,
    rtt_ms: float,
    out_path: Path | str,
    label: str,
    device: torch.device = torch.device("cpu"),
    deterministic: bool = True,
    action_seed: int = 12345,
    recorded_actions: Optional[tuple[Sequence[int], Sequence[int]]] = None,
    actions_out: Optional[list[tuple[int, int]]] = None,
    *,
    rtt_jitter_ms: float = 0.0,
    ticks_per_step: int = 3,
    spawn_idle_wakeup: bool = False,
    start_hambat_freshness: float = -1.0,
    start_bluecaps: int = -1,
    diverse_loadouts: bool = False,
    loadout_preset: int = 0,
    lib_path: Optional[Path] = None,
) -> dict:
    """Run 1 reproducible episode and write a `sim/viewer/index.html`-compatible replay JSON.
    When `recorded_actions=(moves, verbs)` is provided, replays that exact scored sequence;
    otherwise uses the identical per-episode `[1, OBS_DIM]` inference and action RNG as `_run_queue`."""
    rtt_min = max(0.0, rtt_ms - rtt_jitter_ms) if rtt_jitter_ms > 0.0 else rtt_ms
    rtt_max = (rtt_ms + rtt_jitter_ms) if rtt_jitter_ms > 0.0 else rtt_ms
    cfg = SimConfigSpec(
        randomize=False,
        spawn_spiders=spawn_spiders,
        require_chest_open=True,
        auto_reset=False,
        ticks_per_step=ticks_per_step,
        spawn_idle_wakeup=spawn_idle_wakeup,
        rtt_mean_ms=rtt_ms,
        rtt_jitter_ms=rtt_jitter_ms,
        rtt_min_ms=rtt_min,
        rtt_max_ms=rtt_max,
        start_hambat_freshness=start_hambat_freshness,
        start_bluecaps=start_bluecaps,
        diverse_loadouts=diverse_loadouts,
        loadout_preset=loadout_preset,
    )
    if model is not None:
        model.eval()
    rec_m: Optional[np.ndarray] = None
    rec_v: Optional[np.ndarray] = None
    if recorded_actions is not None:
        raw_m = np.asarray(recorded_actions[0])
        raw_v = np.asarray(recorded_actions[1])
        if raw_m.ndim != 1 or raw_v.ndim != 1:
            raise ValueError(f"recorded_actions must be 1D sequences, got shapes {raw_m.shape} and {raw_v.shape}")
        if len(raw_m) == 0 or len(raw_m) != len(raw_v):
            raise ValueError(f"recorded_actions must be non-empty equal-length sequences, got {len(raw_m)} and {len(raw_v)}")
        if not np.issubdtype(raw_m.dtype, np.integer) or not np.issubdtype(raw_v.dtype, np.integer):
            raise ValueError(f"recorded_actions must contain integers, got dtypes {raw_m.dtype} and {raw_v.dtype}")
        if int(raw_m.min()) < 0 or int(raw_m.max()) >= MOVE_ACTIONS:
            raise ValueError(f"recorded move action out of range 0..{MOVE_ACTIONS - 1}")
        if int(raw_v.min()) < 0 or int(raw_v.max()) >= VERB_ACTIONS:
            raise ValueError(f"recorded verb action out of range 0..{VERB_ACTIONS - 1}")
        rec_m = raw_m.astype(np.uint8, copy=False)
        rec_v = raw_v.astype(np.uint8, copy=False)

    with ArenaVecEnv(num_envs=1, num_threads=1, config=cfg, with_critic_extra=False, lib_path=lib_path) as env:
        obs, _, mm, vm = env.reset([seed])
        baseline = ScriptedBaselineBatch(1, lib_path=lib_path) if (recorded_actions is None and agent_kind == "baseline") else None
        h_actor = model.actor.init_hidden(1, device) if (recorded_actions is None and model is not None) else None
        ep_rng = _episode_rng(action_seed, int(seed), spawn_spiders)

        with ReplayRecorder(env, 0, label) as rec:
            rec.capture(0, 0, "start")
            prev_hp = 150.0
            prev_p2 = False
            final_stats = None
            try:
                eff_tps = max(1, min(6, int(ticks_per_step)))
                max_steps = len(rec_m) if rec_m is not None else (int(math.ceil(27_000 / eff_tps)) + 50)
                for step_i in range(max_steps):
                    if rec_m is not None and rec_v is not None:
                        moves = np.array([int(rec_m[step_i])], dtype=np.uint8)
                        verbs = np.array([int(rec_v[step_i])], dtype=np.uint8)
                    elif agent_kind == "baseline":
                        assert baseline is not None
                        moves, verbs = baseline.act_batch(obs)
                    elif agent_kind == "random":
                        legal = np.nonzero(vm[0])[0]
                        moves = np.array([int(ep_rng.integers(0, MOVE_ACTIONS))], dtype=np.uint8)
                        verbs = np.array([int(ep_rng.choice(legal)) if len(legal) else 0], dtype=np.uint8)
                    else:
                        assert model is not None
                        obs_t = torch.from_numpy(obs).to(device)
                        mm_t = torch.from_numpy(mm).to(device)
                        vm_t = torch.from_numpy(vm).to(device)
                        if deterministic:
                            m_t, v_t, h_actor, _ = model.act_inference(
                                obs_t, mm_t, vm_t, h_actor, deterministic=True
                            )
                            moves = m_t.cpu().numpy().astype(np.uint8)
                            verbs = v_t.cpu().numpy().astype(np.uint8)
                        else:
                            m_probs_t, v_probs_t, h_actor, _ = model.act_probs(
                                obs_t, mm_t, vm_t, h_actor
                            )
                            moves = np.array(
                                [_sample_categorical(m_probs_t.cpu().numpy()[0], ep_rng, ep_seed=int(seed), head="move")],
                                dtype=np.uint8,
                            )
                            verbs = np.array(
                                [_sample_categorical(v_probs_t.cpu().numpy()[0], ep_rng, ep_seed=int(seed), head="verb")],
                                dtype=np.uint8,
                            )

                    if actions_out is not None:
                        actions_out.append((int(moves[0]), int(verbs[0])))

                    obs, _, _, dones, outcomes, mm, vm, done_stats = env.step(moves, verbs, collect_stats=True)
                    hp_now = float(obs[0, 0] * 150.0)
                    p2_now = bool(obs[0, 44] > 0.5)
                    if p2_now and not prev_p2:
                        prev_p2 = True
                        rec.record_event("phase2", "AG <= 6000 HP")
                    if hp_now + 0.5 < prev_hp:
                        rec.record_event("wilson_hit", f"-{prev_hp - hp_now:.1f} HP -> {hp_now:.1f}")
                    prev_hp = hp_now

                    if step_i % 2 == 0 or dones[0]:
                        rec.capture(int(moves[0]), int(verbs[0]), VERB_NAMES[int(verbs[0])])
                    if dones[0]:
                        if rec_m is not None and step_i != len(rec_m) - 1:
                            raise ValueError(
                                f"Recorded trajectory terminated early at step {step_i + 1} of {len(rec_m)} "
                                f"({len(rec_m) - 1 - step_i} unused trailing actions)"
                            )
                        final_stats = done_stats[0] if done_stats else env.get_stats(0)
                        out_name = OUTCOME_NAMES[int(outcomes[0])]
                        rec.record_event("done", out_name)
                        rec.write(out_name, out_path)
                        break
                if final_stats is None:
                    if rec_m is not None:
                        raise ValueError(
                            f"Recorded trajectory of {len(rec_m)} actions did not reach terminal completion"
                        )
                    final_stats = env.get_stats(0)
                    rec.write(OUTCOME_NAMES[final_stats["outcome"]], out_path)
            finally:
                if baseline is not None:
                    baseline.close()
    return final_stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Behavior Runner evaluation for dst-ag-sim")
    parser.add_argument("--agent", required=True, help="'random', 'baseline', or path to checkpoint .pt")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--rtt", type=float, default=200.0)
    parser.add_argument("--rtt-jitter", type=float, default=0.0)
    parser.add_argument("--ticks-per-step", type=int, default=3)
    parser.add_argument("--spawn-idle-wakeup", action="store_true")
    parser.add_argument("--start-hambat-freshness", type=float, default=-1.0)
    parser.add_argument("--start-bluecaps", type=int, default=-1)
    parser.add_argument("--diverse-loadouts", action="store_true")
    parser.add_argument("--loadout-preset", type=int, default=0, choices=[0, 1, 2, 3, 4, 5])
    parser.add_argument("--proper-kit-15hz", action="store_true", help="Preset: 15 Hz, 100±25ms RTT, fresh hambat 1.0, 10 bluecaps, rev 13 idle->taunt wake-up")
    parser.add_argument("--ruins-rush-15hz", action="store_true", help="Preset: rev 14 15 Hz, 75±25ms RTT, diverse Ruins-rush loadouts, rev 13 idle->taunt wake-up")
    parser.add_argument("--allow-fp-mismatch", action="store_true")
    parser.add_argument("--max-seeds", type=int, default=None)
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--action-seed", type=int, default=12345)
    parser.add_argument("--export-replay", type=str, default=None)
    parser.add_argument("--replay-seed", type=int, default=None)
    parser.add_argument("--replay-spiders", type=int, default=1)
    parser.add_argument("--save-json", type=str, default=None)
    args = parser.parse_args()

    if args.proper_kit_15hz:
        args.ticks_per_step = 2
        args.spawn_idle_wakeup = True
        args.start_hambat_freshness = 1.0
        args.start_bluecaps = 10
        if args.rtt == 200.0 and args.rtt_jitter == 0.0:
            args.rtt = 100.0
            args.rtt_jitter = 25.0
    elif args.ruins_rush_15hz:
        args.ticks_per_step = 2
        args.spawn_idle_wakeup = True
        args.diverse_loadouts = True
        if args.rtt == 200.0 and args.rtt_jitter == 0.0:
            args.rtt = 75.0
            args.rtt_jitter = 25.0

    device = torch.device("cpu")
    model = None
    if args.agent in ("random", "baseline"):
        kind = args.agent
        label = args.agent
    else:
        kind = "policy"
        ck_hdr = torch.load(Path(args.agent), map_location="cpu", weights_only=True)
        if ck_hdr.get("kind") == "ag_lua_student":
            from .lua_ag_student import load_ag_lua_student_checkpoint
            model, meta = load_ag_lua_student_checkpoint(
                args.agent,
                device=device,
                load_critic=False,
                allow_engine_fingerprint_mismatch=args.allow_fp_mismatch,
            )
        else:
            model, meta = load_checkpoint(
                args.agent,
                device=device,
                load_critic=False,
                allow_engine_fingerprint_mismatch=args.allow_fp_mismatch,
            )
        label = Path(args.agent).name

    trajectories: Optional[dict[tuple[int, bool], tuple[np.ndarray, np.ndarray]]] = (
        {} if args.export_replay else None
    )
    rep = run_behavior_runner(
        label=label,
        agent_kind=kind,
        model=model,
        device=device,
        split=args.split,
        rtt_ms=args.rtt,
        rtt_jitter_ms=args.rtt_jitter,
        ticks_per_step=args.ticks_per_step,
        spawn_idle_wakeup=args.spawn_idle_wakeup,
        start_hambat_freshness=args.start_hambat_freshness,
        start_bluecaps=args.start_bluecaps,
        diverse_loadouts=args.diverse_loadouts,
        loadout_preset=args.loadout_preset,
        deterministic=not args.stochastic,
        max_seeds_per_queue=args.max_seeds,
        print_tables=True,
        action_seed=args.action_seed,
        trajectories_out=trajectories,
    )
    if args.save_json:
        p = Path(args.save_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    if args.export_replay:
        sp_on = bool(args.replay_spiders)
        if args.replay_seed is not None:
            replay_seed = args.replay_seed
        elif args.split == "test":
            replay_seed = TEST_SEEDS_SPIDERS_ON[0] if sp_on else TEST_SEEDS_SPIDERS_OFF[0]
        else:
            replay_seed = VAL_SEEDS_SPIDERS_ON[0] if sp_on else VAL_SEEDS_SPIDERS_OFF[0]
        scored_traj = trajectories.get((int(replay_seed), sp_on)) if trajectories is not None else None
        st = export_policy_replay(
            model=model,
            agent_kind=kind,
            seed=replay_seed,
            spawn_spiders=sp_on,
            rtt_ms=args.rtt,
            rtt_jitter_ms=args.rtt_jitter,
            ticks_per_step=args.ticks_per_step,
            spawn_idle_wakeup=args.spawn_idle_wakeup,
            start_hambat_freshness=args.start_hambat_freshness,
            start_bluecaps=args.start_bluecaps,
            diverse_loadouts=args.diverse_loadouts,
            loadout_preset=args.loadout_preset,
            out_path=args.export_replay,
            label=f"{label}_seed_{replay_seed}",
            device=device,
            deterministic=not args.stochastic,
            action_seed=args.action_seed,
            recorded_actions=scored_traj,
        )
        print(
            f"Exported replay to {args.export_replay} (seed={replay_seed}, action_seed={args.action_seed}) | "
            f"outcome={OUTCOME_NAMES[st['outcome']]} "
            f"t={st['sim_secs']:.1f}s ag_dmg={st['ag_damage']:.0f} hp={st['wilson_hp_end']:.1f}"
        )


if __name__ == "__main__":
    main()
