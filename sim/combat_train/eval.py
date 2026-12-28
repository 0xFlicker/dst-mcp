"""Stratified Val & Locked Test evaluator, 32-case Standoff Probe & replay exporter for `combat_v2`.

Evaluates Random, Rust ScriptedBaseline, or `CombatActorCritic` checkpoints strictly on
disjoint held-out partitions (`val` seeds `[1_000_000..1_999_999]` / `val.bin` and
locked `test` seeds `[2_000_000..2_999_999]` / `test.bin`) across all 6 combat tiers:
`singles`, `groups`, `herds`, `waves`, `ruins`, `escape` (`75` active scenarios; `sid=24` excluded).
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch

from . import (
    ATTACK_SLOT_OFFSET,
    EVAL_TIER_NAMES,
    EXPECTED_ENGINE_FINGERPRINT,
    EXPECTED_OBS_SCHEMA_HASH,
    LOOT_SLOT_OFFSET,
    MIN_PER_SPECIES_WIN_RATE,
    MOVE_ACTIONS,
    SPECIES_NAMES,
    TEST_SEED_MIN,
    TIER_TARGET_AVG_HITS,
    TIER_TARGET_WIN_RATE,
    UTILITY_VERBS,
    V_CRAFT_ARMOR,
    V_CRAFT_TORCH,
    V_CRAFT_WEAPON,
    V_EQUIP_BEST_BODY_ARMOR,
    V_EQUIP_BEST_HEAD_ARMOR,
    V_EQUIP_BEST_WEAPON,
    V_EQUIP_SPEED_ITEM,
    VAL_SEED_MIN,
    VERB_ACTIONS,
    VERB_NAMES,
    WILSON_BASE_RUN_SPEED,
)
from .dataset import CombatFrameObsTracker
from .env import CombatSimConfig, CombatVecEnv, get_scenario_names, get_shard_scenario_ids
from .model import (
    CUDAGraphInferenceRunner,
    CombatActorCritic,
    configure_torch_fast,
    load_checkpoint,
    make_autocast,
)


# Scenario IDs excluded from combat training & eval (`24 = s1_monkey_normal`)
EXCLUDED_SCENARIO_IDS: frozenset[int] = frozenset({24})

# Exact canonical scenario IDs per evaluation tier (`combat_v2`, `rev 14`: 86 active scenarios across 0..86)
TIER_SCENARIO_IDS: dict[str, tuple[int, ...]] = {
    "singles": tuple(i for i in range(0, 40) if i not in EXCLUDED_SCENARIO_IDS) + (76, 77, 84),
    "groups": (
        40, 41, 42, 45, 46, 47, 48, 49, 50, 51, 53, 54, 55, 56, 57, 58,
        68, 69, 70, 71, 72, 73, 74, 78, 80, 81, 82, 85, 86,
    ),
    "herds": (43, 44, 52, 79),
    "waves": (60, 61, 62, 63, 64, 75),
    "ruins": (42, 50, 53, 54, 55, 65, 66, 74),
    "escape": (59, 67, 83),
}

# Explicit mapping for extra single-species scenarios beyond `0..39` -> `species_id`
EXTRA_SINGLE_SCENARIO_SPECIES_ID: dict[int, int] = {
    76: 40,  # s1_lightninggoat -> lightninggoat
    77: 41,  # s1_lightninggoat_charged -> lightninggoat_charged
    84: 42,  # s1_marotter -> otter
}


def get_tier_scenario_ids(
    tier: str,
    shard: str = "all",
    lib_path: Optional[Path | str] = None,
) -> tuple[int, ...]:
    """Return canonical scenario IDs for `(tier, shard)` synced with Rust C-ABI shard lists."""
    base = TIER_SCENARIO_IDS.get(tier, ())
    if str(shard or "all").strip().lower() in ("all", ""):
        return base
    allowed = set(get_shard_scenario_ids(shard, lib_path=lib_path))
    return tuple(sid for sid in base if sid in allowed)


@dataclass
class TierEvalResult:
    tier: str
    episodes: list[dict[str, Any]]
    verb_counts: np.ndarray              # int64   [40]
    verb_legal_counts: np.ndarray        # int64   [40]
    logit_sum: np.ndarray                # float64 [40]
    logit_min: np.ndarray                # float64 [40]
    logit_gap_sum: np.ndarray            # float64 [40]
    logit_steps: int
    failing_seeds: list[dict[str, Any]] = field(default_factory=list)


def get_tier_seeds(split: str, tier: str, seeds_per_tier: int) -> list[int]:
    """Deterministic disjoint seed allocation per `(split, tier)`."""
    if split == "val":
        base = VAL_SEED_MIN
    elif split == "test":
        base = TEST_SEED_MIN
    else:
        raise ValueError(f"split must be 'val' or 'test', got {split!r}")
    if tier not in EVAL_TIER_NAMES:
        raise ValueError(f"Unknown tier={tier!r}; expected one of {EVAL_TIER_NAMES}")
    tier_idx = EVAL_TIER_NAMES.index(tier)
    start = base + tier_idx * 100_000
    return list(range(start, start + int(seeds_per_tier)))


def _episode_rng(action_seed: int, ep_seed: int, tier_idx: int) -> np.random.Generator:
    return np.random.default_rng(
        np.random.SeedSequence([int(action_seed), int(ep_seed), int(tier_idx)])
    )


def _sample_categorical(probs_row: np.ndarray, rng: np.random.Generator) -> int:
    p = np.asarray(probs_row, dtype=np.float64)
    total = float(p.sum())
    if not np.isfinite(total) or total <= 0.0:
        return 0
    cdf = np.cumsum(p) / total
    cdf[-1] = 1.0
    idx = int(np.searchsorted(cdf, float(rng.random()), side="right"))
    return min(idx, len(p) - 1)


def _tier_sim_config(
    tier: str,
    split: str,
    rtt_ms: float,
    rtt_jitter_ms: float = 40.0,
    scenario_id: Optional[int] = None,
    ticks_per_step: int = 3,
    tier_sids: Optional[Sequence[int]] = None,
) -> CombatSimConfig:
    stage = 1 if tier == "singles" else (2 if tier in ("groups", "herds", "escape") else 3)
    eff_sids = tuple(tier_sids) if tier_sids is not None else TIER_SCENARIO_IDS.get(tier, ())
    weights = (
        {str(sid): 1.0 for sid in eff_sids}
        if (scenario_id is None and eff_sids)
        else None
    )
    jit = max(0.0, float(rtt_jitter_ms))
    return CombatSimConfig(
        stage=stage,
        split=split,
        auto_reset=False,
        randomize=False,
        rtt_mean_ms=rtt_ms,
        rtt_jitter_ms=jit,
        rtt_min_ms=max(0.0, rtt_ms - jit),
        rtt_max_ms=rtt_ms + jit,
        ticks_per_step=int(ticks_per_step),
        scenario_id=scenario_id,
        scenario_filter=None if (scenario_id is not None or weights is not None) else tier,
        scenario_weights=weights,
    )


def _default_max_steps_for_ticks(ticks_per_step: int) -> int:
    # 270s wall-clock ceiling (covers all scenarios up to 260s gauntlets at 10 Hz / 15 Hz / 30 Hz!)
    return max(2700, int(math.ceil(270.0 * 30.0 / max(1, int(ticks_per_step)))))


def _run_tier_env(
    tier: str,
    seeds: Sequence[int],
    *,
    env_factory: Callable[[CombatSimConfig, int], Any],
    split: str,
    rtt_ms: float,
    rtt_jitter_ms: float = 40.0,
    ticks_per_step: int = 3,
    agent_kind: str,
    model: Optional[CombatActorCritic],
    device: torch.device,
    deterministic: bool = True,
    action_seed: int = 12345,
    max_steps: Optional[int] = None,
    use_bf16: bool = False,
    balanced: bool = False,
    shard: str = "all",
    lib_path: Optional[Path | str] = None,
) -> TierEvalResult:
    tier_idx = EVAL_TIER_NAMES.index(tier)
    sids = get_tier_scenario_ids(tier, shard=shard, lib_path=lib_path)
    eff_max_steps = int(max_steps) if max_steps is not None else _default_max_steps_for_ticks(ticks_per_step)

    # Build balanced scenario chunks: every scenario in `sids` gets exact equal count!
    chunks: list[tuple[Optional[int], list[int]]] = []
    if balanced and sids and len(seeds) >= len(sids):
        k_per = max(1, len(seeds) // len(sids))
        for si, sid in enumerate(sids):
            chunk_seeds = list(seeds[si * k_per : (si + 1) * k_per])
            chunks.append((sid, chunk_seeds))
        batch_n = k_per
    else:
        chunks.append((None, list(seeds)))
        batch_n = len(seeds)

    verb_counts = np.zeros((VERB_ACTIONS,), dtype=np.int64)
    verb_legal_counts = np.zeros((VERB_ACTIONS,), dtype=np.int64)
    logit_sum = np.zeros((VERB_ACTIONS,), dtype=np.float64)
    logit_min = np.full((VERB_ACTIONS,), np.inf, dtype=np.float64)
    logit_gap_sum = np.zeros((VERB_ACTIONS,), dtype=np.float64)
    logit_steps = 0

    all_episodes: list[dict[str, Any]] = []
    failing_seeds: list[dict[str, Any]] = []

    init_cfg = _tier_sim_config(
        tier,
        split,
        rtt_ms,
        rtt_jitter_ms=rtt_jitter_ms,
        scenario_id=chunks[0][0],
        ticks_per_step=ticks_per_step,
        tier_sids=sids,
    )
    with env_factory(init_cfg, batch_n) as env:
        cuda_runner = (
            CUDAGraphInferenceRunner(model, batch_size=batch_n, deterministic=True, use_bf16=use_bf16)
            if (model is not None and device.type == "cuda" and deterministic)
            else None
        )

        for sid, chunk_seeds in chunks:
            n = len(chunk_seeds)
            if sid is not None and hasattr(env, "set_config"):
                env.set_config(
                    _tier_sim_config(
                        tier, split, rtt_ms, rtt_jitter_ms=rtt_jitter_ms, scenario_id=sid, ticks_per_step=ticks_per_step
                    )
                )
            obs, mm, vm = env.reset(chunk_seeds)
            alive = np.ones((n,), dtype=bool)
            episodes: list[Optional[dict[str, Any]]] = [None] * n
            ep_rngs = [_episode_rng(action_seed, int(sd), tier_idx) for sd in chunk_seeds]
            hidden = model.init_hidden(n, device) if model is not None else None

            for _ in range(eff_max_steps):
                if not np.any(alive):
                    break
                alive_idx = np.nonzero(alive)[0]
                verb_legal_counts += (vm[alive_idx] > 0).sum(axis=0, dtype=np.int64)

                if agent_kind == "random":
                    moves = np.zeros((n,), dtype=np.uint8)
                    verbs = np.zeros((n,), dtype=np.uint8)
                    for i in alive_idx:
                        legal_m = np.nonzero(mm[i])[0]
                        legal_v = np.nonzero(vm[i])[0]
                        moves[i] = int(ep_rngs[i].choice(legal_m)) if len(legal_m) else 0
                        verbs[i] = int(ep_rngs[i].choice(legal_v)) if len(legal_v) else 0
                elif agent_kind == "baseline":
                    moves, verbs = env.baseline_act()
                else:
                    assert model is not None
                    obs_t = torch.from_numpy(obs).to(device, non_blocking=True)
                    mm_t = torch.from_numpy(mm).to(device, non_blocking=True)
                    vm_t = torch.from_numpy(vm).to(device, non_blocking=True)
                    if cuda_runner is not None:
                        m_t, v_t, hidden, raw_v_logits, _ = cuda_runner.step(obs_t, mm_t, vm_t, hidden)
                        moves = m_t.cpu().numpy().astype(np.uint8)
                        verbs = v_t.cpu().numpy().astype(np.uint8)
                    else:
                        with make_autocast(device, use_bf16):
                            if deterministic:
                                m_t, v_t, hidden, raw_v_logits, _ = model.act_inference(
                                    obs_t, mm_t, vm_t, hidden, deterministic=True
                                )
                                moves = m_t.cpu().numpy().astype(np.uint8)
                                verbs = v_t.cpu().numpy().astype(np.uint8)
                            else:
                                mp_t, vp_t, hidden, raw_v_logits, _ = model.act_probs(
                                    obs_t, mm_t, vm_t, hidden
                                )
                                mp_np = mp_t.cpu().numpy()
                                vp_np = vp_t.cpu().numpy()
                                moves = np.zeros((n,), dtype=np.uint8)
                                verbs = np.zeros((n,), dtype=np.uint8)
                                for i in alive_idx:
                                    moves[i] = _sample_categorical(mp_np[i], ep_rngs[i])
                                    verbs[i] = _sample_categorical(vp_np[i], ep_rngs[i])

                    lv = raw_v_logits.float().cpu().numpy()[alive_idx]
                    vm_alive = vm[alive_idx] > 0
                    masked_lv = np.where(vm_alive, lv, -1e9)
                    top_legal = masked_lv.max(axis=1, keepdims=True)
                    gaps = lv - top_legal
                    logit_sum += lv.sum(axis=0, dtype=np.float64)
                    logit_min = np.minimum(logit_min, lv.min(axis=0))
                    logit_gap_sum += np.where(vm_alive, gaps, 0.0).sum(axis=0, dtype=np.float64)
                    logit_steps += len(alive_idx)

                for i in alive_idx:
                    verb_counts[int(verbs[i])] += 1

                obs, mm, vm, _, dones, infos = env.step(moves, verbs, collect_infos=True)
                for info in infos:
                    i = int(info.get("env_idx", 0))
                    if alive[i]:
                        rec = dict(info)
                        rec["seed"] = int(chunk_seeds[i])
                        rec["tier"] = tier
                        episodes[i] = rec
                        alive[i] = False
                        succeeded = bool(rec.get("won")) or bool(rec.get("escaped"))
                        if not succeeded:
                            failing_seeds.append(
                                {
                                    "tier": tier,
                                    "seed": int(chunk_seeds[i]),
                                    "scenario_id": int(rec.get("scenario_id", sid or 0)),
                                    "arena_id": int(rec.get("arena_id", 0)),
                                    "died": bool(rec.get("died", False)),
                                    "timed_out": bool(rec.get("timed_out", False)),
                                    "hits_taken": int(rec.get("hits_taken", 0)),
                                    "hp_end": float(rec.get("hp_end", 0.0)),
                                }
                            )

            for i in range(n):
                if episodes[i] is None:
                    episodes[i] = {
                        "env_idx": i,
                        "seed": int(chunk_seeds[i]),
                        "tier": tier,
                        "won": False,
                        "died": False,
                        "escaped": False,
                        "timed_out": True,
                        "hits_taken": 0,
                        "hits_landed": 0,
                        "kills": 0,
                        "mobs_remaining": 1,
                        "hp_end": 150.0,
                        "dmg_taken": 0.0,
                        "armor_lost": 0.0,
                        "steps": eff_max_steps,
                        "scenario_id": int(sid or 0),
                        "arena_id": 0,
                        "illegal_action_attempts": 0,
                        "flags": 0,
                    }
                    failing_seeds.append(
                        {
                            "tier": tier,
                            "seed": int(chunk_seeds[i]),
                            "scenario_id": int(sid or 0),
                            "arena_id": 0,
                            "died": False,
                            "timed_out": True,
                            "hits_taken": 0,
                            "hp_end": 150.0,
                        }
                    )
            all_episodes.extend(e for e in episodes if e is not None)

    return TierEvalResult(
        tier=tier,
        episodes=all_episodes,
        verb_counts=verb_counts,
        verb_legal_counts=verb_legal_counts,
        logit_sum=logit_sum,
        logit_min=logit_min,
        logit_gap_sum=logit_gap_sum,
        logit_steps=logit_steps,
        failing_seeds=failing_seeds,
    )


def summarize_tier_episodes(
    tier: str,
    episodes: Sequence[dict[str, Any]],
    *,
    ticks_per_step: int = 3,
) -> dict[str, Any]:
    n = max(1, len(episodes))
    step_secs = float(ticks_per_step) / 30.0
    wins = sum(1 for e in episodes if e.get("won") or e.get("escaped"))
    deaths = sum(1 for e in episodes if e.get("died"))
    escapes = sum(1 for e in episodes if e.get("escaped"))
    timeouts = sum(1 for e in episodes if e.get("timed_out"))
    illegal_total = sum(int(e.get("illegal_action_attempts", 0)) for e in episodes)
    total_steps = sum(int(e.get("steps", 0)) for e in episodes)
    takeovers = sum(int(e.get("takeovers", 0)) for e in episodes)

    win_rate = wins / n
    avg_hits = float(np.mean([float(e.get("hits_taken", 0)) for e in episodes])) if episodes else 0.0
    target_win = TIER_TARGET_WIN_RATE.get(tier, 0.85)
    target_hits = TIER_TARGET_AVG_HITS.get(tier, 2.0)

    return {
        "tier": tier,
        "n": len(episodes),
        "win_rate": win_rate,
        "target_win_rate": target_win,
        "win_pass": win_rate >= target_win,
        "death_rate": deaths / n,
        "escape_rate": escapes / n,
        "timeout_rate": timeouts / n,
        "avg_hits_taken": avg_hits,
        "target_avg_hits": target_hits,
        "hits_pass": avg_hits <= target_hits,
        "avg_hits_landed": float(np.mean([float(e.get("hits_landed", 0)) for e in episodes])) if episodes else 0.0,
        "avg_kills": float(np.mean([float(e.get("kills", 0)) for e in episodes])) if episodes else 0.0,
        "avg_hp_end": float(np.mean([float(e.get("hp_end", 0.0)) for e in episodes])) if episodes else 0.0,
        "avg_dmg_taken": float(np.mean([float(e.get("dmg_taken", 0.0)) for e in episodes])) if episodes else 0.0,
        "avg_armor_lost": float(np.mean([float(e.get("armor_lost", 0.0)) for e in episodes])) if episodes else 0.0,
        "avg_sim_secs": float(np.mean([float(e.get("steps", 0)) * step_secs for e in episodes])) if episodes else 0.0,
        "illegal_action_attempts": int(illegal_total),
        "action_ok_rate": (
            max(0.0, 1.0 - illegal_total / max(1, total_steps)) if total_steps > 0 else 1.0
        ),
        "takeover_rate": takeovers / n,
        "total_steps": int(total_steps),
    }


def summarize_by_key(episodes: Sequence[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for e in episodes:
        raw_val = e.get(key)
        if key == "species_id":
            if raw_val is None:
                continue
            if int(e.get("scenario_id", -1)) == 39:
                label = "s1_engage_target_bystanders"
            elif isinstance(raw_val, int) and 0 <= raw_val < len(SPECIES_NAMES):
                label = SPECIES_NAMES[raw_val]
            else:
                label = str(raw_val)
        else:
            label = str(raw_val if raw_val is not None else "unknown")
        groups.setdefault(label, []).append(e)
    out: dict[str, dict[str, Any]] = {}
    for label, eps in sorted(groups.items()):
        n = max(1, len(eps))
        wins = sum(1 for e in eps if e.get("won") or e.get("escaped"))
        out[label] = {
            "n": len(eps),
            "win_rate": wins / n,
            "avg_hits_taken": float(np.mean([float(e.get("hits_taken", 0)) for e in eps])),
            "avg_dmg_taken": float(np.mean([float(e.get("dmg_taken", 0.0)) for e in eps])),
            "avg_armor_lost": float(np.mean([float(e.get("armor_lost", 0.0)) for e in eps])),
            "avg_hp_end": float(np.mean([float(e.get("hp_end", 0.0)) for e in eps])),
            "pass_min_bar": (wins / n) >= MIN_PER_SPECIES_WIN_RATE,
        }
    return out


def build_verb_census(
    verb_counts: np.ndarray,
    verb_legal_counts: np.ndarray,
    logit_sum: np.ndarray,
    logit_min: np.ndarray,
    logit_gap_sum: np.ndarray,
    logit_steps: int,
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Build verb usage + buried/spammed diagnostics across all 40 verbs."""
    total_steps = int(verb_counts.sum())
    non_none_steps = int(verb_counts[1:].sum())
    census: list[dict[str, Any]] = []
    buried: list[str] = []
    spammed: list[str] = []

    for v in range(VERB_ACTIONS):
        cnt = int(verb_counts[v])
        leg = int(verb_legal_counts[v])
        pct = 100.0 * cnt / max(1, total_steps)
        use_when_legal_pct = 100.0 * cnt / max(1, leg) if leg > 0 else 0.0
        mean_l = float(logit_sum[v] / logit_steps) if logit_steps > 0 else None
        min_l = float(logit_min[v]) if (logit_steps > 0 and np.isfinite(logit_min[v])) else None
        mean_gap = float(logit_gap_sum[v] / leg) if (logit_steps > 0 and leg > 0) else None

        is_buried = bool(
            (1 <= v < UTILITY_VERBS or v == ATTACK_SLOT_OFFSET or v == LOOT_SLOT_OFFSET)
            and leg >= 20
            and cnt == 0
            and (
                (mean_l is not None and mean_l < -12.0)
                or (mean_gap is not None and mean_gap < -6.0)
            )
        )
        # Utility verbs (`1..19`) taking >35% of all non-NONE steps indicate spam/thrashing
        is_spammed = bool(
            1 <= v < UTILITY_VERBS
            and non_none_steps >= 50
            and (cnt / max(1, non_none_steps)) > 0.35
        )
        if is_buried:
            buried.append(VERB_NAMES[v])
        if is_spammed:
            spammed.append(VERB_NAMES[v])
        census.append(
            {
                "verb_id": v,
                "verb": VERB_NAMES[v],
                "count": cnt,
                "legal_steps": leg,
                "pct": round(pct, 3),
                "use_when_legal_pct": round(use_when_legal_pct, 3),
                "mean_logit": round(mean_l, 3) if mean_l is not None else None,
                "min_logit": round(min_l, 3) if min_l is not None else None,
                "mean_legal_gap": round(mean_gap, 3) if mean_gap is not None else None,
                "buried": is_buried,
                "spammed": is_spammed,
            }
        )
    return census, buried, spammed


def export_failing_replays(
    failing_seeds: Sequence[dict[str, Any]],
    *,
    out_dir: Path | str,
    split: str,
    rtt_ms: float,
    rtt_jitter_ms: float = 40.0,
    ticks_per_step: int = 3,
    agent_kind: str,
    model: Optional[CombatActorCritic],
    device: torch.device,
    max_replays: int = 8,
    deterministic: bool = True,
    lib_path: Optional[Path | str] = None,
) -> list[str]:
    """Re-run up to `max_replays` failing seeds and write JSON replays for `sim/combat_viewer/index.html`."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    exported: list[str] = []

    for item in list(failing_seeds)[:max_replays]:
        tier = str(item["tier"])
        sd = int(item["seed"])
        sid = item.get("scenario_id")
        cfg = _tier_sim_config(
            tier,
            split,
            rtt_ms,
            rtt_jitter_ms=rtt_jitter_ms,
            scenario_id=(int(sid) if sid is not None else None),
            ticks_per_step=ticks_per_step,
        )
        cfg.record_replay = True
        replay_path = out_p / f"fail_{split}_{tier}_seed_{sd}.json"
        try:
            with CombatVecEnv(num_envs=1, num_threads=1, config=cfg, lib_path=lib_path) as env:
                obs, mm, vm = env.reset([sd])
                hidden = model.init_hidden(1, device) if model is not None else None
                loop_cap = (
                    int(cfg.max_steps)
                    if (cfg.max_steps and cfg.max_steps > 0)
                    else _default_max_steps_for_ticks(ticks_per_step)
                ) + 10
                for _ in range(loop_cap):
                    if agent_kind == "random":
                        legal_m = np.nonzero(mm[0])[0]
                        legal_v = np.nonzero(vm[0])[0]
                        moves = np.array([int(legal_m[0]) if len(legal_m) else 0], dtype=np.uint8)
                        verbs = np.array([int(legal_v[0]) if len(legal_v) else 0], dtype=np.uint8)
                    elif agent_kind == "baseline":
                        moves, verbs = env.baseline_act()
                    else:
                        assert model is not None
                        obs_t = torch.from_numpy(obs).to(device)
                        mm_t = torch.from_numpy(mm).to(device)
                        vm_t = torch.from_numpy(vm).to(device)
                        m_t, v_t, hidden, _, _ = model.act_inference(
                            obs_t, mm_t, vm_t, hidden, deterministic=deterministic
                        )
                        moves = m_t.cpu().numpy().astype(np.uint8)
                        verbs = v_t.cpu().numpy().astype(np.uint8)
                    obs, mm, vm, _, dones, _ = env.step(moves, verbs, collect_infos=True)
                    if dones[0]:
                        break
                env.export_replay_json(0, replay_path)
                exported.append(str(replay_path))
        except NotImplementedError:
            # Write structured fallback failing-seed metadata JSON if DLL export symbol absent
            replay_path.write_text(json.dumps({"metadata": item, "frames": []}, indent=2), encoding="utf-8")
            exported.append(str(replay_path))
    return exported


def evaluate_policy(
    label: str,
    agent_kind: str = "policy",
    model: Optional[CombatActorCritic] = None,
    *,
    device: torch.device | str = "cpu",
    split: str = "val",
    tiers: Sequence[str] = EVAL_TIER_NAMES,
    seeds_per_tier: int = 32,
    rtt_ms: float = 200.0,
    rtt_jitter_ms: float = 40.0,
    ticks_per_step: int = 3,
    deterministic: bool = True,
    action_seed: int = 12345,
    num_threads: int = 8,
    lib_path: Optional[Path | str] = None,
    env_factory: Optional[Callable[[CombatSimConfig, int], Any]] = None,
    replay_out_dir: Optional[Path | str] = None,
    max_failing_replays: int = 8,
    balanced: Optional[bool] = None,
    shard: str = "all",
) -> dict[str, Any]:
    """Run stratified evaluation across all requested tiers and build complete structured report.

    When `balanced=True` (default for real Rust DLL runs), evaluates exact equal counts across
    every scenario ID in `get_tier_scenario_ids(tier, shard)`.
    """
    dev = torch.device(device)
    use_bf16 = configure_torch_fast(dev)
    if model is not None:
        if next(model.parameters()).device != dev:
            model = model.to(dev)
        model.eval()
    use_balanced = (env_factory is None) if balanced is None else bool(balanced)

    if env_factory is None:
        def _default_factory(cfg: CombatSimConfig, n: int) -> CombatVecEnv:
            return CombatVecEnv(
                num_envs=n,
                num_threads=min(num_threads, n),
                config=cfg,
                lib_path=lib_path,
            )
        factory = _default_factory
    else:
        factory = env_factory

    tier_results: list[TierEvalResult] = []
    for tier in tiers:
        if str(shard or "all").strip().lower() not in ("all", "") and not get_tier_scenario_ids(tier, shard=shard, lib_path=lib_path):
            continue
        seeds = get_tier_seeds(split, tier, seeds_per_tier)
        res = _run_tier_env(
            tier,
            seeds,
            env_factory=factory,
            split=split,
            rtt_ms=rtt_ms,
            rtt_jitter_ms=rtt_jitter_ms,
            ticks_per_step=ticks_per_step,
            agent_kind=agent_kind,
            model=model,
            device=dev,
            deterministic=deterministic,
            action_seed=action_seed,
            use_bf16=use_bf16,
            balanced=use_balanced,
            shard=shard,
            lib_path=lib_path,
        )
        tier_results.append(res)

    all_episodes = [ep for r in tier_results for ep in r.episodes]
    scenario_name_map: dict[int, str] = {}
    if env_factory is None:
        try:
            scenario_name_map = get_scenario_names(lib_path=lib_path)
        except Exception:
            scenario_name_map = {}
    for ep in all_episodes:
        sid = int(ep.get("scenario_id", -1))
        if sid in scenario_name_map and "scenario_name" not in ep:
            ep["scenario_name"] = scenario_name_map[sid]
        if "species_id" not in ep:
            if 0 <= sid < 40:
                ep["species_id"] = sid
            elif sid in EXTRA_SINGLE_SCENARIO_SPECIES_ID:
                ep["species_id"] = EXTRA_SINGLE_SCENARIO_SPECIES_ID[sid]
    all_failures = [f for r in tier_results for f in r.failing_seeds]
    total_vcounts = sum((r.verb_counts for r in tier_results), np.zeros((VERB_ACTIONS,), dtype=np.int64))
    total_vlegal = sum((r.verb_legal_counts for r in tier_results), np.zeros((VERB_ACTIONS,), dtype=np.int64))
    total_lsum = sum((r.logit_sum for r in tier_results), np.zeros((VERB_ACTIONS,), dtype=np.float64))
    total_lmin = np.minimum.reduce([r.logit_min for r in tier_results]) if tier_results else np.full((VERB_ACTIONS,), np.inf)
    total_lgap = sum((r.logit_gap_sum for r in tier_results), np.zeros((VERB_ACTIONS,), dtype=np.float64))
    total_lsteps = sum(r.logit_steps for r in tier_results)

    tier_summaries = {
        r.tier: summarize_tier_episodes(r.tier, r.episodes, ticks_per_step=ticks_per_step)
        for r in tier_results
    }
    overall = summarize_tier_episodes("overall", all_episodes, ticks_per_step=ticks_per_step)
    by_species = summarize_by_key(all_episodes, "species_id")
    scen_key = "scenario_name" if any("scenario_name" in e for e in all_episodes) else "scenario_id"
    by_scenario = summarize_by_key(all_episodes, scen_key)
    verb_census, buried_verbs, spammed_verbs = build_verb_census(
        total_vcounts, total_vlegal, total_lsum, total_lmin, total_lgap, total_lsteps
    )
    pointer_attack_total = int(total_vcounts[ATTACK_SLOT_OFFSET:LOOT_SLOT_OFFSET].sum())
    pointer_loot_total = int(total_vcounts[LOOT_SLOT_OFFSET:].sum())
    equip_swaps_total = int(
        total_vcounts[V_EQUIP_BEST_WEAPON]
        + total_vcounts[V_EQUIP_SPEED_ITEM]
        + total_vcounts[V_EQUIP_BEST_HEAD_ARMOR]
        + total_vcounts[V_EQUIP_BEST_BODY_ARMOR]
    )
    crafts_total = int(
        total_vcounts[V_CRAFT_TORCH]
        + total_vcounts[V_CRAFT_ARMOR]
        + total_vcounts[V_CRAFT_WEAPON]
    )
    gear_craft_loot_census = {
        "equip_swaps": equip_swaps_total,
        "equip_best_weapon": int(total_vcounts[V_EQUIP_BEST_WEAPON]),
        "equip_speed_item": int(total_vcounts[V_EQUIP_SPEED_ITEM]),
        "equip_best_head_armor": int(total_vcounts[V_EQUIP_BEST_HEAD_ARMOR]),
        "equip_best_body_armor": int(total_vcounts[V_EQUIP_BEST_BODY_ARMOR]),
        "crafts_total": crafts_total,
        "craft_torch": int(total_vcounts[V_CRAFT_TORCH]),
        "craft_armor": int(total_vcounts[V_CRAFT_ARMOR]),
        "craft_weapon": int(total_vcounts[V_CRAFT_WEAPON]),
        "pointer_attacks": pointer_attack_total,
        "pointer_loot_pickups": pointer_loot_total,
    }

    exported_replays: list[str] = []
    if replay_out_dir is not None and all_failures and env_factory is None:
        exported_replays = export_failing_replays(
            all_failures,
            out_dir=replay_out_dir,
            split=split,
            rtt_ms=rtt_ms,
            rtt_jitter_ms=rtt_jitter_ms,
            ticks_per_step=ticks_per_step,
            agent_kind=agent_kind,
            model=model,
            device=dev,
            max_replays=max_failing_replays,
            deterministic=deterministic,
            lib_path=lib_path,
        )

    return {
        "label": label,
        "agent_kind": agent_kind,
        "split": split,
        "rtt_ms": float(rtt_ms),
        "rtt_jitter_ms": float(rtt_jitter_ms),
        "ticks_per_step": int(ticks_per_step),
        "deterministic": bool(deterministic),
        "action_seed": int(action_seed),
        "obs_schema_hash": f"0x{EXPECTED_OBS_SCHEMA_HASH:016x}",
        "engine_fingerprint": f"0x{EXPECTED_ENGINE_FINGERPRINT:016x}",
        "overall": overall,
        "tiers": tier_summaries,
        "by_species": by_species,
        "by_scenario": by_scenario,
        "verb_census": verb_census,
        "pointer_attack_total": pointer_attack_total,
        "pointer_loot_total": pointer_loot_total,
        "gear_craft_loot_census": gear_craft_loot_census,
        "buried_verbs": buried_verbs,
        "spammed_verbs": spammed_verbs,
        "failing_seeds": all_failures,
        "exported_replays": exported_replays,
    }


def run_standoff_probe(
    model: CombatActorCritic,
    *,
    device: torch.device | str = "cpu",
    steps: Optional[int] = None,
    min_approach_dist: float = 2.0,
    ticks_per_step: int = 3,
) -> dict[str, Any]:
    """Built-in 32-case standoff regression probe (`#236` / `#253`):
    `{bishop, knight} x {12u, 16u} x {engage_target, clear_hostiles} x {+x, -x, +z, -z}` (`tgt=False`).
    Verifies Wilson actively closes >= `min_approach_dist` or attacks within 2.0s (`20` @ 10 Hz / `30` @ 15 Hz).
    """
    dev = torch.device(device)
    model = model.to(dev).eval()
    step_dt = float(ticks_per_step) / 30.0
    eff_steps = int(steps) if steps is not None else max(1, int(round(2.0 / step_dt)))
    bearings: tuple[tuple[str, float, float], ...] = (
        ("+x", 1.0, 0.0),
        ("-x", -1.0, 0.0),
        ("+z", 0.0, 1.0),
        ("-z", 0.0, -1.0),
    )
    cases: list[dict[str, Any]] = []
    core_pass = 0
    eng_pass = 0
    dir4_pass = 0

    for prefab, phys_r in (("bishop", 0.5), ("knight", 0.5)):
        for start_dist in (12.0, 16.0):
            for mode in ("engage_target", "clear_hostiles"):
                for bname, bx, bz in bearings:
                    tracker = CombatFrameObsTracker()
                    hidden = model.init_hidden(1, dev)
                    px, pz = 0.0, 0.0
                    mx, mz = bx * start_dist, bz * start_dist
                    min_d = start_dist
                    attacked = False
                    for st in range(eff_steps):
                        frame = {
                            "sim_t": st * step_dt,
                            "lc": "in_game",
                            "world": {"shard": "surface", "phase": "day", "needs_light": False},
                            "goal": {
                                "mode": mode,
                                "target_ids": ["90001"] if mode == "engage_target" else [],
                                "allow_heal": False,
                                "allow_craft": False,
                                "allow_panflute": False,
                                "preserve_backpack": True,
                                "time_budget_rem": 180.0 - st * step_dt,
                                "loot_mode": "none",
                            },
                            "p": {
                                "x": px,
                                "z": pz,
                                "hp": 150.0,
                                "hun": 150.0,
                                "san": 200.0,
                                "rot": 0.0,
                                "in_light": True,
                                "light_val": 1.0,
                                "hands": "axe",
                                "hands_pct": 1.0,
                                "body": "armorwood",
                                "body_pct": 1.0,
                                "inv": {"free_slots": 12},
                            },
                            "mobs": [
                                {
                                    "id": "90001",
                                    "prefab": prefab,
                                    "x": mx,
                                    "z": mz,
                                    "phys_r": phys_r,
                                    "targeting": False,
                                    "hostile": True,
                                    "can_see": True,
                                    "can_attack": True,
                                    "anim": "idle_loop",
                                }
                            ],
                            "hazards": [],
                            "loot": [],
                        }
                        res = tracker.extract_frame(frame)
                        o_t = torch.from_numpy(res.obs).unsqueeze(0).to(dev)
                        mm_t = torch.from_numpy(res.move_mask).unsqueeze(0).to(dev)
                        vm_t = torch.from_numpy(res.verb_mask).unsqueeze(0).to(dev)
                        m_t, v_t, hidden, _, _ = model.act_inference(
                            o_t, mm_t, vm_t, hidden, deterministic=True
                        )
                        mv = int(m_t.item())
                        vb = int(v_t.item())
                        if ATTACK_SLOT_OFFSET <= vb < LOOT_SLOT_OFFSET:
                            attacked = True
                            break
                        if 1 <= mv < MOVE_ACTIONS:
                            ang = (mv - 1) * (math.tau / 16.0)
                            px += math.cos(ang) * WILSON_BASE_RUN_SPEED * step_dt
                            pz += math.sin(ang) * WILSON_BASE_RUN_SPEED * step_dt
                        d_now = math.hypot(mx - px, mz - pz)
                        if d_now < min_d:
                            min_d = d_now
                    closed = start_dist - min_d
                    passed = bool(attacked or closed >= float(min_approach_dist))
                    if passed:
                        dir4_pass += 1
                        if bname == "+x":
                            core_pass += 1
                            if mode == "engage_target":
                                eng_pass += 1
                    cases.append(
                        {
                            "prefab": prefab,
                            "dist": start_dist,
                            "mode": mode,
                            "bearing": bname,
                            "closed_u": round(closed, 2),
                            "attacked": attacked,
                            "passed": passed,
                        }
                    )

    return {
        "core_pass": core_pass,
        "core_total": 8,
        "eng_pass": eng_pass,
        "eng_total": 4,
        "dir4_pass": dir4_pass,
        "dir4_total": 32,
        "all_core_pass": core_pass == 8,
        "all_dir4_pass": dir4_pass == 32,
        "cases": cases,
    }


def evaluate_six_tier_balanced(
    label: str,
    agent_kind: str = "policy",
    model: Optional[CombatActorCritic] = None,
    *,
    device: torch.device | str = "cpu",
    split: str = "val",
    singles_repeats: int = 4,
    rtt_ms: float = 200.0,
    rtt_jitter_ms: float = 40.0,
    ticks_per_step: int = 3,
    deterministic: bool = True,
    action_seed: int = 12345,
    num_threads: int = 8,
    lib_path: Optional[Path | str] = None,
    env_factory: Optional[Callable[[CombatSimConfig, int], Any]] = None,
    print_tables: bool = False,
    shard: str = "all",
) -> dict[str, Any]:
    """Run exact balanced 6-tier evaluation (optionally scoped to `--shard surface|caves|all`)."""
    from .behavior_runner import format_behavior_runner_report

    s_rep = max(1, int(singles_repeats))
    tier_mults = {
        "singles": s_rep,
        "groups": max(4, s_rep if s_rep <= 9 else 9),
        "herds": max(8, min(52, s_rep * 4)),
        "waves": max(8, min(32, s_rep * 2)),
        "ruins": max(8, min(22, s_rep * 2)),
        "escape": max(12, min(78, s_rep * 5)),
    }
    if str(shard or "all").strip().lower() in ("all", "") and s_rep in (4, 16):
        tier_mults = {"singles": s_rep, "groups": 9, "herds": 52, "waves": 32, "ruins": 22, "escape": 78}
    tier_counts = {
        t: len(get_tier_scenario_ids(t, shard=shard, lib_path=lib_path)) * tier_mults[t]
        for t in EVAL_TIER_NAMES
    }
    out: dict[str, Any] = {
        "label": label,
        "agent_kind": agent_kind,
        "split": split,
        "shard": str(shard or "all").strip().lower(),
        "rtt_ms": float(rtt_ms),
        "rtt_jitter_ms": float(rtt_jitter_ms),
        "ticks_per_step": int(ticks_per_step),
        "deterministic": bool(deterministic),
        "action_seed": int(action_seed),
        "singles_repeats": int(singles_repeats),
        "obs_schema_hash": f"0x{EXPECTED_OBS_SCHEMA_HASH:016x}",
        "engine_fingerprint": f"0x{EXPECTED_ENGINE_FINGERPRINT:016x}",
        "tiers": {},
        "by_scenario": {},
        "by_species": {},
        "buried_verbs_by_tier": {},
        "spammed_verbs_by_tier": {},
    }
    tot_n = 0
    tot_wins = 0.0
    tot_deaths = 0.0
    tot_to = 0.0
    tot_hits = 0.0
    tot_dmg = 0.0
    tot_hp = 0.0
    tot_illegal = 0
    tot_takeovers = 0.0
    tot_vcounts = np.zeros((VERB_ACTIONS,), dtype=np.int64)
    tot_vlegal = np.zeros((VERB_ACTIONS,), dtype=np.int64)

    for tier in EVAL_TIER_NAMES:
        if tier_counts[tier] <= 0:
            continue
        rep = evaluate_policy(
            label=f"{label}_{tier}",
            agent_kind=agent_kind,
            model=model,
            device=device,
            split=split,
            tiers=(tier,),
            seeds_per_tier=tier_counts[tier],
            rtt_ms=rtt_ms,
            rtt_jitter_ms=rtt_jitter_ms,
            ticks_per_step=ticks_per_step,
            deterministic=deterministic,
            action_seed=action_seed,
            num_threads=num_threads,
            lib_path=lib_path,
            env_factory=env_factory,
            shard=shard,
        )
        if print_tables:
            print(format_behavior_runner_report(rep), flush=True)
        ts = rep["tiers"][tier]
        out["tiers"][tier] = ts
        out["by_scenario"].update(rep["by_scenario"])
        out["buried_verbs_by_tier"][tier] = rep.get("buried_verbs", [])
        out["spammed_verbs_by_tier"][tier] = rep.get("spammed_verbs", [])
        if tier == "singles":
            out["by_species"] = rep["by_species"]
        for vc in rep.get("verb_census") or []:
            vid = int(vc["verb_id"])
            tot_vcounts[vid] += int(vc["count"])
            tot_vlegal[vid] += int(vc["legal_steps"])

        n = int(ts["n"])
        tot_n += n
        tot_wins += ts["win_rate"] * n
        tot_deaths += ts["death_rate"] * n
        tot_to += ts["timeout_rate"] * n
        tot_hits += ts["avg_hits_taken"] * n
        tot_dmg += ts["avg_dmg_taken"] * n
        tot_hp += ts["avg_hp_end"] * n
        tot_illegal += int(ts["illegal_action_attempts"])
        tot_takeovers += ts["takeover_rate"] * n

    out["overall"] = {
        "n": tot_n,
        "wins": int(round(tot_wins)),
        "win_rate": tot_wins / max(1, tot_n),
        "death_rate": tot_deaths / max(1, tot_n),
        "timeout_rate": tot_to / max(1, tot_n),
        "avg_hits_taken": tot_hits / max(1, tot_n),
        "avg_dmg_taken": tot_dmg / max(1, tot_n),
        "avg_hp_end": tot_hp / max(1, tot_n),
        "illegal_action_attempts": tot_illegal,
        "action_ok_rate": 1.0 if tot_illegal == 0 else max(0.0, 1.0 - tot_illegal / max(1, int(tot_vcounts.sum()))),
        "takeover_rate": tot_takeovers / max(1, tot_n),
    }
    out["verb_totals"] = {
        VERB_NAMES[v]: {"count": int(tot_vcounts[v]), "legal_steps": int(tot_vlegal[v])}
        for v in range(VERB_ACTIONS)
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Stratified Val/Test evaluation & Standoff Probe for combat_v2")
    parser.add_argument("--agent", required=True, help="'random', 'baseline', or path to checkpoint .pt")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--tiers", nargs="+", default=list(EVAL_TIER_NAMES), choices=list(EVAL_TIER_NAMES))
    parser.add_argument("--seeds-per-tier", type=int, default=32)
    parser.add_argument("--singles-repeats", type=int, default=None, help="Run balanced 6-tier eval with N repeats/single (e.g. 4 or 16)")
    parser.add_argument("--shard", default="all", choices=["all", "surface", "caves"])
    parser.add_argument("--allow-obs-expand", action="store_true")
    parser.add_argument("--rtt", type=float, default=200.0)
    parser.add_argument("--rtt-jitter", type=float, default=40.0)
    parser.add_argument("--ticks-per-step", type=int, default=3)
    parser.add_argument("--standoff-probe", action="store_true", help="Also run 32-case standoff probe")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--save-json", type=Path, default=None)
    parser.add_argument("--replay-dir", type=Path, default=None)
    args = parser.parse_args()

    model = None
    if args.agent in ("random", "baseline"):
        kind = args.agent
        label = args.agent
    else:
        kind = "policy"
        raw_peek = torch.load(Path(args.agent), map_location="cpu", weights_only=True)
        if raw_peek.get("kind") == "combat_lua_student":
            from .lua_student import load_lua_student_checkpoint

            model, _ = load_lua_student_checkpoint(
                args.agent,
                device=args.device,
                allow_engine_fingerprint_mismatch=bool(args.allow_obs_expand),
                allow_obs_expand=bool(args.allow_obs_expand),
            )
        else:
            model, _ = load_checkpoint(
                args.agent,
                device=args.device,
                allow_engine_fingerprint_mismatch=bool(args.allow_obs_expand),
                allow_obs_expand=bool(args.allow_obs_expand),
            )
        del raw_peek
        label = Path(args.agent).name

    if args.singles_repeats is not None:
        report = evaluate_six_tier_balanced(
            label=label,
            agent_kind=kind,
            model=model,
            device=args.device,
            split=args.split,
            singles_repeats=args.singles_repeats,
            rtt_ms=args.rtt,
            rtt_jitter_ms=args.rtt_jitter,
            ticks_per_step=args.ticks_per_step,
            deterministic=not args.stochastic,
            print_tables=True,
            shard=args.shard,
        )
        if args.standoff_probe and model is not None:
            report["standoff_probe"] = run_standoff_probe(
                model, device=args.device, ticks_per_step=args.ticks_per_step
            )
            sp = report["standoff_probe"]
            print(
                f"[STANDOFF] core={sp['core_pass']}/{sp['core_total']} "
                f"eng={sp['eng_pass']}/{sp['eng_total']} 4dir={sp['dir4_pass']}/{sp['dir4_total']}",
                flush=True,
            )
        if args.save_json is not None:
            args.save_json.parent.mkdir(parents=True, exist_ok=True)
            args.save_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return

    report = evaluate_policy(
        label=label,
        agent_kind=kind,
        model=model,
        device=args.device,
        split=args.split,
        tiers=args.tiers,
        seeds_per_tier=args.seeds_per_tier,
        rtt_ms=args.rtt,
        rtt_jitter_ms=args.rtt_jitter,
        ticks_per_step=args.ticks_per_step,
        deterministic=not args.stochastic,
        replay_out_dir=args.replay_dir,
        shard=args.shard,
    )
    if args.save_json is not None:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    from .behavior_runner import format_behavior_runner_report
    print(format_behavior_runner_report(report))


if __name__ == "__main__":
    main()
