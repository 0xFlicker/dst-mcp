"""Minimal Kickstart Behavior Cloning (`bc.py`) for `combat_v2` (`game-autoresearch` Phase 4 Path 3).

Strict train-only (`split="train"`, `train.bin` ONLY — zero `val.bin` / `test.bin` contamination!)
trajectory collector and recurrent BPTT Behavior Cloning warm-starter across ALL 75 active
scenarios (`24 = s1_monkey_normal` excluded), honoring each scenario's true time budget
(`max_steps=None` -> `45s/120s/200s/240s/260s`, never silently truncating at `180s`!).

Features:
- Collects filtered low-hit (`<= 1h` preferred) winning `ScriptedBaseline` trajectories across
  every active scenario (`singles`, `groups`, `herds`, `waves`, `ruins`, `escape`) plus optional
  teacher retention rollouts on scenarios where the warm-start policy already excels.
- Tracks and upsamples episodes exercising all abstract survival utility verbs (`1..19`) and
  pointer loot pickups (`PICKUP_LOOT_0..7` at `36..43`) so zero survival verbs remain buried
  entering untethered Outcome RL (`kl -> 0`).
- Runs Post-BC 6-tier Val check (`val.bin`, zero scripts) reporting per-tier Win/Hits AND exact
  survival-verb fire counts vs legal steps.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from . import (
    EVAL_TIER_NAMES,
    LOOT_SLOT_OFFSET,
    MOVE_ACTIONS,
    OBS_DIM,
    SCENARIO_COUNT,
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
    V_PICKUP_LANTERN,
    V_PICKUP_TORCH,
    V_PLAY_PANFLUTE,
    V_REFUEL_LANTERN,
    V_TOSS_TORCH,
    VAL_SEED_MIN,
    VERB_ACTIONS,
    VERB_NAMES,
)
from .behavior_runner import run_behavior_runner
from .env import CombatSimConfig, CombatVecEnv
from .eval import EXCLUDED_SCENARIO_IDS, TIER_SCENARIO_IDS
from .model import (
    CombatActorCritic,
    compute_move_causal_mask,
    configure_torch_fast,
    load_checkpoint,
    make_adam_fast,
    make_autocast,
    masked_logits,
    save_checkpoint,
)


# High-priority singles that suffered face-tanking or flight-paralysis in rev 5
PRIORITY_SINGLES_IDS: tuple[int, ...] = (
    3,   # s1_spider_spitter
    5,   # s1_tallbird
    6,   # s1_beefalo
    7,   # s1_werepig
    8,   # s1_frankenpig
    9,   # s1_pigman
    13,  # s1_merm
    19,  # s1_bunnyman
    20,  # s1_bunnyman_beardlord
    21,  # s1_slurtle
    22,  # s1_snurtle
    23,  # s1_worm
    28,  # s1_bishop
    29,  # s1_bishop_nightmare
    30,  # s1_rook
    31,  # s1_rook_nightmare
    33,  # s1_crawlingnightmare
    34,  # s1_terrorbeak
    35,  # s1_nightmarebeak
    36,  # s1_ruinsnightmare
    38,  # s1_slurper
    39,  # s1_engage_target_bystanders
    76,  # s1_lightninggoat
    77,  # s1_lightninggoat_charged
    84,  # s1_marotter
)

# Sparse multi-step cliffs & Stage 2/3 scenarios (including rev 12 Volt Goat / night / bishop ±z scenarios 78..81)
STAGE23_PRIORITY_IDS: tuple[int, ...] = (
    43,  # s2_beefalo_pair_day
    44,  # s2_beefalo_pair_dusk_night
    46,  # s2_clockwork_pair_bishop_knight
    47,  # s2_clockwork_knight_rook
    48,  # s2_clockwork_trio_2axe
    50,  # s2_shadow_trio
    52,  # s2_bunnyman_pack_meat
    55,  # s2_slurper_shadow
    58,  # s2_dark_lantern_fight
    59,  # s2_evade_and_escape_ruins
    62,  # s3_depthworm_wave_2
    63,  # s3_depthworm_wave_4
    65,  # s3_ruins_corridor_chaos
    66,  # s3_ruins_clockwork_monkeys_shadows
    67,  # s3_ruins_escape_dark_chaos
    68,  # s2_low_armor_craft_duel
    69,  # s2_low_dur_weapon_swap_craft
    70,  # s2_cane_kite_duel
    71,  # s2_midfight_meat_pigskin_snatch
    72,  # s2_beefalo_meat_hunt_loot
    73,  # s2_wanted_loot_clear
    74,  # s2_gear_recovery_frog_slurper
    75,  # s3_long_gauntlet_gear_mgmt
    78,  # s2_lightninggoat_charged_night
    79,  # s2_lightninggoat_herd
    80,  # s2_tallbird_night
    81,  # s2_bishop_cardinal_z
    82,  # s2_lightninggoat_charged_night_insulated
    83,  # s2_lightninggoat_charged_uninsulated_evade
    85,  # s2_marotter_coast_pair
    86,  # s2_killerbee_swarm
)

# All remaining Stage 2/3 scenarios (full 75-scenario coverage!)
STAGE23_OTHER_IDS: tuple[int, ...] = tuple(
    sid
    for sid in range(40, SCENARIO_COUNT)
    if sid not in STAGE23_PRIORITY_IDS and sid not in EXCLUDED_SCENARIO_IDS
)

# Abstract critical survival/gear/craft/light verbs that must never stay buried (`combat_v2`)
RARE_SURVIVAL_VERBS: tuple[int, ...] = (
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


@dataclass
class EpisodeTrajectory:
    obs: np.ndarray        # float32 [T, 948]
    mm: np.ndarray         # uint8   [T, 17]
    vm: np.ndarray         # uint8   [T, 40]
    m_act: np.ndarray      # uint8   [T]
    v_act: np.ndarray      # uint8   [T]
    scenario_id: int
    source: str            # "baseline" | "teacher"
    hits_taken: int
    won: bool


def _assert_train_seeds(seeds: Sequence[int]) -> None:
    for sd in seeds:
        s = int(sd)
        if s < TRAIN_SEED_MIN or s >= VAL_SEED_MIN:
            raise ValueError(
                f"BC data leak guard violated: seed {s} is outside train range "
                f"[{TRAIN_SEED_MIN}, {VAL_SEED_MIN})!"
            )


def collect_filtered_episodes(
    scenario_ids: Sequence[int],
    *,
    source: str,
    target_per_scenario: int,
    max_attempts_per_scenario: int,
    max_hits: Optional[int] = None,
    fallback_max_hits: Optional[int] = None,
    randomize: bool = True,
    rtt_mean_ms: float = 210.0,
    rtt_jitter_ms: float = 70.0,
    ticks_per_step: int = 3,
    seed_base: int = TRAIN_SEED_MIN + 200_000,
    num_envs: int = 16,
    num_threads: int = 8,
    max_steps: Optional[int] = None,
    teacher_model: Optional[CombatActorCritic] = None,
    device: torch.device = torch.device("cpu"),
    lib_path: Optional[Path | str] = None,
    env_factory: Optional[Callable[[CombatSimConfig, int], Any]] = None,
) -> tuple[list[EpisodeTrajectory], dict[str, Any]]:
    """Collect filtered winning (and optionally low-hit) trajectories strictly on `split='train'`."""
    if source not in ("baseline", "teacher"):
        raise ValueError(f"source must be 'baseline' or 'teacher', got {source!r}")
    if source == "teacher" and teacher_model is None:
        raise ValueError("teacher_model is required when source='teacher'")

    use_bf16 = configure_torch_fast(device) if source == "teacher" else False
    if teacher_model is not None:
        teacher_model.eval()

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

    collected: list[EpisodeTrajectory] = []
    per_scen_stats: dict[str, dict[str, Any]] = {}
    batch_n = max(1, int(num_envs))
    eff_max_steps = (
        int(max_steps)
        if max_steps is not None
        else max(2700, int(math.ceil(270.0 * 30.0 / max(1, int(ticks_per_step)))))
    )

    def _make_cfg(sid: int) -> CombatSimConfig:
        stage = 1 if sid < 40 else (2 if (sid < 60 or 68 <= sid <= 74) else 3)
        return CombatSimConfig(
            stage=stage,
            split="train",     # HARD LOCK: train.bin ONLY!
            auto_reset=False,
            randomize=bool(randomize),
            rtt_mean_ms=float(rtt_mean_ms),
            rtt_jitter_ms=float(rtt_jitter_ms),
            rtt_min_ms=max(0.0, float(rtt_mean_ms - rtt_jitter_ms)),
            rtt_max_ms=float(rtt_mean_ms + rtt_jitter_ms),
            ticks_per_step=int(ticks_per_step),
            max_steps=None,    # Honor each scenario's true time budget (45s/120s/200s/240s/260s)!
            scenario_id=int(sid),
        )

    valid_sids = [int(s) for s in scenario_ids if int(s) not in EXCLUDED_SCENARIO_IDS]
    if not valid_sids:
        return collected, {"episodes": 0, "transitions": 0, "by_scenario": {}}

    with factory(_make_cfg(valid_sids[0]), batch_n) as env:
        for s_idx, sid in enumerate(valid_sids):
            if hasattr(env, "set_config"):
                env.set_config(_make_cfg(sid))

            strict_wins: list[EpisodeTrajectory] = []
            fallback_wins: list[EpisodeTrajectory] = []
            attempts = 0
            wins_total = 0

            while len(strict_wins) < target_per_scenario and attempts < max_attempts_per_scenario:
                n_run = min(batch_n, max_attempts_per_scenario - attempts)
                batch_seeds = [
                    seed_base + s_idx * 1_000 + attempts + i
                    for i in range(batch_n)
                ]
                _assert_train_seeds(batch_seeds)
                obs, mm, vm = env.reset(batch_seeds)

                alive = np.zeros((batch_n,), dtype=bool)
                alive[:n_run] = True
                ep_obs: list[list[np.ndarray]] = [[] for _ in range(n_run)]
                ep_mm: list[list[np.ndarray]] = [[] for _ in range(n_run)]
                ep_vm: list[list[np.ndarray]] = [[] for _ in range(n_run)]
                ep_m: list[list[int]] = [[] for _ in range(n_run)]
                ep_v: list[list[int]] = [[] for _ in range(n_run)]
                ep_infos: list[Optional[dict[str, Any]]] = [None] * n_run

                hidden = teacher_model.init_hidden(batch_n, device) if teacher_model is not None else None

                for _ in range(eff_max_steps):
                    if not np.any(alive):
                        break
                    if source == "baseline":
                        moves, verbs = env.baseline_act()
                    else:
                        assert teacher_model is not None
                        with torch.no_grad():
                            obs_t = torch.from_numpy(obs).to(device, non_blocking=True)
                            mm_t = torch.from_numpy(mm).to(device, non_blocking=True)
                            vm_t = torch.from_numpy(vm).to(device, non_blocking=True)
                            with make_autocast(device, use_bf16):
                                m_t, v_t, hidden, _, _ = teacher_model.act_inference(
                                    obs_t, mm_t, vm_t, hidden, deterministic=True
                                )
                            moves = m_t.cpu().numpy().astype(np.uint8)
                            verbs = v_t.cpu().numpy().astype(np.uint8)

                    for i in range(n_run):
                        if alive[i]:
                            ep_obs[i].append(obs[i].copy())
                            ep_mm[i].append(mm[i].copy())
                            ep_vm[i].append(vm[i].copy())
                            ep_m[i].append(int(moves[i]))
                            ep_v[i].append(int(verbs[i]))

                    obs, mm, vm, _, dones, infos = env.step(moves, verbs, collect_infos=True)
                    for inf in infos:
                        idx = int(inf.get("env_idx", 0))
                        if idx < n_run and alive[idx]:
                            alive[idx] = False
                            ep_infos[idx] = dict(inf)

                attempts += n_run
                for i in range(n_run):
                    inf = ep_infos[i]
                    if inf is None or not ep_obs[i]:
                        continue
                    won = bool(inf.get("won")) or bool(inf.get("escaped"))
                    if not won:
                        continue
                    wins_total += 1
                    hits = int(inf.get("hits_taken", 0))
                    traj = EpisodeTrajectory(
                        obs=np.stack(ep_obs[i], axis=0).astype(np.float32),
                        mm=np.stack(ep_mm[i], axis=0).astype(np.uint8),
                        vm=np.stack(ep_vm[i], axis=0).astype(np.uint8),
                        m_act=np.asarray(ep_m[i], dtype=np.uint8),
                        v_act=np.asarray(ep_v[i], dtype=np.uint8),
                        scenario_id=int(inf.get("scenario_id", sid)),
                        source=source,
                        hits_taken=hits,
                        won=True,
                    )
                    if max_hits is None or hits <= max_hits:
                        strict_wins.append(traj)
                    elif fallback_max_hits is None or hits <= fallback_max_hits:
                        fallback_wins.append(traj)

            strict_wins.sort(key=lambda tr: tr.hits_taken)
            fallback_wins.sort(key=lambda tr: tr.hits_taken)
            chosen = strict_wins[:target_per_scenario]
            if len(chosen) < target_per_scenario and fallback_wins:
                chosen.extend(fallback_wins[: target_per_scenario - len(chosen)])

            collected.extend(chosen)
            per_scen_stats[str(sid)] = {
                "source": source,
                "attempts": attempts,
                "wins": wins_total,
                "kept": len(chosen),
                "transitions": int(sum(len(tr.m_act) for tr in chosen)),
                "avg_hits_kept": (
                    round(float(np.mean([tr.hits_taken for tr in chosen])), 2) if chosen else None
                ),
            }

    total_trans = int(sum(len(tr.m_act) for tr in collected))
    return collected, {
        "source": source,
        "episodes": len(collected),
        "transitions": total_trans,
        "by_scenario": per_scen_stats,
    }


def summarize_dataset_verbs(episodes: Sequence[EpisodeTrajectory]) -> dict[str, int]:
    counts = np.zeros((VERB_ACTIONS,), dtype=np.int64)
    for ep in episodes:
        bc = np.bincount(ep.v_act.astype(np.int64), minlength=VERB_ACTIONS)
        counts += bc[:VERB_ACTIONS]
    summary = {VERB_NAMES[v]: int(counts[v]) for v in RARE_SURVIVAL_VERBS}
    summary["PICKUP_LOOT_TOTAL"] = int(counts[LOOT_SLOT_OFFSET:].sum())
    return summary


def pack_episodes_to_streams(
    episodes: Sequence[EpisodeTrajectory],
    *,
    num_streams: int,
    bptt_len: int,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Pack variable-length episodes into `num_streams` parallel contiguous streams aligned to `bptt_len`."""
    if not episodes:
        raise ValueError("Cannot pack an empty episode list")
    B = max(1, min(int(num_streams), len(episodes)))
    order = rng.permutation(len(episodes))

    stream_eps: list[list[EpisodeTrajectory]] = [[] for _ in range(B)]
    stream_lens = np.zeros((B,), dtype=np.int64)
    for idx in order:
        ep = episodes[int(idx)]
        b = int(np.argmin(stream_lens))
        stream_eps[b].append(ep)
        stream_lens[b] += len(ep.m_act)

    max_len = int(stream_lens.max())
    T_pad = ((max_len + bptt_len - 1) // bptt_len) * bptt_len

    obs = np.zeros((T_pad, B, OBS_DIM), dtype=np.float32)
    mm = np.zeros((T_pad, B, MOVE_ACTIONS), dtype=np.uint8)
    vm = np.zeros((T_pad, B, VERB_ACTIONS), dtype=np.uint8)
    mm[:, :, 0] = 1
    vm[:, :, 0] = 1
    m_act = np.zeros((T_pad, B), dtype=np.int64)
    v_act = np.zeros((T_pad, B), dtype=np.int64)
    prev_done = np.ones((T_pad, B), dtype=np.float32)
    valid = np.zeros((T_pad, B), dtype=np.float32)

    for b in range(B):
        cur = 0
        for ep in stream_eps[b]:
            L = len(ep.m_act)
            obs[cur : cur + L, b] = ep.obs
            mm[cur : cur + L, b] = ep.mm
            vm[cur : cur + L, b] = ep.vm
            m_act[cur : cur + L, b] = ep.m_act
            v_act[cur : cur + L, b] = ep.v_act
            prev_done[cur : cur + L, b] = 0.0
            prev_done[cur, b] = 1.0
            valid[cur : cur + L, b] = 1.0
            cur += L

    return {
        "obs": obs,
        "mm": mm,
        "vm": vm,
        "m_act": m_act,
        "v_act": v_act,
        "prev_done": prev_done,
        "valid": valid,
        "num_streams": B,
        "T_pad": T_pad,
    }


def train_bc(
    episodes: Sequence[EpisodeTrajectory],
    *,
    init_ckpt: Optional[Path | str],
    out_ckpt: Path | str,
    epochs: int = 12,
    num_streams: int = 64,
    bptt_len: int = 64,
    lr: float = 3e-4,
    lr_end: float = 3e-5,
    util_verb_weight: float = 4.0,
    rare_verb_weight: float = 6.0,
    move_loss_weight: float = 1.0,
    verb_loss_weight: float = 1.0,
    max_grad_norm: float = 1.0,
    unbury_bias_floor: float = -3.0,
    seed: int = 777,
    device_str: str = "auto",
    model_override: Optional[CombatActorCritic] = None,
    metadata_extra: Optional[dict[str, Any]] = None,
) -> tuple[CombatActorCritic, dict[str, Any]]:
    """Train recurrent BPTT Behavior Cloning on filtered train-only trajectories and save SHA-locked ckpt."""
    if not episodes:
        raise ValueError("train_bc requires at least 1 episode")

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    use_bf16 = configure_torch_fast(device)

    if model_override is not None:
        model = model_override.to(device)
    elif init_ckpt is not None:
        model, _ = load_checkpoint(init_ckpt, device=device, allow_engine_fingerprint_mismatch=True)
    else:
        model = CombatActorCritic(d_model=128, hidden_dim=256, num_attn_layers=2, use_gru=True).to(device)

    # Surgically lift buried survival verb biases (< -3.0 -> -0.5) before BC so gradients flow cleanly!
    with torch.no_grad():
        for v in range(UTILITY_VERBS):
            if float(model.utility_verb_head.bias[v].item()) < unbury_bias_floor:
                model.utility_verb_head.bias[v].fill_(-0.5)

    rare_ids_t = torch.tensor(RARE_SURVIVAL_VERBS, dtype=torch.long, device=device)
    optimizer = make_adam_fast(model.parameters(), lr=lr, eps=1e-5, device=device)
    history: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    # Duplicate episodes that fire rare survival verbs or pointer loot pickups
    rare_set = set(RARE_SURVIVAL_VERBS) | set(range(LOOT_SLOT_OFFSET, VERB_ACTIONS))
    train_eps: list[EpisodeTrajectory] = list(episodes)
    rare_bonus_eps = [
        ep for ep in episodes if any(int(v) in rare_set for v in np.unique(ep.v_act))
    ]
    if rare_bonus_eps:
        train_eps.extend(rare_bonus_eps)

    for ep_i in range(1, int(epochs) + 1):
        frac = (ep_i - 1) / max(1, int(epochs) - 1)
        cur_lr = float(lr) + (float(lr_end) - float(lr)) * frac
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        packed = pack_episodes_to_streams(
            train_eps, num_streams=num_streams, bptt_len=bptt_len, rng=rng
        )
        T_pad = int(packed["T_pad"])
        B = int(packed["num_streams"])
        num_chunks = T_pad // bptt_len

        obs_all = torch.from_numpy(packed["obs"])
        mm_all = torch.from_numpy(packed["mm"])
        vm_all = torch.from_numpy(packed["vm"])
        ma_all = torch.from_numpy(packed["m_act"])
        va_all = torch.from_numpy(packed["v_act"])
        pd_all = torch.from_numpy(packed["prev_done"])
        val_all = torch.from_numpy(packed["valid"])

        model.train()
        hidden = model.init_hidden(B, device)

        m_loss_sum = 0.0
        v_loss_sum = 0.0
        m_correct = 0.0
        m_total = 0.0
        v_correct = 0.0
        v_total = 0.0
        u_correct = 0.0
        u_total = 0.0

        for ch in range(num_chunks):
            s0 = ch * bptt_len
            s1 = s0 + bptt_len
            vld_cpu = val_all[s0:s1]
            if float(vld_cpu.sum().item()) <= 0.0:
                continue
            o_ch = obs_all[s0:s1].to(device, non_blocking=True)
            mm_ch = mm_all[s0:s1].to(device, non_blocking=True)
            vm_ch = vm_all[s0:s1].to(device, non_blocking=True)
            ma_ch = ma_all[s0:s1].to(device, non_blocking=True)
            va_ch = va_all[s0:s1].to(device, non_blocking=True)
            pd_ch = pd_all[s0:s1].to(device, non_blocking=True)
            vld_ch = vld_cpu.to(device, non_blocking=True)

            if hidden is not None:
                hidden = hidden.detach()

            m_causal = compute_move_causal_mask(o_ch, va_ch) * vld_ch
            is_util = (((va_ch >= 1) & (va_ch < UTILITY_VERBS)) | (va_ch >= LOOT_SLOT_OFFSET)).to(dtype=torch.float32) * vld_ch
            is_rare = (torch.isin(va_ch, rare_ids_t) | (va_ch >= LOOT_SLOT_OFFSET)).to(dtype=torch.float32) * vld_ch
            v_weights = vld_ch * (
                1.0
                + (float(util_verb_weight) - 1.0) * is_util
                + max(0.0, float(rare_verb_weight) - float(util_verb_weight)) * is_rare
            )

            with make_autocast(device, use_bf16):
                m_logits, v_logits, _, hidden = model.forward_sequence(o_ch, pd_ch, hidden)
                m_logits_m = masked_logits(m_logits, mm_ch)
                v_logits_m = masked_logits(v_logits, vm_ch)

                m_ce = F.cross_entropy(
                    m_logits_m.reshape(-1, MOVE_ACTIONS),
                    ma_ch.reshape(-1),
                    reduction="none",
                ).view_as(m_causal)
                v_ce = F.cross_entropy(
                    v_logits_m.reshape(-1, VERB_ACTIONS),
                    va_ch.reshape(-1),
                    reduction="none",
                ).view_as(vld_ch)

                m_denom = m_causal.sum().clamp(min=1.0)
                v_denom = v_weights.sum().clamp(min=1.0)
                loss_m = (m_ce * m_causal).sum() / m_denom
                loss_v = (v_ce * v_weights).sum() / v_denom
                loss = float(move_loss_weight) * loss_m + float(verb_loss_weight) * loss_v

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(max_grad_norm))
            optimizer.step()

            with torch.no_grad():
                m_loss_sum += float(loss_m.item())
                v_loss_sum += float(loss_v.item())
                m_pred = m_logits_m.argmax(dim=-1)
                v_pred = v_logits_m.argmax(dim=-1)
                m_correct += float(((m_pred == ma_ch).float() * m_causal).sum().item())
                m_total += float(m_causal.sum().item())
                v_correct += float(((v_pred == va_ch).float() * vld_ch).sum().item())
                v_total += float(vld_ch.sum().item())
                u_correct += float(((v_pred == va_ch).float() * is_util).sum().item())
                u_total += float(is_util.sum().item())

        rec = {
            "epoch": ep_i,
            "lr": round(cur_lr, 6),
            "loss_move": round(m_loss_sum / max(1, num_chunks), 4),
            "loss_verb": round(v_loss_sum / max(1, num_chunks), 4),
            "acc_move": round(m_correct / max(1.0, m_total), 4),
            "acc_verb": round(v_correct / max(1.0, v_total), 4),
            "acc_util": round(u_correct / max(1.0, u_total), 4) if u_total > 0 else None,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        history.append(rec)
        print(
            f"[BC] epoch={ep_i}/{epochs} lr={cur_lr:.2e} "
            f"loss_m={rec['loss_move']:.4f} loss_v={rec['loss_verb']:.4f} "
            f"acc_m={rec['acc_move']*100:.1f}% acc_v={rec['acc_verb']*100:.1f}% "
            f"acc_util={(rec['acc_util']*100 if rec['acc_util'] is not None else 0.0):.1f}% "
            f"t={rec['elapsed_s']:.1f}s",
            flush=True,
        )

    out_p = Path(out_ckpt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "kind": "bc_kickstart",
        "init_ckpt": str(init_ckpt) if init_ckpt is not None else None,
        "epochs": int(epochs),
        "episodes": len(episodes),
        "rare_upsampled_episodes": len(rare_bonus_eps),
        "transitions": int(sum(len(e.m_act) for e in episodes)),
        "rare_survival_verb_steps": summarize_dataset_verbs(episodes),
        "history": history,
        **(metadata_extra or {}),
    }
    save_checkpoint(out_p, model, metadata=meta)
    return model, meta


def run_kickstart_bc_pipeline(
    *,
    init_ckpt: Optional[Path | str],
    out_dir: Path | str = Path(".local/combat_train/stage3_rev6_bc"),
    priority_singles_eps: int = 16,
    other_singles_eps: int = 8,
    stage23_priority_eps: int = 24,
    stage23_other_eps: int = 10,
    epochs: int = 12,
    lr: float = 3e-4,
    lr_end: float = 3e-5,
    num_envs: int = 32,
    num_threads: int = 12,
    eval_seeds_per_tier: int = 80,
    ticks_per_step: int = 3,
    rtt_mean_ms: Optional[float] = None,
    rtt_jitter_ms: Optional[float] = None,
    eval_rtt_ms: Optional[float] = None,
    eval_rtt_jitter_ms: Optional[float] = None,
    seed: int = 888,
    device_str: str = "auto",
) -> Path:
    """Full 75-scenario train-only Kickstart BC pipeline on `train.bin` -> Post-BC Val gate."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device_str == "auto"
        else torch.device(device_str)
    )
    eff_rtt = float(rtt_mean_ms) if rtt_mean_ms is not None else (55.0 if int(ticks_per_step) == 2 else 210.0)
    eff_jit = float(rtt_jitter_ms) if rtt_jitter_ms is not None else (30.0 if int(ticks_per_step) == 2 else 70.0)
    eff_eval_rtt = float(eval_rtt_ms) if eval_rtt_ms is not None else (50.0 if int(ticks_per_step) == 2 else 200.0)
    eff_eval_jit = float(eval_rtt_jitter_ms) if eval_rtt_jitter_ms is not None else (20.0 if int(ticks_per_step) == 2 else 40.0)
    t0 = time.perf_counter()

    # 1. Priority singles (<=1 hit preferred, canonical + randomized on train.bin)
    print("[BC] 1/4 Collecting <=1h ScriptedBaseline priority singles on train.bin...", flush=True)
    ps_c, st_ps_c = collect_filtered_episodes(
        PRIORITY_SINGLES_IDS,
        source="baseline",
        target_per_scenario=max(1, priority_singles_eps // 2),
        max_attempts_per_scenario=max(32, priority_singles_eps * 3),
        max_hits=1,
        fallback_max_hits=None,
        randomize=False,
        rtt_mean_ms=eff_rtt,
        rtt_jitter_ms=eff_jit,
        ticks_per_step=int(ticks_per_step),
        seed_base=TRAIN_SEED_MIN + 50_000,
        num_envs=num_envs,
        num_threads=num_threads,
    )
    ps_r, st_ps_r = collect_filtered_episodes(
        PRIORITY_SINGLES_IDS,
        source="baseline",
        target_per_scenario=max(1, priority_singles_eps - priority_singles_eps // 2),
        max_attempts_per_scenario=max(32, priority_singles_eps * 3),
        max_hits=1,
        fallback_max_hits=None,
        randomize=True,
        rtt_mean_ms=eff_rtt,
        rtt_jitter_ms=eff_jit,
        ticks_per_step=int(ticks_per_step),
        seed_base=TRAIN_SEED_MIN + 150_000,
        num_envs=num_envs,
        num_threads=num_threads,
    )
    print(
        f"[BC] Priority singles: canon={st_ps_c['episodes']} ({st_ps_c['transitions']:,}), "
        f"rand={st_ps_r['episodes']} ({st_ps_r['transitions']:,}) in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    # 2. Remaining singles (<=1 hit preferred, randomized on train.bin)
    other_singles = [s for s in TIER_SCENARIO_IDS["singles"] if s not in PRIORITY_SINGLES_IDS]
    print("[BC] 2/4 Collecting <=1h ScriptedBaseline remaining singles on train.bin...", flush=True)
    os_r, st_os_r = collect_filtered_episodes(
        other_singles,
        source="baseline",
        target_per_scenario=other_singles_eps,
        max_attempts_per_scenario=max(24, other_singles_eps * 3),
        max_hits=1,
        fallback_max_hits=None,
        randomize=True,
        rtt_mean_ms=eff_rtt,
        rtt_jitter_ms=eff_jit,
        ticks_per_step=int(ticks_per_step),
        seed_base=TRAIN_SEED_MIN + 260_000,
        num_envs=num_envs,
        num_threads=num_threads,
    )
    print(f"[BC] Remaining singles: {st_os_r['episodes']} ({st_os_r['transitions']:,})", flush=True)

    # 3. Stage 2/3 priority scenarios (canonical + randomized on train.bin, full 240s/260s horizon!)
    print("[BC] 3/4 Collecting ScriptedBaseline Stage 2/3 priority & other scenarios on train.bin...", flush=True)
    s23_c, st_s23_c = collect_filtered_episodes(
        STAGE23_PRIORITY_IDS,
        source="baseline",
        target_per_scenario=max(1, stage23_priority_eps // 2),
        max_attempts_per_scenario=max(48, stage23_priority_eps * 4),
        max_hits=None,
        randomize=False,
        rtt_mean_ms=eff_rtt,
        rtt_jitter_ms=eff_jit,
        ticks_per_step=int(ticks_per_step),
        seed_base=TRAIN_SEED_MIN + 380_000,
        num_envs=num_envs,
        num_threads=num_threads,
    )
    s23_r, st_s23_r = collect_filtered_episodes(
        STAGE23_PRIORITY_IDS,
        source="baseline",
        target_per_scenario=max(1, stage23_priority_eps - stage23_priority_eps // 2),
        max_attempts_per_scenario=max(48, stage23_priority_eps * 4),
        max_hits=None,
        randomize=True,
        rtt_mean_ms=eff_rtt,
        rtt_jitter_ms=eff_jit,
        ticks_per_step=int(ticks_per_step),
        seed_base=TRAIN_SEED_MIN + 500_000,
        num_envs=num_envs,
        num_threads=num_threads,
    )
    s23_o, st_s23_o = collect_filtered_episodes(
        STAGE23_OTHER_IDS,
        source="baseline",
        target_per_scenario=stage23_other_eps,
        max_attempts_per_scenario=max(24, stage23_other_eps * 3),
        max_hits=None,
        randomize=True,
        rtt_mean_ms=eff_rtt,
        rtt_jitter_ms=eff_jit,
        ticks_per_step=int(ticks_per_step),
        seed_base=TRAIN_SEED_MIN + 650_000,
        num_envs=num_envs,
        num_threads=num_threads,
    )
    print(
        f"[BC] Stage 2/3 baseline: prio_canon={st_s23_c['episodes']} ({st_s23_c['transitions']:,}), "
        f"prio_rand={st_s23_r['episodes']} ({st_s23_r['transitions']:,}), "
        f"other={st_s23_o['episodes']} ({st_s23_o['transitions']:,})",
        flush=True,
    )

    all_eps = ps_c + ps_r + os_r + s23_c + s23_r + s23_o
    rare_counts = summarize_dataset_verbs(all_eps)
    total_steps = int(sum(len(e.m_act) for e in all_eps))
    print(
        f"[BC] 4/4 Training recurrent BPTT BC on {len(all_eps)} train-only episodes ({total_steps:,} steps)\n"
        f"     Rare survival verb steps in BC dataset: {rare_counts}",
        flush=True,
    )
    bc_ckpt = out_p / "bc.pt"
    model, bc_meta = train_bc(
        all_eps,
        init_ckpt=init_ckpt,
        out_ckpt=bc_ckpt,
        epochs=epochs,
        num_streams=64,
        bptt_len=64,
        lr=lr,
        lr_end=lr_end,
        util_verb_weight=4.0,
        rare_verb_weight=6.0,
        seed=seed,
        device_str=str(device),
        metadata_extra={
            "ticks_per_step": int(ticks_per_step),
            "rtt_mean_ms": eff_rtt,
            "rtt_jitter_ms": eff_jit,
            "collection": {
                "priority_singles_canon": st_ps_c,
                "priority_singles_rand": st_ps_r,
                "other_singles_rand": st_os_r,
                "stage23_priority_canon": st_s23_c,
                "stage23_priority_rand": st_s23_r,
                "stage23_other_rand": st_s23_o,
            }
        },
    )

    if eval_seeds_per_tier > 0:
        print(f"\n[BC] Running Post-BC 6-Tier Val gate ({eval_seeds_per_tier}/tier, val.bin) on {bc_ckpt}...", flush=True)
        val_rep = run_behavior_runner(
            label="stage3_rev6_bc_val",
            agent_kind="policy",
            model=model,
            device=device,
            split="val",
            tiers=EVAL_TIER_NAMES,
            seeds_per_tier=eval_seeds_per_tier,
            rtt_ms=eff_eval_rtt,
            rtt_jitter_ms=eff_eval_jit,
            ticks_per_step=int(ticks_per_step),
            print_tables=True,
        )
        vc_map = {int(v["verb_id"]): v for v in val_rep.get("verb_census") or []}
        print("\n[BC] Post-BC Val Survival Verb Fire Census (count / legal_steps, use%, mean/min logit, gap):")
        for vid in RARE_SURVIVAL_VERBS:
            vc = vc_map.get(vid, {})
            print(
                f"  {VERB_NAMES[vid]:20s}: {vc.get('count', 0):5d} / {vc.get('legal_steps', 0):6d} "
                f"({vc.get('use_when_legal_pct', 0.0):5.2f}% | mean={vc.get('mean_logit')} "
                f"min={vc.get('min_logit')} gap={vc.get('mean_legal_gap')} buried={vc.get('buried')})"
            )
        (out_p / "bc_val_report.json").write_text(json.dumps(val_rep, indent=2), encoding="utf-8")

    (out_p / "bc_collection_summary.json").write_text(
        json.dumps(bc_meta, indent=2), encoding="utf-8"
    )
    return bc_ckpt


def main() -> None:
    parser = argparse.ArgumentParser(description="Full-roster train-only Kickstart BC for combat_v2")
    parser.add_argument("--init-ckpt", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path(".local/combat_train/stage3_rev6_bc"))
    parser.add_argument("--priority-singles-eps", type=int, default=16)
    parser.add_argument("--other-singles-eps", type=int, default=8)
    parser.add_argument("--stage23-priority-eps", type=int, default=24)
    parser.add_argument("--stage23-other-eps", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lr-end", type=float, default=3e-5)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--num-threads", type=int, default=12)
    parser.add_argument("--eval-seeds", type=int, default=80)
    parser.add_argument("--ticks-per-step", type=int, default=3)
    parser.add_argument("--rtt", type=float, default=None)
    parser.add_argument("--rtt-jitter", type=float, default=None)
    parser.add_argument("--eval-rtt", type=float, default=None)
    parser.add_argument("--eval-rtt-jitter", type=float, default=None)
    parser.add_argument("--seed", type=int, default=888)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    out = run_kickstart_bc_pipeline(
        init_ckpt=args.init_ckpt,
        out_dir=args.out_dir,
        priority_singles_eps=args.priority_singles_eps,
        other_singles_eps=args.other_singles_eps,
        stage23_priority_eps=args.stage23_priority_eps,
        stage23_other_eps=args.stage23_other_eps,
        epochs=args.epochs,
        lr=args.lr,
        lr_end=args.lr_end,
        num_envs=args.num_envs,
        num_threads=args.num_threads,
        eval_seeds_per_tier=args.eval_seeds,
        ticks_per_step=args.ticks_per_step,
        rtt_mean_ms=args.rtt,
        rtt_jitter_ms=args.rtt_jitter,
        eval_rtt_ms=args.eval_rtt,
        eval_rtt_jitter_ms=args.eval_rtt_jitter,
        seed=args.seed,
        device_str=args.device,
    )
    print(f"[BC] Finished. Saved checkpoint: {out}", flush=True)


if __name__ == "__main__":
    main()
