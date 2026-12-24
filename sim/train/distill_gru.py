"""Harvest clean winning trajectories from a teacher checkpoint (e.g. MLP-256 `b768v6_r5_mps/best.pt`)
on strictly disjoint training seeds and distill into a fresh recurrent `GRU-256` student via
Behavior Cloning + soft-logit KL distillation + optional human-demo utility-verb mixing.

Preserves all Truth Gate invariants:
- Disjoint seed space (`seed >= DISTILL_SEED_BASE = 5_000_000`), never touching Val or Locked Test.
- Strictly client-visible 196-float actor observations (`load_critic=False` on teacher).
- Portable CPU-serialized checkpoint with `EXPECTED_OBS_SCHEMA_HASH` & `EXPECTED_ENGINE_FINGERPRINT`.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from . import (
    EXPECTED_ENGINE_FINGERPRINT,
    EXPECTED_OBS_SCHEMA_HASH,
    MOVE_ACTIONS,
    OBS_DIM,
    VERB_ACTIONS,
    VERB_NAMES,
)
from .dataset import (
    V_CRAFT_HAT,
    V_EAT_BLUECAP,
    V_EAT_GLOWBERRY,
    V_PICKUP_TORCH,
    V_TOSS_TORCH,
    load_human_bc_dataset,
)
from .env import ArenaVecEnv, SimConfigSpec
from .eval import run_behavior_runner
from .model import ActorCritic, load_checkpoint, masked_logits, save_checkpoint

# Strictly disjoint from Val (10k..20k), Test (30k..40k), and standard PPO train (1M..2M).
DISTILL_SEED_BASE = 5_000_000
UTILITY_VERBS = (V_EAT_GLOWBERRY, V_EAT_BLUECAP, V_CRAFT_HAT, V_TOSS_TORCH, V_PICKUP_TORCH)


@dataclass
class HarvestedDataset:
    obs: np.ndarray           # float32 [N, 196]
    move_probs: np.ndarray    # float32 [N, 17]
    verb_probs: np.ndarray    # float32 [N, 18]
    move_acts: np.ndarray     # int64   [N]
    verb_acts: np.ndarray     # int64   [N]
    verb_masks: np.ndarray    # uint8   [N, 18]
    ep_ids: np.ndarray        # int32   [N]
    meta: dict


@torch.no_grad()
def harvest_clean_wins(
    teacher_ckpt: Path | str,
    *,
    target_wins: int = 120,
    max_episodes: int = 1200,
    min_hp: float = 20.0,
    max_ag_hits: int = 5,
    max_tent_hits: int = 4,
    num_envs: int = 64,
    num_threads: int = 12,
    device_str: str = "cpu",
    deterministic: bool = False,
    rtt_mean_ms: float = 200.0,
    rtt_jitter_ms: float = 35.0,
    seed_base: int = DISTILL_SEED_BASE,
    cache_path: Optional[Path | str] = None,
    allow_prior_rev_teacher: bool = False,
) -> HarvestedDataset:
    """Roll out a teacher policy across disjoint training seeds and keep clean `ChestOpened` wins."""
    device = torch.device(device_str)
    teacher = _load_distill_teacher(
        teacher_ckpt,
        device=device,
        allow_prior_rev_teacher=allow_prior_rev_teacher,
    )

    kept_obs: list[np.ndarray] = []
    kept_mp: list[np.ndarray] = []
    kept_vp: list[np.ndarray] = []
    kept_ma: list[np.ndarray] = []
    kept_va: list[np.ndarray] = []
    kept_vm: list[np.ndarray] = []
    kept_ep: list[np.ndarray] = []
    kept_stats: list[dict] = []

    total_eps = 0
    total_wins = 0
    batch_idx = 0
    t0 = time.perf_counter()

    while len(kept_stats) < target_wins and total_eps < max_episodes:
        spawn_spiders = (batch_idx % 2 == 0)
        batch_n = min(num_envs, max_episodes - total_eps)
        seeds = [seed_base + batch_idx * 1000 + i for i in range(batch_n)]
        batch_idx += 1

        cfg = SimConfigSpec(
            randomize=False,
            spawn_spiders=spawn_spiders,
            require_chest_open=True,
            auto_reset=False,
            rtt_mean_ms=rtt_mean_ms,
            rtt_jitter_ms=rtt_jitter_ms,
            rtt_min_ms=max(100.0, rtt_mean_ms - rtt_jitter_ms),
            rtt_max_ms=rtt_mean_ms + rtt_jitter_ms,
        )

        ep_obs: list[list[np.ndarray]] = [[] for _ in range(batch_n)]
        ep_mp: list[list[np.ndarray]] = [[] for _ in range(batch_n)]
        ep_vp: list[list[np.ndarray]] = [[] for _ in range(batch_n)]
        ep_ma: list[list[int]] = [[] for _ in range(batch_n)]
        ep_va: list[list[int]] = [[] for _ in range(batch_n)]
        ep_vm: list[list[np.ndarray]] = [[] for _ in range(batch_n)]
        ep_done_stats: list[Optional[dict]] = [None] * batch_n

        with ArenaVecEnv(num_envs=batch_n, num_threads=min(num_threads, batch_n), config=cfg, with_critic_extra=False) as env:
            obs, _, mm, vm = env.reset(seeds)
            alive = np.ones((batch_n,), dtype=bool)
            h_actor = teacher.actor.init_hidden(batch_n, device)

            for _ in range(9050):
                if not np.any(alive):
                    break
                obs_t = torch.from_numpy(obs).to(device)
                mm_t = torch.from_numpy(mm).to(device)
                vm_t = torch.from_numpy(vm).to(device)
                mp_t, vp_t, h_actor, _ = teacher.act_probs(obs_t, mm_t, vm_t, h_actor)
                if deterministic:
                    ma_t = mp_t.argmax(dim=-1)
                    va_t = vp_t.argmax(dim=-1)
                else:
                    ma_t = torch.multinomial(mp_t, 1).squeeze(-1)
                    va_t = torch.multinomial(vp_t, 1).squeeze(-1)

                mp_np = mp_t.cpu().numpy().astype(np.float32)
                vp_np = vp_t.cpu().numpy().astype(np.float32)
                ma_np = ma_t.cpu().numpy().astype(np.uint8)
                va_np = va_t.cpu().numpy().astype(np.uint8)

                for i in np.nonzero(alive)[0]:
                    ep_obs[i].append(obs[i].copy())
                    ep_mp[i].append(mp_np[i])
                    ep_vp[i].append(vp_np[i])
                    ep_ma[i].append(int(ma_np[i]))
                    ep_va[i].append(int(va_np[i]))
                    ep_vm[i].append(vm[i].copy())

                obs, _, _, _, _, mm, vm, done_stats = env.step(ma_np, va_np, collect_stats=True)
                for st in done_stats:
                    idx = st["env_idx"]
                    if alive[idx]:
                        ep_done_stats[idx] = st
                        alive[idx] = False

        for i in range(batch_n):
            st = ep_done_stats[i]
            if st is None:
                continue
            total_eps += 1
            if st["outcome"] == 2:  # ChestOpened
                total_wins += 1
                clean = (
                    st["wilson_hp_end"] >= min_hp
                    and st["ag_hits_taken"] <= max_ag_hits
                    and st["tentacle_hits_taken"] <= max_tent_hits
                )
                if clean and len(ep_obs[i]) >= 16 and len(kept_stats) < target_wins:
                    ep_id = len(kept_stats)
                    n_t = len(ep_obs[i])
                    kept_obs.append(np.asarray(ep_obs[i], dtype=np.float32))
                    kept_mp.append(np.asarray(ep_mp[i], dtype=np.float32))
                    kept_vp.append(np.asarray(ep_vp[i], dtype=np.float32))
                    kept_ma.append(np.asarray(ep_ma[i], dtype=np.int64))
                    kept_va.append(np.asarray(ep_va[i], dtype=np.int64))
                    kept_vm.append(np.asarray(ep_vm[i], dtype=np.uint8))
                    kept_ep.append(np.full((n_t,), ep_id, dtype=np.int32))
                    kept_stats.append(
                        {
                            "ep_id": ep_id,
                            "seed": int(st["seed"]),
                            "spiders": bool(spawn_spiders),
                            "steps": n_t,
                            "sim_secs": round(float(st["sim_secs"]), 1),
                            "hp_end": round(float(st["wilson_hp_end"]), 1),
                            "ag_hits": int(st["ag_hits_taken"]),
                            "sh_hits": int(st["shadow_hits_taken"]),
                            "tn_hits": int(st["tentacle_hits_taken"]),
                        }
                    )

        elapsed = time.perf_counter() - t0
        print(
            f"[harvest] eps={total_eps}/{max_episodes} wins={total_wins} "
            f"clean_kept={len(kept_stats)}/{target_wins} ({elapsed:.1f}s)",
            flush=True,
        )

    if not kept_obs:
        raise RuntimeError(
            f"Teacher {teacher_ckpt} produced 0 clean wins in {total_eps} episodes "
            f"(min_hp={min_hp}, max_ag_hits={max_ag_hits}, max_tent_hits={max_tent_hits})"
        )

    obs_arr = np.concatenate(kept_obs, axis=0)
    mp_arr = np.concatenate(kept_mp, axis=0)
    vp_arr = np.concatenate(kept_vp, axis=0)
    ma_arr = np.concatenate(kept_ma, axis=0)
    va_arr = np.concatenate(kept_va, axis=0)
    vm_arr = np.concatenate(kept_vm, axis=0)
    ep_arr = np.concatenate(kept_ep, axis=0)
    meta = {
        "teacher_ckpt": str(teacher_ckpt),
        "obs_schema_hash": EXPECTED_OBS_SCHEMA_HASH,
        "engine_fingerprint": EXPECTED_ENGINE_FINGERPRINT,
        "total_episodes": total_eps,
        "total_wins": total_wins,
        "clean_wins": len(kept_stats),
        "num_steps": int(obs_arr.shape[0]),
        "mean_hp_end": round(float(np.mean([s["hp_end"] for s in kept_stats])), 1),
        "mean_ag_hits": round(float(np.mean([s["ag_hits"] for s in kept_stats])), 2),
        "mean_tn_hits": round(float(np.mean([s["tn_hits"] for s in kept_stats])), 2),
        "episodes": kept_stats,
    }

    if cache_path is not None:
        cp = Path(cache_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cp,
            obs=obs_arr,
            move_probs=mp_arr,
            verb_probs=vp_arr,
            move_acts=ma_arr,
            verb_acts=va_arr,
            verb_masks=vm_arr,
            ep_ids=ep_arr,
            meta_json=np.array(json.dumps(meta)),
        )

    return HarvestedDataset(
        obs=obs_arr,
        move_probs=mp_arr,
        verb_probs=vp_arr,
        move_acts=ma_arr,
        verb_acts=va_arr,
        verb_masks=vm_arr,
        ep_ids=ep_arr,
        meta=meta,
    )


def _slice_episode_chunks(ep_ids: np.ndarray, seq_len: int) -> list[tuple[int, int]]:
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")
    chunks: list[tuple[int, int]] = []
    n = len(ep_ids)
    i = 0
    while i < n:
        eid = ep_ids[i]
        j = i
        while j < n and ep_ids[j] == eid:
            j += 1
        pos = i
        while pos < j:
            end = min(j, pos + seq_len)
            if end > pos:
                chunks.append((pos, end))
            pos += seq_len
        i = j
    return chunks


def distill_to_gru(
    dataset: HarvestedDataset,
    *,
    hidden_dim: int = 256,
    arch: str = "gru",
    epochs: int = 12,
    batch_size: int = 64,
    seq_len: int = 128,
    lr: float = 1e-3,
    kl_weight: float = 0.65,
    human_mix_weight: float = 0.15,
    unbury_bias: float = -1.25,
    device_str: str = "cuda",
    seed: int = 42,
    out_dir: Path | str = Path(".local/train/distill/gru256_from_r5"),
    eval_seeds: int = 50,
    demos_dir: Optional[Path | str] = Path(".local/human-demos"),
) -> Path:
    """Distill harvested clean winning rollouts (+ optional human utility demos) into a GRU student."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(device_str if (device_str != "cuda" or torch.cuda.is_available()) else "cpu")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    chunks = _slice_episode_chunks(dataset.ep_ids, seq_len=seq_len)
    if not chunks:
        raise ValueError("No episode chunks built from harvested dataset")

    # Optional human-demo auxiliary pool (keeps BLUECAP, GLOWBERRY, TOSS_TORCH, CRAFT_HAT alive!)
    h_obs = h_mv = h_vb = h_vm = h_wt = None
    h_chunks: list[tuple[int, int]] = []
    if human_mix_weight > 0.0 and demos_dir is not None and Path(demos_dir).is_dir():
        try:
            hds = load_human_bc_dataset(demos_dir=demos_dir)
            h_obs = torch.from_numpy(hds.obs)
            h_mv = torch.from_numpy(hds.move_targets)
            h_vb = torch.from_numpy(hds.verb_targets)
            h_vm = torch.from_numpy(hds.verb_masks)
            # Boost human utility verbs that r5_mps buried (BLUECAP, GLOWBERRY, TOSS_TORCH, PICKUP_TORCH, CRAFT_HAT).
            util_boost = np.ones((len(hds.obs),), dtype=np.float32)
            for uv in UTILITY_VERBS:
                util_boost[hds.verb_targets == uv] = 5.0
            h_wt = torch.from_numpy(hds.weights * util_boost)
            h_chunks = _slice_episode_chunks(hds.seg_ids, seq_len=min(seq_len, 64))
            print(f"[distill] Mixed in human demos: {len(hds.obs)} steps ({len(h_chunks)} chunks, weight={human_mix_weight})")
        except Exception as exc:
            print(f"[distill] Skipping human demo mix ({exc})")

    obs_all = torch.from_numpy(dataset.obs)
    mp_all = torch.from_numpy(dataset.move_probs)
    vp_all = torch.from_numpy(dataset.verb_probs)
    ma_all = torch.from_numpy(dataset.move_acts)
    va_all = torch.from_numpy(dataset.verb_acts)
    vm_all = torch.from_numpy(dataset.verb_masks)

    model = ActorCritic(hidden_dim=hidden_dim, arch=arch).to(device)
    optimizer = torch.optim.AdamW(model.actor.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.1)

    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    print(
        f"[distill] arch={arch} hidden={hidden_dim} teacher_steps={len(dataset.obs)} "
        f"chunks={len(chunks)} seq_len={seq_len} epochs={epochs} device={device}",
        flush=True,
    )

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(chunks))
        loss_sum = 0.0
        mv_acc_n = 0
        vb_acc_n = 0
        tot_n = 0
        n_batches = 0

        for bi in range(0, len(order), batch_size):
            b_ids = order[bi : bi + batch_size]
            B = len(b_ids)
            max_t = max(chunks[idx][1] - chunks[idx][0] for idx in b_ids)

            obs_b = torch.zeros((max_t, B, OBS_DIM), dtype=torch.float32)
            mp_b = torch.zeros((max_t, B, MOVE_ACTIONS), dtype=torch.float32)
            vp_b = torch.zeros((max_t, B, VERB_ACTIONS), dtype=torch.float32)
            ma_b = torch.full((max_t, B), -100, dtype=torch.long)
            va_b = torch.full((max_t, B), -100, dtype=torch.long)
            vm_b = torch.ones((max_t, B, VERB_ACTIONS), dtype=torch.uint8)
            pad_b = torch.zeros((max_t, B), dtype=torch.bool)

            for k, cid in enumerate(b_ids):
                s, e = chunks[cid]
                L = e - s
                obs_b[:L, k] = obs_all[s:e]
                mp_b[:L, k] = mp_all[s:e]
                vp_b[:L, k] = vp_all[s:e]
                ma_b[:L, k] = ma_all[s:e]
                va_b[:L, k] = va_all[s:e]
                vm_b[:L, k] = vm_all[s:e]
                pad_b[:L, k] = True

            obs_b = obs_b.to(device)
            mp_b = mp_b.to(device)
            vp_b = vp_b.to(device)
            ma_b = ma_b.to(device)
            va_b = va_b.to(device)
            vm_b = vm_b.to(device)
            pad_b = pad_b.to(device)
            pad_f = pad_b.to(dtype=torch.float32)
            denom = pad_f.sum().clamp_min(1.0)

            m_logits, v_logits, _ = model.actor.forward_sequence(obs_b, dones_seq=None, init_h=None)
            v_masked = masked_logits(v_logits, vm_b)

            m_logp = F.log_softmax(m_logits, dim=-1)
            v_logp = F.log_softmax(v_masked, dim=-1)

            # Soft distribution cross-entropy (equivalent to KL up to constant) + hard action CE
            m_soft = -(mp_b * m_logp).sum(dim=-1)
            v_soft = -(vp_b * v_logp).sum(dim=-1)
            soft_loss = ((m_soft + 1.4 * v_soft) * pad_f).sum() / denom

            m_ce = F.cross_entropy(m_logits.reshape(-1, MOVE_ACTIONS), ma_b.reshape(-1), ignore_index=-100, reduction="none").reshape(max_t, B)
            v_ce = F.cross_entropy(v_masked.reshape(-1, VERB_ACTIONS), va_b.reshape(-1), ignore_index=-100, reduction="none").reshape(max_t, B)
            hard_loss = ((m_ce + 1.4 * v_ce) * pad_f).sum() / denom

            loss = kl_weight * soft_loss + (1.0 - kl_weight) * hard_loss

            # Auxiliary human-demo batch to preserve utility verbs (bluecap, glowberry, toss_torch, craft_hat)
            if h_chunks and h_obs is not None and h_mv is not None and h_vb is not None and h_vm is not None and h_wt is not None:
                hb = min(16, len(h_chunks))
                h_ids = rng.integers(0, len(h_chunks), size=hb)
                h_max_t = max(h_chunks[int(idx)][1] - h_chunks[int(idx)][0] for idx in h_ids)
                ho = torch.zeros((h_max_t, hb, OBS_DIM), dtype=torch.float32)
                hm = torch.full((h_max_t, hb), -100, dtype=torch.long)
                hv = torch.full((h_max_t, hb), -100, dtype=torch.long)
                hmk = torch.ones((h_max_t, hb, VERB_ACTIONS), dtype=torch.uint8)
                hwt = torch.zeros((h_max_t, hb), dtype=torch.float32)
                hpd = torch.zeros((h_max_t, hb), dtype=torch.bool)
                for k, cid in enumerate(h_ids):
                    s, e = h_chunks[int(cid)]
                    L = e - s
                    ho[:L, k] = h_obs[s:e]
                    hm[:L, k] = h_mv[s:e]
                    hv[:L, k] = h_vb[s:e]
                    hmk[:L, k] = h_vm[s:e]
                    hwt[:L, k] = h_wt[s:e]
                    hpd[:L, k] = True
                ho, hm, hv, hmk, hwt, hpd = ho.to(device), hm.to(device), hv.to(device), hmk.to(device), hwt.to(device), hpd.to(device)
                hm_l, hv_l, _ = model.actor.forward_sequence(ho, dones_seq=None, init_h=None)
                hv_m = masked_logits(hv_l, hmk)
                h_mce = F.cross_entropy(hm_l.reshape(-1, MOVE_ACTIONS), hm.reshape(-1), ignore_index=-100, reduction="none").reshape(h_max_t, hb)
                h_vce = F.cross_entropy(hv_m.reshape(-1, VERB_ACTIONS), hv.reshape(-1), ignore_index=-100, reduction="none").reshape(h_max_t, hb)
                h_mv_ok = hpd & (hm >= 0)
                h_vb_ok = hpd & (hv >= 0)
                h_loss = (
                    (h_mce * hwt * h_mv_ok).sum() / (hwt * h_mv_ok).sum().clamp_min(1.0)
                    + 1.5 * (h_vce * hwt * h_vb_ok).sum() / (hwt * h_vb_ok).sum().clamp_min(1.0)
                )
                loss = loss + human_mix_weight * h_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.actor.parameters(), 1.0)
            optimizer.step()

            with torch.no_grad():
                loss_sum += float(loss.item())
                n_batches += 1
                mv_acc_n += int(((m_logits.argmax(dim=-1) == ma_b) & pad_b).sum().item())
                vb_acc_n += int(((v_masked.argmax(dim=-1) == va_b) & pad_b).sum().item())
                tot_n += int(pad_b.sum().item())

        scheduler.step()
        if ep == 1 or ep % 2 == 0 or ep == epochs:
            print(
                f"  epoch {ep:2d}/{epochs} ({time.perf_counter() - t0:5.1f}s) | "
                f"loss={loss_sum/max(1,n_batches):.4f} | "
                f"mv_acc={100*mv_acc_n/max(1,tot_n):.1f}% | vb_acc={100*vb_acc_n/max(1,tot_n):.1f}%",
                flush=True,
            )

    if unbury_bias is not None:
        unburied = model.actor.unbury_verb_biases(min_bias=unbury_bias)
        print(f"[distill] Surgical logit unburying (min_bias={unbury_bias}): unburied={unburied} verbs", flush=True)

    # Evaluate on held-out Day 9.74 validation queues (CPU rollout for speed on small eval)
    eval_dev = torch.device("cpu")
    eval_model = ActorCritic(hidden_dim=hidden_dim, arch=arch).to(eval_dev)
    eval_model.actor.load_state_dict({k: v.detach().cpu() for k, v in model.actor.state_dict().items()})
    eval_model.eval()
    rep_det = run_behavior_runner(
        label=f"Distilled-{arch}-{hidden_dim} (det)",
        agent_kind="policy",
        model=eval_model,
        device=eval_dev,
        split="val",
        rtt_ms=200.0,
        deterministic=True,
        max_seeds_per_queue=eval_seeds,
        print_tables=True,
    )

    ckpt_path = out_path / f"distill_{arch}_{hidden_dim}.pt"
    save_checkpoint(
        ckpt_path,
        eval_model,
        metadata={
            "stage": "distill",
            "arch": arch,
            "hidden_dim": hidden_dim,
            "epochs": epochs,
            "teacher_meta": dataset.meta,
            "human_mix_weight": human_mix_weight,
            "unbury_bias": unbury_bias,
            "val_det": rep_det["overall"],
        },
    )
    (out_path / "distill_eval.json").write_text(json.dumps(rep_det, indent=2), encoding="utf-8")
    print(
        f"[distill] Saved {ckpt_path} | Val Win={rep_det['overall']['win_rate']*100:.1f}% "
        f"Kill={rep_det['overall']['ag_kill_rate']*100:.1f}% P2={rep_det['overall']['phase2_rate']*100:.1f}% "
        f"Dmg={rep_det['overall']['mean_ag_dmg']:.0f}",
        flush=True,
    )
    return ckpt_path


def _load_distill_teacher(
    teacher_ckpt: Path | str,
    device: torch.device,
    allow_prior_rev_teacher: bool = False,
) -> ActorCritic:
    """Load strictly client-visible teacher actor for distillation.

    Never relaxes `EXPECTED_OBS_SCHEMA_HASH`; when `allow_prior_rev_teacher=True`, allows distilling
    from a prior simulator revision teacher (e.g. rev 6 MLP -> rev 7 GRU) while the distilled
    student is always saved and validated under current `EXPECTED_ENGINE_FINGERPRINT`.
    """
    if not allow_prior_rev_teacher:
        teacher, _ = load_checkpoint(teacher_ckpt, device=device, load_critic=False)
        teacher.eval()
        return teacher
    ck = torch.load(teacher_ckpt, map_location=device, weights_only=True)
    if ck.get("obs_schema_hash") != EXPECTED_OBS_SCHEMA_HASH:
        raise ValueError(
            f"Teacher obs_schema_hash mismatch: {ck.get('obs_schema_hash')} != {EXPECTED_OBS_SCHEMA_HASH:016x}"
        )
    teacher = ActorCritic(
        hidden_dim=int(ck["hidden_dim"]),
        arch=str(ck["arch"]),
        obs_dim=int(ck.get("obs_dim", OBS_DIM)),
    ).to(device)
    teacher.actor.load_state_dict(ck["actor_state_dict"])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


def _clean_rev9_teacher_verb_probs(
    obs_t: torch.Tensor,
    vm_t: torch.Tensor,
    t_vp: torch.Tensor,
) -> torch.Tensor:
    """Filter rev-9-incompatible teacher habits out of soft verb distributions.

    1. Never teach `ATTACK_AG` (verb 1) while holding a torch (`obs[:, 13] > 0.5`);
       redirect removed mass to `EQUIP_HAMBAT` (verb 4) when legal, else renormalize.
    2. Never teach `CRAFT_TORCH` (verb 12) when already carrying or having an active
       ground torch (`obs[:, 18]*3 + sum(ground_torches) >= 0.9`); renormalize legal verbs.
    """
    vp = t_vp.clone()
    vm_b = vm_t.to(dtype=torch.bool)
    holding_torch = obs_t[:, 13] > 0.5
    if bool(holding_torch.any()):
        removed_atk = torch.where(holding_torch, vp[:, 1], torch.zeros_like(vp[:, 1]))
        vp[:, 1] = torch.where(holding_torch, torch.zeros_like(vp[:, 1]), vp[:, 1])
        can_bat = holding_torch & vm_b[:, 4]
        vp[:, 4] = torch.where(can_bat, vp[:, 4] + removed_atk, vp[:, 4])

    gt_cnt = (
        (obs_t[:, 156] > 0.5).to(dtype=obs_t.dtype)
        + (obs_t[:, 160] > 0.5).to(dtype=obs_t.dtype)
        + (obs_t[:, 164] > 0.5).to(dtype=obs_t.dtype)
        + (obs_t[:, 168] > 0.5).to(dtype=obs_t.dtype)
    )
    has_torch = (obs_t[:, 18] * 3.0 + gt_cnt) >= 0.9
    if bool(has_torch.any()):
        vp[:, 12] = torch.where(has_torch, torch.zeros_like(vp[:, 12]), vp[:, 12])

    vp = torch.where(vm_b, vp, torch.zeros_like(vp))
    row_sum = vp.sum(dim=-1, keepdim=True)
    empty = row_sum.squeeze(-1) <= 1e-8
    if bool(empty.any()):
        vp[empty] = 0.0
        vp[empty, 0] = 1.0
        row_sum = vp.sum(dim=-1, keepdim=True)
    return vp / row_sum


def dagger_distill_to_gru(
    teacher_ckpt: Path | str,
    *,
    hidden_dim: int = 256,
    arch: str = "gru",
    rounds: int = 60,
    num_envs: int = 512,
    num_threads: int = 12,
    rollout_len: int = 128,
    train_epochs: int = 3,
    num_minibatches: int = 8,
    lr: float = 8e-4,
    teacher_beta_frac: float = 0.25,
    allow_prior_rev_teacher: bool = False,
    clean_rev9_teacher: bool = False,
    device_str: str = "cuda",
    seed: int = 42,
    out_dir: Path | str = Path(".local/train/distill/gru256_v7_dagger"),
    eval_seeds: int = 50,
) -> Path:
    """On-policy DAgger KL distillation from a teacher (e.g. MLP-256) into a recurrent GRU-256.

    Eliminates offline BC covariate shift and `init_h=None` boundary mismatch by rolling out the
    student continuously with exact `prev_done` hidden resets while the teacher labels every
    visited client-visible state with exact legal action probabilities.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(device_str if (device_str != "cuda" or torch.cuda.is_available()) else "cpu")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    teacher = _load_distill_teacher(teacher_ckpt, device=device, allow_prior_rev_teacher=allow_prior_rev_teacher)
    student = ActorCritic(hidden_dim=hidden_dim, arch=arch).to(device)
    if teacher.arch == arch and teacher.hidden_dim == hidden_dim:
        student.actor.load_state_dict(teacher.actor.state_dict())
        print(f"[dagger] Warm-started full student.actor from matching teacher ({teacher.arch}-{teacher.hidden_dim})", flush=True)
    elif teacher.hidden_dim == hidden_dim:
        student.actor.enc.load_state_dict(teacher.actor.enc.state_dict())
        print(f"[dagger] Warm-started student.actor.enc from teacher ({teacher.arch}-{teacher.hidden_dim})", flush=True)

    optimizer = torch.optim.AdamW(student.actor.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, rounds), eta_min=lr * 0.1)

    n_on = num_envs // 2
    n_off = num_envs - n_on
    cfg_on = SimConfigSpec(
        randomize=False, spawn_spiders=True, require_chest_open=True, auto_reset=True,
        rtt_mean_ms=200.0, rtt_jitter_ms=25.0, rtt_min_ms=150.0, rtt_max_ms=250.0,
    )
    cfg_off = SimConfigSpec(
        randomize=False, spawn_spiders=False, require_chest_open=True, auto_reset=True,
        rtt_mean_ms=200.0, rtt_jitter_ms=25.0, rtt_min_ms=150.0, rtt_max_ms=250.0,
    )
    t_on = max(1, num_threads // 2)
    t_off = max(1, num_threads - t_on)
    n_splits = min(num_envs, max(1, num_minibatches))

    b_obs = torch.zeros((rollout_len, num_envs, OBS_DIM), dtype=torch.float32, device=device)
    b_mm = torch.zeros((rollout_len, num_envs, MOVE_ACTIONS), dtype=torch.uint8, device=device)
    b_vm = torch.zeros((rollout_len, num_envs, VERB_ACTIONS), dtype=torch.uint8, device=device)
    b_pd = torch.zeros((rollout_len, num_envs), dtype=torch.float32, device=device)
    b_tmp = torch.zeros((rollout_len, num_envs, MOVE_ACTIONS), dtype=torch.float32, device=device)
    b_tvp = torch.zeros((rollout_len, num_envs, VERB_ACTIONS), dtype=torch.float32, device=device)

    t0 = time.perf_counter()
    print(
        f"[dagger] arch={arch}-{hidden_dim} rounds={rounds} N={num_envs} T={rollout_len} "
        f"({rounds * num_envs * rollout_len:,} on-policy steps) device={device}",
        flush=True,
    )

    with (
        ArenaVecEnv(num_envs=n_on, num_threads=t_on, config=cfg_on, with_critic_extra=False) as env_on,
        ArenaVecEnv(num_envs=n_off, num_threads=t_off, config=cfg_off, with_critic_extra=False) as env_off,
    ):
        s_on = np.arange(DISTILL_SEED_BASE + seed * 10_000, DISTILL_SEED_BASE + seed * 10_000 + n_on, dtype=np.uint64)
        s_off = np.arange(DISTILL_SEED_BASE + seed * 10_000 + n_on, DISTILL_SEED_BASE + seed * 10_000 + num_envs, dtype=np.uint64)
        o1, _, m1, v1 = env_on.reset(s_on)
        o2, _, m2, v2 = env_off.reset(s_off)
        obs_np = np.concatenate([o1, o2], axis=0)
        mm_np = np.concatenate([m1, m2], axis=0)
        vm_np = np.concatenate([v1, v2], axis=0)

        # Light episode stagger so envs cover P1/P2/late-game uniformly from round 1
        stagger_rng = np.random.default_rng(seed + 99)
        for s_i in range(60):
            act_m = (np.arange(num_envs) % 60) > s_i
            mv_s = np.where(act_m, stagger_rng.integers(0, MOVE_ACTIONS, size=num_envs), 0).astype(np.uint8)
            vb_s = np.zeros((num_envs,), dtype=np.uint8)
            o1, _, _, _, _, m1, v1, _ = env_on.step(mv_s[:n_on], vb_s[:n_on], collect_stats=False)
            o2, _, _, _, _, m2, v2, _ = env_off.step(mv_s[n_on:], vb_s[n_on:], collect_stats=False)
            obs_np = np.concatenate([o1, o2], axis=0)
            mm_np = np.concatenate([m1, m2], axis=0)
            vm_np = np.concatenate([v1, v2], axis=0)

        h_stu = student.actor.init_hidden(num_envs, device)
        h_tea = teacher.actor.init_hidden(num_envs, device)
        prev_done = torch.zeros((num_envs,), dtype=torch.float32, device=device)

        for rd in range(1, rounds + 1):
            beta = max(0.0, 1.0 - (rd - 1) / max(1.0, rounds * teacher_beta_frac))
            init_h_stu = h_stu.detach().clone() if h_stu is not None else None
            student.eval()
            with torch.no_grad():
                for t in range(rollout_len):
                    obs_t = torch.from_numpy(obs_np).to(device)
                    mm_t = torch.from_numpy(mm_np).to(device)
                    vm_t = torch.from_numpy(vm_np).to(device)
                    if h_stu is not None:
                        rm = (1.0 - prev_done).view(1, num_envs, 1)
                        h_stu = h_stu * rm
                    if h_tea is not None:
                        rm = (1.0 - prev_done).view(1, num_envs, 1)
                        h_tea = h_tea * rm

                    b_obs[t] = obs_t
                    b_mm[t] = mm_t
                    b_vm[t] = vm_t
                    b_pd[t] = prev_done

                    t_mp, t_vp, h_tea, _ = teacher.act_probs(obs_t, mm_t, vm_t, h_tea)
                    if clean_rev9_teacher:
                        t_vp = _clean_rev9_teacher_verb_probs(obs_t, vm_t, t_vp)
                    s_mp, s_vp, h_stu, _ = student.act_probs(obs_t, mm_t, vm_t, h_stu)
                    b_tmp[t] = t_mp
                    b_tvp[t] = t_vp

                    use_t = (torch.rand((num_envs,), device=device) < beta).unsqueeze(-1)
                    act_mp = torch.where(use_t, t_mp, s_mp)
                    act_vp = torch.where(use_t, t_vp, s_vp)
                    ma = torch.multinomial(act_mp, 1).squeeze(-1).cpu().numpy().astype(np.uint8)
                    va = torch.multinomial(act_vp, 1).squeeze(-1).cpu().numpy().astype(np.uint8)

                    o1, _, _, d1, _, m1, v1, _ = env_on.step(ma[:n_on], va[:n_on], collect_stats=False)
                    o2, _, _, d2, _, m2, v2, _ = env_off.step(ma[n_on:], va[n_on:], collect_stats=False)
                    obs_np = np.concatenate([o1, o2], axis=0)
                    mm_np = np.concatenate([m1, m2], axis=0)
                    vm_np = np.concatenate([v1, v2], axis=0)
                    prev_done = torch.from_numpy(np.concatenate([d1, d2], axis=0).astype(np.float32)).to(device)

            student.train()
            loss_sum = 0.0
            mv_acc_sum = 0.0
            vb_acc_sum = 0.0
            nb = 0
            for _ in range(train_epochs):
                perm = torch.randperm(num_envs, device=device)
                for idx in torch.tensor_split(perm, n_splits):
                    mb_h = init_h_stu[:, idx].contiguous() if init_h_stu is not None else None
                    ml, vl, _ = student.actor.forward_sequence(b_obs[:, idx], b_pd[:, idx], mb_h)
                    m_lp = F.log_softmax(masked_logits(ml, b_mm[:, idx]), dim=-1)
                    v_lp = F.log_softmax(masked_logits(vl, b_vm[:, idx]), dim=-1)
                    t_mp_mb = b_tmp[:, idx]
                    t_vp_mb = b_tvp[:, idx]
                    # Pure KL(pi_teacher || pi_student) = sum p_t * (log p_t - log p_s)
                    m_kl = (t_mp_mb * (t_mp_mb.clamp_min(1e-8).log() - m_lp)).sum(dim=-1).mean()
                    v_kl = (t_vp_mb * (t_vp_mb.clamp_min(1e-8).log() - v_lp)).sum(dim=-1).mean()
                    loss = m_kl + 1.5 * v_kl

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(student.actor.parameters(), 1.0)
                    optimizer.step()

                    with torch.no_grad():
                        loss_sum += float(loss.item())
                        mv_acc_sum += float((m_lp.argmax(dim=-1) == t_mp_mb.argmax(dim=-1)).float().mean().item())
                        vb_acc_sum += float((v_lp.argmax(dim=-1) == t_vp_mb.argmax(dim=-1)).float().mean().item())
                        nb += 1

            scheduler.step()
            if rd == 1 or rd % 10 == 0 or rd == rounds:
                print(
                    f"  [dagger] rd {rd:2d}/{rounds} ({time.perf_counter()-t0:5.1f}s) beta={beta:.2f} | "
                    f"kl={loss_sum/max(1,nb):.4f} | mv_acc={100*mv_acc_sum/max(1,nb):.1f}% | vb_acc={100*vb_acc_sum/max(1,nb):.1f}%",
                    flush=True,
                )

    eval_dev = torch.device("cpu")
    eval_model = ActorCritic(hidden_dim=hidden_dim, arch=arch).to(eval_dev)
    eval_model.actor.load_state_dict({k: v.detach().cpu() for k, v in student.actor.state_dict().items()})
    eval_model.eval()
    rep_det = run_behavior_runner(
        label=f"DAgger-{arch}-{hidden_dim} (det)",
        agent_kind="policy",
        model=eval_model,
        device=eval_dev,
        split="val",
        rtt_ms=200.0,
        deterministic=True,
        max_seeds_per_queue=eval_seeds,
        print_tables=True,
    )
    ckpt_path = out_path / f"dagger_{arch}_{hidden_dim}.pt"
    save_checkpoint(
        ckpt_path,
        eval_model,
        metadata={
            "stage": "dagger_distill",
            "arch": arch,
            "hidden_dim": hidden_dim,
            "rounds": rounds,
            "teacher_ckpt": str(teacher_ckpt),
            "val_det": rep_det["overall"],
        },
    )
    (out_path / "dagger_eval.json").write_text(json.dumps(rep_det, indent=2), encoding="utf-8")
    print(
        f"[dagger] Saved {ckpt_path} | Val Win={rep_det['overall']['win_rate']*100:.1f}% "
        f"Kill={rep_det['overall']['ag_kill_rate']*100:.1f}% P2={rep_det['overall']['phase2_rate']*100:.1f}% "
        f"Dmg={rep_det['overall']['mean_ag_dmg']:.0f}",
        flush=True,
    )
    return ckpt_path


def load_harvested_cache(cache_path: Path | str) -> HarvestedDataset:
    """Load a cached `.npz` harvested dataset and enforce obs_schema_hash + engine_fingerprint locks."""
    cp = Path(cache_path)
    with np.load(cp, allow_pickle=False) as z:
        meta = json.loads(str(z["meta_json"]))
        schema = meta.get("obs_schema_hash")
        fp = meta.get("engine_fingerprint")
        if schema != EXPECTED_OBS_SCHEMA_HASH:
            raise ValueError(
                f"Harvested cache {cp} obs_schema_hash mismatch: "
                f"got {schema!r}, expected 0x{EXPECTED_OBS_SCHEMA_HASH:016x}"
            )
        if fp != EXPECTED_ENGINE_FINGERPRINT:
            raise ValueError(
                f"Harvested cache {cp} engine_fingerprint mismatch: "
                f"got {fp!r}, expected 0x{EXPECTED_ENGINE_FINGERPRINT:016x}"
            )
        return HarvestedDataset(
            obs=z["obs"].astype(np.float32),
            move_probs=z["move_probs"].astype(np.float32),
            verb_probs=z["verb_probs"].astype(np.float32),
            move_acts=z["move_acts"].astype(np.int64),
            verb_acts=z["verb_acts"].astype(np.int64),
            verb_masks=z["verb_masks"].astype(np.uint8),
            ep_ids=z["ep_ids"].astype(np.int32),
            meta=meta,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Harvest clean teacher wins and distill into GRU-256")
    parser.add_argument("--teacher-ckpt", type=Path, default=None)
    parser.add_argument("--target-wins", type=int, default=120)
    parser.add_argument("--max-episodes", type=int, default=1200)
    parser.add_argument("--min-hp", type=float, default=20.0)
    parser.add_argument("--max-ag-hits", type=int, default=5)
    parser.add_argument("--max-tent-hits", type=int, default=4)
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--num-threads", type=int, default=12)
    parser.add_argument("--arch", default="gru", choices=["mlp", "gru"])
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--human-mix-weight", type=float, default=0.15)
    parser.add_argument("--unbury-bias", type=float, default=-1.25)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--eval-seeds", type=int, default=50)
    parser.add_argument("--out-dir", type=Path, default=Path(".local/train/distill/gru256_from_r5"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--harvest-only", action="store_true", help="Only harvest and cache teacher wins, skip training")
    parser.add_argument("--from-cache", type=Path, default=None, help="Load previously harvested .npz cache instead of rolling out teacher")
    parser.add_argument("--dagger", action="store_true", help="Run on-policy DAgger KL distillation directly in simulator")
    parser.add_argument("--rounds", type=int, default=60)
    parser.add_argument("--rollout-len", type=int, default=128)
    parser.add_argument("--allow-prior-rev-teacher", action="store_true", help="Allow teacher from prior sim rev (same obs_schema_hash)")
    parser.add_argument("--clean-rev9-teacher", action="store_true", help="Filter torch-AG and torch-overcraft from teacher labels during DAgger")
    args = parser.parse_args()

    if args.dagger:
        if args.teacher_ckpt is None:
            parser.error("--dagger requires --teacher-ckpt")
        dagger_distill_to_gru(
            args.teacher_ckpt,
            hidden_dim=args.hidden_dim,
            arch=args.arch,
            rounds=args.rounds,
            num_envs=args.num_envs,
            num_threads=args.num_threads,
            rollout_len=args.rollout_len,
            lr=args.lr,
            allow_prior_rev_teacher=args.allow_prior_rev_teacher,
            clean_rev9_teacher=args.clean_rev9_teacher,
            device_str=args.device,
            seed=args.seed,
            out_dir=args.out_dir,
            eval_seeds=args.eval_seeds,
        )
        return

    if args.seq_len <= 0:
        parser.error(f"--seq-len must be a positive integer, got {args.seq_len}")
    if args.from_cache is None and args.teacher_ckpt is None:
        parser.error("Specify either --teacher-ckpt or --from-cache")
    cache_path = args.from_cache if args.from_cache is not None else (args.out_dir / "harvested_wins.npz")
    if args.from_cache is not None:
        ds = load_harvested_cache(cache_path)
        meta = ds.meta
        print(f"[distill] Loaded cached dataset {cache_path}: {len(ds.obs)} steps ({meta.get('clean_wins')} clean wins)", flush=True)
    else:
        ds = harvest_clean_wins(
            args.teacher_ckpt,
            target_wins=args.target_wins,
            max_episodes=args.max_episodes,
            min_hp=args.min_hp,
            max_ag_hits=args.max_ag_hits,
            max_tent_hits=args.max_tent_hits,
            num_envs=args.num_envs,
            num_threads=args.num_threads,
            device_str="cpu",
            deterministic=False,
            cache_path=cache_path,
            allow_prior_rev_teacher=args.allow_prior_rev_teacher,
        )
    if args.harvest_only:
        print(f"[harvest] Saved cache -> {cache_path} ({len(ds.obs)} steps, {ds.meta['clean_wins']} clean wins)", flush=True)
        return
    distill_to_gru(
        ds,
        hidden_dim=args.hidden_dim,
        arch=args.arch,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        lr=args.lr,
        human_mix_weight=args.human_mix_weight,
        unbury_bias=args.unbury_bias,
        device_str=args.device,
        seed=args.seed,
        out_dir=args.out_dir,
        eval_seeds=args.eval_seeds,
    )


if __name__ == "__main__":
    main()
