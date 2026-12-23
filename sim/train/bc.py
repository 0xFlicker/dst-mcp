"""Behavior Cloning (BC) kickstart trainer over `.local/human-demos/run-*.jsonl`.

Trains the strictly client-visible `ActorNet` (196-float obs -> move_17, verb_18)
with sequence chunking (for GRU), masked verb loss (`ignore_index=-100`),
inverse-sqrt class balancing for rare high-leverage verbs, and live Behavior Runner
validation on held-out Day 9.74 World 7 seeds at 200ms RTT.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import VERB_ACTIONS, VERB_NAMES
from .dataset import HumanBCDataset, load_human_bc_dataset
from .eval import export_policy_replay, run_behavior_runner
from .model import ActorCritic, masked_logits, save_checkpoint


def _build_chunks(ds: HumanBCDataset, seq_len: int) -> list[tuple[int, int]]:
    """Build contiguous `(start, end)` chunks strictly within single human segments."""
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")
    chunks: list[tuple[int, int]] = []
    n = len(ds.seg_ids)
    i = 0
    while i < n:
        seg = ds.seg_ids[i]
        j = i
        while j < n and ds.seg_ids[j] == seg:
            j += 1
        # Slice [i..j) into contiguous chunks of length <= seq_len, preserving short tails
        # (e.g. terminal OPEN_CHEST steps) via the padded batch valid mask.
        pos = i
        while pos < j:
            end = min(j, pos + seq_len)
            if end > pos:
                chunks.append((pos, end))
            pos += seq_len
        i = j
    return chunks


def _compute_verb_class_weights(verb_targets: np.ndarray, max_weight: float = 8.0) -> torch.Tensor:
    """Inverse-sqrt class weights so rare strategic verbs (TOSS, DROP_LANTERN, CRAFT, EAT, CHEST)
    aren't drowned out by 95% NONE frames."""
    valid = verb_targets[verb_targets >= 0]
    counts = np.bincount(valid, minlength=VERB_ACTIONS).astype(np.float64)
    none_cnt = max(1.0, counts[0])
    w = np.ones((VERB_ACTIONS,), dtype=np.float32)
    for v in range(1, VERB_ACTIONS):
        if counts[v] > 0:
            w[v] = float(np.clip(np.sqrt(none_cnt / counts[v]) * 0.65, 1.5, max_weight))
        else:
            w[v] = 1.0
    return torch.from_numpy(w)


def train_bc(
    arch: str = "gru",
    hidden_dim: int = 256,
    epochs: int = 35,
    batch_size: int = 32,
    seq_len: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    obs_noise_std: float = 0.01,
    seed: int = 42,
    out_dir: Path | str = Path(".local/train/bc"),
    eval_seeds: int = 25,
    device_str: str = "cpu",
) -> Path:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(device_str)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    ds = load_human_bc_dataset()
    chunks = _build_chunks(ds, seq_len=seq_len)
    if not chunks:
        raise ValueError(f"No usable BC training chunks constructed (steps={len(ds.obs)}, seq_len={seq_len})")
    verb_class_w = _compute_verb_class_weights(ds.verb_targets).to(device)
    # Downweight STOP (0) so BC does not fall into a causal-confusion inertia lock at t=0.
    move_class_w = torch.ones((17,), dtype=torch.float32, device=device)
    move_class_w[0] = 0.35

    model = ActorCritic(hidden_dim=hidden_dim, arch=arch).to(device)
    optimizer = torch.optim.AdamW(model.actor.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.1)

    obs_all = torch.from_numpy(ds.obs)
    mv_all = torch.from_numpy(ds.move_targets)
    vb_all = torch.from_numpy(ds.verb_targets)
    vm_all = torch.from_numpy(ds.verb_masks)
    wt_all = torch.from_numpy(ds.weights)

    print(
        f"[BC] arch={arch} hidden={hidden_dim} steps={len(ds.obs)} chunks={len(chunks)} "
        f"epochs={epochs} lr={lr} device={device}"
    )
    print(
        "[BC] verb_weights="
        + ", ".join(f"{VERB_NAMES[i]}:{verb_class_w[i].item():.1f}" for i in range(VERB_ACTIONS) if ds.meta["verb_counts"][VERB_NAMES[i]] > 0)
    )

    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(chunks))
        loss_sum = 0.0
        mv_correct = 0
        mv_total = 0
        vb_correct = 0
        vb_total = 0
        nz_correct = 0
        nz_total = 0
        n_batches = 0

        for bi in range(0, len(order), batch_size):
            batch_ids = order[bi : bi + batch_size]
            B = len(batch_ids)
            max_t = max(chunks[idx][1] - chunks[idx][0] for idx in batch_ids)

            obs_b = torch.zeros((max_t, B, ds.obs.shape[1]), dtype=torch.float32)
            mv_b = torch.full((max_t, B), -100, dtype=torch.long)
            vb_b = torch.full((max_t, B), -100, dtype=torch.long)
            vm_b = torch.ones((max_t, B, VERB_ACTIONS), dtype=torch.uint8)
            wt_b = torch.zeros((max_t, B), dtype=torch.float32)
            pad_b = torch.zeros((max_t, B), dtype=torch.bool)

            for k, cid in enumerate(batch_ids):
                s, e = chunks[cid]
                L = e - s
                obs_b[:L, k] = obs_all[s:e]
                mv_b[:L, k] = mv_all[s:e]
                vb_b[:L, k] = vb_all[s:e]
                vm_b[:L, k] = vm_all[s:e]
                wt_b[:L, k] = wt_all[s:e]
                pad_b[:L, k] = True

            obs_b = obs_b.to(device)
            # Break causal-confusion inertia: mask Wilson's own velocity/moving flags (obs[3:6])
            # on 85% of BC steps so the policy must read AG/pillar/shadow geometry instead of copying vx/vz/mv!
            vel_drop = (torch.rand((max_t, B, 1), device=device) < 0.85)
            obs_b = obs_b.clone()
            obs_b[:, :, 3:6] = torch.where(vel_drop, torch.zeros_like(obs_b[:, :, 3:6]), obs_b[:, :, 3:6])
            if obs_noise_std > 0.0:
                obs_b = obs_b + torch.randn_like(obs_b) * obs_noise_std
            mv_b = mv_b.to(device)
            vb_b = vb_b.to(device)
            vm_b = vm_b.to(device)
            wt_b = wt_b.to(device)
            pad_b = pad_b.to(device)

            m_logits, v_logits, _ = model.actor.forward_sequence(obs_b, dones_seq=None, init_h=None)
            v_masked = masked_logits(v_logits, vm_b)

            # Weighted move cross-entropy (with STOP downweighting)
            mv_ce = F.cross_entropy(
                m_logits.reshape(-1, m_logits.shape[-1]),
                mv_b.reshape(-1),
                ignore_index=-100,
                reduction="none",
            ).reshape(max_t, B)
            mv_valid = pad_b & (mv_b >= 0)
            mv_eff_w = wt_b * move_class_w[mv_b.clamp_min(0)] * mv_valid
            mv_loss = (mv_ce * mv_eff_w).sum() / mv_eff_w.sum().clamp_min(1.0)

            # Weighted masked verb cross-entropy with class balancing
            vb_ce = F.cross_entropy(
                v_masked.reshape(-1, v_masked.shape[-1]),
                vb_b.reshape(-1),
                ignore_index=-100,
                reduction="none",
            ).reshape(max_t, B)
            vb_valid = pad_b & (vb_b >= 0)
            vb_cls_w = verb_class_w[vb_b.clamp_min(0)]
            vb_eff_w = wt_b * vb_cls_w * vb_valid
            vb_loss = (vb_ce * vb_eff_w).sum() / vb_eff_w.sum().clamp_min(1.0)

            loss = mv_loss + 1.5 * vb_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.actor.parameters(), 1.0)
            optimizer.step()

            with torch.no_grad():
                loss_sum += float(loss.item())
                n_batches += 1
                m_pred = m_logits.argmax(dim=-1)
                v_pred = v_masked.argmax(dim=-1)
                mv_correct += int(((m_pred == mv_b) & mv_valid).sum().item())
                mv_total += int(mv_valid.sum().item())
                vb_correct += int(((v_pred == vb_b) & vb_valid).sum().item())
                vb_total += int(vb_valid.sum().item())
                nz_mask = vb_valid & (vb_b > 0)
                nz_correct += int(((v_pred == vb_b) & nz_mask).sum().item())
                nz_total += int(nz_mask.sum().item())

        scheduler.step()
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            elapsed = time.perf_counter() - t0
            print(
                f"  epoch {ep:2d}/{epochs} ({elapsed:5.1f}s) | loss={loss_sum/max(1,n_batches):.4f} | "
                f"mv_acc={100*mv_correct/max(1,mv_total):.1f}% | "
                f"vb_acc={100*vb_correct/max(1,vb_total):.1f}% | "
                f"non_none_vb_acc={100*nz_correct/max(1,nz_total):.1f}%"
            )

    ckpt_path = out_path / f"bc_{arch}.pt"
    # Run online Behavior Runner retention check on held-out Day 9.74 val seeds (both deterministic & stochastic!)
    rep_det = run_behavior_runner(
        label=f"BC-{arch} (det)",
        agent_kind="policy",
        model=model,
        device=device,
        split="val",
        rtt_ms=200.0,
        deterministic=True,
        max_seeds_per_queue=eval_seeds,
        print_tables=True,
    )
    rep_sto = run_behavior_runner(
        label=f"BC-{arch} (sto)",
        agent_kind="policy",
        model=model,
        device=device,
        split="val",
        rtt_ms=200.0,
        deterministic=False,
        max_seeds_per_queue=eval_seeds,
        print_tables=True,
    )
    save_checkpoint(
        ckpt_path,
        model,
        metadata={
            "stage": "bc",
            "arch": arch,
            "hidden_dim": hidden_dim,
            "epochs": epochs,
            "dataset_steps": int(len(ds.obs)),
            "val_det": rep_det["overall"],
            "val_sto": rep_sto["overall"],
        },
    )
    (out_path / f"bc_{arch}_eval.json").write_text(
        json.dumps({"det": rep_det, "sto": rep_sto}, indent=2), encoding="utf-8"
    )
    replay_path = out_path.parent / "replays" / f"bc_{arch}_seed10000.json"
    st = export_policy_replay(
        model=model,
        agent_kind="policy",
        seed=10_000,
        spawn_spiders=True,
        rtt_ms=200.0,
        out_path=replay_path,
        label=f"bc_{arch}_seed10000",
        device=device,
        deterministic=False,
    )
    print(
        f"[BC] Saved checkpoint -> {ckpt_path} | replay -> {replay_path} "
        f"(ag_dmg={st['ag_damage']:.0f}, t={st['sim_secs']:.1f}s)"
    )
    return ckpt_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Behavior Cloning kickstart for dst-ag-sim")
    parser.add_argument("--arch", default="gru", choices=["mlp", "gru"])
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default=".local/train/bc")
    parser.add_argument("--eval-seeds", type=int, default=25)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    train_bc(
        arch=args.arch,
        hidden_dim=args.hidden_dim,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        lr=args.lr,
        seed=args.seed,
        out_dir=args.out_dir,
        eval_seeds=args.eval_seeds,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
