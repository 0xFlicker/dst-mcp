"""PyTorch MPS training pipeline for 1:1 tile DST Overworld & Caves MapUNets.

Usage:
  .local/venv/bin/python -m map_model.train --shard surface --epochs 40 --batch-size 8
  .local/venv/bin/python -m map_model.train --shard caves --epochs 40 --batch-size 8
  .local/venv/bin/python -m map_model.train --shard surface --smoke
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ._lifecycle import arm_parent_exit_watchdog
from .fog_sim import DSTMapDataset
from .taxonomy import PAD_SIZE, TAXONOMY_HASH, TILE_VOCAB_SIZE, get_shard_spec
from .unet import MapUNet, count_parameters

DEFAULT_DATASET_DIR = Path(__file__).resolve().parent.parent / ".local" / "map_dataset"
DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / ".local" / "map_model"


def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def supports_bf16(device: torch.device) -> bool:
    """Return True only when the selected accelerator supports BF16 autocast."""
    if device.type == "mps":
        mps_backend = getattr(torch.backends, "mps", None)
        return bool(mps_backend is not None and mps_backend.is_available())
    if device.type == "cuda":
        fn = getattr(torch.cuda, "is_bf16_supported", None)
        if not (torch.cuda.is_available() and callable(fn)):
            return False
        with torch.cuda.device(device):
            return bool(fn())
    return False


class PoiTargetSmoother(nn.Module):
    """Fast GPU/MPS separable Gaussian dilation for sparse POI target channels."""

    def __init__(self, sigmas: Sequence[float]) -> None:
        super().__init__()
        self.sigmas = tuple(float(s) for s in sigmas)
        max_r = max((int(math.ceil(s * 3.0)) for s in self.sigmas if s > 0), default=1)
        k_size = 2 * max_r + 1
        xs = torch.arange(-max_r, max_r + 1, dtype=torch.float32)
        kernels = []
        for s in self.sigmas:
            if s <= 0.0:
                k = torch.zeros(k_size, dtype=torch.float32)
                k[max_r] = 1.0
            else:
                k = torch.exp(-0.5 * (xs / s) ** 2)
                k = k / k.max()
            kernels.append(k)
        k1d = torch.stack(kernels, dim=0)  # [C, K]
        self.pad = max_r
        self.register_buffer("kx", k1d[:, None, None, :])  # [C, 1, 1, K]
        self.register_buffer("ky", k1d[:, None, :, None])  # [C, 1, K, 1]

    @torch.no_grad()
    def forward(self, poi_raw: torch.Tensor) -> torch.Tensor:
        c = poi_raw.shape[1]
        h = F.conv2d(poi_raw, self.kx, padding=(0, self.pad), groups=c)
        out = F.conv2d(h, self.ky, padding=(self.pad, 0), groups=c)
        return out.clamp(0.0, 1.0)


def compute_loss(
    biome_logits: torch.Tensor,
    poi_logits: torch.Tensor,
    biome_target: torch.Tensor,
    poi_target: torch.Tensor,
    valid_mask: torch.Tensor,
    revealed_mask: torch.Tensor,
    fog_weight: float = 3.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Multi-task fog-weighted loss: BCE + SoftDice for biomes, Focal BCE for POIs."""
    # Spatial weight: 0 outside valid 425x425 region, 1 on revealed, fog_weight in fog
    unrevealed = (1.0 - revealed_mask) * valid_mask
    spatial_w = valid_mask * (1.0 + (fog_weight - 1.0) * unrevealed)  # [B, H, W]
    w_exp = spatial_w.unsqueeze(1)  # [B, 1, H, W]
    w_denom = w_exp.sum().clamp_min(1.0)

    # 1. Biome BCE + Soft Dice
    biome_bce_raw = F.binary_cross_entropy_with_logits(biome_logits, biome_target, reduction="none")
    biome_bce = (biome_bce_raw * w_exp).sum() / (w_denom * biome_logits.shape[1])

    biome_probs = torch.sigmoid(biome_logits)
    inter = (biome_probs * biome_target * w_exp).sum(dim=(0, 2, 3))
    denom = ((biome_probs + biome_target) * w_exp).sum(dim=(0, 2, 3)) + 1.0
    biome_dice = 1.0 - (2.0 * inter + 1.0) / denom
    biome_dice_loss = biome_dice.mean()

    # 2. POI Focal-weighted BCE (handles severe sparsity for singletons like pigking / minotaur)
    poi_bce_raw = F.binary_cross_entropy_with_logits(poi_logits, poi_target, reduction="none")
    poi_probs = torch.sigmoid(poi_logits)
    # Continuous focal factor |y - p|^2 + positive boost so rare POIs are never collapsed to 0
    focal_mod = (poi_target - poi_probs).abs().pow(2.0)
    pos_boost = 1.0 + 9.0 * poi_target
    poi_loss = (poi_bce_raw * focal_mod * pos_boost * w_exp).sum() / (w_denom * poi_logits.shape[1])

    total = biome_bce + 0.5 * biome_dice_loss + 4.0 * poi_loss
    return total, {
        "total": float(total.detach().item()),
        "biome_bce": float(biome_bce.detach().item()),
        "biome_dice": float(biome_dice_loss.detach().item()),
        "poi_focal": float(poi_loss.detach().item()),
    }


@torch.no_grad()
def evaluate_fog_metrics(
    model: MapUNet,
    loader: DataLoader,
    device: torch.device,
    shard: str,
    smoother: PoiTargetSmoother,
    use_bf16: bool = True,
) -> Dict[str, float]:
    """Evaluate biome IoU and rare-POI peak localization error strictly on unrevealed fog tiles."""
    model.eval()
    spec = get_shard_spec(shard)
    num_biomes = len(spec.biomes)
    inter_b = np.zeros(num_biomes, dtype=np.float64)
    union_b = np.zeros(num_biomes, dtype=np.float64)

    key_pois = (
        ("poi_pigking", "poi_pighouse", "poi_gold_rock", "poi_grass", "poi_oasis", "poi_dragonfly")
        if spec.shard == "surface"
        else ("poi_ancient_guardian", "poi_ancient_altar", "poi_lightbulb", "poi_glowberry", "poi_lichen")
    )
    key_poi_indices = {name: spec.pois.index(name) for name in key_pois if name in spec.pois}
    peak_dists: Dict[str, List[float]] = {name: [] for name in key_poi_indices}

    total_loss = 0.0
    n_batches = 0
    autocast_ctx = (
        torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16)
        if use_bf16 and device.type in ("mps", "cuda")
        else torch.amp.autocast(device_type="cpu", enabled=False)
    )

    for batch in loader:
        tv = batch["tile_vocab"].to(device)
        cf = batch["cont_feats"].to(device)
        bt = batch["biome_target"].to(device)
        pt_raw = batch["poi_target"].to(device)
        pt = smoother(pt_raw)
        vm = batch["valid_mask"].to(device)
        rm = batch["revealed_mask"].to(device)

        with autocast_ctx:
            b_logits, p_logits = model(tv, cf)
            loss, _ = compute_loss(b_logits.float(), p_logits.float(), bt, pt, vm, rm)

        total_loss += float(loss.item())
        n_batches += 1

        fog = ((1.0 - rm) * vm).cpu().numpy() > 0.5  # [B, H, W]
        b_pred = (torch.sigmoid(b_logits.float()).cpu().numpy() >= 0.5)
        b_true = (bt.cpu().numpy() >= 0.5)
        for bi in range(num_biomes):
            p_m = b_pred[:, bi] & fog
            t_m = b_true[:, bi] & fog
            inter_b[bi] += float((p_m & t_m).sum())
            union_b[bi] += float((p_m | t_m).sum())

        p_prob = torch.sigmoid(p_logits.float()).cpu().numpy()
        # Use raw binary POI coordinates (never Gaussian halos) for localization error
        p_true_raw = pt_raw.cpu().numpy()
        bsz = p_prob.shape[0]
        for pname, pidx in key_poi_indices.items():
            for b in range(bsz):
                fog_b = fog[b]
                true_mask = (p_true_raw[b, pidx] > 0.5) & fog_b
                if not np.any(true_mask):
                    continue
                ty_arr, tx_arr = np.nonzero(true_mask)
                masked_prob = p_prob[b, pidx] * fog_b
                flat_idx = int(np.argmax(masked_prob))
                py_pred, px_pred = divmod(flat_idx, masked_prob.shape[1])
                d_min = float(np.hypot(ty_arr - py_pred, tx_arr - px_pred).min())
                peak_dists[pname].append(d_min)

    ious = np.where(union_b > 0, inter_b / np.maximum(union_b, 1.0), np.nan)
    metrics: Dict[str, float] = {
        "val_loss": total_loss / max(n_batches, 1),
        "fog_biome_miou": float(np.nanmean(ious)),
    }
    for pname, dists in peak_dists.items():
        if dists:
            metrics[f"peak_dist_{pname}"] = float(np.mean(dists))
    return metrics


def save_checkpoint(
    path: Path,
    model: MapUNet,
    shard: str,
    epoch: int,
    metrics: Dict[str, float],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    spec = get_shard_spec(shard)
    payload = {
        "shard": spec.shard,
        "taxonomy_hash": TAXONOMY_HASH,
        "pad_size": PAD_SIZE,
        "biomes": list(spec.biomes),
        "pois": list(spec.pois),
        "model_config": model.config,
        "epoch": epoch,
        "metrics": metrics,
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
    }
    tmp = path.with_suffix(".tmp.pt")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_checkpoint(
    path: str | Path,
    device: torch.device | str = "cpu",
    expected_shard: Optional[str] = None,
) -> Tuple[MapUNet, Dict[str, object]]:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Invalid checkpoint payload in {path}.")
    if ckpt.get("taxonomy_hash") != TAXONOMY_HASH:
        raise ValueError(
            f"Checkpoint taxonomy_hash {ckpt.get('taxonomy_hash')!r} != current {TAXONOMY_HASH!r}"
        )
    if int(ckpt.get("pad_size", -1)) != PAD_SIZE:
        raise ValueError(
            f"Checkpoint pad_size {ckpt.get('pad_size')!r} != current {PAD_SIZE!r}"
        )
    shard = str(ckpt.get("shard", ""))
    spec = get_shard_spec(shard)
    if expected_shard is not None and spec.shard != expected_shard:
        raise ValueError(
            f"Checkpoint {path} is for shard {spec.shard!r}, expected {expected_shard!r}."
        )
    if tuple(ckpt.get("biomes", ())) != spec.biomes or tuple(ckpt.get("pois", ())) != spec.pois:
        raise ValueError(f"Checkpoint {path} channel ordering does not match {spec.shard!r} taxonomy.")
    cfg = ckpt["model_config"]
    if (
        int(cfg["num_biomes"]) != len(spec.biomes)
        or int(cfg["num_pois"]) != len(spec.pois)
        or int(cfg["cont_channels"]) != 6 + len(spec.pois)
        or int(cfg["tile_vocab_size"]) != TILE_VOCAB_SIZE
    ):
        raise ValueError(f"Checkpoint {path} model_config dimensions mismatch {spec.shard!r}.")
    model = MapUNet(
        cont_channels=int(cfg["cont_channels"]),
        num_biomes=int(cfg["num_biomes"]),
        num_pois=int(cfg["num_pois"]),
        tile_vocab_size=int(cfg["tile_vocab_size"]),
        tile_embed_dim=int(cfg["tile_embed_dim"]),
        channels=tuple(cfg["channels"]),
        bottleneck_layers=int(cfg["bottleneck_layers"]),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt


def _positive_int(raw: str) -> int:
    val = int(raw)
    if val < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1 (got {val})")
    return val


def _non_negative_int(raw: str) -> int:
    val = int(raw)
    if val < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0 (got {val})")
    return val


def _positive_float(raw: str) -> float:
    val = float(raw)
    if not math.isfinite(val) or val <= 0.0:
        raise argparse.ArgumentTypeError(f"must be finite and > 0 (got {raw!r})")
    return val


def _configure_cuda_device(device: torch.device) -> None:
    """Select active CUDA device only when an explicit GPU index is provided."""
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"non-standard JSON constant {token!r}")


def _sanitize_history_row(row: Dict[str, object]) -> Dict[str, object]:
    """Convert nonfinite optional float metrics (e.g. NaN mIoU on empty fog) to None for strict JSON."""
    return {
        k: (None if isinstance(v, float) and not math.isfinite(v) else v)
        for k, v in row.items()
    }


def _resolve_history_path(out_dir: Path, shard: str, resume: Optional[Path], start_epoch: int) -> Path:
    """Return a non-destructive history file path, validating any existing history on resume."""
    base_hist = out_dir / f"{shard}_history.json"
    if resume is None or not (base_hist.exists() or base_hist.is_symlink()):
        return base_hist
    try:
        raw = base_hist.read_text(encoding="utf-8")
        parsed = json.loads(raw, parse_constant=_reject_json_constant)
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"Existing history file {base_hist} could not be read or parsed as JSON ({exc}). "
            "Fix or move it before resuming."
        ) from exc
    if not isinstance(parsed, list):
        raise ValueError(
            f"Existing history file {base_hist} must contain a JSON list (got {type(parsed).__name__}). "
            "Fix or move it before resuming."
        )
    # Preserve prior history intact to avoid duplicate epochs / ambiguous lineage on resume
    seq = 1
    while True:
        cand = out_dir / f"{shard}_history_resume_ep{start_epoch}_{seq}.json"
        if not (cand.exists() or cand.is_symlink()):
            return cand
        seq += 1


def make_lr_lambda(total_epochs: int, warmup_epochs: int = 0, min_ratio: float = 0.05):
    """Linear warmup from 0.1x -> 1.0x followed by cosine decay to min_ratio."""
    total = max(1, int(total_epochs))
    warmup = max(0, min(int(warmup_epochs), total - 1))

    def _lr_factor(epoch_idx: int) -> float:
        if warmup > 0 and epoch_idx < warmup:
            return 0.1 + 0.9 * (epoch_idx / warmup)
        if total <= warmup + 1:
            return 1.0
        progress = min(1.0, max(0.0, (epoch_idx - warmup) / (total - warmup - 1)))
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))

    return _lr_factor


def main(argv: Optional[Sequence[str]] = None) -> int:
    arm_parent_exit_watchdog()
    parser = argparse.ArgumentParser(description="Train 1:1 tile DST MapUNet.")
    parser.add_argument("--shard", choices=("surface", "caves"), required=True)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--resume", type=Path, default=None, help="Existing .pt checkpoint to warm-start/resume from.")
    parser.add_argument("--epochs", type=_positive_int, default=30)
    parser.add_argument("--batch-size", type=_positive_int, default=8)
    parser.add_argument(
        "--grad-accum",
        type=_positive_int,
        default=1,
        help="Micro-batches per optimizer step (effective batch size = batch_size * grad_accum).",
    )
    parser.add_argument("--lr", type=_positive_float, default=1.5e-3)
    parser.add_argument("--warmup-epochs", type=_non_negative_int, default=0)
    parser.add_argument("--workers", type=_non_negative_int, default=4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Fast 2-epoch smoke run.")
    args = parser.parse_args(argv)

    splits_file = args.dataset_dir / "splits.json"
    if not splits_file.is_file():
        raise FileNotFoundError(f"Missing {splits_file}. Run map_model.generate_maps first.")
    splits = json.loads(splits_file.read_text(encoding="utf-8"))
    if splits.get("taxonomy_hash") != TAXONOMY_HASH:
        raise ValueError(
            f"Splits manifest taxonomy_hash {splits.get('taxonomy_hash')!r} != current {TAXONOMY_HASH!r}. "
            "Regenerate dataset with `npm run map:generate`."
        )
    if args.shard not in splits:
        raise ValueError(f"Shard {args.shard!r} not found in {splits_file}")

    shard_dir = args.dataset_dir / args.shard
    train_paths = [shard_dir / name for name in splits[args.shard]["train"]]
    val_paths = [shard_dir / name for name in splits[args.shard]["val"]]
    if not train_paths or not val_paths:
        raise ValueError(f"Empty train ({len(train_paths)}) or val ({len(val_paths)}) split for {args.shard!r}.")
    out_dir = args.out_dir / "smoke" if args.smoke else args.out_dir
    if args.smoke:
        train_paths = train_paths[:16]
        val_paths = val_paths[:4]
        args.epochs = 2
        args.batch_size = min(args.batch_size, 4)

    device = select_device(args.device)
    _configure_cuda_device(device)
    use_bf16 = (not args.no_bf16) and supports_bf16(device)
    spec = get_shard_spec(args.shard)

    train_ds = DSTMapDataset(train_paths, args.shard, augment=True, poi_obs_dropout=0.25)
    val_ds = DSTMapDataset(val_paths, args.shard, augment=False, poi_obs_dropout=0.0, fixed_seed=9001)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
        pin_memory=False,
        drop_last=len(train_ds) >= args.batch_size,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=min(2, args.workers),
        persistent_workers=min(2, args.workers) > 0,
        pin_memory=False,
    )

    smoother = PoiTargetSmoother(spec.poi_sigmas).to(device)
    start_epoch = 0
    best_val = float("inf")
    if args.resume is not None:
        model, prev_ckpt = load_checkpoint(args.resume, device=device, expected_shard=args.shard)
        start_epoch = int(prev_ckpt.get("epoch", 0))
        hist_path = _resolve_history_path(out_dir, args.shard, args.resume, start_epoch)
        init_val = evaluate_fog_metrics(model, val_loader, device, args.shard, smoother, use_bf16=use_bf16)
        init_val_loss = init_val["val_loss"]
        if not math.isfinite(init_val_loss):
            raise RuntimeError(
                f"Resumed checkpoint {args.resume} (epoch={start_epoch}) produced nonfinite baseline "
                f"validation loss ({init_val_loss}); aborting to preserve existing checkpoint and history."
            )
        best_val = float(init_val_loss)
        init_peaks = " ".join(
            f"{k.replace('peak_dist_poi_', '')}={v:.1f}t"
            for k, v in init_val.items()
            if k.startswith("peak_dist_")
        )
        print(
            f"[{args.shard}] Resumed from {args.resume} (epoch={start_epoch}) | "
            f"baseline val={best_val:.4f} fog_mIoU={init_val['fog_biome_miou']:.3f} {init_peaks}",
            flush=True,
        )
    else:
        model = MapUNet(
            cont_channels=train_ds.cont_channels,
            num_biomes=len(spec.biomes),
            num_pois=len(spec.pois),
        ).to(device)
        hist_path = _resolve_history_path(out_dir, args.shard, None, start_epoch)
    eff_bs = args.batch_size * args.grad_accum
    print(
        f"[{args.shard}] MapUNet params={count_parameters(model):,} | "
        f"device={device} bf16={use_bf16} | train={len(train_ds)} val={len(val_ds)} | "
        f"epochs={args.epochs} (start={start_epoch}) bs={args.batch_size}x{args.grad_accum} (eff={eff_bs}) "
        f"lr={args.lr:.2e} warmup={args.warmup_epochs} history={hist_path.name}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=make_lr_lambda(args.epochs, args.warmup_epochs, min_ratio=0.05)
    )

    saved_any = False
    saw_finite_val = False
    ckpt_path = out_dir / f"{args.shard}_unet.pt"
    history: List[Dict[str, object]] = []

    num_batches = len(train_loader)
    if num_batches == 0:
        raise ValueError(f"Train DataLoader produced 0 batches (train={len(train_ds)}, bs={args.batch_size}).")

    for run_ep in range(1, args.epochs + 1):
        global_epoch = start_epoch + run_ep
        lr_used = float(optimizer.param_groups[0]["lr"])
        t0 = time.monotonic()
        model.train()
        running = {"total": 0.0, "biome_bce": 0.0, "biome_dice": 0.0, "poi_focal": 0.0}
        n_steps = 0
        window_steps = 1

        for b_idx, batch in enumerate(train_loader):
            if b_idx % args.grad_accum == 0:
                optimizer.zero_grad(set_to_none=True)
                window_steps = min(args.grad_accum, num_batches - b_idx)

            tv = batch["tile_vocab"].to(device)
            cf = batch["cont_feats"].to(device)
            bt = batch["biome_target"].to(device)
            pt = smoother(batch["poi_target"].to(device))
            vm = batch["valid_mask"].to(device)
            rm = batch["revealed_mask"].to(device)

            if use_bf16:
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                    b_logits, p_logits = model(tv, cf)
                    loss, parts = compute_loss(b_logits.float(), p_logits.float(), bt, pt, vm, rm)
            else:
                b_logits, p_logits = model(tv, cf)
                loss, parts = compute_loss(b_logits, p_logits, bt, pt, vm, rm)

            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                raise RuntimeError(f"Nonfinite training loss encountered at epoch {global_epoch}: {loss.item()}")
            (loss / window_steps).backward()

            is_window_end = ((b_idx + 1) % args.grad_accum == 0) or ((b_idx + 1) == num_batches)
            if is_window_end:
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                if not torch.isfinite(grad_norm):
                    optimizer.zero_grad(set_to_none=True)
                    raise RuntimeError(f"Nonfinite gradient norm encountered at epoch {global_epoch}: {grad_norm.item()}")
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            for k, v in parts.items():
                running[k] += v
            n_steps += 1

        scheduler.step()
        train_avg = {k: v / max(n_steps, 1) for k, v in running.items()}
        val_metrics = evaluate_fog_metrics(model, val_loader, device, args.shard, smoother, use_bf16=use_bf16)
        dt = time.monotonic() - t0

        peak_summary = " ".join(
            f"{k.replace('peak_dist_poi_', '')}={v:.1f}t"
            for k, v in val_metrics.items()
            if k.startswith("peak_dist_")
        )
        print(
            f"[{args.shard}] ep {global_epoch:02d} ({run_ep:02d}/{args.epochs}, {dt:.1f}s) "
            f"lr={lr_used:.2e} train={train_avg['total']:.4f} val={val_metrics['val_loss']:.4f} "
            f"fog_mIoU={val_metrics['fog_biome_miou']:.3f} {peak_summary}",
            flush=True,
        )

        val_loss = val_metrics["val_loss"]
        if not math.isfinite(val_loss):
            raise RuntimeError(f"Nonfinite validation loss encountered at epoch {global_epoch}: {val_loss}")
        saw_finite_val = True
        if val_loss < best_val:
            best_val = val_loss
            save_checkpoint(ckpt_path, model, args.shard, global_epoch, val_metrics)
            saved_any = True

        row: Dict[str, object] = _sanitize_history_row(
            {"epoch": global_epoch, "lr": lr_used, "sec": round(dt, 1), **train_avg, **val_metrics}
        )
        if args.resume is not None:
            row["resumed_from"] = str(args.resume)
            row["resumed_epoch"] = start_epoch
        history.append(row)
        # Persist strict JSON every epoch so long runs can be monitored live
        hist_payload = json.dumps(history, indent=2, allow_nan=False) + "\n"
        hist_path.parent.mkdir(parents=True, exist_ok=True)
        hist_tmp = hist_path.with_suffix(".tmp.json")
        hist_tmp.write_text(hist_payload, encoding="utf-8")
        hist_tmp.replace(hist_path)

    if not saw_finite_val or (args.resume is None and not saved_any):
        raise RuntimeError(f"Training completed without producing a finite validation checkpoint for {args.shard!r}.")
    if saved_any:
        print(f"[{args.shard}] Best val_loss={best_val:.4f} saved to {ckpt_path}")
    else:
        print(f"[{args.shard}] Finished without beating resumed best val_loss={best_val:.4f} (kept prior checkpoint).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
