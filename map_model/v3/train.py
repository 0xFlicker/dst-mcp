"""PyTorch MPS/CUDA training pipeline for MapUNet v3 (isolated from v2).

Logs v3-specific scientific diagnostics every epoch:
  - Caves: `poi_labyrinth_gateway` peak dist, `biome_labyrinth_approach` fog IoU,
    `biome_toadstool_mud`/`biome_toadstool_cave` IoU, and `toadstool` 3-site top-3
    recall + post-revealing-1 remaining-2-site recall!
  - Surface: forest sub-type IoUs (`moonstone_forest`, `mandrake_forest`,
    `pig_village`, `deep_forest`), `livingtree`/`mandrake`/`junkyard`/`terrarium`
    peak dists, AND Ocean Brier gain over a spatial-prior baseline so honest
    uncertainty is preserved when coastline cues have weak/no predictive power!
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
from torch.utils.data import DataLoader

from .._lifecycle import arm_parent_exit_watchdog
from ..frontier_planner import extract_top_peaks
from ..train import (
    PoiTargetSmoother,
    _configure_cuda_device,
    _non_negative_int,
    _positive_float,
    _positive_int,
    _sanitize_history_row,
    compute_loss,
    make_lr_lambda,
    select_device,
    supports_bf16,
)
from ..unet import MapUNet, count_parameters
from .fog_sim import DSTMapDatasetV3
from .generate_maps import DEFAULT_DATASET_DIR_V3
from .taxonomy import (
    FORMAT_VERSION_V3,
    OCEAN_EVAL_POIS_V3,
    PAD_SIZE,
    TAXONOMY_HASH_V3,
    TILE_VOCAB_SIZE,
    get_shard_spec_v3,
)

DEFAULT_MODEL_DIR_V3 = Path(__file__).resolve().parent.parent.parent / ".local" / "map_model" / "v3"


@torch.no_grad()
def evaluate_fog_metrics_v3(
    model: MapUNet,
    loader: DataLoader,
    device: torch.device,
    shard: str,
    smoother: PoiTargetSmoother,
    use_bf16: bool = True,
) -> Dict[str, float]:
    """Evaluate v3 biome IoU, POI localization, Toadstool 3-site recall & Ocean gain."""
    model.eval()
    spec = get_shard_spec_v3(shard)
    num_biomes = len(spec.biomes)
    b_idx_map = {n: i for i, n in enumerate(spec.biomes)}
    p_idx_map = {n: i for i, n in enumerate(spec.pois)}
    inter_b = np.zeros(num_biomes, dtype=np.float64)
    union_b = np.zeros(num_biomes, dtype=np.float64)

    key_pois = (
        (
            "poi_pigking",
            "poi_pighouse",
            "poi_gold_rock",
            "poi_livingtree",
            "poi_mandrake",
            "poi_junkyard",
            "poi_terrarium",
            "poi_moonbase",
            "poi_crabking",
            "poi_pearl",
            "poi_moon_quay",
            "poi_mangroves",
        )
        if spec.shard == "surface"
        else (
            "poi_ancient_guardian",
            "poi_labyrinth_gateway",
            "poi_ancient_altar",
            "poi_toadstool",
            "poi_lightbulb",
            "poi_glowberry",
            "poi_lichen",
        )
    )
    key_poi_indices = {name: p_idx_map[name] for name in key_pois if name in p_idx_map}
    peak_dists: Dict[str, List[float]] = {name: [] for name in key_poi_indices}
    toad_recalls: List[float] = []

    # Ocean calibration accumulators (comparing UNet Brier vs dataset mean-prior Brier in fog)
    ocean_brier_model: Dict[str, float] = {n: 0.0 for n in OCEAN_EVAL_POIS_V3 if n in p_idx_map}
    ocean_gt_sum: Dict[str, float] = {n: 0.0 for n in ocean_brier_model}
    ocean_gt_sq_sum: Dict[str, float] = {n: 0.0 for n in ocean_brier_model}
    ocean_pix: float = 0.0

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

        fog = ((1.0 - rm) * vm).cpu().numpy() > 0.5
        b_pred = torch.sigmoid(b_logits.float()).cpu().numpy() >= 0.5
        b_true = bt.cpu().numpy() >= 0.5
        for bi in range(num_biomes):
            p_m = b_pred[:, bi] & fog
            t_m = b_true[:, bi] & fog
            inter_b[bi] += float((p_m & t_m).sum())
            union_b[bi] += float((p_m | t_m).sum())

        p_prob = torch.sigmoid(p_logits.float()).cpu().numpy()
        p_true_raw = pt_raw.cpu().numpy()
        p_true_smooth = pt.cpu().numpy()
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

                if spec.shard == "caves" and pname == "poi_toadstool":
                    peaks = extract_top_peaks(
                        p_prob[b, pidx],
                        fog_b.astype(np.float32),
                        width=masked_prob.shape[1],
                        height=masked_prob.shape[0],
                        top_k=3,
                        nms_radius=18,
                    )
                    hits = sum(
                        1
                        for ty, tx in zip(ty_arr.tolist(), tx_arr.tolist())
                        if any(math.hypot(pk["tile_y"] - ty, pk["tile_x"] - tx) <= 25.0 for pk in peaks)
                    )
                    toad_recalls.append(hits / max(len(ty_arr), 1))

        if spec.shard == "surface" and ocean_brier_model:
            fog_f = fog.astype(np.float64)
            ocean_pix += float(fog_f.sum())
            for oname in ocean_brier_model:
                oidx = p_idx_map[oname]
                y = p_true_smooth[:, oidx].astype(np.float64)
                p = p_prob[:, oidx].astype(np.float64)
                ocean_brier_model[oname] += float((((p - y) ** 2) * fog_f).sum())
                ocean_gt_sum[oname] += float((y * fog_f).sum())
                ocean_gt_sq_sum[oname] += float(((y * y) * fog_f).sum())

    ious = np.where(union_b > 0, inter_b / np.maximum(union_b, 1.0), np.nan)
    metrics: Dict[str, float] = {
        "val_loss": total_loss / max(n_batches, 1),
        "fog_biome_miou": float(np.nanmean(ious)),
    }
    report_biomes = (
        ("biome_moonstone_forest", "biome_mandrake_forest", "biome_pig_village", "biome_deep_forest", "biome_lunar_island")
        if spec.shard == "surface"
        else ("biome_labyrinth", "biome_labyrinth_approach", "biome_toadstool_mud", "biome_toadstool_cave", "biome_ruins_all")
    )
    for bname in report_biomes:
        if bname in b_idx_map and math.isfinite(float(ious[b_idx_map[bname]])):
            metrics[f"iou_{bname}"] = float(ious[b_idx_map[bname]])
    for pname, dists in peak_dists.items():
        if dists:
            metrics[f"peak_dist_{pname}"] = float(np.mean(dists))
    if toad_recalls:
        metrics["toadstool_top3_recall_25t"] = float(np.mean(toad_recalls))
    if spec.shard == "surface" and ocean_pix > 0:
        for oname in ocean_brier_model:
            b_mod = ocean_brier_model[oname] / ocean_pix
            mean_y = ocean_gt_sum[oname] / ocean_pix
            var_y = max(0.0, (ocean_gt_sq_sum[oname] / ocean_pix) - mean_y * mean_y)
            if var_y > 1e-8:
                # Positive Brier skill score => beats constant fog base rate
                metrics[f"ocean_bss_{oname}"] = float(1.0 - b_mod / var_y)
    return metrics


def save_checkpoint_v3(
    path: Path, model: MapUNet, shard: str, epoch: int, metrics: Dict[str, float]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    spec = get_shard_spec_v3(shard)
    payload = {
        "format_version": FORMAT_VERSION_V3,
        "shard": spec.shard,
        "taxonomy_hash": TAXONOMY_HASH_V3,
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


def load_checkpoint_v3(
    path: str | Path, device: torch.device | str = "cpu", expected_shard: Optional[str] = None
) -> Tuple[MapUNet, Dict[str, object]]:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Invalid v3 checkpoint payload in {path}.")
    if ckpt.get("taxonomy_hash") != TAXONOMY_HASH_V3:
        raise ValueError(
            f"Checkpoint taxonomy_hash {ckpt.get('taxonomy_hash')!r} != v3 {TAXONOMY_HASH_V3!r}"
        )
    if int(ckpt.get("pad_size", -1)) != PAD_SIZE:
        raise ValueError(f"Checkpoint pad_size {ckpt.get('pad_size')!r} != {PAD_SIZE!r}")
    shard = str(ckpt.get("shard", ""))
    spec = get_shard_spec_v3(shard)
    if expected_shard is not None and spec.shard != expected_shard:
        raise ValueError(f"Checkpoint {path} is for {spec.shard!r}, expected {expected_shard!r}.")
    if tuple(ckpt.get("biomes", ())) != spec.biomes or tuple(ckpt.get("pois", ())) != spec.pois:
        raise ValueError(f"Checkpoint {path} channel ordering does not match v3 {spec.shard!r}.")
    cfg = ckpt["model_config"]
    if (
        int(cfg["num_biomes"]) != len(spec.biomes)
        or int(cfg["num_pois"]) != len(spec.pois)
        or int(cfg["cont_channels"]) != 6 + len(spec.pois)
        or int(cfg["tile_vocab_size"]) != TILE_VOCAB_SIZE
    ):
        raise ValueError(f"Checkpoint {path} model_config dimensions mismatch v3 {spec.shard!r}.")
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


def main(argv: Optional[Sequence[str]] = None) -> int:
    arm_parent_exit_watchdog()
    parser = argparse.ArgumentParser(description="Train 1:1 tile MapUNet v3.")
    parser.add_argument("--shard", choices=("surface", "caves"), required=True)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR_V3)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_MODEL_DIR_V3)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--epochs", type=_positive_int, default=30)
    parser.add_argument("--batch-size", type=_positive_int, default=8)
    parser.add_argument("--grad-accum", type=_positive_int, default=1)
    parser.add_argument("--lr", type=_positive_float, default=1.5e-3)
    parser.add_argument("--warmup-epochs", type=_non_negative_int, default=0)
    parser.add_argument("--workers", type=_non_negative_int, default=4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)

    splits_file = args.dataset_dir / "splits.json"
    if not splits_file.is_file():
        raise FileNotFoundError(f"Missing {splits_file}. Run map_model.v3.generate_maps first.")
    splits = json.loads(splits_file.read_text(encoding="utf-8"))
    if splits.get("taxonomy_hash") != TAXONOMY_HASH_V3:
        raise ValueError(
            f"Splits manifest taxonomy_hash {splits.get('taxonomy_hash')!r} != v3 {TAXONOMY_HASH_V3!r}."
        )

    shard_dir = args.dataset_dir / args.shard
    train_paths = [shard_dir / name for name in splits[args.shard]["train"]]
    val_paths = [shard_dir / name for name in splits[args.shard]["val"]]
    out_dir = args.out_dir / "smoke" if args.smoke else args.out_dir
    if args.smoke:
        train_paths = train_paths[: min(16, len(train_paths))]
        val_paths = val_paths[: min(4, len(val_paths))]
        args.epochs = min(args.epochs, 2)
        args.batch_size = min(args.batch_size, max(1, len(train_paths)), 4)

    device = select_device(args.device)
    _configure_cuda_device(device)
    use_bf16 = (not args.no_bf16) and supports_bf16(device)
    spec = get_shard_spec_v3(args.shard)

    train_ds = DSTMapDatasetV3(train_paths, args.shard, augment=True, poi_obs_dropout=0.25)
    val_ds = DSTMapDatasetV3(val_paths, args.shard, augment=False, poi_obs_dropout=0.0, fixed_seed=9001)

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
        batch_size=min(args.batch_size, max(1, len(val_ds))),
        shuffle=False,
        num_workers=min(2, args.workers),
        persistent_workers=min(2, args.workers) > 0,
        pin_memory=False,
    )

    smoother = PoiTargetSmoother(spec.poi_sigmas).to(device)
    start_epoch = 0
    best_val = float("inf")
    if args.resume is not None:
        model, prev_ckpt = load_checkpoint_v3(args.resume, device=device, expected_shard=args.shard)
        start_epoch = int(prev_ckpt.get("epoch", 0))
        init_val = evaluate_fog_metrics_v3(model, val_loader, device, args.shard, smoother, use_bf16=use_bf16)
        best_val = float(init_val["val_loss"])
    else:
        model = MapUNet(
            cont_channels=train_ds.cont_channels,
            num_biomes=len(spec.biomes),
            num_pois=len(spec.pois),
        ).to(device)

    print(
        f"[v3:{args.shard}] MapUNet params={count_parameters(model):,} | hash={TAXONOMY_HASH_V3} | "
        f"targets={len(spec.biomes)}B+{len(spec.pois)}P | device={device} bf16={use_bf16} | "
        f"train={len(train_ds)} val={len(val_ds)} epochs={args.epochs} bs={args.batch_size}x{args.grad_accum}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=make_lr_lambda(args.epochs, args.warmup_epochs, min_ratio=0.05)
    )
    ckpt_path = out_dir / f"{args.shard}_unet_v3.pt"
    hist_path = out_dir / f"{args.shard}_history_v3.json"
    history: List[Dict[str, object]] = []
    num_batches = len(train_loader)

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
                raise RuntimeError(f"Nonfinite v3 train loss at ep {global_epoch}: {loss.item()}")
            (loss / window_steps).backward()

            if ((b_idx + 1) % args.grad_accum == 0) or ((b_idx + 1) == num_batches):
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                if not torch.isfinite(grad_norm):
                    raise RuntimeError(f"Nonfinite v3 grad_norm at ep {global_epoch}")
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for k, v in parts.items():
                running[k] += v
            n_steps += 1

        scheduler.step()
        train_avg = {k: v / max(n_steps, 1) for k, v in running.items()}
        val_metrics = evaluate_fog_metrics_v3(model, val_loader, device, args.shard, smoother, use_bf16=use_bf16)
        dt = time.monotonic() - t0

        extras = " ".join(
            f"{k.replace('peak_dist_poi_', '')}={v:.1f}t"
            for k, v in val_metrics.items()
            if k.startswith("peak_dist_")
        )
        print(
            f"[v3:{args.shard}] ep {global_epoch:02d}/{start_epoch + args.epochs} ({dt:.1f}s) "
            f"lr={lr_used:.2e} train={train_avg['total']:.4f} val={val_metrics['val_loss']:.4f} "
            f"fog_mIoU={val_metrics['fog_biome_miou']:.3f} {extras}",
            flush=True,
        )
        if val_metrics["val_loss"] < best_val:
            best_val = float(val_metrics["val_loss"])
            save_checkpoint_v3(ckpt_path, model, args.shard, global_epoch, val_metrics)

        history.append(_sanitize_history_row({"epoch": global_epoch, "lr": lr_used, "sec": round(dt, 1), **train_avg, **val_metrics}))
        hist_path.parent.mkdir(parents=True, exist_ok=True)
        hist_tmp = hist_path.with_suffix(".tmp.json")
        hist_tmp.write_text(json.dumps(history, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        hist_tmp.replace(hist_path)

    print(f"[v3:{args.shard}] Best val_loss={best_val:.4f} -> {ckpt_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
