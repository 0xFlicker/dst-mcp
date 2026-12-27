"""Offline travel-time benchmark comparing UNet-guided vs baseline frontier search.

Simulates walking from spawn under strict fog-of-war on held-out test maps
until a target POI (e.g. pigking, pighouse, rock2, flower_cave, wormlight_plant,
ancient_altar, minotaur) is revealed, measuring total distance walked in tiles.

Usage:
  .local/venv/bin/python -m map_model.eval_travel --shard surface --maps 50
  .local/venv/bin/python -m map_model.eval_travel --shard caves --maps 50
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ._lifecycle import arm_parent_exit_watchdog
from .fog_sim import _TILE_PASSABLE_LUT, _TILE_TO_VOCAB_LUT, _stamp_disk, build_input_tensors
from .frontier_planner import compute_geodesic_distance, rank_frontiers_for_target, reconstruct_path
from .mobile_unet import load_any_map_checkpoint
from .parse_save import load_parsed_map
from .taxonomy import PAD_SIZE, get_shard_spec, pad_offset, tile_to_world
from .train import DEFAULT_DATASET_DIR, DEFAULT_MODEL_DIR, load_checkpoint, select_device, supports_bf16

_supports_bf16 = supports_bf16


def _positive_int(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid int value: {raw!r}") from exc
    if val < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return val


def _extract_fog_frontiers(revealed: np.ndarray, passable: np.ndarray, stride: int = 8) -> List[Dict[str, float]]:
    """Sample revealed passable tiles adjacent to unrevealed fog."""
    h, w = revealed.shape
    fog = revealed == 0
    padded = np.pad(fog, 1, mode="constant", constant_values=False)
    adj_fog = padded[:-2, 1:-1] | padded[2:, 1:-1] | padded[1:-1, :-2] | padded[1:-1, 2:]
    cand = (revealed > 0) & (passable > 0) & adj_fog
    ys, xs = np.nonzero(cand)
    frontiers: List[Dict[str, float]] = []
    seen = set()
    for ty, tx in zip(ys, xs):
        bucket = (int(ty) // stride, int(tx) // stride)
        if bucket in seen:
            continue
        seen.add(bucket)
        wx, wz = tile_to_world(int(tx), int(ty), w, h)
        frontiers.append({"x": wx, "z": wz, "ty": int(ty), "tx": int(tx)})
    return frontiers


def _simulate_episode(
    m,
    target_poi: str,
    model: Optional[torch.nn.Module],
    device: torch.device,
    *,
    max_steps: int = 120,
    reveal_radius: int = 8,
    use_bf16_override: Optional[bool] = None,
) -> Tuple[Optional[bool], float]:
    """Simulate strict fog-of-war exploration using ONLY revealed terrain for routing.

    Returns `(None, 0.0)` if the map lacks the target POI, `(True, walk_tiles)` on
    discovery, or `(False, walk_tiles)` if exhausted/unreachable.
    """
    if max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {max_steps}.")
    spec = get_shard_spec(m.shard)
    poi_idx = spec.pois.index(target_poi)
    h, w = m.height, m.width
    tiles_c = np.minimum(m.tiles, 511)
    tile_vocab = _TILE_TO_VOCAB_LUT[tiles_c]
    true_passable = _TILE_PASSABLE_LUT[tiles_c]

    poi_raw = np.zeros((len(spec.pois), h, w), dtype=np.float32)
    if len(m.poi_coords) > 0:
        poi_raw[m.poi_coords[:, 0], m.poi_coords[:, 1], m.poi_coords[:, 2]] = 1.0
    target_mask = poi_raw[poi_idx] > 0
    if not np.any(target_mask):
        return None, 0.0

    # Start at first spawn anchor
    if len(m.spawn_tiles) > 0:
        sy, sx = int(m.spawn_tiles[0, 0]), int(m.spawn_tiles[0, 1])
    else:
        ys, xs = np.nonzero(true_passable)
        sy, sx = int(ys[0]), int(xs[0])

    cy, cx = sy, sx
    revealed = np.zeros((h, w), dtype=np.uint8)
    _stamp_disk(revealed, cy, cx, reveal_radius)
    total_walk = 0.0
    py_off = pad_offset(h, PAD_SIZE)
    px_off = pad_offset(w, PAD_SIZE)

    for _ in range(max_steps):
        if np.any(target_mask & (revealed > 0)):
            return True, total_walk

        # Policy sees ONLY revealed passable tiles and revealed roads (zero hidden map info!)
        rev_passable = true_passable & revealed
        rev_roads = m.roads & revealed
        frontiers = _extract_fog_frontiers(revealed, rev_passable, stride=10)
        if not frontiers:
            break

        geodesic, prev = compute_geodesic_distance(
            rev_passable, rev_roads, (cy, cx), return_prev=True
        )
        reachable_frontiers = [
            f for f in frontiers if math.isfinite(float(geodesic[f["ty"], f["tx"]]))
        ]
        if not reachable_frontiers:
            break

        if model is not None:
            tv_pad, cf_pad = build_input_tensors(
                tile_vocab, true_passable, m.roads, revealed, poi_raw, (sy, sx), (cy, cx), PAD_SIZE
            )
            with torch.no_grad():
                tv_t = torch.from_numpy(tv_pad).unsqueeze(0).to(device)
                cf_t = torch.from_numpy(cf_pad).unsqueeze(0).to(device)
                use_bf16 = _supports_bf16(device) if use_bf16_override is None else bool(use_bf16_override)
                if device.type == "cuda":
                    with torch.cuda.device(device):
                        if use_bf16:
                            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                                _, p_logits = model(tv_t, cf_t)
                        else:
                            _, p_logits = model(tv_t, cf_t)
                elif use_bf16:
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                        _, p_logits = model(tv_t, cf_t)
                else:
                    _, p_logits = model(tv_t, cf_t)
                prob_map = torch.sigmoid(p_logits.float())[
                    0, poi_idx, py_off : py_off + h, px_off : px_off + w
                ].cpu().numpy()
            ranked = rank_frontiers_for_target(
                prob_map, (1 - revealed).astype(np.float32), geodesic, (cy, cx), reachable_frontiers, width=w, height=h
            )
            if not ranked:
                break
            chosen = reachable_frontiers[ranked[0]["index"]]
        else:
            reachable_frontiers.sort(key=lambda f: float(geodesic[f["ty"], f["tx"]]))
            chosen = reachable_frontiers[0]

        ny, nx = int(chosen["ty"]), int(chosen["tx"])
        path = reconstruct_path(prev, (cy, cx), (ny, nx))
        if len(path) < 2:
            break
        # Walk along the actual reconstructed walkable path, revealing as we go
        for (py_step, px_step), (qy_step, qx_step) in zip(path, path[1:]):
            step_len = math.hypot(qy_step - py_step, qx_step - px_step)
            if rev_roads[qy_step, qx_step]:
                step_len /= 1.3
            total_walk += step_len
            cy, cx = qy_step, qx_step
            _stamp_disk(revealed, cy, cx, reveal_radius)
            if np.any(target_mask & (revealed > 0)):
                return True, total_walk

    return bool(np.any(target_mask & (revealed > 0))), total_walk


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark UNet vs baseline exploration travel distance.")
    parser.add_argument("--shard", choices=("surface", "caves"), required=True)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--ckpt", type=Path, default=None, help="Explicit .pt checkpoint (MapUNet or MobileUNet).")
    parser.add_argument("--maps", type=_positive_int, default=30, help="Number of held-out maps (>= 1).")
    parser.add_argument(
        "--max-steps",
        type=_positive_int,
        default=120,
        help="Maximum frontier steps per episode (must be >= 1; 0 is rejected).",
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no-bf16", action="store_true", help="Run evaluation in strict FP32 (recommended for fake_int8 QAT).")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    arm_parent_exit_watchdog()
    args = _build_arg_parser().parse_args(argv)

    splits = json.loads((args.dataset_dir / "splits.json").read_text(encoding="utf-8"))
    test_files = [args.dataset_dir / args.shard / f for f in splits[args.shard]["test"][: args.maps]]
    device = select_device(args.device)
    ckpt_path = args.ckpt if args.ckpt is not None else (args.model_dir / f"{args.shard}_unet.pt")
    model, _ = load_any_map_checkpoint(ckpt_path, device=device, expected_shard=args.shard)
    bf16_override: Optional[bool] = False if args.no_bf16 else None

    targets = (
        ("poi_pigking", "poi_pighouse", "poi_gold_rock", "poi_oasis")
        if args.shard == "surface"
        else ("poi_ancient_guardian", "poi_ancient_altar", "poi_lightbulb", "poi_glowberry")
    )

    print(f"=== Travel-Time Benchmark ({args.shard}, {len(test_files)} held-out maps, ckpt={ckpt_path.name}) ===")
    for poi in targets:
        paired_base: List[float] = []
        paired_unet: List[float] = []
        eligible = 0
        base_ok = 0
        unet_ok = 0
        for fp in test_files:
            m = load_parsed_map(fp, expected_shard=args.shard)
            ok_b, d_b = _simulate_episode(
                m, poi, None, device, max_steps=args.max_steps, use_bf16_override=bf16_override
            )
            ok_u, d_u = _simulate_episode(
                m, poi, model, device, max_steps=args.max_steps, use_bf16_override=bf16_override
            )
            if ok_b is None or ok_u is None:
                continue
            eligible += 1
            if ok_b:
                base_ok += 1
            if ok_u:
                unet_ok += 1
            if ok_b and ok_u:
                paired_base.append(d_b)
                paired_unet.append(d_u)
        mb = float(np.mean(paired_base)) if paired_base else float("nan")
        mu = float(np.mean(paired_unet)) if paired_unet else float("nan")
        saving_str = (
            f"{(1.0 - mu / mb) * 100.0:+.1f}%"
            if (paired_base and math.isfinite(mb) and mb > 0 and math.isfinite(mu))
            else "N/A"
        )
        print(
            f"  {poi:22s} | eligible={eligible:2d} | paired={len(paired_base):2d} "
            f"| base={mb:6.1f}t ({base_ok}/{eligible}) "
            f"| UNet={mu:6.1f}t ({unet_ok}/{eligible}) | paired saved: {saving_str}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
