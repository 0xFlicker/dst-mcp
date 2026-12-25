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

from .fog_sim import _TILE_PASSABLE_LUT, _TILE_TO_VOCAB_LUT, _stamp_disk, build_input_tensors
from .frontier_planner import compute_geodesic_distance, rank_frontiers_for_target
from .parse_save import load_parsed_map
from .taxonomy import PAD_SIZE, get_shard_spec, pad_offset, tile_to_world
from .train import DEFAULT_DATASET_DIR, DEFAULT_MODEL_DIR, load_checkpoint, select_device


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
) -> Tuple[bool, float]:
    spec = get_shard_spec(m.shard)
    poi_idx = spec.pois.index(target_poi)
    h, w = m.height, m.width
    tiles_c = np.minimum(m.tiles, 511)
    tile_vocab = _TILE_TO_VOCAB_LUT[tiles_c]
    passable = _TILE_PASSABLE_LUT[tiles_c]

    poi_raw = np.zeros((len(spec.pois), h, w), dtype=np.float32)
    if len(m.poi_coords) > 0:
        poi_raw[m.poi_coords[:, 0], m.poi_coords[:, 1], m.poi_coords[:, 2]] = 1.0
    target_mask = poi_raw[poi_idx] > 0
    if not np.any(target_mask):
        return False, 0.0

    # Start at first spawn anchor
    if len(m.spawn_tiles) > 0:
        sy, sx = int(m.spawn_tiles[0, 0]), int(m.spawn_tiles[0, 1])
    else:
        ys, xs = np.nonzero(passable)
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

        frontiers = _extract_fog_frontiers(revealed, passable, stride=10)
        if not frontiers:
            break

        geodesic = compute_geodesic_distance(passable, m.roads, (cy, cx))

        if model is not None:
            tv_pad, cf_pad = build_input_tensors(
                tile_vocab, passable, m.roads, revealed, poi_raw, (sy, sx), (cy, cx), PAD_SIZE
            )
            with torch.no_grad():
                tv_t = torch.from_numpy(tv_pad).unsqueeze(0).to(device)
                cf_t = torch.from_numpy(cf_pad).unsqueeze(0).to(device)
                _, p_logits = model(tv_t, cf_t)
                prob_map = torch.sigmoid(p_logits.float())[0, poi_idx, py_off : py_off + h, px_off : px_off + w].cpu().numpy()
            ranked = rank_frontiers_for_target(
                prob_map, (1 - revealed).astype(np.float32), geodesic, (cy, cx), frontiers, width=w, height=h
            )
            chosen = frontiers[ranked[0]["index"]]
        else:
            # Baseline: nearest reachable frontier (greedy BFS / Euclidean)
            frontiers.sort(
                key=lambda f: float(geodesic[f["ty"], f["tx"]])
                if math.isfinite(float(geodesic[f["ty"], f["tx"]]))
                else math.hypot(f["ty"] - cy, f["tx"] - cx) * 1.35
            )
            chosen = frontiers[0]

        ny, nx = int(chosen["ty"]), int(chosen["tx"])
        step_d = float(geodesic[ny, nx])
        if not math.isfinite(step_d):
            step_d = math.hypot(ny - cy, nx - cx)
        total_walk += max(step_d, 1.0)
        # Stamp reveal along straight hop segments so travel reveals along the way
        steps_along = max(1, int(math.hypot(ny - cy, nx - cx) // 5))
        for s in range(1, steps_along + 1):
            iy = int(round(cy + (ny - cy) * s / steps_along))
            ix = int(round(cx + (nx - cx) * s / steps_along))
            _stamp_disk(revealed, iy, ix, reveal_radius)
        cy, cx = ny, nx

    return bool(np.any(target_mask & (revealed > 0))), total_walk


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark UNet vs baseline exploration travel distance.")
    parser.add_argument("--shard", choices=("surface", "caves"), required=True)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--maps", type=int, default=30)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args(argv)

    splits = json.loads((args.dataset_dir / "splits.json").read_text(encoding="utf-8"))
    test_files = [args.dataset_dir / args.shard / f for f in splits[args.shard]["test"][: args.maps]]
    device = select_device(args.device)
    model, _ = load_checkpoint(args.model_dir / f"{args.shard}_unet.pt", device=device)

    targets = (
        ("poi_pigking", "poi_pighouse", "poi_gold_rock", "poi_oasis")
        if args.shard == "surface"
        else ("poi_ancient_guardian", "poi_ancient_altar", "poi_lightbulb", "poi_glowberry")
    )

    print(f"=== Travel-Time Benchmark ({args.shard}, {len(test_files)} held-out maps) ===")
    for poi in targets:
        base_dists: List[float] = []
        unet_dists: List[float] = []
        base_ok = 0
        unet_ok = 0
        for fp in test_files:
            m = load_parsed_map(fp)
            ok_b, d_b = _simulate_episode(m, poi, None, device)
            ok_u, d_u = _simulate_episode(m, poi, model, device)
            if ok_b:
                base_ok += 1
                base_dists.append(d_b)
            if ok_u:
                unet_ok += 1
                unet_dists.append(d_u)
        mb = float(np.mean(base_dists)) if base_dists else float("nan")
        mu = float(np.mean(unet_dists)) if unet_dists else float("nan")
        saving = (1.0 - mu / mb) * 100.0 if (mb > 0 and math.isfinite(mu)) else 0.0
        print(
            f"  {poi:22s} | baseline={mb:6.1f}t ({base_ok}/{len(test_files)}) "
            f"| UNet={mu:6.1f}t ({unet_ok}/{len(test_files)}) | travel saved: {saving:+.1f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
