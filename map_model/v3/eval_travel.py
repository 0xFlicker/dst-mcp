"""Strict revealed-only held-out travel-time benchmark for MapUNet v3.

Evaluates v3 targets (`poi_labyrinth_gateway`, `poi_ancient_altar`,
`poi_ancient_guardian`, `poi_toadstool`, `poi_livingtree`, `poi_junkyard`,
`poi_terrarium`, `poi_mandrake`, `poi_pigking`, `poi_gold_rock`) while strictly
masking `DERIVED_ONLY_POIS` out of input `witnessed_pois`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .._lifecycle import arm_parent_exit_watchdog
from ..eval_travel import _extract_fog_frontiers, _positive_int
from ..fog_sim import _TILE_PASSABLE_LUT, _TILE_TO_VOCAB_LUT, _stamp_disk, build_input_tensors
from ..frontier_planner import compute_geodesic_distance, rank_frontiers_for_target, reconstruct_path
from ..train import select_device, supports_bf16
from .generate_maps import DEFAULT_DATASET_DIR_V3
from .parse_save import load_parsed_map_v3
from .taxonomy import PAD_SIZE, get_shard_spec_v3, pad_offset
from .train import DEFAULT_MODEL_DIR_V3, load_checkpoint_v3


def _simulate_episode_v3(
    m,
    target_poi: str,
    model: Optional[torch.nn.Module],
    device: torch.device,
    *,
    max_steps: int = 120,
    reveal_radius: int = 8,
    use_bf16_override: Optional[bool] = None,
) -> Tuple[Optional[bool], float]:
    spec = get_shard_spec_v3(m.shard)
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

    # Zero derived-only POIs in input tensor so live-client parity is 100% strict
    witnessed_src = poi_raw.copy()
    for d_idx in spec.derived_only_poi_indices:
        witnessed_src[d_idx] = 0.0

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
        rev_passable = true_passable & revealed
        rev_roads = m.roads & revealed
        frontiers = _extract_fog_frontiers(revealed, rev_passable, stride=10)
        if not frontiers:
            break
        geodesic, prev = compute_geodesic_distance(rev_passable, rev_roads, (cy, cx), return_prev=True)
        reachable = [f for f in frontiers if math.isfinite(float(geodesic[f["ty"], f["tx"]]))]
        if not reachable:
            break

        if model is not None:
            tv_pad, cf_pad = build_input_tensors(
                tile_vocab, true_passable, m.roads, revealed, witnessed_src, (sy, sx), (cy, cx), PAD_SIZE
            )
            with torch.no_grad():
                tv_t = torch.from_numpy(tv_pad).unsqueeze(0).to(device)
                cf_t = torch.from_numpy(cf_pad).unsqueeze(0).to(device)
                use_bf16 = supports_bf16(device) if use_bf16_override is None else bool(use_bf16_override)
                if use_bf16 and device.type in ("mps", "cuda"):
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                        _, p_logits = model(tv_t, cf_t)
                else:
                    _, p_logits = model(tv_t, cf_t)
                prob_map = torch.sigmoid(p_logits.float())[
                    0, poi_idx, py_off : py_off + h, px_off : px_off + w
                ].cpu().numpy()
            ranked = rank_frontiers_for_target(
                prob_map, (1 - revealed).astype(np.float32), geodesic, (cy, cx), reachable, width=w, height=h
            )
            if not ranked:
                break
            chosen = reachable[ranked[0]["index"]]
        else:
            reachable.sort(key=lambda f: float(geodesic[f["ty"], f["tx"]]))
            chosen = reachable[0]

        path = reconstruct_path(prev, (cy, cx), (int(chosen["ty"]), int(chosen["tx"])))
        if len(path) < 2:
            break
        for (py_s, px_s), (qy_s, qx_s) in zip(path, path[1:]):
            step_len = math.hypot(qy_s - py_s, qx_s - px_s)
            if rev_roads[qy_s, qx_s]:
                step_len /= 1.3
            total_walk += step_len
            cy, cx = qy_s, qx_s
            _stamp_disk(revealed, cy, cx, reveal_radius)
            if np.any(target_mask & (revealed > 0)):
                return True, total_walk

    return bool(np.any(target_mask & (revealed > 0))), total_walk


def main(argv: Optional[Sequence[str]] = None) -> int:
    arm_parent_exit_watchdog()
    parser = argparse.ArgumentParser(description="Held-out v3 travel-time benchmark.")
    parser.add_argument("--shard", choices=("surface", "caves"), required=True)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR_V3)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR_V3)
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--maps", type=_positive_int, default=50)
    parser.add_argument("--max-steps", type=_positive_int, default=120)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no-bf16", action="store_true")
    args = parser.parse_args(argv)

    splits = json.loads((args.dataset_dir / "splits.json").read_text(encoding="utf-8"))
    test_files = [args.dataset_dir / args.shard / f for f in splits[args.shard]["test"][: args.maps]]
    device = select_device(args.device)
    ckpt_path = args.ckpt if args.ckpt is not None else (args.model_dir / f"{args.shard}_unet_v3.pt")
    model, _ = load_checkpoint_v3(ckpt_path, device=device, expected_shard=args.shard)
    bf16_override = False if args.no_bf16 else None

    targets = (
        ("poi_pigking", "poi_livingtree", "poi_junkyard", "poi_terrarium", "poi_mandrake", "poi_gold_rock", "poi_pighouse")
        if args.shard == "surface"
        else ("poi_labyrinth_gateway", "poi_ancient_altar", "poi_ancient_guardian", "poi_toadstool", "poi_glowberry", "poi_lightbulb")
    )

    print(f"=== MapUNet v3 Travel-Time Benchmark ({args.shard}, {len(test_files)} maps, ckpt={ckpt_path.name}) ===")
    for poi in targets:
        paired_base: List[float] = []
        paired_unet: List[float] = []
        eligible = base_ok = unet_ok = 0
        for fp in test_files:
            m = load_parsed_map_v3(fp, expected_shard=args.shard)
            ok_b, d_b = _simulate_episode_v3(m, poi, None, device, max_steps=args.max_steps, use_bf16_override=bf16_override)
            ok_u, d_u = _simulate_episode_v3(m, poi, model, device, max_steps=args.max_steps, use_bf16_override=bf16_override)
            if ok_b is None or ok_u is None:
                continue
            eligible += 1
            if ok_b: base_ok += 1
            if ok_u: unet_ok += 1
            if ok_b and ok_u:
                paired_base.append(d_b)
                paired_unet.append(d_u)
        mb = float(np.mean(paired_base)) if paired_base else float("nan")
        mu = float(np.mean(paired_unet)) if paired_unet else float("nan")
        saving = f"{(1.0 - mu / mb) * 100.0:+.1f}%" if (paired_base and mb > 0 and math.isfinite(mu)) else "N/A"
        print(
            f"  {poi:24s} | elig={eligible:2d} | paired={len(paired_base):2d} "
            f"| base={mb:6.1f}t ({base_ok}/{eligible}) | v3={mu:6.1f}t ({unet_ok}/{eligible}) | saved={saving}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
