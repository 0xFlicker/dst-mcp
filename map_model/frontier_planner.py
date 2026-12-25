"""Geodesic travel-time frontier optimizer, NMS peak extractor, and PNG renderer.

Given 1:1 tile-resolution UNet probability maps and the currently revealed
passable/road grid, computes:
  1. Walkable geodesic distances from Wilson to every fog frontier (respecting
     ocean/void barriers and road speed bonus 1.3x).
  2. Non-maximum-suppressed predicted POI clusters in unrevealed fog.
  3. Travel-time-minimizing frontier rankings combining walk cost to each
     frontier with expected target probability mass reachable beyond it.
"""

from __future__ import annotations

import heapq
import math
import struct
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .taxonomy import NATIVE_SIZE, TILE_SIZE_WORLD, tile_to_world, world_to_tile


def compute_geodesic_distance(
    passable: np.ndarray,
    roads: np.ndarray,
    start_yx: Tuple[int, int],
    max_dist: Optional[float] = None,
    return_prev: bool = False,
):
    """Exact 1:1 8-connected Dijkstra over revealed passable tiles (road bonus 1.3x).

    Preserves 1-tile barriers and forbids diagonal corner-cutting across blocked
    orthogonal neighbors.
    """
    h, w = passable.shape
    p_grid = (passable > 0)
    r_grid = (roads > 0)
    sy = min(max(0, int(start_yx[0])), h - 1)
    sx = min(max(0, int(start_yx[1])), w - 1)

    dist = np.full((h, w), np.inf, dtype=np.float32)
    prev = np.full((h, w), -1, dtype=np.int32) if return_prev else None
    if not p_grid[sy, sx]:
        return (dist, prev) if return_prev else dist

    dist[sy, sx] = 0.0
    heap: List[Tuple[float, int, int]] = [(0.0, sy, sx)]

    # 8-connected neighbor offsets & step lengths in native tile units
    nbrs = (
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, 1.4142135),
        (-1, 1, 1.4142135),
        (1, -1, 1.4142135),
        (1, 1, 1.4142135),
    )

    while heap:
        d, y, x = heapq.heappop(heap)
        if d > dist[y, x] or (max_dist is not None and d > max_dist):
            continue
        for dy, dx, base_cost in nbrs:
            ny, nx = y + dy, x + dx
            if not (0 <= ny < h and 0 <= nx < w) or not p_grid[ny, nx]:
                continue
            # Prevent diagonal corner-cutting across 1-tile walls/voids
            if dy != 0 and dx != 0 and not (p_grid[y + dy, x] and p_grid[y, x + dx]):
                continue
            step_cost = base_cost / 1.3 if r_grid[ny, nx] else base_cost
            nd = d + step_cost
            if nd < dist[ny, nx]:
                dist[ny, nx] = nd
                if prev is not None:
                    prev[ny, nx] = y * w + x
                heapq.heappush(heap, (nd, ny, nx))

    return (dist, prev) if return_prev else dist


def reconstruct_path(
    prev: np.ndarray, start_yx: Tuple[int, int], goal_yx: Tuple[int, int]
) -> List[Tuple[int, int]]:
    """Reconstruct a walkable tile path from `start_yx` to `goal_yx` using `prev`."""
    h, w = prev.shape
    gy, gx = goal_yx
    sy, sx = start_yx
    path: List[Tuple[int, int]] = []
    cur_y, cur_x = gy, gx
    steps = 0
    limit = h * w
    while (cur_y, cur_x) != (sy, sx):
        path.append((cur_y, cur_x))
        p_idx = int(prev[cur_y, cur_x])
        if p_idx < 0 or steps > limit:
            return []
        cur_y, cur_x = divmod(p_idx, w)
        steps += 1
    path.append((sy, sx))
    path.reverse()
    return path


def extract_top_peaks(
    prob_map: np.ndarray,
    fog_mask: np.ndarray,
    *,
    width: int = NATIVE_SIZE,
    height: int = NATIVE_SIZE,
    top_k: int = 5,
    nms_radius: int = 18,
    min_prob: float = 0.03,
) -> List[Dict[str, Any]]:
    """Extract top-K non-maximum-suppressed predicted peaks in unrevealed fog."""
    work = (prob_map * fog_mask).astype(np.float32, copy=True)
    h, w = work.shape
    peaks: List[Dict[str, Any]] = []

    for _ in range(top_k):
        flat_idx = int(np.argmax(work))
        val = float(work.flat[flat_idx])
        if val < min_prob:
            break
        ty, tx = divmod(flat_idx, w)
        wx, wz = tile_to_world(tx, ty, width, height)
        # Local 9x9 mass as confidence proxy
        y0, y1 = max(0, ty - 4), min(h, ty + 5)
        x0, x1 = max(0, tx - 4), min(w, tx + 5)
        local_mass = float(work[y0:y1, x0:x1].mean())
        peaks.append(
            {
                "x": round(wx, 1),
                "z": round(wz, 1),
                "tile_x": int(tx),
                "tile_y": int(ty),
                "probability": round(val, 4),
                "local_mean": round(local_mass, 4),
            }
        )
        # Suppress neighborhood
        sy0, sy1 = max(0, ty - nms_radius), min(h, ty + nms_radius + 1)
        sx0, sx1 = max(0, tx - nms_radius), min(w, tx + nms_radius + 1)
        work[sy0:sy1, sx0:sx1] = 0.0

    return peaks


def rank_frontiers_for_target(
    prob_map: np.ndarray,
    fog_mask: np.ndarray,
    geodesic_dist: np.ndarray,
    player_yx: Tuple[int, int],
    frontiers: Sequence[Dict[str, Any]],
    *,
    width: int = NATIVE_SIZE,
    height: int = NATIVE_SIZE,
    decay_tiles: float = 65.0,
) -> List[Dict[str, Any]]:
    """Rank fog frontiers to minimize expected travel time to a predicted target.

    Uses 4x4 coarse-pooled fog probability mass so scoring hundreds of frontiers
    takes <3ms while accurately valuing nearby high-probability unrevealed regions.
    """
    if not frontiers:
        return []

    h, w = prob_map.shape
    fog_prob = (prob_map * fog_mask).astype(np.float32)

    # Pool 4x4 blocks to speed up kernel evaluation over all fog cells
    stride = 4
    hs = (h + stride - 1) // stride
    ws = (w + stride - 1) // stride
    padded = np.zeros((hs * stride, ws * stride), dtype=np.float32)
    padded[:h, :w] = fog_prob
    pooled = padded.reshape(hs, stride, ws, stride).mean(axis=(1, 3))

    # Keep only informative coarse fog cells (top active mass)
    thresh = max(0.01, float(pooled.max()) * 0.08)
    cy_idx, cx_idx = np.nonzero(pooled >= thresh)
    if len(cy_idx) == 0:
        cy_idx, cx_idx = np.nonzero(pooled > 0)

    cell_y = (cy_idx.astype(np.float32) + 0.5) * stride
    cell_x = (cx_idx.astype(np.float32) + 0.5) * stride
    cell_w = pooled[cy_idx, cx_idx].astype(np.float32)

    py, px = player_yx
    ranked: List[Dict[str, Any]] = []

    for idx, f in enumerate(frontiers):
        fx_w = float(f.get("x", 0.0))
        fz_w = float(f.get("z", 0.0))
        ftx, fty = world_to_tile(fx_w, fz_w, width, height)
        if not (0 <= ftx < w and 0 <= fty < h):
            continue
        ftx_c, fty_c = ftx, fty

        # Strictly require walkable geodesic reachability on revealed terrain
        d_geo = float(geodesic_dist[fty_c, ftx_c])
        if not math.isfinite(d_geo):
            continue
        walk_tiles = max(d_geo, 0.5)

        if len(cell_w) > 0:
            dy = cell_y - fty_c
            dx = cell_x - ftx_c
            d_fog = np.hypot(dy, dx) + 1e-3

            # Directional alignment bonus if frontier carries an outward fog heading
            hx = f.get("heading_x")
            hz = f.get("heading_z")
            if hx is not None and hz is not None and math.hypot(float(hx), float(hz)) > 0.1:
                h_norm = math.hypot(float(hx), float(hz))
                cos_sim = (dx * (float(hx) / h_norm) + dy * (float(hz) / h_norm)) / d_fog
                dir_weight = 0.65 + 0.35 * np.clip(cos_sim, -1.0, 1.0)
            else:
                dir_weight = 1.0

            spatial_value = cell_w * np.exp(-d_fog / decay_tiles) * dir_weight
            info_gain = float(spatial_value.sum())

            # Expected remaining distance to the most likely target cell from this frontier
            best_c = int(np.argmax(spatial_value))
            best_ty = float(cell_y[best_c])
            best_tx = float(cell_x[best_c])
            best_prob = float(cell_w[best_c])
            est_fog_tiles = float(d_fog[best_c])
            best_wx, best_wz = tile_to_world(best_tx, best_ty, width, height)
        else:
            info_gain = 0.0
            best_prob = 0.0
            est_fog_tiles = 100.0
            best_wx, best_wz = fx_w, fz_w

        # Minimize total expected travel time: reward high info gain per unit travel cost
        score = info_gain / (walk_tiles + 18.0)
        ranked.append(
            {
                "index": idx,
                "x": round(fx_w, 2),
                "z": round(fz_w, 2),
                "score": round(score, 5),
                "info_gain": round(info_gain, 4),
                "walk_dist_world": round(walk_tiles * TILE_SIZE_WORLD, 1),
                "est_total_dist_world": round((walk_tiles + est_fog_tiles) * TILE_SIZE_WORLD, 1),
                "target_peak_prob": round(best_prob, 4),
                "target_peak_world": {"x": round(best_wx, 1), "z": round(best_wz, 1)},
            }
        )

    ranked.sort(key=lambda item: item["score"], reverse=True)
    return ranked


def write_rgb_png(rgb: np.ndarray, out_path: str | Path) -> Path:
    """Write an HxWx3 uint8 NumPy array to a PNG file with zero external deps."""
    h, w, c = rgb.shape
    if c != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected HxWx3 uint8 RGB array.")

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    raw_rows = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))
    ihdr = struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_rows, level=6))
        + _chunk(b"IEND", b"")
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(png_bytes)
    return out


def render_prediction_preview(
    revealed: np.ndarray,
    passable: np.ndarray,
    prob_map: np.ndarray,
    player_yx: Tuple[int, int],
    peaks: Sequence[Dict[str, Any]],
    out_path: str | Path,
) -> Path:
    """Render a diagnostic RGB heatmap PNG (revealed land=teal, fog=dark, prob=hot orange/yellow)."""
    h, w = prob_map.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    # Dark slate background for fog
    rgb[:, :, 0] = 16
    rgb[:, :, 1] = 22
    rgb[:, :, 2] = 32

    # Revealed terrain: teal for land, deep navy for water/void
    rev = revealed > 0
    rev_land = rev & (passable > 0)
    rev_void = rev & (passable == 0)
    rgb[rev_void] = (24, 42, 74)
    rgb[rev_land] = (46, 118, 108)

    # Overlay probability heatmap in warm amber/red/yellow
    p = np.clip(prob_map, 0.0, 1.0)
    alpha = np.clip(p * 1.4, 0.0, 0.88)
    heat_r = np.clip(p * 2.5, 0.0, 1.0) * 255.0
    heat_g = np.clip((p - 0.25) * 1.8, 0.0, 1.0) * 245.0
    heat_b = np.clip((p - 0.7) * 3.0, 0.0, 1.0) * 180.0
    rgb[:, :, 0] = np.clip((1.0 - alpha) * rgb[:, :, 0] + alpha * heat_r, 0, 255).astype(np.uint8)
    rgb[:, :, 1] = np.clip((1.0 - alpha) * rgb[:, :, 1] + alpha * heat_g, 0, 255).astype(np.uint8)
    rgb[:, :, 2] = np.clip((1.0 - alpha) * rgb[:, :, 2] + alpha * heat_b, 0, 255).astype(np.uint8)

    # Mark player in bright cyan
    py, px = player_yx
    rgb[max(0, py - 3) : min(h, py + 4), max(0, px - 3) : min(w, px + 4)] = (102, 255, 225)
    # Mark top peaks in white
    for pk in peaks[:3]:
        ty, tx = int(pk["tile_y"]), int(pk["tile_x"])
        rgb[max(0, ty - 2) : min(h, ty + 3), max(0, tx - 2) : min(w, tx + 3)] = (255, 255, 255)

    return write_rgb_png(rgb, out_path)
