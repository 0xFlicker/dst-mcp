"""Online fog-of-war simulator and 1:1 tile tensor builder for DST map UNet training.

Simulates realistic DST player exploration trajectories (coastline/void hugging,
road following, branching random walks, and occasional wormhole/tentacle jumps)
strictly starting from spawn/sinkhole anchors, then builds zero-leakage 448x448
1:1 tile input & target tensors.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .parse_save import ParsedMap, load_parsed_map
from .taxonomy import (
    PAD_SIZE,
    ShardSpec,
    get_shard_spec,
    is_tile_passable,
    pad_offset,
    tile_id_to_vocab,
)

# Precomputed vectorized tile lookup tables (for fast uint16 -> vocab / passable)
_MAX_TILE_ID = 512
_TILE_TO_VOCAB_LUT = np.ones(_MAX_TILE_ID, dtype=np.int64)
_TILE_TO_VOCAB_LUT[0] = 0
_TILE_PASSABLE_LUT = np.zeros(_MAX_TILE_ID, dtype=np.uint8)
for _tid in range(1, _MAX_TILE_ID):
    _TILE_TO_VOCAB_LUT[_tid] = tile_id_to_vocab(_tid)
    _TILE_PASSABLE_LUT[_tid] = 1 if is_tile_passable(_tid) else 0

# Precomputed reveal disks (radius 6..9 tiles ≈ 24..36 world units)
_DISK_OFFSETS: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
for _r in (5, 6, 7, 8, 9):
    _ys, _xs = np.ogrid[-_r : _r + 1, -_r : _r + 1]
    _mask = (_xs * _xs + _ys * _ys) <= _r * _r
    _dy, _dx = np.nonzero(_mask)
    _DISK_OFFSETS[_r] = (_dy - _r, _dx - _r)


def _stamp_disk(revealed: np.ndarray, cy: int, cx: int, radius: int) -> None:
    h, w = revealed.shape
    dy, dx = _DISK_OFFSETS[radius]
    yy = cy + dy
    xx = cx + dx
    valid = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
    revealed[yy[valid], xx[valid]] = 1


def _find_edge_mask(passable: np.ndarray) -> np.ndarray:
    """Boolean mask of passable tiles within 3 tiles of ocean/void (coastline/edge)."""
    impass = passable == 0
    padded = np.pad(impass, 2, mode="constant", constant_values=True)
    near_edge = (
        padded[:-4, 2:-2]
        | padded[4:, 2:-2]
        | padded[2:-2, :-4]
        | padded[2:-2, 4:]
        | padded[1:-3, 1:-3]
        | padded[3:-1, 3:-1]
        | padded[1:-3, 3:-1]
        | padded[3:-1, 1:-3]
    )
    return (passable == 1) & near_edge


def simulate_fog_of_war(
    passable: np.ndarray,
    roads: np.ndarray,
    spawn_tiles: np.ndarray,
    rng: np.random.Generator,
    target_fraction: Optional[float] = None,
) -> Tuple[np.ndarray, Tuple[int, int], Tuple[int, int]]:
    """Simulate a realistic DST fog-of-war reveal mask.

    Returns:
        revealed: uint8[H, W] (1 = revealed on minimap, 0 = fog)
        spawn_yx: (ty, tx) starting anchor
        player_yx: (ty, tx) ending player position
    """
    h, w = passable.shape
    revealed = np.zeros((h, w), dtype=np.uint8)
    total_land = int(passable.sum())
    if total_land == 0:
        return revealed, (h // 2, w // 2), (h // 2, w // 2)

    # Pick starting point from actual spawn/cave_exit anchors (or fallback to land)
    if len(spawn_tiles) > 0:
        idx = int(rng.integers(0, len(spawn_tiles)))
        sy, sx = int(spawn_tiles[idx, 0]), int(spawn_tiles[idx, 1])
    else:
        ys, xs = np.nonzero(passable)
        idx = int(rng.integers(0, len(ys)))
        sy, sx = int(ys[idx]), int(xs[idx])

    # Sample target revealed land fraction: weighted toward early/mid exploration
    if target_fraction is None:
        regime = float(rng.random())
        if regime < 0.35:
            target_fraction = float(rng.uniform(0.02, 0.12))  # early game
        elif regime < 0.80:
            target_fraction = float(rng.uniform(0.12, 0.40))  # mid game
        else:
            target_fraction = float(rng.uniform(0.40, 0.78))  # late game

    target_land = max(120, int(total_land * target_fraction))
    edge_mask = _find_edge_mask(passable)
    radius = int(rng.choice((7, 8, 9)))

    cy, cx = sy, sx
    _stamp_disk(revealed, cy, cx, radius)

    # Mix of exploration styles: coastline-hugging, road-following, branching random walks
    style = float(rng.random())
    prefer_edge = style < 0.45
    prefer_road = 0.45 <= style < 0.70

    # 8 compass directions
    dirs = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
    heading = int(rng.integers(0, 8))
    step_stride = 4
    max_steps = max(40, int(target_fraction * 900))
    anchors: List[Tuple[int, int]] = [(sy, sx)]

    for step in range(max_steps):
        # Periodically check revealed land count
        if step % 15 == 0 and step > 0:
            rev_land = int((revealed & passable).sum())
            if rev_land >= target_land:
                break

        # Occasional branch back to an earlier waypoint (realistic hub-and-spoke scouting)
        if step > 10 and rng.random() < 0.04 and anchors:
            cy, cx = anchors[int(rng.integers(0, len(anchors)))]
            heading = int(rng.integers(0, 8))
        # Rare wormhole / tentacle jump to another passable pocket
        elif step > 20 and rng.random() < 0.008:
            ys, xs = np.nonzero(passable)
            j = int(rng.integers(0, len(ys)))
            cy, cx = int(ys[j]), int(xs[j])
            _stamp_disk(revealed, cy, cx, radius)
            anchors.append((cy, cx))
            continue

        # Score candidate next steps
        best_candidates: List[Tuple[float, int, int, int]] = []
        for delta in (0, -1, 1, -2, 2, -3, 3, 4):
            d_idx = (heading + delta) % 8
            dy, dx = dirs[d_idx]
            ny = cy + dy * step_stride
            nx = cx + dx * step_stride
            if not (0 <= ny < h and 0 <= nx < w) or passable[ny, nx] == 0:
                continue
            # Prefer forward momentum + unrevealed frontier + style bonus
            score = (4 - abs(delta)) * 1.5 + float(rng.uniform(0.0, 2.5))
            if revealed[ny, nx] == 0:
                score += 5.0
            if prefer_edge and edge_mask[ny, nx]:
                score += 4.5
            if prefer_road and roads[ny, nx]:
                score += 5.5
            best_candidates.append((score, d_idx, ny, nx))

        if not best_candidates:
            # Dead end: bounce to a previous anchor or random revealed land tile
            if anchors:
                cy, cx = anchors[int(rng.integers(0, len(anchors)))]
            heading = int(rng.integers(0, 8))
            continue

        best_candidates.sort(key=lambda t: t[0], reverse=True)
        _, heading, cy, cx = best_candidates[0]
        _stamp_disk(revealed, cy, cx, radius)
        if step % 12 == 0 and len(anchors) < 32:
            anchors.append((cy, cx))

    return revealed, (sy, sx), (cy, cx)


def _pad_2d(arr: np.ndarray, pad_size: int = PAD_SIZE, value: int = 0) -> np.ndarray:
    h, w = arr.shape
    if h > pad_size or w > pad_size:
        # Center-crop fallback if an unusual map exceeds pad_size
        y0 = max(0, (h - pad_size) // 2)
        x0 = max(0, (w - pad_size) // 2)
        arr = arr[y0 : y0 + pad_size, x0 : x0 + pad_size]
        h, w = arr.shape
    py = pad_offset(h, pad_size)
    px = pad_offset(w, pad_size)
    out = np.full((pad_size, pad_size), value, dtype=arr.dtype)
    out[py : py + h, px : px + w] = arr
    return out


def _pad_3d(arr: np.ndarray, pad_size: int = PAD_SIZE, value: int = 0) -> np.ndarray:
    c, h, w = arr.shape
    if h > pad_size or w > pad_size:
        y0 = max(0, (h - pad_size) // 2)
        x0 = max(0, (w - pad_size) // 2)
        arr = arr[:, y0 : y0 + pad_size, x0 : x0 + pad_size]
        h, w = arr.shape[1], arr.shape[2]
    py = pad_offset(h, pad_size)
    px = pad_offset(w, pad_size)
    out = np.full((c, pad_size, pad_size), value, dtype=arr.dtype)
    out[:, py : py + h, px : px + w] = arr
    return out


def _make_gaussian_kernel_1d(sigma: float) -> np.ndarray:
    radius = max(1, int(math.ceil(sigma * 3.0)))
    xs = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-0.5 * (xs / sigma) ** 2)
    return k / k.max()  # peak=1.0 so single-point POIs stay at target=1.0 at their center


_GAUSS_KERNELS: Dict[float, np.ndarray] = {}


def _blur_poi_channel(channel: np.ndarray, sigma: float) -> np.ndarray:
    """Separable 2D Gaussian dilation peaking at 1.0 (pure NumPy, fast on sparse maps)."""
    if sigma <= 0.0 or not np.any(channel):
        return channel
    k = _GAUSS_KERNELS.get(sigma)
    if k is None:
        k = _make_gaussian_kernel_1d(sigma)
        _GAUSS_KERNELS[sigma] = k
    r = len(k) // 2
    # Horizontal pass
    tmp = np.zeros_like(channel, dtype=np.float32)
    for i, w_val in enumerate(k):
        shift = i - r
        if shift == 0:
            np.maximum(tmp, channel * w_val, out=tmp)
        elif shift > 0:
            np.maximum(tmp[:, shift:], channel[:, :-shift] * w_val, out=tmp[:, shift:])
        else:
            np.maximum(tmp[:, :shift], channel[:, -shift:] * w_val, out=tmp[:, :shift])
    # Vertical pass
    out = np.zeros_like(channel, dtype=np.float32)
    for i, w_val in enumerate(k):
        shift = i - r
        if shift == 0:
            np.maximum(out, tmp * w_val, out=out)
        elif shift > 0:
            np.maximum(out[shift:, :], tmp[:-shift, :] * w_val, out=out[shift:, :])
        else:
            np.maximum(out[:shift, :], tmp[-shift:, :] * w_val, out=out[:shift, :])
    return out


def build_input_tensors(
    tile_vocab: np.ndarray,
    passable: np.ndarray,
    roads: np.ndarray,
    revealed: np.ndarray,
    witnessed_pois: np.ndarray,
    spawn_yx: Optional[Tuple[int, int]],
    player_yx: Optional[Tuple[int, int]],
    pad_size: int = PAD_SIZE,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build strictly fog-masked 1:1 padded `(tile_vocab_pad, cont_feats_pad)`.

    Zero-leakage guarantee: every tile where `revealed == 0` has `tile_vocab = 0`,
    `passable = 0`, `impassable = 0`, `roads = 0`, and `witnessed_pois = 0`.
    """
    h, w = tile_vocab.shape
    rev = (revealed > 0).astype(np.uint8)
    rev_f = rev.astype(np.float32)

    # Strictly mask all map channels by revealed
    tv_masked = (tile_vocab * rev).astype(np.int64)
    pass_masked = (passable > 0).astype(np.float32) * rev_f
    impass_masked = (passable == 0).astype(np.float32) * rev_f
    road_masked = (roads > 0).astype(np.float32) * rev_f
    poi_masked = (witnessed_pois > 0).astype(np.float32) * rev_f[None, :, :]

    # Spawn & player spatial anchor channels — strictly gated on revealed tiles (zero leakage)
    spawn_ch = np.zeros((h, w), dtype=np.float32)
    if (
        spawn_yx is not None
        and 0 <= spawn_yx[0] < h
        and 0 <= spawn_yx[1] < w
        and rev[spawn_yx[0], spawn_yx[1]] > 0
    ):
        spawn_ch[spawn_yx[0], spawn_yx[1]] = 1.0
        spawn_ch = _blur_poi_channel(spawn_ch, 4.0)

    player_ch = np.zeros((h, w), dtype=np.float32)
    if (
        player_yx is not None
        and 0 <= player_yx[0] < h
        and 0 <= player_yx[1] < w
        and rev[player_yx[0], player_yx[1]] > 0
    ):
        player_ch[player_yx[0], player_yx[1]] = 1.0
        player_ch = _blur_poi_channel(player_ch, 4.0)

    # Stack continuous features: [revealed, passable, impassable, road, spawn, player, ...witnessed_pois]
    cont = np.concatenate(
        [
            rev_f[None, :, :],
            pass_masked[None, :, :],
            impass_masked[None, :, :],
            road_masked[None, :, :],
            spawn_ch[None, :, :],
            player_ch[None, :, :],
            poi_masked,
        ],
        axis=0,
    )

    tv_pad = _pad_2d(tv_masked, pad_size=pad_size, value=0)
    cont_pad = _pad_3d(cont, pad_size=pad_size, value=0)
    return tv_pad, cont_pad


def _apply_dihedral(arr: np.ndarray, k_rot: int, flip_h: bool) -> np.ndarray:
    """Apply dihedral D4 symmetry (k*90 deg rotation + optional horizontal flip)."""
    out = arr
    if k_rot:
        out = np.rot90(out, k=k_rot, axes=(-2, -1))
    if flip_h:
        out = np.flip(out, axis=-1)
    return np.ascontiguousarray(out)


class DSTMapDataset(Dataset):
    """PyTorch Dataset of 1:1 DST maps with online fog-of-war & D4 augmentation."""

    def __init__(
        self,
        npz_paths: Sequence[str | Path],
        shard: str,
        *,
        augment: bool = True,
        poi_obs_dropout: float = 0.25,
        fixed_seed: Optional[int] = None,
        pad_size: int = PAD_SIZE,
    ) -> None:
        self.paths = [Path(p) for p in npz_paths]
        self.spec: ShardSpec = get_shard_spec(shard)
        self.augment = augment
        self.poi_obs_dropout = poi_obs_dropout
        self.fixed_seed = fixed_seed
        self.pad_size = pad_size
        self.num_biomes = len(self.spec.biomes)
        self.num_pois = len(self.spec.pois)
        self.cont_channels = 6 + self.num_pois

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rng = (
            np.random.default_rng(self.fixed_seed + idx)
            if self.fixed_seed is not None
            else np.random.default_rng()
        )
        m: ParsedMap = load_parsed_map(self.paths[idx], expected_shard=self.spec.shard)
        h, w = m.height, m.width
        if h > self.pad_size or w > self.pad_size:
            raise ValueError(f"Map {self.paths[idx]} is {w}x{h}, exceeding PAD_SIZE={self.pad_size}.")

        tiles_clamped = np.minimum(m.tiles, _MAX_TILE_ID - 1)
        tile_vocab = _TILE_TO_VOCAB_LUT[tiles_clamped]
        passable = _TILE_PASSABLE_LUT[tiles_clamped]

        # Rasterize exact sparse POI coordinates into binary [P, H, W]
        poi_raw = np.zeros((self.num_pois, h, w), dtype=np.float32)
        if len(m.poi_coords) > 0:
            p_idx = m.poi_coords[:, 0]
            py = m.poi_coords[:, 1]
            px = m.poi_coords[:, 2]
            poi_raw[p_idx, py, px] = 1.0

        # Simulate realistic fog of war
        revealed, spawn_yx, player_yx = simulate_fog_of_war(
            passable, m.roads, m.spawn_tiles, rng
        )

        # Apply optional entity-observation dropout on witnessed POIs during training
        # so the model remains accurate even when some entities weren't logged in live play.
        witnessed_pois = poi_raw
        if self.augment and self.poi_obs_dropout > 0.0:
            keep = (rng.random(poi_raw.shape) >= self.poi_obs_dropout).astype(np.float32)
            witnessed_pois = poi_raw * keep

        tv_pad, cont_pad = build_input_tensors(
            tile_vocab=tile_vocab,
            passable=passable,
            roads=m.roads,
            revealed=revealed,
            witnessed_pois=witnessed_pois,
            spawn_yx=spawn_yx,
            player_yx=player_yx,
            pad_size=self.pad_size,
        )

        # Build ground-truth biome + raw binary POI targets at 1:1 padded resolution
        # (Gaussian dilation for rare POIs is applied on GPU inside train.py for ~15x faster loading)
        biome_tgt = _pad_3d(m.biomes.astype(np.float32), pad_size=self.pad_size, value=0)
        poi_tgt = _pad_3d(poi_raw, pad_size=self.pad_size, value=0)
        valid_pad = _pad_2d(np.ones((h, w), dtype=np.float32), pad_size=self.pad_size, value=0)
        rev_pad = cont_pad[0]  # already padded revealed mask

        if self.augment:
            k_rot = int(rng.integers(0, 4))
            flip_h = bool(rng.integers(0, 2))
            if k_rot or flip_h:
                tv_pad = _apply_dihedral(tv_pad, k_rot, flip_h)
                cont_pad = _apply_dihedral(cont_pad, k_rot, flip_h)
                biome_tgt = _apply_dihedral(biome_tgt, k_rot, flip_h)
                poi_tgt = _apply_dihedral(poi_tgt, k_rot, flip_h)
                valid_pad = _apply_dihedral(valid_pad, k_rot, flip_h)
                rev_pad = cont_pad[0]

        return {
            "tile_vocab": torch.from_numpy(tv_pad),        # int64 [P, P]
            "cont_feats": torch.from_numpy(cont_pad),      # float32 [C_in, P, P]
            "biome_target": torch.from_numpy(biome_tgt),   # float32 [B, P, P]
            "poi_target": torch.from_numpy(poi_tgt),       # float32 [K, P, P]
            "valid_mask": torch.from_numpy(valid_pad),     # float32 [P, P]
            "revealed_mask": torch.from_numpy(rev_pad),    # float32 [P, P]
        }
