"""Zero-leakage fog-of-war dataset loader for MapUNet v3.

Reuses all fog simulation & tensor packing primitives from `map_model/fog_sim.py`
and additionally masks out `DERIVED_ONLY_POIS` (such as `poi_labyrinth_gateway`)
from the input `witnessed_pois` channels so live-impossible topological labels
are supervised on output ONLY and never leaked into model inputs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from ..fog_sim import (
    _MAX_TILE_ID,
    _TILE_PASSABLE_LUT,
    _TILE_TO_VOCAB_LUT,
    _apply_dihedral,
    _pad_2d,
    _pad_3d,
    build_input_tensors,
    simulate_fog_of_war,
)
from ..parse_save import ParsedMap
from .parse_save import load_parsed_map_v3
from .taxonomy import PAD_SIZE, ShardSpecV3, get_shard_spec_v3


class DSTMapDatasetV3(Dataset):
    """PyTorch Dataset of 1:1 v3 DST maps with online fog-of-war & D4 augmentation."""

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
        self.spec: ShardSpecV3 = get_shard_spec_v3(shard)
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
        m: ParsedMap = load_parsed_map_v3(self.paths[idx], expected_shard=self.spec.shard)
        h, w = m.height, m.width
        if h > self.pad_size or w > self.pad_size:
            raise ValueError(
                f"Map {self.paths[idx]} is {w}x{h}, exceeding PAD_SIZE={self.pad_size}."
            )

        tiles_clamped = np.minimum(m.tiles, _MAX_TILE_ID - 1)
        tile_vocab = _TILE_TO_VOCAB_LUT[tiles_clamped]
        passable = _TILE_PASSABLE_LUT[tiles_clamped]

        poi_raw = np.zeros((self.num_pois, h, w), dtype=np.float32)
        if len(m.poi_coords) > 0:
            poi_raw[m.poi_coords[:, 0], m.poi_coords[:, 1], m.poi_coords[:, 2]] = 1.0

        revealed, spawn_yx, player_yx = simulate_fog_of_war(
            passable, m.roads, m.spawn_tiles, rng
        )

        # Build witnessed_pois strictly excluding derived-only topological POIs
        witnessed_pois = poi_raw.copy()
        for d_idx in self.spec.derived_only_poi_indices:
            witnessed_pois[d_idx] = 0.0
        if self.augment and self.poi_obs_dropout > 0.0:
            keep = (rng.random(witnessed_pois.shape) >= self.poi_obs_dropout).astype(np.float32)
            witnessed_pois *= keep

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

        biome_tgt = _pad_3d(m.biomes.astype(np.float32), pad_size=self.pad_size, value=0)
        poi_tgt = _pad_3d(poi_raw, pad_size=self.pad_size, value=0)
        valid_pad = _pad_2d(np.ones((h, w), dtype=np.float32), pad_size=self.pad_size, value=0)
        rev_pad = cont_pad[0]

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
            "tile_vocab": torch.from_numpy(tv_pad),
            "cont_feats": torch.from_numpy(cont_pad),
            "biome_target": torch.from_numpy(biome_tgt),
            "poi_target": torch.from_numpy(poi_tgt),
            "valid_mask": torch.from_numpy(valid_pad),
            "revealed_mask": torch.from_numpy(rev_pad),
        }
