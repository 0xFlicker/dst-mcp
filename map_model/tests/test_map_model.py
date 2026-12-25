"""Unit tests for map_model taxonomy, fog-of-war zero-leakage, UNet, and frontier planner."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from map_model.fog_sim import build_input_tensors, simulate_fog_of_war
from map_model.frontier_planner import (
    compute_geodesic_distance,
    extract_top_peaks,
    rank_frontiers_for_target,
    render_prediction_preview,
)
from map_model.taxonomy import (
    CAVES_BIOMES,
    CAVES_POIS,
    PAD_SIZE,
    SURFACE_BIOMES,
    SURFACE_POIS,
    resolve_target_alias,
    tile_to_world,
    world_to_tile,
)
from map_model.unet import MapUNet


class TestMapModel(unittest.TestCase):
    def test_taxonomy_aliases(self) -> None:
        self.assertEqual(resolve_target_alias("surface", "pig king biome"), "biome_pig_king")
        self.assertEqual(resolve_target_alias("surface", "pig houses"), "poi_pighouse")
        self.assertEqual(resolve_target_alias("surface", "gold rocks"), "poi_gold_rock")
        self.assertEqual(resolve_target_alias("surface", "grass"), "poi_grass")
        self.assertEqual(resolve_target_alias("surface", "moonbase"), "poi_moonbase")
        self.assertEqual(resolve_target_alias("surface", "glommer"), "poi_glommer")
        self.assertEqual(resolve_target_alias("caves", "light bubls"), "poi_lightbulb")
        self.assertEqual(resolve_target_alias("caves", "mud biome"), "biome_mud")
        self.assertEqual(resolve_target_alias("caves", "glowberries"), "poi_glowberry")
        self.assertEqual(resolve_target_alias("caves", "the ruins"), "biome_ruins_all")
        self.assertEqual(resolve_target_alias("caves", "ancient psuedo sciene station"), "poi_ancient_altar")
        self.assertEqual(resolve_target_alias("caves", "the ancient guardian"), "poi_ancient_guardian")
        self.assertEqual(len(SURFACE_BIOMES), 17)
        self.assertEqual(len(SURFACE_POIS), 26)
        self.assertEqual(len(CAVES_BIOMES), 18)
        self.assertEqual(len(CAVES_POIS), 20)

    def test_world_tile_roundtrip(self) -> None:
        tx, ty = world_to_tile(560.0, -672.0, 425, 425)
        self.assertEqual((tx, ty), (352, 44))
        wx, wz = tile_to_world(tx, ty, 425, 425)
        self.assertAlmostEqual(wx, 560.0, delta=2.5)
        self.assertAlmostEqual(wz, -672.0, delta=2.5)

    def test_fog_of_war_zero_leakage(self) -> None:
        h, w = 64, 64
        tile_vocab = np.full((h, w), 7, dtype=np.int64)
        passable = np.ones((h, w), dtype=np.uint8)
        roads = np.ones((h, w), dtype=np.uint8)
        witnessed = np.ones((4, h, w), dtype=np.float32)
        revealed = np.zeros((h, w), dtype=np.uint8)
        revealed[20:30, 20:30] = 1

        tv_pad, cf_pad = build_input_tensors(
            tile_vocab, passable, roads, revealed, witnessed, (25, 25), (25, 25), pad_size=64
        )
        fog = revealed == 0
        # Every unrevealed tile must be strictly zero in tile_vocab, passable, impassable, road, and witnessed_pois
        self.assertEqual(int(tv_pad[fog].sum()), 0)
        self.assertEqual(float(cf_pad[0][fog].sum()), 0.0)  # revealed
        self.assertEqual(float(cf_pad[1][fog].sum()), 0.0)  # passable
        self.assertEqual(float(cf_pad[2][fog].sum()), 0.0)  # impassable
        self.assertEqual(float(cf_pad[3][fog].sum()), 0.0)  # road
        self.assertEqual(float(cf_pad[6:][:, fog].sum()), 0.0)  # witnessed POIs

    def test_simulate_fog_of_war_bounds(self) -> None:
        passable = np.zeros((100, 100), dtype=np.uint8)
        passable[10:90, 10:90] = 1
        roads = np.zeros((100, 100), dtype=np.uint8)
        roads[50, 10:90] = 1
        spawns = np.array([[50, 50]], dtype=np.int16)
        rev, spawn_yx, player_yx = simulate_fog_of_war(
            passable, roads, spawns, np.random.default_rng(42), target_fraction=0.15
        )
        self.assertEqual(spawn_yx, (50, 50))
        self.assertGreater(int(rev.sum()), 100)
        self.assertEqual(int(rev[player_yx[0], player_yx[1]]), 1)

    def test_unet_1to1_forward_shape(self) -> None:
        model = MapUNet(
            cont_channels=6 + len(SURFACE_POIS),
            num_biomes=len(SURFACE_BIOMES),
            num_pois=len(SURFACE_POIS),
            channels=(16, 32, 64, 96, 128),
            bottleneck_layers=1,
        )
        tv = torch.zeros((1, PAD_SIZE, PAD_SIZE), dtype=torch.long)
        cf = torch.zeros((1, 6 + len(SURFACE_POIS), PAD_SIZE, PAD_SIZE), dtype=torch.float32)
        with torch.no_grad():
            b_logits, p_logits = model(tv, cf)
        self.assertEqual(tuple(b_logits.shape), (1, len(SURFACE_BIOMES), PAD_SIZE, PAD_SIZE))
        self.assertEqual(tuple(p_logits.shape), (1, len(SURFACE_POIS), PAD_SIZE, PAD_SIZE))

    def test_geodesic_and_frontier_ranking(self) -> None:
        h, w = 100, 100
        passable = np.ones((h, w), dtype=np.uint8)
        # Impassable wall splitting left and right except at y=90
        passable[:85, 50] = 0
        roads = np.zeros((h, w), dtype=np.uint8)
        geodesic = compute_geodesic_distance(passable, roads, (20, 20))
        # Direct point on same side is closer than point across wall
        self.assertLess(float(geodesic[20, 40]), float(geodesic[20, 60]))

        # Target hotspot near (20, 80) -> frontier near (20, 75) should beat (80, 10)
        prob = np.zeros((h, w), dtype=np.float32)
        prob[16:25, 76:85] = 0.9
        fog = np.ones((h, w), dtype=np.float32)
        f1x, f1z = tile_to_world(10, 80, w, h)
        f2x, f2z = tile_to_world(70, 20, w, h)
        ranked = rank_frontiers_for_target(
            prob, fog, geodesic, (20, 20), [{"x": f1x, "z": f1z}, {"x": f2x, "z": f2z}], width=w, height=h
        )
        self.assertEqual(ranked[0]["index"], 1)

        peaks = extract_top_peaks(prob, fog, width=w, height=h, top_k=2)
        self.assertEqual(len(peaks), 1)
        self.assertGreater(peaks[0]["probability"], 0.85)

        with tempfile.TemporaryDirectory() as td:
            png = render_prediction_preview(
                1 - fog.astype(np.uint8), passable, prob, (20, 20), peaks, Path(td) / "preview.png"
            )
            self.assertTrue(png.is_file())
            self.assertTrue(png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))


if __name__ == "__main__":
    unittest.main()
