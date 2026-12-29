"""Standalone verification suite for MapUNet v3 (keeps v2 tests untouched)."""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import tempfile
import unittest
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch

from ..taxonomy import TAXONOMY_HASH as TAXONOMY_HASH_V2
from ..unet import MapUNet
from .fog_sim import DSTMapDatasetV3
from .generate_maps import extract_from_raw_dir_v3
from .parse_save import (
    ParsedMap,
    ParsedMapV3,
    compute_labyrinth_connectivity,
    is_valid_map_file_v3,
    load_parsed_map_v3,
    parse_save_file_v3,
    parse_save_seed,
    save_parsed_map_v3,
)
from .taxonomy import (
    CAVES_BIOMES_V3,
    CAVES_POIS_V3,
    DERIVED_ONLY_POIS,
    PAD_SIZE,
    SURFACE_BIOMES_V3,
    SURFACE_POIS_V3,
    TAXONOMY_HASH_V3,
    get_shard_spec_v3,
    resolve_target_alias_v3,
)
from .train import load_checkpoint_v3, save_checkpoint_v3


class TestMapModelV3(unittest.TestCase):
    def test_v2_taxonomy_hash_completely_untouched(self) -> None:
        self.assertEqual(TAXONOMY_HASH_V2, "3ad1b680272899b5")
        self.assertNotEqual(TAXONOMY_HASH_V3, TAXONOMY_HASH_V2)
        self.assertEqual(len(SURFACE_BIOMES_V3), 22)
        self.assertEqual(len(SURFACE_POIS_V3), 34)
        self.assertEqual(len(CAVES_BIOMES_V3), 21)
        self.assertEqual(len(CAVES_POIS_V3), 21)

    def test_v3_aliases(self) -> None:
        self.assertEqual(resolve_target_alias_v3("surface", "livingtree"), "poi_livingtree")
        self.assertEqual(resolve_target_alias_v3("surface", "scrappy werepig"), "poi_junkyard")
        self.assertEqual(resolve_target_alias_v3("surface", "terrarium"), "poi_terrarium")
        self.assertEqual(resolve_target_alias_v3("surface", "mandrake forest"), "biome_mandrake_forest")
        self.assertEqual(resolve_target_alias_v3("surface", "moonstone forest"), "biome_moonstone_forest")
        self.assertEqual(resolve_target_alias_v3("surface", "pig village"), "biome_pig_village")
        self.assertEqual(resolve_target_alias_v3("surface", "crab king"), "poi_crabking")
        self.assertEqual(resolve_target_alias_v3("surface", "pearl"), "poi_pearl")
        self.assertEqual(resolve_target_alias_v3("surface", "moon quay"), "poi_moon_quay")
        self.assertEqual(resolve_target_alias_v3("surface", "mangroves"), "poi_mangroves")
        self.assertEqual(resolve_target_alias_v3("caves", "labyrinth gateway"), "poi_labyrinth_gateway")
        self.assertEqual(resolve_target_alias_v3("caves", "labyrinth approach"), "biome_labyrinth_approach")
        self.assertEqual(resolve_target_alias_v3("caves", "toadstool mud"), "biome_toadstool_mud")
        self.assertEqual(resolve_target_alias_v3("caves", "toadstool cave"), "biome_toadstool_cave")
        self.assertEqual(resolve_target_alias_v3("caves", "light bubls"), "poi_lightbulb")
        self.assertEqual(resolve_target_alias_v3("caves", "ancient psuedo sciene station"), "poi_ancient_altar")
        self.assertEqual(resolve_target_alias_v3("caves", "ruins sacred"), "biome_ruins_sacred")
        self.assertEqual(resolve_target_alias_v3("caves", "blue mushroom"), "biome_blue_mushtree")
        self.assertEqual(resolve_target_alias_v3("surface", "pig houses"), "poi_pighouse")
        self.assertEqual(resolve_target_alias_v3("surface", "gold rocks"), "poi_gold_rock")
        self.assertEqual(resolve_target_alias_v3("surface", "forest"), "biome_forest_all")
        self.assertEqual(TAXONOMY_HASH_V3, "f45853067b132027")

    def test_passable_labyrinth_connectivity_excludes_chasms_and_finds_multiple_bridges(self) -> None:
        h, w = 64, 64
        passable = np.zeros((h, w), dtype=np.uint8)
        lab_mask = np.zeros((h, w), dtype=np.uint8)
        # Main cave landmass on the left (x=5..25)
        passable[10:55, 5:26] = 1
        # Labyrinth landmass on the right (x=30..55), separated by a 4-tile chasm (x=26..29)
        passable[10:55, 30:55] = 1
        lab_mask[10:55, 30:55] = 1
        # Bridge 1 (top, y=15..16) and Bridge 2 (bottom, y=45..46) cross the chasm
        passable[15:17, 26:30] = 1
        passable[45:47, 26:30] = 1
        # Unreachable island adjacent to Labyrinth on far right (no spawn path!)
        passable[25:35, 56:60] = 1

        spawns = np.array([[30, 10]], dtype=np.int16)
        approach, gateways = compute_labyrinth_connectivity(passable, lab_mask, spawns)

        self.assertEqual(len(gateways), 2, f"Expected 2 distinct passable gateways, got {gateways}")
        # Chasm middle cliff at y=30, x=25 must NOT be a gateway
        for gy, gx in gateways:
            self.assertEqual(passable[gy, gx], 1)
            self.assertEqual(lab_mask[gy, gx], 0)
            self.assertTrue(gy in (15, 16, 45, 46), f"Unexpected gateway row {gy}")
            self.assertEqual(gx, 29)
        # Approach funnel must NEVER touch the unreachable island at x>=56
        self.assertEqual(int(approach[:, 56:].sum()), 0)
        self.assertGreater(int(approach.sum()), 20)

    def test_derived_only_poi_never_leaks_into_witnessed_inputs(self) -> None:
        spec = get_shard_spec_v3("caves")
        gw_idx = spec.pois.index("poi_labyrinth_gateway")
        self.assertIn("poi_labyrinth_gateway", DERIVED_ONLY_POIS)
        self.assertIn(gw_idx, spec.derived_only_poi_indices)

        with tempfile.TemporaryDirectory() as td:
            npz = Path(td) / "map_00000.npz"
            pm = ParsedMap(
                shard="caves",
                width=64,
                height=64,
                tiles=np.full((64, 64), 13, dtype=np.uint16),
                roads=np.zeros((64, 64), dtype=np.uint8),
                biomes=np.zeros((len(spec.biomes), 64, 64), dtype=np.uint8),
                # Place poi_labyrinth_gateway RIGHT AT spawn (32, 32) so it is 100% revealed!
                poi_coords=np.array([[gw_idx, 32, 32]], dtype=np.int16),
                spawn_tiles=np.array([[32, 32]], dtype=np.int16),
            )
            save_parsed_map_v3(pm, npz)
            ds = DSTMapDatasetV3([npz], "caves", augment=False, poi_obs_dropout=0.0, fixed_seed=7, pad_size=64)
            item = ds[0]
            # Target must be active at (32, 32)
            self.assertEqual(float(item["poi_target"][gw_idx, 32, 32]), 1.0)
            # Input witnessed_pois channel (6 + gw_idx) MUST be strictly 0 everywhere!
            self.assertEqual(float(item["cont_feats"][6 + gw_idx].sum()), 0.0)

    def test_v3_checkpoint_roundtrip_and_shard_guard(self) -> None:
        spec = get_shard_spec_v3("surface")
        model = MapUNet(
            cont_channels=6 + len(spec.pois),
            num_biomes=len(spec.biomes),
            num_pois=len(spec.pois),
            channels=(8, 16, 32, 48, 64),
            bottleneck_layers=1,
        )
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "surface_unet_v3.pt"
            save_checkpoint_v3(ckpt, model, "surface", 1, {"val_loss": 0.9})
            loaded, meta = load_checkpoint_v3(ckpt, device="cpu", expected_shard="surface")
            self.assertEqual(meta["taxonomy_hash"], TAXONOMY_HASH_V3)
            self.assertIsInstance(loaded, MapUNet)
            with self.assertRaises(ValueError):
                load_checkpoint_v3(ckpt, device="cpu", expected_shard="caves")

    def test_seed_parsing_and_gzip_raw_reextraction(self) -> None:
        lua_int_seed = (
            'tablefunctions["meta_fn"] = function()\n'
            'return {build_version="768999",seed=1417335538,saveversion=5.27}\nend\n'
        )
        lua_str_seed = 'savedata["meta"] = {seed="987654321"}\n'
        self.assertEqual(parse_save_seed(lua_int_seed), "1417335538")
        self.assertEqual(parse_save_seed(lua_str_seed), "987654321")

        # Build a minimal valid 8x8 synthetic DST forest save and gzip it
        tiles = np.full((8, 8), 6, dtype="<u2")
        tiles_b64 = base64.b64encode(tiles.tobytes()).decode("ascii")
        synth_lua = (
            'tablefunctions["meta_fn"] = function()\n'
            'return {level_id="SURVIVAL_TOGETHER",seed=1417335538}\nend\n'
            'tablefunctions["map_fn"] = function()\n'
            f'return {{prefab="forest",width=8,height=8,tiles="{tiles_b64}",roads={{}},topology={{ids={{}},nodes={{}}}}}}\n'
            'end\n'
            'savedata["map"] = tablefunctions["map_fn"]()\n'
            'tablefunctions["ents_livingtree_fn"] = function()\n'
            'return {{x=0.0,z=0.0}}\nend\n'
        )
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            raw_surf = td_p / "raw" / "surface"
            raw_surf.mkdir(parents=True)
            gz_file = raw_surf / "map_00000.lua.gz"
            with gzip.open(gz_file, "wt", encoding="utf-8") as fh:
                fh.write(synth_lua)

            # Direct .gz parse
            pm = parse_save_file_v3(gz_file, shard="surface")
            self.assertEqual(pm.seed, "1417335538")
            self.assertEqual(pm.width, 8)

            # Full --from-raw-dir extraction on .lua.gz -> .npz + seeds.jsonl
            out_dir = td_p / "out"
            fails = extract_from_raw_dir_v3(td_p / "raw", out_dir, "surface", workers=1)
            self.assertEqual(fails, 0)
            npz_path = out_dir / "surface" / "map_00000.npz"
            self.assertTrue(is_valid_map_file_v3(npz_path, "surface", require_seed=True))
            loaded = load_parsed_map_v3(npz_path, expected_shard="surface")
            self.assertEqual(loaded.seed, "1417335538")
            seeds_lines = (out_dir / "surface" / "seeds.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(seeds_lines), 1)
            rec = json.loads(seeds_lines[0])
            self.assertEqual(rec, {"file": "map_00000.npz", "shard": "surface", "seed": "1417335538", "width": 8, "height": 8})

            # Missing-seed npz must fail require_seed=True
            no_seed_npz = out_dir / "surface" / "no_seed.npz"
            save_parsed_map_v3(
                ParsedMapV3(
                    shard="surface", width=8, height=8, tiles=pm.tiles, roads=pm.roads,
                    biomes=pm.biomes, poi_coords=pm.poi_coords, spawn_tiles=pm.spawn_tiles, seed=""
                ),
                no_seed_npz,
            )
            self.assertTrue(is_valid_map_file_v3(no_seed_npz, "surface", require_seed=False))
            self.assertFalse(is_valid_map_file_v3(no_seed_npz, "surface", require_seed=True))


def audit_raw_saves(raw_dir: Path) -> None:
    """Audit extracted v3 positive rates across a directory of raw saves."""
    for shard in ("surface", "caves"):
        sdir = raw_dir / shard
        if not sdir.is_dir():
            continue
        files = sorted(p for p in sdir.iterdir() if p.is_file() and not p.name.endswith(".meta") and not p.name.startswith("."))
        if not files:
            continue
        spec = get_shard_spec_v3(shard)
        b_present = np.zeros(len(spec.biomes), dtype=np.int32)
        p_present = np.zeros(len(spec.pois), dtype=np.int32)
        p_total = np.zeros(len(spec.pois), dtype=np.int32)
        impass_non_ocean_pois = 0
        ocean_pois = {"poi_crabking", "poi_pearl", "poi_moon_quay", "poi_mangroves"}
        for fp in files:
            pm = parse_save_file_v3(fp, shard=shard)
            for bi in range(len(spec.biomes)):
                if pm.biomes[bi].any():
                    b_present[bi] += 1
            seen_p = set()
            for pi, ty, tx in pm.poi_coords.tolist():
                seen_p.add(pi)
                p_total[pi] += 1
                if spec.pois[pi] not in ocean_pois and pm.biomes[spec.biomes.index("biome_land_passable"), ty, tx] == 0:
                    impass_non_ocean_pois += 1
            for pi in seen_p:
                p_present[pi] += 1
        print(f"\n=== V3 RAW SAVE AUDIT ({shard}, N={len(files)}, hash={TAXONOMY_HASH_V3}) ===")
        print(f"  Non-ocean POIs on impassable tiles: {impass_non_ocean_pois}")
        print("  New/key biomes present:")
        for bi, bname in enumerate(spec.biomes):
            if b_present[bi] < len(files) or any(k in bname for k in ("forest", "pig_village", "mactusk", "toadstool", "labyrinth", "waterlogged")):
                print(f"    {bname:28s}: {b_present[bi]:2d}/{len(files)}")
        print("  New/key POIs present (count avg):")
        for pi, pname in enumerate(spec.pois):
            if any(k in pname for k in ("living", "mandrake", "junk", "terrarium", "crab", "pearl", "quay", "mangrove", "gateway", "toadstool", "guardian", "altar", "moonbase")):
                print(f"    {pname:28s}: {p_present[pi]:2d}/{len(files)} (avg {p_total[pi]/max(p_present[pi],1):.2f})")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Verify MapUNet v3 unit invariants and optional raw saves.")
    parser.add_argument("--raw-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestMapModelV3)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful():
        return 1
    if args.raw_dir is not None:
        audit_raw_saves(args.raw_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
