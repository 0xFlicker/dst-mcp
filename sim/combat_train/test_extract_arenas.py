"""Unit and bank-integrity tests for `sim/combat_train/extract_arenas.py`.

Verifies:
1. Bitgrid pack/unpack roundtrip, coordinate alignment, and road/web passable masking.
2. Klei physics radius table sanity (including NOBLOCK exclusion of `pillar_stalactite`).
3. Raw Lua save entity + road-spline parsing and exact sub-tile patch slicing.
4. Binary `DSTCA001` zero-allocation layout, stride alignment, and roundtrip fidelity.
5. Spawn point connectivity (same LCC), obstacle clearance (>= 1.5u), and zero NaNs.
6. Synthetic split-disjoint pipeline end-to-end test + leakage detection.
7. Live generated `.local/combat_arenas/` bank integrity check (when present on disk):
   SHA-256 verification of `train.bin`/`val.bin`/`test.bin`, strict zero map/world
   overlap across Train / Val / Locked Test, archetype coverage, obstacle radii,
   zero NaNs, and spawn clearance across EVERY arena in all three splits!
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from map_model.parse_save import ParsedMap, save_parsed_map
from map_model.taxonomy import TAXONOMY_HASH, get_shard_spec
from sim.combat_train import extract_arenas as ea


def _make_synthetic_save_text(shard: str, width: int = 32, height: int = 32) -> str:
    """Create a minimal synthetic DST Lua save string for unit-testing the entity/road parser."""
    prefab = "cave" if shard == "caves" else "forest"
    base_tile = 17 if shard == "caves" else 6  # MUD or GRASS
    tiles = np.full((height, width), base_tile, dtype="<u2")
    # Put an impassable strip along left edge (x tiles 0..1) and a web tile at (16, 16)
    tiles[:, :2] = 1 if shard == "caves" else 201
    tiles[16, 16] = ea.WORLD_TILE_WEB
    raw_bytes = b"VRSN" + struct.pack("<I", 1) + tiles.tobytes()
    b64 = base64.b64encode(raw_bytes).decode("ascii")

    task_name = "MudWorld" if shard == "caves" else "Forest hunters"
    # Tile (16, 16) has world center ((16 - 16)*4, (16 - 16)*4) = (0.0, 0.0)
    poly = "{-60,-60},{60,-60},{60,60},{-60,60}"
    if shard == "caves":
        ents = (
            'tablefunctions["ents_pillar_ruins_fn"] = function() return {{x=10.25,z=-8.5}} end\n'
            'tablefunctions["ents_pillar_stalactite_fn"] = function() return {{x=0.0,z=0.0}} end\n'
            'tablefunctions["ents_stalagmite_fn"] = function() return {{x=-12.75,z=6.25}} end\n'
            'tablefunctions["ents_flower_cave_double_fn"] = function() return {{x=4.5,z=4.5}} end\n'
            'tablefunctions["ents_nightmarelight_fn"] = function() return {{x=-8.0,z=-10.0}} end\n'
            'tablefunctions["ents_dropperweb_fn"] = function() return {{x=14.0,z=14.0}} end\n'
            'tablefunctions["ents_ruins_statue_head_spawner_fn"] = function() return {{x=-4.0,z=12.0}} end\n'
        )
    else:
        ents = (
            'tablefunctions["ents_evergreen_fn"] = function() return {{x=8.25,z=-6.75},{x=-14.5,z=10.0}} end\n'
            'tablefunctions["ents_rock2_fn"] = function() return {{x=-10.0,z=-12.0}} end\n'
            'tablefunctions["ents_pond_fn"] = function() return {{x=16.0,z=12.0}} end\n'
            'tablefunctions["ents_spiderden_fn"] = function() return {{x=-18.0,z=14.0,data={stage=3}}} end\n'
            'tablefunctions["ents_pighouse_fn"] = function() return {{x=12.0,z=-16.0}} end\n'
            'tablefunctions["ents_tallbirdnest_fn"] = function() return {{x=-2.0,z=18.0}} end\n'
            'tablefunctions["ents_gravestone_fn"] = function() return {{x=18.0,z=-4.0}} end\n'
        )

    return (
        'local tablefunctions = {}\n'
        'tablefunctions["map_fn"] = function()\n'
        'return {\n'
        f'  prefab="{prefab}",\n'
        f'  width={width},\n'
        f'  height={height},\n'
        f'  tiles="{b64}",\n'
        '  roads={{1,{-24.0,0.0},{24.0,0.0}}},\n'
        f'  topology={{ids={{"{task_name}:0:Room"}},nodes={{{{poly={{{poly}}}}}}}}},\n'
        '}\n'
        'end\n'
        'savedata["map"] = tablefunctions["map_fn"]()\n'
        + ents
    )


class TestExtractArenasCore(unittest.TestCase):
    def test_struct_sizes_and_alignment(self) -> None:
        self.assertEqual(ea.HEADER_SIZE, 64)
        self.assertEqual(ea.ARENA_STRIDE, 1600)
        self.assertEqual(ea.SUBREC_STRIDE, 16)
        self.assertEqual(ea.ARENA_HEADER_STRUCT.size, 64)
        self.assertEqual(ea.GRID_ROWS_STRUCT.size, 512)

    def test_bitgrid_pack_unpack_roundtrip(self) -> None:
        rng = np.random.default_rng(42)
        mask = rng.random((64, 64)) > 0.37
        packed = ea.bool_grid_to_u64(mask)
        self.assertEqual(packed.dtype, np.uint64)
        self.assertEqual(packed.shape, (64,))
        unpacked = ea.u64_to_bool_grid(packed)
        np.testing.assert_array_equal(mask, unpacked)

        # Verify bit ix in row iz matches cell (ix, iz)
        single = np.zeros((64, 64), dtype=bool)
        single[17, 63] = True
        single[0, 0] = True
        p = ea.bool_grid_to_u64(single)
        self.assertEqual(int(p[17]), 1 << 63)
        self.assertEqual(int(p[0]), 1)

    def test_klei_physics_radii_and_noblock_exclusions(self) -> None:
        self.assertAlmostEqual(ea.PREFAB_OBSTACLES["evergreen"][0], 0.25)
        self.assertAlmostEqual(ea.PREFAB_OBSTACLES["rock2"][0], 1.00)
        self.assertAlmostEqual(ea.PREFAB_OBSTACLES["stalagmite"][0], 1.00)
        self.assertAlmostEqual(ea.PREFAB_OBSTACLES["pillar_ruins"][0], 2.35)
        self.assertTrue(ea.PREFAB_OBSTACLES["pillar_ruins"][2] & ea.OBS_FLAG_CHARGE_BARRIER)
        self.assertFalse(ea.PREFAB_OBSTACLES["pillar_ruins"][2] & ea.OBS_FLAG_DESTRUCTIBLE)
        self.assertAlmostEqual(ea.PREFAB_OBSTACLES["pond"][0], 1.95)
        self.assertTrue(ea.PREFAB_OBSTACLES["pond"][2] & ea.OBS_FLAG_WATER_HAZARD)
        self.assertAlmostEqual(ea.PREFAB_OBSTACLES["ruins_statue_head"][0], 0.66)
        self.assertAlmostEqual(ea.PREFAB_OBSTACLES["wall_ruins"][0], 0.50)
        self.assertAlmostEqual(ea.PREFAB_OBSTACLES["spiderden"][0], 0.50)
        self.assertAlmostEqual(ea.PREFAB_OBSTACLES["pighouse"][0], 1.00)
        self.assertAlmostEqual(ea.PREFAB_OBSTACLES["monkeybarrel_spawner"][0], 1.00)
        self.assertAlmostEqual(ea.PREFAB_OBSTACLES["houndmound"][0], 0.50)
        self.assertAlmostEqual(ea.PREFAB_OBSTACLES["ancient_altar_spawner"][0], 0.80)
        self.assertNotIn("pillar_stalactite", ea.PREFAB_OBSTACLES)
        # Ambient lights & webs
        self.assertAlmostEqual(ea.PREFAB_LIGHTS["flower_cave"][0], 8.19)
        self.assertAlmostEqual(ea.PREFAB_LIGHTS["flower_cave_double"][0], 12.54)
        self.assertAlmostEqual(ea.PREFAB_LIGHTS["nightmarelight"][0], 6.00)
        self.assertAlmostEqual(ea.PREFAB_WEBS["dropperweb"][0], 5.00)
        self.assertAlmostEqual(ea.PREFAB_WEBS["spiderden"][0], 5.00)
        self.assertAlmostEqual(ea.PREFAB_WEBS["spiderden_3"][0], 9.00)

    def test_parse_synthetic_save_entities_and_subtile_patch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # Surface save test
            surf_save = td_p / "surf_save"
            surf_save.write_text(_make_synthetic_save_text("surface"), encoding="utf-8")
            raw_s = ea.parse_worldgen_save_entities(surf_save, "surface")
            self.assertEqual(raw_s.shard, "surface")
            self.assertEqual(len(raw_s.road_polylines), 1)
            # Check stage=3 spiderden escalated web creep radius to 9.0u
            self.assertEqual(len(raw_s.webs), 1)
            self.assertAlmostEqual(raw_s.webs[0][2], 9.0)
            # Check sub-tile exact coordinates preserved
            obs_xs = [round(o[0], 2) for o in raw_s.obstacles]
            self.assertIn(8.25, obs_xs)
            self.assertIn(16.0, obs_xs)
            patches_s = ea.extract_patches_from_raw_world(
                raw_s, split_id=0, world_id=10000, patches_target=2, seed=7
            )
            self.assertGreaterEqual(len(patches_s), 1)
            for p in patches_s:
                self.assertEqual(ea.validate_arena_record(p), [])
                self.assertGreater(int(ea.u64_to_bool_grid(p.road_grid).sum()), 0)

            # Caves save test
            cave_save = td_p / "cave_save"
            cave_save.write_text(_make_synthetic_save_text("caves"), encoding="utf-8")
            raw_c = ea.parse_worldgen_save_entities(cave_save, "caves")
            # pillar_stalactite must be excluded, pillar_ruins included with r=2.35
            pillars = [o for o in raw_c.obstacles if o[3] == ea.OBS_PILLAR]
            self.assertEqual(len(pillars), 1)
            self.assertAlmostEqual(pillars[0][0], 10.25)
            self.assertAlmostEqual(pillars[0][2], 2.35)
            self.assertEqual(len(raw_c.lights), 2)  # flower_cave_double + nightmarelight
            self.assertEqual(len(raw_c.webs), 1)    # dropperweb
            patches_c = ea.extract_patches_from_raw_world(
                raw_c, split_id=1, world_id=21000, patches_target=2, seed=9
            )
            self.assertGreaterEqual(len(patches_c), 1)
            for p in patches_c:
                self.assertEqual(ea.validate_arena_record(p), [])

    def test_all_procedural_benchmarks_valid_and_binary_roundtrip(self) -> None:
        arenas, wids, next_id = ea.generate_procedural_benchmarks(
            split_name="val",
            variants_per_kind=3,
            include_canonical=True,
            next_id=100,
            seed=12345,
        )
        self.assertEqual(len(arenas), len(ea.BENCHMARK_KINDS) * 4)
        self.assertEqual(len(set(wids)), len(wids))
        self.assertEqual(next_id, 100 + len(arenas))

        # Check every canonical benchmark tag is present and valid
        tags = {a.benchmark_tag for a in arenas if a.benchmark_tag}
        self.assertEqual(tags, set(ea.BENCHMARK_KINDS))
        for a in arenas:
            self.assertEqual(ea.validate_arena_record(a), [])

        # Write binary -> read back -> verify exact match
        with tempfile.TemporaryDirectory() as td:
            out_bin = Path(td) / "val.bin"
            stats = ea.write_arena_bank(out_bin, ea.SPLIT_TO_ID["val"], arenas)
            self.assertEqual(stats["num_arenas"], len(arenas))
            self.assertEqual(
                stats["sha256"], hashlib.sha256(out_bin.read_bytes()).hexdigest()
            )
            meta, loaded = ea.read_arena_bank(out_bin)
            self.assertEqual(meta["split"], ea.SPLIT_TO_ID["val"])
            self.assertEqual(len(loaded), len(arenas))
            for orig, back in zip(arenas, loaded):
                self.assertEqual(orig.arena_id, back.arena_id)
                self.assertEqual(orig.split, back.split)
                self.assertEqual(orig.shard, back.shard)
                self.assertEqual(orig.source, back.source)
                self.assertEqual(orig.archetype, back.archetype)
                self.assertEqual(orig.source_world_id, back.source_world_id)
                np.testing.assert_array_equal(orig.passable_grid, back.passable_grid)
                np.testing.assert_array_equal(orig.road_grid, back.road_grid)
                np.testing.assert_array_equal(orig.web_grid, back.web_grid)
                self.assertEqual(len(orig.obstacles), len(back.obstacles))
                self.assertEqual(len(orig.lights), len(back.lights))
                self.assertEqual(len(orig.webs), len(back.webs))
                self.assertEqual(len(orig.spawns), len(back.spawns))
                self.assertEqual(ea.validate_arena_record(back), [])

    def test_synthetic_end_to_end_pipeline_disjointness(self) -> None:
        """Build a mini synthetic map_dataset + run full build_arena_bank (skip_worldgen) and verify zero split leakage."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds_dir = root / "map_dataset"
            out_dir = root / "combat_arenas"

            splits_doc = {"taxonomy_hash": TAXONOMY_HASH}
            for shard in ("surface", "caves"):
                spec = get_shard_spec(shard)
                shard_dir = ds_dir / shard
                shard_dir.mkdir(parents=True, exist_ok=True)
                fnames = []
                for idx in range(6):
                    h, w = 48, 48
                    tiles = np.full((h, w), 17 if shard == "caves" else 6, dtype=np.uint16)
                    tiles[:, :8] = 1 if shard == "caves" else 201
                    roads = np.zeros((h, w), dtype=np.uint8)
                    roads[24, 10:44] = 1
                    biomes = np.ones((len(spec.biomes), h, w), dtype=np.uint8)
                    biomes[:, :, :8] = 0
                    pois = np.array([[0, 20, 20], [1, 22, 26], [3, 28, 30]], dtype=np.int16)
                    spawns = np.array([[24, 24]], dtype=np.int16)
                    pm = ParsedMap(shard=shard, width=w, height=h, tiles=tiles, roads=roads, biomes=biomes, poi_coords=pois, spawn_tiles=spawns)
                    fname = f"map_{idx:05d}.npz"
                    save_parsed_map(pm, shard_dir / fname)
                    fnames.append(fname)
                splits_doc[shard] = {
                    "train": fnames[:2],
                    "val": fnames[2:4],
                    "test": fnames[4:6],
                }
            (ds_dir / "splits.json").write_text(json.dumps(splits_doc), encoding="utf-8")

            res = ea.build_arena_bank(
                dataset_dir=ds_dir,
                out_dir=out_dir,
                map_counts={"train": 4, "val": 4, "test": 4},
                wg_worlds={"train": 0, "val": 0, "test": 0},
                wg_patches_per_world={"train": 0, "val": 0, "test": 0},
                bench_variants={"train": 1, "val": 1, "test": 1},
                skip_worldgen=True,
                seed=99,
            )
            manifest = res["manifest"]
            self.assertEqual(manifest["format"]["magic"], "DSTCA001")
            for split_name in ea.SPLIT_NAMES:
                bin_p = out_dir / f"{split_name}.bin"
                self.assertTrue(bin_p.is_file())
                self.assertEqual(
                    manifest["splits"][split_name]["sha256"],
                    hashlib.sha256(bin_p.read_bytes()).hexdigest(),
                )
            # Disjoint map_dataset IDs across splits
            for shard in ("surface", "caves"):
                t_set = set(manifest["provenance_world_ids"]["train"]["map_dataset_10k"][shard])
                v_set = set(manifest["provenance_world_ids"]["val"]["map_dataset_10k"][shard])
                x_set = set(manifest["provenance_world_ids"]["test"]["map_dataset_10k"][shard])
                self.assertTrue(t_set.isdisjoint(v_set))
                self.assertTrue(t_set.isdisjoint(x_set))
                self.assertTrue(v_set.isdisjoint(x_set))

    def test_spawn_clearance_rejects_cramped_obstacle_trap(self) -> None:
        # 64x64 open ground but completely filled with dense 2.0u pillars every 2.5u -> no valid spawns
        passable = np.ones((64, 64), dtype=bool)
        road = np.zeros((64, 64), dtype=bool)
        web = np.zeros((64, 64), dtype=bool)
        obs = []
        for x in range(-30, 31, 3):
            for z in range(-30, 31, 3):
                obs.append((float(x), float(z), 2.0, ea.OBS_PILLAR, ea.OBS_FLAG_CHARGE_BARRIER))
        rec = ea.finalize_arena(
            arena_id=1,
            split=0,
            shard=0,
            source=2,
            archetype=0,
            source_world_id=99999,
            passable_mask=passable,
            road_mask=road,
            web_mask=web,
            obstacles=obs,
            lights=[],
            webs=[],
        )
        self.assertIsNone(rec)


class TestLiveLocalArenaBank(unittest.TestCase):
    """Validates the actual built `.local/combat_arenas/` bank when present."""

    BANK_DIR = _REPO_ROOT / ".local" / "combat_arenas"
    MAP_SPLITS = _REPO_ROOT / ".local" / "map_dataset" / "splits.json"

    def test_built_arena_bank_integrity_and_disjointness(self) -> None:
        manifest_path = self.BANK_DIR / "manifest.json"
        if not manifest_path.is_file():
            self.skipTest(".local/combat_arenas/manifest.json not yet built")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["format"]["magic"], "DSTCA001")
        self.assertEqual(manifest["format"]["arena_stride_bytes"], 1600)
        self.assertFalse((self.BANK_DIR / "_tmp_worldgen").exists(), "Temp worldgen dir must be deleted")

        map_splits = (
            json.loads(self.MAP_SPLITS.read_text(encoding="utf-8"))
            if self.MAP_SPLITS.is_file()
            else None
        )

        seen_arena_ids: set[int] = set()
        seen_worlds_by_split: dict[str, set[tuple[int, int, int]]] = {}

        for split_name in ea.SPLIT_NAMES:
            split_id = ea.SPLIT_TO_ID[split_name]
            bin_path = self.BANK_DIR / f"{split_name}.bin"
            self.assertTrue(bin_path.is_file(), f"Missing {bin_path}")

            actual_sha = hashlib.sha256(bin_path.read_bytes()).hexdigest()
            self.assertEqual(actual_sha, manifest["splits"][split_name]["sha256"])

            meta, arenas = ea.read_arena_bank(bin_path)
            self.assertEqual(meta["split"], split_id)
            self.assertEqual(len(arenas), manifest["splits"][split_name]["num_arenas"])
            self.assertGreater(len(arenas), 0)

            # All 3 sources must be represented in every split
            sources_present = {ea.SOURCE_NAMES[a.source] for a in arenas}
            self.assertEqual(sources_present, set(ea.SOURCE_NAMES), f"Split {split_name} missing source(s)")

            # Both shards must be represented
            shards_present = {ea.SHARD_NAMES[a.shard] for a in arenas}
            self.assertEqual(shards_present, {"surface", "caves"})

            # All 15 archetypes should be present in train/val/test
            archs_present = {ea.ARCHETYPE_NAMES[a.archetype] for a in arenas}
            self.assertEqual(archs_present, set(ea.ARCHETYPE_NAMES), f"Split {split_name} missing archetype(s)")

            world_keys: set[tuple[int, int, int]] = set()
            for a in arenas:
                self.assertEqual(a.split, split_id)
                self.assertNotIn(a.arena_id, seen_arena_ids, f"Duplicate arena_id {a.arena_id}")
                seen_arena_ids.add(a.arena_id)
                world_keys.add((a.source, a.shard, a.source_world_id))

                errs = ea.validate_arena_record(a)
                self.assertEqual(errs, [], f"Arena {a.arena_id} ({split_name}) failed validation: {errs}")

                # Verify map_dataset_10k source maps genuinely belong to splits.json[shard][split_name]
                if map_splits is not None and a.source == ea.SOURCE_TO_ID["map_dataset_10k"]:
                    shard_name = ea.SHARD_NAMES[a.shard]
                    expected_fname = f"map_{a.source_world_id:05d}.npz"
                    self.assertIn(
                        expected_fname,
                        map_splits[shard_name][split_name],
                        f"{expected_fname} leaked into {split_name}!",
                    )

            seen_worlds_by_split[split_name] = world_keys

        # Strictly ZERO overlap of (source, shard, source_world_id) across train, val, and test!
        self.assertTrue(seen_worlds_by_split["train"].isdisjoint(seen_worlds_by_split["val"]))
        self.assertTrue(seen_worlds_by_split["train"].isdisjoint(seen_worlds_by_split["test"]))
        self.assertTrue(seen_worlds_by_split["val"].isdisjoint(seen_worlds_by_split["test"]))

        # Verify canonical benchmarks exist in both val and test
        for eval_split in ("val", "test"):
            self.assertEqual(
                set(manifest["canonical_benchmarks"][eval_split].keys()),
                set(ea.BENCHMARK_KINDS),
            )


if __name__ == "__main__":
    unittest.main()
