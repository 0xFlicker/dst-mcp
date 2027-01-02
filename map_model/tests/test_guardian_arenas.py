"""Tiny, invented save records for exact room extraction. No installed game required."""

import base64
import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from map_model.generate_maps import generate_shard
from map_model.guardian_arenas import extract_room, import_dataset, write_banks
from map_model.v3.taxonomy import TAXONOMY_HASH_V3


class GuardianArenas(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)

    def fixture(self, *, width=24, height=21, x=2, z=-4, shard="cave", extra="", walls=7, pillars=4):
        tiles = np.arange(width * height, dtype="<u2").reshape(height, width)
        terrain = base64.b64encode(tiles.tobytes()).decode()
        body = f'prefab="{shard}",width={width},height={height},tiles="{terrain}"'
        grid = np.full_like(tiles, 3)
        grid[:, :8] = 1
        grid[2, 5] = 0
        body += ',nodeidtilemap="' + base64.b64encode(grid.tobytes()).decode() + '"'
        body += ',topology={ids={"left","outside","right"},nodes={{tags={"noquaker"}},{tags={}},{tags={"Nightmare"}}}}'
        parts = ['tablefunctions["map_fn"] = function() return {' + body + '} end savedata["map"]']

        def add(name, rows):
            entries = ",".join(f"{{z={z+b},data={{x=85,z=2}},x={x+a}}}" for a, b in rows)
            parts.append(f'tablefunctions["ents_{name}_fn"] = function() return {{{entries}}} end')

        add("minotaur_spawner", [(0, 0)])
        add("pillar_ruins", [(j + 0.125, j - 0.625) for j in range(pillars)])
        add("wall_ruins", [(20, j) for j in range(walls)])
        add("brokenwall_ruins", [(-20, j) for j in range(6)])
        add("flower_cave_double", [(11.5, -32), (32, 0)])
        add("dropperweb", [(31.5, -31.75)])
        add("cave_fern", [(14, 2), (30, 6)])
        add("rabbithouse", [(23, 29)])
        path = self.root / "save"
        path.write_text("\n".join(parts + [extra]))
        return path, tiles

    def test_exact_native_crop_and_objects(self):
        save, tiles = self.fixture()
        room = extract_room(save)
        self.assertEqual(room["id"], hashlib.sha256(save.read_bytes()).hexdigest())
        # The chosen x, z sit on the boundary of tile 13, 10.
        self.assertEqual(room["tiles"], tiles[2:18, 5:21].tolist())
        self.assertEqual(room["node_ids"][0][:4], [0, 1, 1, 2])
        self.assertEqual(room["nodes"], [{"id": "left", "tags": ["noquaker"]},
                                         {"id": "right", "tags": ["Nightmare"]}])
        by_name = {}
        for o in room["objects"]:
            by_name.setdefault(o["prefab"], []).append((o["x"], o["z"]))
        self.assertEqual(by_name["minotaur_spawner"], [(0, 0)])
        self.assertEqual(by_name["pillar_ruins"][1], (1.125, 0.375))
        self.assertEqual(len(by_name["wall_ruins"]), 7)
        self.assertEqual(len(by_name["brokenwall_ruins"]), 6)
        self.assertEqual(by_name["flower_cave_double"], [(11.5, -32)])
        self.assertEqual(by_name["dropperweb"], [(31.5, -31.75)])
        self.assertEqual(by_name["cave_fern"], [(14, 2)])
        self.assertNotIn("rabbithouse", by_name)

    def test_neighboring_ruins_props_are_retained(self):
        props = ["pandoraschest", "rocks", "ruins_chipbowl", "ruins_rubble_chair", "ruins_rubble_vase"]
        extra = "\n".join(
            f'tablefunctions["ents_{name}_fn"] = function() return {{{{x={i+11},z=-18}}}} end'
            for i, name in enumerate(props)
        )
        objects = extract_room(self.fixture(extra=extra, pillars=5)[0])["objects"]
        self.assertEqual(sum(o["prefab"] == "pillar_ruins" for o in objects), 5)
        for i, name in enumerate(props):
            self.assertIn(dict(prefab=name, x=9+i, z=-14), objects)

    def test_invalid_or_incomplete_saves(self):
        entity = 'tablefunctions["ents_{}_fn"] = function() return {{{{x=2,z=-4}}}} end'
        for args, reason in [
            (dict(shard="forest"), "disagrees"),
            (dict(x=1.5), "off the native tile boundary"),
            (dict(z=36), "beyond the source map"),
            (dict(walls=6), "Expected 7 wall_ruins"),
            (dict(pillars=3), "Expected 4 pillar_ruins"),
            (dict(extra=entity.format("minotaur_spawner")), "exactly one"),
            (dict(extra=entity.format("rabbithouse")), "Unsupported Guardian room object"),
        ]:
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, reason):
                extract_room(self.fixture(**args)[0])

    def test_order_independent_split_and_duplicate_rejection(self):
        first = extract_room(self.fixture()[0])
        second = extract_room(self.fixture(x=-2)[0])
        other = self.root / "other"
        other.mkdir()
        write_banks([first, second], self.root, 1)
        write_banks([second, first], other, 1)
        ids = set()
        for split in ("train", "val"):
            path = self.root / f"{split}.json"
            self.assertEqual(path.read_bytes(), (other / path.name).read_bytes())
            bank = json.loads(path.read_bytes())
            self.assertEqual(bank["schema"], "dst_guardian_rooms_v2")
            self.assertEqual(bank["split"], split)
            self.assertEqual(len(bank["rooms"]), 1)
            ids.add(bank["rooms"][0]["id"])
        self.assertEqual(ids, {first["id"], second["id"]})
        with self.assertRaisesRegex(ValueError, "Duplicate source"):
            write_banks([first, first], self.root, 1)
        with self.assertRaisesRegex(ValueError, "Duplicate Guardian room geometry"):
            write_banks([first, dict(first, id=second["id"])], self.root, 1)
        with self.assertRaises(FileExistsError):
            write_banks([first, second], self.root, 1)

    def test_sealed_dir_and_flag_persist_sealed_marker_across_copies(self):
        from sim.native_train.env import check_guardian_bank, is_verified_locked_test_bank

        first = extract_room(self.fixture()[0])
        second = extract_room(self.fixture(x=-2)[0])
        sealed_dir = self.root / "sealed"
        sealed_dir.mkdir()
        write_banks([first, second], sealed_dir, 1)
        sealed_val = sealed_dir / "val.json"
        sealed_train = sealed_dir / "train.json"
        val_data = json.loads(sealed_val.read_bytes())
        train_data = json.loads(sealed_train.read_bytes())
        self.assertTrue(val_data.get("sealed") is True, "sealed/val.json must persist sealed=true in JSON")
        self.assertNotIn("sealed", train_data)

        # Copying sealed/val.json to an unsealed directory must STILL enforce locked-test gating!
        copied = self.root / "unsealed_copy" / "val.json"
        copied.parent.mkdir()
        copied.write_bytes(sealed_val.read_bytes())
        with self.assertRaises(ValueError):
            check_guardian_bank(copied, "val", allow_locked_test=False)
        check_guardian_bank(copied, "val", allow_locked_test=True)
        self.assertTrue(
            is_verified_locked_test_bank({"allow_locked_test_eval": True, "arena_bank_path": str(copied)}, True),
            "copied sealed Guardian bank must remain classified as locked_test",
        )

        # Explicit sealed=True flag in a non-'sealed' directory also persists sealed=true
        explicit_dir = self.root / "explicit_out"
        explicit_dir.mkdir()
        write_banks([first, second], explicit_dir, 1, sealed=True)
        self.assertTrue(json.loads((explicit_dir / "val.json").read_bytes()).get("sealed") is True)

    def test_archive_retains_assignment_without_opening_test_sources(self):
        raw = self.root / "raw_gz" / "caves"
        raw.mkdir(parents=True)
        plots = {"train": ["a.npz", "b.npz"], "val": ["c.npz"], "test": ["absent.npz"]}
        manifest = dict(format_version=3, taxonomy_hash=TAXONOMY_HASH_V3, caves=plots)
        index = self.root / "splits.json"
        index.write_text(json.dumps(manifest))
        ids = {}
        for name, x in (("a", 2), ("b", 1.5), ("c", -2)):
            source = self.fixture(x=x)[0].read_bytes()
            ids[name] = hashlib.sha256(source).hexdigest()
            (raw / f"{name}.lua.gz").write_bytes(gzip.compress(source))
        import_dataset(self.root, self.root, 1)
        for split, key in (("train", "a"), ("val", "c")):
            bank = json.loads((self.root / f"{split}.json").read_bytes())
            self.assertEqual([r["id"] for r in bank["rooms"]], [ids[key]])
        skips = json.loads((self.root / "skipped.json").read_bytes())
        self.assertEqual([r["source"] for r in skips], ["b.lua.gz"])
        self.assertIn("off the native tile boundary", skips[0]["reason"])
        plots["test"].append("a.npz")
        index.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "Duplicate source in cave split manifest"):
            import_dataset(self.root, self.root, 1)

    def test_fresh_room_consumer_runs_before_save_disposal_and_bypasses_map_cache(self):
        save, _ = self.fixture()
        source = save.read_bytes()
        rooms = []

        def fake_server(argv, **kwargs):
            temp_root = Path(argv[argv.index("-persistent_storage_root") + 1])
            self.assertEqual(temp_root.parent, self.root)
            self.assertEqual(argv[argv.index("-port") + 1], "11002")
            shard = temp_root / "dst-gen" / "MapGen" / "Master"
            self.assertTrue((shard / "worldgenoverride.lua").exists())
            f = shard / "save" / "session" / "fixture" / "0000000002"
            f.parent.mkdir(parents=True)
            f.write_bytes(source.ljust(100001, b" "))
            f.with_suffix(".meta").touch()
            return mock.Mock()

        def on_save(path):
            room = extract_room(path)
            rooms.append(room)
            return room["id"]

        with mock.patch("map_model.generate_maps.spawn_child_process", side_effect=fake_server), \
                mock.patch("map_model.generate_maps.stop_child_process"), \
                mock.patch("map_model.generate_maps.is_valid_map_file", return_value=True):
            failures = generate_shard(Path("fake"), self.root, "caves", 1, 1, on_save=on_save)
        self.assertEqual(failures, 0)
        self.assertEqual(len(rooms), 1)
        self.assertEqual(rooms[0]["tiles"], extract_room(save)["tiles"])
        self.assertEqual(list(self.root.iterdir()), [save])
