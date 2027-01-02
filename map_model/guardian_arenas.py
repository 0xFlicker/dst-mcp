"""Extract measured Guardian rooms from local offline DST worldgen saves.

Generate both banks together. The simulator's 64-unit crop retains the native
terrain and the spawner's exact position relative to all room props. The
perimeter retains lights and webs, excluding adjacent room loot and inhabitants.

    python -m map_model.guardian_arenas --train 128 --val 32 --workers 4 \
        --out-dir .local/guardian
    python -m map_model.guardian_arenas --save PATH --out-dir .local/one-room
    python -m map_model.guardian_arenas --dataset V3_DIR --out-dir .local/guardian-v3
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import threading
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Sequence

import numpy as np

from ._lifecycle import arm_parent_exit_watchdog, terminate_registered_children
from .generate_maps import _host_port_lock, generate_shard, resolve_dst_server_bin
from .parse_save import _parse_tiles, entity_positions, map_body_and_shard, node_map_and_tags
from .taxonomy import TILE_SIZE_WORLD, tile_to_world, world_to_tile
from .v3.taxonomy import TAXONOMY_HASH_V3

SCHEMA = "dst_guardian_rooms_v2"
SPAWNER = "minotaur_spawner"
STRUCTURES = {SPAWNER: 1, "pillar_ruins": 4, "wall_ruins": 7, "brokenwall_ruins": 6}
FLOWERS = {"flower_cave", "flower_cave_double", "flower_cave_triple"}
ROOM = STRUCTURES.keys() | FLOWERS | {
    "lichen", "cave_fern", "pandoraschest", "rocks", "ruins_chipbowl",
    "ruins_rubble_chair", "ruins_rubble_vase",
}
PERIMETER = FLOWERS | {"dropperweb"}


class UnsupportedRoom(ValueError):
    """A valid source map that cannot be represented by this room schema."""


def extract_room(save: Path) -> dict:
    """Read a single worldgen save without modifying it or copying its source."""
    raw = save.read_bytes()
    if save.suffix == ".gz":
        raw = gzip.decompress(raw)
    text = raw.decode("utf-8", errors="replace")
    body, _ = map_body_and_shard(text, save, "caves")
    width, height, tiles = _parse_tiles(body)
    positions = list(entity_positions(text))
    bosses = [(x, z) for name, x, z in positions if name == SPAWNER]
    if len(bosses) != 1:
        raise UnsupportedRoom(f"Expected exactly one {SPAWNER}, found {len(bosses)}")
    bx, bz = bosses[0]
    tx, tz = world_to_tile(bx, bz, width, height)
    cx, cz = tile_to_world(tx, tz, width, height)
    if (cx - bx, cz - bz) != (TILE_SIZE_WORLD / 2,) * 2:
        raise UnsupportedRoom("Guardian spawner is off the native tile boundary")
    if not (8 <= tx <= width - 8 and 8 <= tz <= height - 8):
        raise UnsupportedRoom("Guardian crop extends beyond the source map")
    crop = tiles[tz - 8 : tz + 8, tx - 8 : tx + 8]
    # The native mini-quake checks area tags at the collision and debris
    # locations. Keep every touched node, including neighboring rooms.
    grid, nodes = node_map_and_tags(body, width, height)
    local = grid[tz - 8 : tz + 8, tx - 8 : tx + 8]
    used = np.unique(local[local != 0])
    if not local[8, 8] or used[-1] > len(nodes):
        raise UnsupportedRoom("Missing Guardian area topology")
    lookup = np.zeros(len(nodes) + 1, dtype=np.uint16)
    lookup[used] = np.arange(1, len(used) + 1)

    objects = []
    for prefab, wx, wz in positions:
        x, z = wx - bx, wz - bz
        if not math.isfinite(x) or not math.isfinite(z):
            raise ValueError(f"Non-finite coordinates for {prefab}")
        if max(abs(x), abs(z)) <= 20:
            if prefab not in ROOM:
                raise UnsupportedRoom(f"Unsupported Guardian room object {prefab}")
        elif not (-32 <= x < 32 and -32 <= z < 32 and prefab in PERIMETER):
            continue
        objects.append({"prefab": prefab, "x": x, "z": z})
    counts = Counter(o["prefab"] for o in objects)
    for prefab, expected in STRUCTURES.items():
        # An adjacent set piece can put another pillar inside the crop.
        if prefab == "pillar_ruins" and counts[prefab] > expected:
            continue
        if counts[prefab] != expected:
            raise UnsupportedRoom(f"Expected {expected} {prefab}, found {counts[prefab]}")
    objects.sort(key=lambda o: (o["prefab"], o["x"], o["z"]))
    return {"id": hashlib.sha256(raw).hexdigest(), "tiles": crop.tolist(), "objects": objects,
            "node_ids": lookup[local].tolist(), "nodes": [nodes[int(i) - 1] for i in used]}


def _write_splits(train: Sequence[dict], val: Sequence[dict], out: Path, *, sealed: bool | None = None) -> None:
    rooms = [*train, *val]
    if len({r["id"] for r in rooms}) != len(rooms):
        raise ValueError("Duplicate source save")
    if len({json.dumps([r["tiles"], r["objects"]]) for r in rooms}) != len(rooms):
        raise ValueError("Duplicate Guardian room geometry")
    seal_val = any(p.lower() == "sealed" for p in out.expanduser().resolve().parts) if sealed is None else bool(sealed)
    for split, rows in (("train", train), ("val", val)):
        if rows:
            payload = {"schema": SCHEMA, "split": split, "rooms": rows}
            if seal_val and split != "train":
                payload["sealed"] = True
            path = out / f"{split}.json"
            with path.open("x", encoding="utf-8") as f:
                json.dump(payload, f, allow_nan=False, separators=(",", ":"))
                f.write("\n")
            print(f"{split}: {len(rows)} rooms, sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}")


def write_banks(rooms: Sequence[dict], out: Path, validation_count: int, *, sealed: bool | None = None) -> None:
    """Stable split by source digest, independent of worker completion order."""
    if not 0 <= validation_count < len(rooms):
        raise ValueError("The split must leave at least one training room")
    ordered = sorted(rooms, key=lambda r: r["id"])
    _write_splits(ordered[validation_count:], ordered[:validation_count], out, sealed=sealed)


def _archive_room(path: Path) -> dict | str:
    try:
        return extract_room(path)
    except UnsupportedRoom as exc:
        return str(exc)


def import_dataset(dataset: Path, out: Path, workers: int, *, sealed: bool | None = None) -> None:
    """Use the v3 split assignments. Only train and val raw saves are opened."""
    manifest = json.loads((dataset / "splits.json").read_bytes())
    if manifest["format_version"] != 3 or manifest["taxonomy_hash"] != TAXONOMY_HASH_V3:
        raise ValueError("Expected a v3 map dataset")
    splits = manifest["caves"]
    names = [name for split in ("train", "val", "test") for name in splits[split]]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate source in cave split manifest")
    banks = {"train": [], "val": []}
    skips = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for split, rooms in banks.items():
            paths = []
            for name in splits[split]:
                if Path(name).name != name or not name.endswith(".npz"):
                    raise ValueError(f"Unexpected map filename {name!r}")
                src = dataset / "raw_gz" / "caves" / Path(name).with_suffix(".lua.gz")
                if src.is_symlink() or not src.is_file():
                    raise ValueError(f"Missing or linked source save {src}")
                paths.append(src)
            results = pool.map(_archive_room, paths, chunksize=4)
            for index, (path, result) in enumerate(zip(paths, results), start=1):
                if isinstance(result, str):
                    skips.append(dict(split=split, source=path.name, reason=result))
                else:
                    rooms.append(result)
                if index % 500 == 0 or index == len(paths):
                    print(f"{split} {index}/{len(paths)} reviewed, {len(rooms)} retained", flush=True)
    if skips:
        with (out / "skipped.json").open("x", encoding="utf-8") as f:
            json.dump(skips, f, indent=2)
        print("Skipped", dict(Counter(r["reason"] for r in skips)))
    if not all(banks.values()):
        raise ValueError("Both splits need usable rooms")
    _write_splits(banks["train"], banks["val"], out, sealed=sealed)


def generate_rooms(out: Path, count: int, workers: int) -> list[dict]:
    rooms = []
    lock = threading.Lock()

    def collect(save: Path) -> str:
        room = extract_room(save)
        with lock:
            rooms.append(room)
        return room["id"]

    arm_parent_exit_watchdog()
    dst_bin = resolve_dst_server_bin()
    with _host_port_lock():
        try:
            failures = generate_shard(dst_bin, out, "caves", count, workers, on_save=collect)
        finally:
            terminate_registered_children()
    if failures or len(rooms) != count:
        raise RuntimeError(f"Generated {len(rooms)}/{count} rooms, {failures} failed after retries")
    return rooms


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--train", type=int, help="Number of fresh training rooms")
    source.add_argument("--save", action="append", type=Path, help="Owned worldgen save, repeatable")
    source.add_argument("--dataset", type=Path, help="V3 dataset with retained raw_gz saves and splits")
    parser.add_argument("--val", type=int, default=0, help="Number of rooms reserved for validation")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--sealed", action="store_true", help="Mark written validation bank sealed=true in JSON")
    parser.add_argument("--out-dir", type=Path, required=True, help="New private directory for bank files")
    args = parser.parse_args(argv)
    if args.workers < 1 or args.val < 0 or (args.train is not None and args.train < 1):
        parser.error("Use positive worker and train counts, and a nonnegative validation count")
    if args.save and len(args.save) <= args.val:
        parser.error("Provide enough saves for validation and at least one training room")
    if args.dataset and args.val:
        parser.error("The retained dataset already defines its own validation split")
    args.out_dir.mkdir(mode=0o700, parents=True)
    sealed_opt = True if args.sealed else None
    if args.dataset:
        import_dataset(args.dataset, args.out_dir, args.workers, sealed=sealed_opt)
        return
    if args.save:
        rooms = [extract_room(path) for path in args.save]
    else:
        rooms = generate_rooms(args.out_dir, args.train + args.val, args.workers)
    write_banks(rooms, args.out_dir, args.val, sealed=sealed_opt)


if __name__ == "__main__":
    main()
