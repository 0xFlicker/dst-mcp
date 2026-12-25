"""Parallel offline DST worldgen dataset generator.

Drives the locally installed `dontstarve_dedicated_server_nullrenderer` binary
in isolated offline worker directories, stops each server cleanly as soon as
worldgen writes its initial save (`000000*.meta`), parses the save into a
compact 1:1 tile `.npz` tensor, and deletes the temporary cluster directory.

Usage:
  .local/venv/bin/python -m map_model.generate_maps --shard both --count 5000 --workers 12
  .local/venv/bin/python -m map_model.generate_maps --smoke
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import json
import os
import queue
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .parse_save import parse_save_file, save_parsed_map
from .taxonomy import TAXONOMY_HASH, get_shard_spec

DEFAULT_DST_MAC = Path.home() / (
    "Library/Application Support/Steam/steamapps/common/"
    "Don't Starve Together/dontstarve_steam.app/Contents/MacOS/"
    "dontstarve_dedicated_server_nullrenderer"
)
DEFAULT_DATASET_DIR = Path(__file__).resolve().parent.parent / ".local" / "map_dataset"


def resolve_dst_server_bin() -> Path:
    env_dir = os.environ.get("DST_GAME_DIR")
    if env_dir:
        base = Path(env_dir)
        for rel in (
            "dontstarve_steam.app/Contents/MacOS/dontstarve_dedicated_server_nullrenderer",
            "bin64/dontstarve_dedicated_server_nullrenderer_x64.exe",
            "bin/dontstarve_dedicated_server_nullrenderer",
        ):
            cand = base / rel
            if cand.is_file():
                return cand
    if DEFAULT_DST_MAC.is_file():
        return DEFAULT_DST_MAC
    raise FileNotFoundError(
        "Could not locate dontstarve_dedicated_server_nullrenderer. "
        "Set DST_GAME_DIR or install Don't Starve Together via Steam."
    )


def generate_one_map(
    dst_bin: Path,
    out_path: Path,
    tmp_root: Path,
    shard: str,
    port: int,
    timeout_sec: float = 90.0,
) -> Tuple[bool, float, str]:
    """Generate a single DST map, parse it to `.npz`, and remove the temp cluster."""
    spec = get_shard_spec(shard)
    shutil.rmtree(tmp_root, ignore_errors=True)
    cluster_dir = tmp_root / "dst-gen" / "MapGen"
    shard_dir = cluster_dir / "Master"
    shard_dir.mkdir(parents=True, exist_ok=True)

    (cluster_dir / "cluster.ini").write_text(
        "[GAMEPLAY]\n"
        "game_mode = survival\n"
        "max_players = 1\n"
        "pvp = false\n"
        "[NETWORK]\n"
        "cluster_name = MapGen\n"
        "offline_cluster = true\n"
        "lan_only_cluster = true\n"
        "[SHARD]\n"
        "shard_enabled = false\n"
        "[MISC]\n"
        "console_enabled = true\n",
        encoding="utf-8",
    )
    (cluster_dir / "cluster_token.txt").write_text("offline_dummy_token\n", encoding="utf-8")
    (shard_dir / "server.ini").write_text(
        f"[NETWORK]\nserver_port = {port}\n"
        f"[SHARD]\nis_master = true\n"
        f"[STEAM]\nmaster_server_port = {27100 + (port % 4000)}\n"
        f"authentication_port = {31100 + (port % 4000)}\n",
        encoding="utf-8",
    )
    if spec.shard == "caves":
        (shard_dir / "worldgenoverride.lua").write_text(
            'return {\n    override_enabled = true,\n    preset = "DST_CAVE",\n}\n',
            encoding="utf-8",
        )

    t0 = time.monotonic()
    proc = subprocess.Popen(
        [
            str(dst_bin),
            "-persistent_storage_root",
            str(tmp_root),
            "-conf_dir",
            "dst-gen",
            "-cluster",
            "MapGen",
            "-shard",
            "Master",
            "-bind_ip",
            "127.0.0.1",
            "-port",
            str(port),
            "-skip_update_server_mods",
        ],
        cwd=str(dst_bin.parent),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    saved_file: Optional[Path] = None
    try:
        pattern = str(shard_dir / "save" / "session" / "*" / "000000*.meta")
        while time.monotonic() - t0 < timeout_sec:
            metas = glob.glob(pattern)
            if metas:
                cand = Path(metas[0][:-5])
                if cand.is_file() and cand.stat().st_size > 100_000:
                    saved_file = cand
                    break
            if proc.poll() is not None:
                # Check once more in case it wrote right before exiting
                metas = glob.glob(pattern)
                if metas:
                    cand = Path(metas[0][:-5])
                    if cand.is_file() and cand.stat().st_size > 100_000:
                        saved_file = cand
                break
            time.sleep(0.15)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    if saved_file is None:
        shutil.rmtree(tmp_root, ignore_errors=True)
        return False, time.monotonic() - t0, "worldgen did not produce a save file"

    try:
        parsed = parse_save_file(saved_file, shard=spec.shard)
        save_parsed_map(parsed, out_path)
    except Exception as exc:
        shutil.rmtree(tmp_root, ignore_errors=True)
        return False, time.monotonic() - t0, f"parse error: {exc}"

    shutil.rmtree(tmp_root, ignore_errors=True)
    return True, time.monotonic() - t0, f"{parsed.width}x{parsed.height} pois={len(parsed.poi_coords)}"


def write_splits(dataset_dir: Path, seed: int = 1337) -> Path:
    """Create deterministic 90/5/5 train/val/test split manifests for available shards."""
    splits: Dict[str, Dict[str, List[str]]] = {"taxonomy_hash": TAXONOMY_HASH}  # type: ignore[assignment]
    rng = random.Random(seed)
    for shard in ("surface", "caves"):
        shard_dir = dataset_dir / shard
        if not shard_dir.is_dir():
            continue
        files = sorted(p.name for p in shard_dir.glob("map_*.npz"))
        if not files:
            continue
        shuffled = list(files)
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_val = max(1, int(round(n * 0.05))) if n >= 10 else max(1, n // 5)
        n_test = max(1, int(round(n * 0.05))) if n >= 10 else max(1, n // 5)
        n_train = max(1, n - n_val - n_test)
        splits[shard] = {
            "train": sorted(shuffled[:n_train]),
            "val": sorted(shuffled[n_train : n_train + n_val]),
            "test": sorted(shuffled[n_train + n_val :]),
        }
    out = dataset_dir / "splits.json"
    out.write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8")
    return out


def generate_shard(
    dst_bin: Path,
    dataset_dir: Path,
    shard: str,
    count: int,
    workers: int,
    base_port: int,
) -> None:
    shard_dir = dataset_dir / shard
    shard_dir.mkdir(parents=True, exist_ok=True)
    todo = [
        idx
        for idx in range(count)
        if not (shard_dir / f"map_{idx:05d}.npz").is_file()
    ]
    already = count - len(todo)
    if not todo:
        print(f"[{shard}] All {count} maps already exist in {shard_dir}.")
        return

    # LAN-only DST servers strictly require server_port in [10998, 11018].
    # Cap workers to 16 so ports [11002..11017] stay unique and avoid 10999/11000.
    workers = max(1, min(workers, 16, len(todo)))
    slot_pool: "queue.Queue[int]" = queue.Queue()
    for s in range(workers):
        slot_pool.put(s)

    print(
        f"[{shard}] Generating {len(todo)} maps ({already} already present) "
        f"with {workers} parallel workers..."
    )
    t_start = time.monotonic()
    completed = 0
    failed = 0

    def _run_idx(idx: int) -> Tuple[int, bool, float, str]:
        slot = slot_pool.get()
        try:
            port = 11002 + slot
            tmp_root = dataset_dir / f"_tmp_{shard}_{idx:05d}"
            out_path = shard_dir / f"map_{idx:05d}.npz"
            dt = 0.0
            info = ""
            for _ in range(3):
                ok, dt, info = generate_one_map(dst_bin, out_path, tmp_root, shard, port)
                if ok:
                    return idx, True, dt, info
            return idx, False, dt, info
        finally:
            slot_pool.put(slot)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_run_idx, idx) for idx in todo]
        for fut in concurrent.futures.as_completed(futures):
            idx, ok, dt, info = fut.result()
            if ok:
                completed += 1
            else:
                failed += 1
                print(f"[{shard}] FAILED map_{idx:05d}: {info}", file=sys.stderr)
            done = completed + failed
            if done % max(1, min(25, len(todo) // 10 or 1)) == 0 or done == len(todo):
                elapsed = time.monotonic() - t_start
                rate = done / max(elapsed, 1e-3)
                eta = (len(todo) - done) / max(rate, 1e-3)
                print(
                    f"[{shard}] {already + completed}/{count} ok "
                    f"(failed={failed}) | {rate:.2f} maps/s | ETA {eta/60:.1f} min",
                    flush=True,
                )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate DST Overworld & Caves map dataset.")
    parser.add_argument("--shard", choices=("surface", "caves", "both"), default="both")
    parser.add_argument("--count", type=int, default=5000, help="Maps per shard.")
    parser.add_argument("--workers", type=int, default=12, help="Parallel DST worldgen workers.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--smoke", action="store_true", help="Generate 20 maps per shard for smoke verification.")
    args = parser.parse_args(argv)

    count = 20 if args.smoke else args.count
    workers = min(args.workers, count)
    dst_bin = resolve_dst_server_bin()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    shards = ("surface", "caves") if args.shard == "both" else (args.shard,)
    for i, shard in enumerate(shards):
        generate_shard(dst_bin, args.out_dir, shard, count, workers, base_port=12000 + i * 5000)

    splits_path = write_splits(args.out_dir)
    print(f"Wrote splits manifest to {splits_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
